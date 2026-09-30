//! Description of quantized tensors.
//!
//! A quantized tensor is not a single buffer: it is packed payload plus the
//! metadata needed to reconstruct real numbers from it. Modelling that as a
//! [`DType`](crate::dtype::DType) variant would let callers build tensors that
//! cannot be interpreted, so it gets its own view type instead.

use crate::shape::Shape;
use crate::tensor::{TensorMut, TensorRef};

/// Granularity at which quantization parameters are shared.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum QuantGranularity {
    /// One scale (and zero point) for the whole tensor.
    PerTensor,
    /// One per output channel, i.e. per row of a weight matrix.
    PerChannel,
    /// One per token, i.e. per row of an activation matrix. Computed at runtime.
    PerToken,
    /// One per contiguous run of `size` elements along the reduction axis.
    PerGroup {
        /// Number of elements sharing a scale. Typically 32, 64 or 128.
        size: usize,
    },
    /// One per two-dimensional `rows × cols` tile — a block scale. The FP8
    /// block-scale schemes use this in two shapes: `rows == 1` for a per-token
    /// activation scale that still spans `cols` reduction elements (the "1×128"
    /// recipe), and a square weight tile (the "128×128" recipe).
    Block {
        /// Elements sharing a scale along the outer (row / token) axis.
        rows: usize,
        /// Elements sharing a scale along the reduction (column) axis.
        cols: usize,
    },
}

/// A concrete quantization format.
///
/// Backends advertise the exact set they accept through
/// [`Capabilities::quant_schemes`](crate::device::Capabilities::quant_schemes);
/// the engine is expected to match against that list at model-load time rather
/// than discovering gaps on the first forward pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum QuantScheme {
    /// Symmetric 8-bit integer.
    Int8 {
        /// Scale sharing granularity.
        granularity: QuantGranularity,
    },
    /// 4-bit integer, two values per byte.
    Int4 {
        /// Scale sharing granularity. `PerGroup` in practice.
        granularity: QuantGranularity,
        /// Whether a zero point is present (asymmetric) or implied to be zero.
        asymmetric: bool,
    },
    /// 8-bit float, `E4M3`.
    Fp8E4M3 {
        /// Scale sharing granularity.
        granularity: QuantGranularity,
    },
    /// NormalFloat4, as used by QLoRA.
    Nf4 {
        /// Scale sharing granularity. `PerGroup` in practice.
        granularity: QuantGranularity,
    },
}

/// How the packed payload of a quantized tensor is arranged.
///
/// Two backends can both claim `Int4 { PerGroup { 128 }, .. }` and still
/// disagree on bit interleaving. This field makes that disagreement explicit,
/// so the engine can pick a checkpoint format the backend actually reads
/// instead of silently producing garbage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PackFormat {
    /// Values in ascending index order, no interleaving. The reference format.
    Linear,
    /// AWQ / GPTQ-style interleaving used by many CUDA kernels.
    Interleaved {
        /// Backend-defined interleave identifier, e.g. a lane count.
        variant: u16,
    },
}

/// Physical arrangement of a quantized tensor's block scales.
///
/// The scale *values* are the same either way; this changes only where block
/// `(mb, kb)` — the `mb`-th block along the outer/token axis, `kb`-th along the
/// reduction axis — is written in the flat `scales` buffer. It is an **explicit**
/// part of the operand contract: a quantizer writes the layout the caller asks
/// for, and the consuming GEMM validates the layout it needs, so the producer
/// and consumer never diverge silently across backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ScaleLayout {
    /// Row-major over the block grid: block `(mb, kb)` at `mb · ⌈k/cols⌉ + kb`,
    /// buffer length `⌈m/rows⌉ · ⌈k/cols⌉`. Derivable from the logical shape
    /// alone and portable across backends — the reference (CPU) `quant_gemm`
    /// reads scales in this layout, and it is the default a caller assumes
    /// unless a kernel documents otherwise.
    RowMajor,
    /// MN-major, m-contiguous, padded to the FP8 TMA alignment: block `(mb, kb)`
    /// at `kb · align(⌈m/rows⌉, 4) + mb`, buffer length
    /// `⌈k/cols⌉ · align(⌈m/rows⌉, 4)`, with the pad rows
    /// `mb ∈ [⌈m/rows⌉, align(⌈m/rows⌉, 4))` **zero-filled**.
    ///
    /// This is the `sfa` layout DeepGEMM's SM90 FP8 kernel loads by TMA (upstream
    /// `get_mn_major_tma_aligned_tensor`). Only the per-token (`rows == 1`)
    /// activation scale needs it; the `128×128` weight scale (`sfb`) stays
    /// [`RowMajor`](Self::RowMajor). The alignment factor is `4` because the
    /// 16-byte TMA granule holds four f32 scales.
    MnMajorTmaAligned,
}

impl ScaleLayout {
    /// f32 scales per 16-byte TMA granule — the [`MnMajorTmaAligned`](Self::MnMajorTmaAligned)
    /// outer-block-count alignment.
    pub const TMA_F32_ALIGN: usize = 4;

    /// Number of f32 scale entries this layout needs for a block grid of
    /// `nblocks = ⌈m/rows⌉` outer blocks by `kblocks = ⌈k/cols⌉` reduction blocks.
    pub const fn num_scales(self, nblocks: usize, kblocks: usize) -> usize {
        match self {
            ScaleLayout::RowMajor => nblocks * kblocks,
            ScaleLayout::MnMajorTmaAligned => {
                kblocks * nblocks.next_multiple_of(Self::TMA_F32_ALIGN)
            }
        }
    }

    /// Flat index of block `(mb, kb)` in this layout, given the grid dims.
    pub const fn index(self, mb: usize, kb: usize, nblocks: usize, kblocks: usize) -> usize {
        match self {
            ScaleLayout::RowMajor => mb * kblocks + kb,
            ScaleLayout::MnMajorTmaAligned => {
                kb * nblocks.next_multiple_of(Self::TMA_F32_ALIGN) + mb
            }
        }
    }
}

/// A quantization format a backend accepts, paired with the block-scale layout
/// it requires for that format.
///
/// [`Capabilities::quant_schemes`](crate::device::Capabilities::quant_schemes)
/// advertises one of these per accepted scheme, so the engine can *discover* the
/// required scale placement instead of hardcoding a per-operand convention. The
/// FP8 SM90 path, for instance, needs the per-token activation scale
/// (`Block { rows: 1, .. }`) as [`MnMajorTmaAligned`](ScaleLayout::MnMajorTmaAligned)
/// and the `128×128` weight scale as [`RowMajor`](ScaleLayout::RowMajor); a
/// producer ([`QuantizedTensorMut::scale_layout`](QuantizedTensorMut)) writes,
/// and the consuming quantized GEMM validates, exactly the layout named here.
///
/// The layout travels *with* the scheme rather than in a parallel list precisely
/// so the two cannot drift apart: a backend cannot advertise a scheme without
/// also committing to the layout it reads for it. This mirrors why
/// [`PackFormat`] is explicit — the placement is a real part of the operand
/// contract, not something the engine should infer from the arch or the shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct QuantSchemeSupport {
    /// The accepted quantization format.
    pub scheme: QuantScheme,
    /// The block-scale arrangement the backend requires for `scheme`.
    pub scale_layout: ScaleLayout,
}

/// A read-only view of a quantized tensor.
#[derive(Debug, Clone, Copy)]
pub struct QuantizedTensorRef<'a> {
    /// Packed values, typically `U8` or `I32` storage.
    pub packed: TensorRef<'a>,
    /// Dequantization scales. Extents follow `scheme`'s granularity.
    pub scales: TensorRef<'a>,
    /// Zero points, present only for asymmetric schemes.
    pub zero_points: Option<TensorRef<'a>>,
    /// Per-group bias added after dequantization, used by some GPTQ exports.
    pub group_bias: Option<TensorRef<'a>>,
    /// Format the payload was quantized in.
    pub scheme: QuantScheme,
    /// Payload packing.
    pub pack: PackFormat,
    /// Physical arrangement of `scales` over the block grid.
    pub scale_layout: ScaleLayout,
    /// Logical (dequantized) extents, which `packed.desc.shape` does not carry.
    pub logical_shape: Shape,
}

/// A writable view of a quantized tensor, used as the destination of
/// quantization operations.
#[derive(Debug)]
pub struct QuantizedTensorMut<'a> {
    /// Packed values.
    pub packed: TensorMut<'a>,
    /// Dequantization scales.
    pub scales: TensorMut<'a>,
    /// Zero points, for asymmetric schemes.
    pub zero_points: Option<TensorMut<'a>>,
    /// Target format.
    pub scheme: QuantScheme,
    /// Target packing.
    pub pack: PackFormat,
    /// Physical arrangement to write `scales` in over the block grid.
    pub scale_layout: ScaleLayout,
    /// Logical (dequantized) extents.
    pub logical_shape: Shape,
}
