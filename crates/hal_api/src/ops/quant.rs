//! `Quant` group: activation/weight quantization into a packed + scaled payload.
//!
//! The group's first landed member is [`quantize`](QuantOps::quantize) — the
//! **dynamic activation quantizer** that turns a floating `src` into the
//! FP8 e4m3 block-scaled payload the quantized GEMM consumes. It is the upstream
//! half of the FP8 matmul path: [`quant_gemm`](crate::ops::matmul::MatmulOps::quant_gemm)
//! only *reads* a [`QuantizedTensorRef`](crate::quant::QuantizedTensorRef); this
//! op is the one that *produces* it, at runtime, from the previous layer's
//! activations (`activation_scheme = "dynamic"`).
//!
//! Like `quant_gemm`, the arithmetic is chosen from the operand — the destination
//! [`QuantizedTensorMut::scheme`](crate::quant::QuantizedTensorMut) — not from the
//! method name, so a future int8 or NF4 quantizer reuses this same entry point.

use crate::error::Result;
use crate::quant::QuantizedTensorMut;
use crate::stream::{LaunchCtx, LaunchInfo};
use crate::tensor::TensorRef;

/// Quantization operations: pack a floating tensor into a lower-precision payload
/// plus the scales needed to reconstruct it.
///
/// Backends that do not implement the group still implement these methods and
/// return [`KernelError::Unsupported`](crate::KernelError::Unsupported);
/// engines rule that out at start-up by checking
/// [`Capabilities::op_groups`](crate::device::Capabilities::op_groups) for
/// [`OpGroup::Quant`](crate::device::OpGroup::Quant).
pub trait QuantOps {
    /// Quantizes `src` into `out`, choosing the format from
    /// [`out.scheme`](crate::quant::QuantizedTensorMut). Today the only accepted
    /// scheme is FP8 e4m3 with a block granularity
    /// ([`Fp8E4M3 { Block { rows, cols } }`](crate::quant::QuantScheme::Fp8E4M3));
    /// with `rows == 1` this is the per-token activation recipe the quantized
    /// GEMM reads.
    ///
    /// For each `rows × cols` block of `src`, the block scale is
    /// `scale = amax / 448.0` (`amax` the block's maximum magnitude, `448.0` the
    /// largest finite e4m3 value), and each element is stored as
    /// `packed = round_to_nearest_even(src / scale)`, saturating to ±448. An
    /// all-zero block takes `scale = 1.0` and packed bytes of `0`.
    ///
    /// # Operands
    ///
    /// - `src`: `[m, k]`, dtype `F32`/`F16`/`Bf16`, **contiguous**. A strided
    ///   view must be [`materialize`](crate::ops::transform::TransformOps::materialize)d
    ///   first — quantization is contiguous-only, like every group but `Transform`.
    /// - `out.packed`: same shape as `src`, dtype
    ///   [`F8E4M3`](crate::dtype::DType::F8E4M3), contiguous.
    /// - `out.scales`: dtype [`F32`](crate::dtype::DType::F32), one entry per
    ///   `rows × cols` block, arranged as
    ///   [`out.scale_layout`](crate::quant::QuantizedTensorMut) requests:
    ///   [`RowMajor`](crate::quant::ScaleLayout::RowMajor) (length
    ///   `⌈m / rows⌉ · ⌈k / cols⌉`, block `(mb, kb)` at `mb · ⌈k / cols⌉ + kb` —
    ///   the portable, shape-derivable layout; it is what `quant_gemm` reads for
    ///   the `128×128` weight scale `sfb`) or
    ///   [`MnMajorTmaAligned`](crate::quant::ScaleLayout::MnMajorTmaAligned)
    ///   (transposed, m-contiguous, pad rows zero-filled — the DeepGEMM SM90
    ///   `sfa` layout that `quant_gemm` requires for the per-token activation
    ///   scale). Use [`ScaleLayout::num_scales`](crate::quant::ScaleLayout::num_scales)
    ///   to size the buffer.
    ///
    /// This op **moves precision, never dtype-casts the container**: `out.packed`
    /// must be `F8E4M3` and `out.scales` `F32`, or the call fails with
    /// [`DTypeMismatch`](crate::KernelError::DTypeMismatch); any other scheme is
    /// [`UnsupportedConfig`](crate::KernelError::UnsupportedConfig).
    ///
    /// # Semantics
    ///
    /// Enqueues on `lc.stream` and returns; completion is observed through stream
    /// synchronisation. Shape/dtype/device/scheme validation errors are reported
    /// eagerly from this call. Needs no workspace. The returned [`LaunchInfo`]
    /// describes what was submitted.
    fn quantize(
        &self,
        out: QuantizedTensorMut<'_>,
        src: TensorRef<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;
}
