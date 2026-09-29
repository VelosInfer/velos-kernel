//! `Quant` group: the CPU reference `quantize` — a floating→FP8-e4m3 block-scale
//! pack, and the numerical oracle for the CUDA kernel.
//!
//! This is the dynamic activation quantizer: it turns the previous layer's
//! floating activations into the FP8 e4m3 payload
//! ([`quant_gemm`](super::matmul))'s `a` operand — packed bytes plus per-block
//! f32 scales, laid out exactly as the GEMM reads them
//! (`scale[(row / rows) · kblocks + col / cols]`). See [`fp8`](super::fp8) for the
//! encoder; the block math (`scale = amax / 448`, `packed = round(v / scale)`)
//! lives here.
//!
//! Like the quantized GEMM this op does **not** route through
//! [`check_operands`](super::check_operands): its operands are deliberately of
//! mixed dtype (floating `src`, `F8E4M3` packed, `F32` scales), so it runs its
//! own validation. Dispatch mirrors [`norm`](super::norm) / [`transform`](super::transform):
//! a [`DType`]-keyed [`VariantSet`] over a type-erased fn, one generic
//! monomorphisation per *source* element type.

use hal_api::dtype::DType;
use hal_api::element::Element;
use hal_api::error::{KernelError, Result};
use hal_api::ops::quant::QuantOps;
use hal_api::quant::{QuantGranularity, QuantScheme, QuantizedTensorMut, ScaleLayout};
use hal_api::shape::{Layout, Shape};
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::TensorRef;
use hal_api::variant::{Variant, VariantSet};

use super::fp8::{f32_to_e4m3, E4M3_MAX};
use super::{host_ptr, CpuKernels};

/// Selection key: the *source* element type. The pack is source-dtype-generic
/// (read as `E`, widen to f32, encode), so the dtype alone picks the variant.
struct QuantizeKey {
    dtype: DType,
}

/// Type-erased signature shared by every `quantize` variant. `src` is read
/// through `E` (guaranteed by the variant's `usable` predicate); `packed` is
/// written as e4m3 bytes and `scales` as f32. `src` is `[m, k]` row-major (m =
/// product of all but the innermost axis); `layout` selects where each block's
/// scale lands (and, for the MN-major layout, zeroes the alignment padding).
type QuantizeFn = unsafe fn(
    packed: *mut u8,
    scales: *mut f32,
    src: *const u8,
    m: usize,
    k: usize,
    rows: usize,
    cols: usize,
    layout: ScaleLayout,
);

/// Registration point: one generic monomorphisation per supported source dtype.
static QUANTIZE: VariantSet<QuantizeKey, QuantizeFn> = VariantSet {
    op: "quantize",
    candidates: &[
        scalar_variant::<f32>("scalar_f32"),
        scalar_variant::<hal_api::element::f16>("scalar_f16"),
        scalar_variant::<hal_api::element::bf16>("scalar_bf16"),
    ],
};

/// One generic registration for source element type `E`.
const fn scalar_variant<E: Element>(name: &'static str) -> Variant<QuantizeKey, QuantizeFn> {
    fn usable<E: Element>(k: &QuantizeKey) -> bool {
        k.dtype == E::DTYPE
    }
    Variant {
        name,
        usable: usable::<E>,
        kernel: run::<E>,
    }
}

/// Total element count of a shape.
fn numel(shape: &Shape) -> usize {
    shape.dims[..shape.rank as usize].iter().product()
}

impl QuantOps for CpuKernels {
    fn quantize(
        &self,
        out: QuantizedTensorMut<'_>,
        src: TensorRef<'_>,
        _lc: &LaunchCtx<'_>, // inline execution: stream ordering is trivial, no workspace
    ) -> Result<LaunchInfo> {
        const OP: &str = "quantize";

        // Own validation — `check_operands` assumes one shared dtype, but this
        // op's operands are deliberately mixed (float src, F8E4M3 packed, F32
        // scales).
        for d in [out.packed.device, out.scales.device, src.device] {
            if d != self.device {
                return Err(KernelError::DeviceMismatch { op: OP, expected: self.device, actual: d });
            }
        }
        // Container dtypes are fixed: this op packs into F8E4M3 + F32 scales.
        if out.packed.desc.dtype != DType::F8E4M3 {
            return Err(KernelError::DTypeMismatch {
                op: OP,
                expected: DType::F8E4M3,
                actual: out.packed.desc.dtype,
            });
        }
        if out.scales.desc.dtype != DType::F32 {
            return Err(KernelError::DTypeMismatch {
                op: OP,
                expected: DType::F32,
                actual: out.scales.desc.dtype,
            });
        }
        // Only FP8 e4m3 block-scale is implemented today.
        let (rows, cols) = match out.scheme {
            QuantScheme::Fp8E4M3 { granularity: QuantGranularity::Block { rows, cols } } => (rows, cols),
            other => {
                return Err(KernelError::UnsupportedConfig {
                    op: OP,
                    detail: format!("quantize reference accepts only Fp8E4M3 block-scale, got {other:?}"),
                });
            }
        };
        if rows == 0 || cols == 0 {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: "block dims must be non-zero".into(),
            });
        }
        // Contiguous only; a strided view must be `materialize`d first.
        for layout in [src.desc.layout, out.packed.desc.layout] {
            if layout != Layout::Contiguous {
                return Err(KernelError::UnsupportedConfig {
                    op: OP,
                    detail: "quantize requires contiguous src and packed (materialize a strided view first)".into(),
                });
            }
        }
        // packed carries the same logical shape as src.
        if out.packed.desc.shape != src.desc.shape {
            return Err(KernelError::ShapeMismatch {
                op: OP,
                expected: format!("{:?}", &src.desc.shape.dims[..src.desc.shape.rank as usize]),
                actual: format!("{:?}", &out.packed.desc.shape.dims[..out.packed.desc.shape.rank as usize]),
            });
        }

        // Fold to 2-D `[m, k]`: the innermost axis is the reduction axis (`cols`
        // blocks), everything outer is the token axis (`rows` blocks).
        let rank = src.desc.shape.rank as usize;
        if rank == 0 {
            return Err(KernelError::InvalidArgument { op: OP, detail: "quantize needs rank >= 1".into() });
        }
        let k = src.desc.shape.dims[rank - 1];
        let m: usize = src.desc.shape.dims[..rank - 1].iter().product::<usize>().max(1);
        let nblocks = m.div_ceil(rows);
        let kblocks = k.div_ceil(cols);

        // scales must be exactly one f32 per block, in the requested layout
        // (the MN-major layout pads the outer-block count up to the TMA granule).
        let want_scales = out.scale_layout.num_scales(nblocks, kblocks);
        let got_scales = numel(&out.scales.desc.shape);
        if got_scales != want_scales {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!(
                    "scales length {got_scales} != {want_scales} for {:?}",
                    out.scale_layout
                ),
            });
        }

        let key = QuantizeKey { dtype: src.desc.dtype };
        let variant = QUANTIZE.select(&key)?;
        // SAFETY: dtype-checked pointers; `m`/`k` describe in-bounds elements of
        // both the contiguous src and packed buffers; scales sized above.
        unsafe {
            (variant.kernel)(
                host_ptr(out.packed.ptr),
                host_ptr(out.scales.ptr) as *mut f32,
                host_ptr(src.ptr),
                m,
                k,
                rows,
                cols,
                out.scale_layout,
            );
        }
        Ok(LaunchInfo::with_variant(variant.name))
    }
}

// ── variant ──────────────────────────────────────────────────────────────────

/// Rank-generic (folded to `[m, k]`) FP8 e4m3 block-scale pack, one per
/// [`Element`]. For each `rows × cols` block: `amax = max|src|`,
/// `scale = amax / 448` (`1.0` for an all-zero block), then every element is
/// stored as `e4m3_round_rne(src / scale)`. Each block's scale is written at
/// [`ScaleLayout::index`]; the packed bytes are always dense `[m, k]` row-major
/// (only the *scales* change layout). For [`ScaleLayout::MnMajorTmaAligned`] the
/// alignment-pad rows are zero-filled up front so the DeepGEMM TMA load of the
/// final `(block_m, 1)` tile reads defined values.
///
/// # Safety
///
/// `packed` and `src` must address `m*k` in-bounds elements (packed as bytes,
/// src as `E`), and `scales` must hold `layout.num_scales(⌈m/rows⌉, ⌈k/cols⌉)`
/// f32s.
unsafe fn run<E: Element>(
    packed: *mut u8,
    scales: *mut f32,
    src: *const u8,
    m: usize,
    k: usize,
    rows: usize,
    cols: usize,
    layout: ScaleLayout,
) {
    unsafe {
        let src = src as *const E;
        let kblocks = k.div_ceil(cols);
        let nblocks = m.div_ceil(rows);
        // MN-major carries alignment padding the block loop never visits; zero it
        // first so those entries are defined (the row-major layout has no pad).
        if layout == ScaleLayout::MnMajorTmaAligned {
            for i in 0..layout.num_scales(nblocks, kblocks) {
                *scales.add(i) = 0.0;
            }
        }
        let mut br = 0;
        let mut r0 = 0;
        while r0 < m {
            let r1 = (r0 + rows).min(m);
            for bc in 0..kblocks {
                let c0 = bc * cols;
                let c1 = (c0 + cols).min(k);

                // 1) block max-abs.
                let mut amax = 0f32;
                for r in r0..r1 {
                    for c in c0..c1 {
                        let v = (*src.add(r * k + c)).to_f32().abs();
                        if v > amax {
                            amax = v;
                        }
                    }
                }

                // 2) block scale (an all-zero block keeps scale 1, bytes 0).
                let scale = if amax == 0.0 { 1.0 } else { amax / E4M3_MAX };
                *scales.add(layout.index(br, bc, nblocks, kblocks)) = scale;

                // 3) encode every element of the block.
                for r in r0..r1 {
                    for c in c0..c1 {
                        let v = (*src.add(r * k + c)).to_f32();
                        *packed.add(r * k + c) = f32_to_e4m3(v / scale);
                    }
                }
            }
            br += 1;
            r0 += rows;
        }
    }
}

#[cfg(test)]
mod tests {
    use core::marker::PhantomData;

    use hal_api::device::{DeviceId, DeviceKind};
    use hal_api::memory::Workspace;
    use hal_api::quant::PackFormat;
    use hal_api::shape::{Shape, MAX_RANK};
    use hal_api::stream::StreamPriority;
    use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut};

    use super::*;
    use crate::ops::fp8::fp8_e4m3_to_f32;

    fn dev() -> DeviceId {
        DeviceId { kind: DeviceKind::Cpu, index: 0 }
    }
    fn dptr<T>(v: &[T]) -> DevicePtr {
        DevicePtr { base: v.as_ptr() as u64, byte_offset: 0 }
    }
    fn shape(dims: &[usize]) -> Shape {
        let mut s = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
        s.dims[..dims.len()].copy_from_slice(dims);
        s
    }
    fn desc(dt: DType, dims: &[usize]) -> TensorDesc {
        TensorDesc { dtype: dt, shape: shape(dims), layout: Layout::Contiguous }
    }
    fn block(rows: usize, cols: usize) -> QuantScheme {
        QuantScheme::Fp8E4M3 { granularity: QuantGranularity::Block { rows, cols } }
    }

    /// Drives the full trait entry point (validation + launch) over host buffers.
    fn call(out: QuantizedTensorMut<'_>, src: TensorRef<'_>) -> Result<LaunchInfo> {
        let k = CpuKernels::new(dev());
        let stream = crate::stream::CpuStream::new(dev(), StreamPriority::Normal);
        let ws = Workspace { ptr: DevicePtr { base: 0, byte_offset: 0 }, size: 0, lifetime: PhantomData };
        let lc = LaunchCtx { stream: &stream, workspace: ws };
        k.quantize(out, src, &lc)
    }

    #[test]
    fn dispatch_is_keyed_by_src_dtype() {
        let name = |d| QUANTIZE.select(&QuantizeKey { dtype: d }).map(|v| v.name);
        assert_eq!(name(DType::F32).unwrap(), "scalar_f32");
        assert_eq!(name(DType::F16).unwrap(), "scalar_f16");
        assert_eq!(name(DType::Bf16).unwrap(), "scalar_bf16");
        assert!(matches!(
            QUANTIZE.select(&QuantizeKey { dtype: DType::F64 }),
            Err(KernelError::UnsupportedConfig { .. })
        ));
    }

    /// Per-token (`rows == 1`) FP8 e4m3 pack: scales are exactly `amax / 448`,
    /// laid out row-major `[m, ⌈k/cols⌉]`, and dequant reconstructs each element
    /// within the block's e4m3 tolerance. The block max reconstructs exactly.
    #[test]
    fn quantizes_per_token_block_scale() {
        const M: usize = 3;
        const K: usize = 8;
        const ROWS: usize = 1;
        const COLS: usize = 4;
        let kblocks = K.div_ceil(COLS); // 2
        let nblocks = M.div_ceil(ROWS); // 3

        // Deterministic, block-varying magnitudes.
        let src: Vec<f32> =
            (0..M * K).map(|i| ((i as f32) * 0.37).sin() * (1.0 + (i % 5) as f32)).collect();
        let packed = vec![0u8; M * K];
        let scales = vec![0f32; nblocks * kblocks];

        let src_t = TensorRef {
            ptr: dptr(&src),
            desc: desc(DType::F32, &[M, K]),
            device: dev(),
            lifetime: PhantomData,
        };
        let out = QuantizedTensorMut {
            packed: TensorMut { ptr: dptr(&packed), desc: desc(DType::F8E4M3, &[M, K]), device: dev(), lifetime: PhantomData },
            scales: TensorMut { ptr: dptr(&scales), desc: desc(DType::F32, &[nblocks * kblocks]), device: dev(), lifetime: PhantomData },
            zero_points: None,
            scheme: block(ROWS, COLS),
            pack: PackFormat::Linear,
            scale_layout: ScaleLayout::RowMajor,
            logical_shape: shape(&[M, K]),
        };
        call(out, src_t).expect("quantize should succeed");

        for r in 0..M {
            for bc in 0..kblocks {
                let amax = (bc * COLS..((bc + 1) * COLS).min(K))
                    .map(|c| src[r * K + c].abs())
                    .fold(0f32, f32::max);
                let want = if amax == 0.0 { 1.0 } else { amax / 448.0 };
                assert_eq!(scales[r * kblocks + bc], want, "scale[{r},{bc}]");
            }
        }

        for r in 0..M {
            for c in 0..K {
                let s = scales[r * kblocks + c / COLS];
                let recon = fp8_e4m3_to_f32(packed[r * K + c]) * s;
                let v = src[r * K + c];
                // 3-bit mantissa → ≤ 1/16 relative, plus the subnormal floor.
                let tol = 0.07 * v.abs() + s * 2f32.powi(-9) + 1e-6;
                assert!((recon - v).abs() <= tol, "recon {recon} vs {v} (tol {tol})");
            }
        }
    }

    /// The `MnMajorTmaAligned` layout transposes each block's scale to
    /// `kb·align(nblocks,4)+mb`, zero-fills the alignment-pad rows, and leaves
    /// the packed bytes byte-identical to the row-major pack (only the scale
    /// placement changes).
    #[test]
    fn quantizes_mn_major_tma_aligned_layout() {
        const M: usize = 3; // nblocks = 3 → aligned up to 4 (one pad row)
        const K: usize = 8;
        const ROWS: usize = 1;
        const COLS: usize = 4;
        let kblocks = K.div_ceil(COLS); // 2
        let nblocks = M.div_ceil(ROWS); // 3
        let aligned = nblocks.next_multiple_of(ScaleLayout::TMA_F32_ALIGN); // 4

        let src: Vec<f32> =
            (0..M * K).map(|i| ((i as f32) * 0.29).cos() * (1.0 + (i % 3) as f32)).collect();
        let src_t = || TensorRef {
            ptr: dptr(&src),
            desc: desc(DType::F32, &[M, K]),
            device: dev(),
            lifetime: PhantomData,
        };
        let mk_out = |packed: &[u8], scales: &[f32], layout: ScaleLayout| QuantizedTensorMut {
            packed: TensorMut { ptr: dptr(packed), desc: desc(DType::F8E4M3, &[M, K]), device: dev(), lifetime: PhantomData },
            scales: TensorMut { ptr: dptr(scales), desc: desc(DType::F32, &[scales.len()]), device: dev(), lifetime: PhantomData },
            zero_points: None,
            scheme: block(ROWS, COLS),
            pack: PackFormat::Linear,
            scale_layout: layout,
            logical_shape: shape(&[M, K]),
        };

        let rm_packed = vec![0u8; M * K];
        let rm_scales = vec![0f32; nblocks * kblocks];
        call(mk_out(&rm_packed, &rm_scales, ScaleLayout::RowMajor), src_t()).expect("row-major");

        let mn_packed = vec![0u8; M * K];
        let mn_scales = vec![0f32; kblocks * aligned];
        call(mk_out(&mn_packed, &mn_scales, ScaleLayout::MnMajorTmaAligned), src_t()).expect("mn-major");

        // Packed bytes are layout-independent.
        assert_eq!(mn_packed, rm_packed, "packed bytes must not depend on scale layout");
        // Real blocks transpose into place; pad rows stay zero.
        for kb in 0..kblocks {
            for mb in 0..nblocks {
                assert_eq!(mn_scales[kb * aligned + mb], rm_scales[mb * kblocks + kb], "scale ({mb},{kb})");
            }
            for mb in nblocks..aligned {
                assert_eq!(mn_scales[kb * aligned + mb], 0.0, "pad ({mb},{kb}) must be zero");
            }
        }
    }

    /// This op packs into `F8E4M3` + `F32` scales; a differently-typed `packed`
    /// is a mismatch, never a re-interpretation.
    #[test]
    fn rejects_wrong_packed_dtype() {
        let src = vec![0f32; 4];
        let packed = vec![0u16; 4]; // wrong: not F8E4M3-width byte storage
        let scales = vec![0f32; 1];
        let src_t = TensorRef { ptr: dptr(&src), desc: desc(DType::F32, &[1, 4]), device: dev(), lifetime: PhantomData };
        let out = QuantizedTensorMut {
            packed: TensorMut { ptr: dptr(&packed), desc: desc(DType::F16, &[1, 4]), device: dev(), lifetime: PhantomData },
            scales: TensorMut { ptr: dptr(&scales), desc: desc(DType::F32, &[1]), device: dev(), lifetime: PhantomData },
            zero_points: None,
            scheme: block(1, 4),
            pack: PackFormat::Linear,
            scale_layout: ScaleLayout::RowMajor,
            logical_shape: shape(&[1, 4]),
        };
        assert!(matches!(
            call(out, src_t),
            Err(KernelError::DTypeMismatch { expected: DType::F8E4M3, .. })
        ));
    }

    /// Only FP8 e4m3 block-scale is implemented; any other scheme is rejected.
    #[test]
    fn rejects_non_block_scheme() {
        let src = vec![0f32; 4];
        let packed = vec![0u8; 4];
        let scales = vec![0f32; 1];
        let src_t = TensorRef { ptr: dptr(&src), desc: desc(DType::F32, &[1, 4]), device: dev(), lifetime: PhantomData };
        let out = QuantizedTensorMut {
            packed: TensorMut { ptr: dptr(&packed), desc: desc(DType::F8E4M3, &[1, 4]), device: dev(), lifetime: PhantomData },
            scales: TensorMut { ptr: dptr(&scales), desc: desc(DType::F32, &[1]), device: dev(), lifetime: PhantomData },
            zero_points: None,
            scheme: QuantScheme::Fp8E4M3 { granularity: QuantGranularity::PerTensor },
            pack: PackFormat::Linear,
            scale_layout: ScaleLayout::RowMajor,
            logical_shape: shape(&[1, 4]),
        };
        assert!(matches!(call(out, src_t), Err(KernelError::UnsupportedConfig { .. })));
    }

    /// A scales buffer of the wrong length is caught before any write.
    #[test]
    fn rejects_wrong_scales_length() {
        let src = vec![0f32; 8];
        let packed = vec![0u8; 8];
        let scales = vec![0f32; 1]; // want nblocks*kblocks = 1*2 = 2
        let src_t = TensorRef { ptr: dptr(&src), desc: desc(DType::F32, &[1, 8]), device: dev(), lifetime: PhantomData };
        let out = QuantizedTensorMut {
            packed: TensorMut { ptr: dptr(&packed), desc: desc(DType::F8E4M3, &[1, 8]), device: dev(), lifetime: PhantomData },
            scales: TensorMut { ptr: dptr(&scales), desc: desc(DType::F32, &[1]), device: dev(), lifetime: PhantomData },
            zero_points: None,
            scheme: block(1, 4),
            pack: PackFormat::Linear,
            scale_layout: ScaleLayout::RowMajor,
            logical_shape: shape(&[1, 8]),
        };
        assert!(matches!(call(out, src_t), Err(KernelError::InvalidArgument { .. })));
    }
}

