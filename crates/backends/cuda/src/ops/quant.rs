//! `Quant` group: CUDA launch site for the dynamic activation `quantize`.
//!
//! Wired to our own hand-written `velos_quantize_fp8`
//! (`crate::ffi::velos_kernels::quantize_fp8`) under the `velos_kernels` feature
//! — the numerical twin of the CPU reference: one thread per `rows × cols`
//! block-tile, reducing the tile max-abs to `scale = amax / 448` and encoding
//! each element as `e4m3(src / scale)` (round-to-nearest-even, `__NV_SATFINITE`),
//! matching the CPU encoder bit-for-bit. Like the CPU op its operands are
//! deliberately of mixed dtype (floating `src`, F8E4M3 packed, F32 scales), so it
//! does *not* route through [`check_operands`](super::check_operands) (one shared
//! dtype) — it runs its own validation, matching the CPU oracle so the two
//! backends reject the same inputs identically. Without the feature (so without
//! the nvcc-compiled archive linked in) the entry point is an `Unsupported` stub,
//! and `context.rs` correspondingly omits
//! [`OpGroup::Quant`](hal_api::device::OpGroup::Quant) from its capabilities.

use hal_api::error::{KernelError, Result};
use hal_api::ops::quant::QuantOps;
use hal_api::quant::QuantizedTensorMut;
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::TensorRef;

use super::CudaKernels;
// Only the Unsupported stub arm names the backend; under `velos_kernels` the
// launch site returns through the FFI, so this would be a dead import there.
#[cfg(not(feature = "velos_kernels"))]
use crate::BACKEND_NAME;

#[cfg(feature = "velos_kernels")]
use hal_api::dtype::DType;
#[cfg(feature = "velos_kernels")]
use hal_api::quant::{QuantGranularity, QuantScheme};
#[cfg(feature = "velos_kernels")]
use hal_api::shape::Layout;
#[cfg(feature = "velos_kernels")]
use super::raw_stream;

impl QuantOps for CudaKernels {
    fn quantize(
        &self,
        out: QuantizedTensorMut<'_>,
        src: TensorRef<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "quantize";
        #[cfg(feature = "velos_kernels")]
        {
            // Own validation — `check_operands` assumes one shared dtype, but
            // this op's operands are deliberately mixed (float src, F8E4M3
            // packed, F32 scales). Mirrors the CPU reference exactly.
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
                        detail: format!("quantize accepts only Fp8E4M3 block-scale, got {other:?}"),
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

            // Fold to 2-D `[m, k]`: the innermost axis is the reduction axis
            // (`cols` blocks), everything outer is the token axis (`rows` blocks).
            let rank = src.desc.shape.rank as usize;
            if rank == 0 {
                return Err(KernelError::InvalidArgument { op: OP, detail: "quantize needs rank >= 1".into() });
            }
            let k = src.desc.shape.dims[rank - 1];
            let m: usize = src.desc.shape.dims[..rank - 1].iter().product::<usize>().max(1);
            let nblocks = m.div_ceil(rows);
            let kblocks = k.div_ceil(cols);

            // scales must be exactly one f32 per block, in the requested layout
            // (the MN-major layout pads the outer-block count up to the TMA
            // granule).
            let want_scales = out.scale_layout.num_scales(nblocks, kblocks);
            let got_scales: usize =
                out.scales.desc.shape.dims[..out.scales.desc.shape.rank as usize].iter().product();
            if got_scales != want_scales {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: format!(
                        "scales length {got_scales} != {want_scales} for {:?}",
                        out.scale_layout
                    ),
                });
            }

            let stream = raw_stream(OP, lc)?;
            crate::ffi::velos_kernels::quantize_fp8(
                OP,
                out.packed.ptr,
                out.scales.ptr,
                src.ptr,
                m,
                k,
                rows,
                cols,
                out.scale_layout,
                src.desc.dtype,
                stream,
            )?;
            Ok(LaunchInfo::with_variant("velos_quantize_fp8"))
        }
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (out, src, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }
}
