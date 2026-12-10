//! `Matmul` group: CUDA launch sites.
//!
//! Three backends sit behind this one trait. The FP8 quantized entry points
//! (`quant_grouped_gemm`, `quant_gemm`) are wired to the DeepGEMM FFI
//! (`crate::ffi::deepgemm`) under the `deepgemm` feature — the SM90 (Hopper)
//! m-grouped FP8 GEMM in its two forms plus the dense one. Without that feature
//! (so without the offline-compiled `libdeepgemm_ffi.a`) they are `Unsupported`
//! stubs. The 16-bit grouped GEMM (`grouped_gemm`, the `Offsets` form) is the
//! port of vLLM's CUTLASS `cutlass_moe_mm` (`csrc/cutlass_moe.cu`) under the
//! `cutlass_moe` feature, likewise an `Unsupported` stub without it. The float
//! dense GEMM (`gemm`) instead goes through cuBLAS
//! (`crate::ffi::cublas`), which links no offline archive — it dlopens
//! `libcublas` — so it is available whenever the backend is built. That is why
//! `context.rs` advertises [`OpGroup::Matmul`](hal_api::device::OpGroup::Matmul)
//! under `cuda` and only gates the FP8 *schemes* on `deepgemm`.

use hal_api::error::{KernelError, Result};
use hal_api::ops::matmul::{GroupedForm, MatmulOps};
use hal_api::quant::QuantizedTensorRef;
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::{TensorMut, TensorRef};

use super::CudaKernels;
#[cfg(feature = "cuda")]
use super::raw_stream;

// Only the `Unsupported` stub arms below need this; gated so a build where the
// stubs are compiled out stays warning-clean. (`not(deepgemm)` also covers the
// featureless skeleton, since `deepgemm` implies `cuda`.)
#[cfg(any(not(feature = "deepgemm"), not(feature = "cutlass_moe")))]
use crate::BACKEND_NAME;

/// The `UnsupportedConfig` for a form the entry point does not take.
fn wrong_form(op: &'static str, takes: &str) -> KernelError {
    KernelError::UnsupportedConfig { op, detail: format!("takes the {takes} form only") }
}

impl MatmulOps for CudaKernels {
    fn quant_grouped_gemm(
        &self,
        out: TensorMut<'_>,
        a: QuantizedTensorRef<'_>,
        b: QuantizedTensorRef<'_>,
        form: GroupedForm<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        #[cfg(feature = "deepgemm")]
        {
            // HAL merges the forms at the trait; the FFI stays split, so
            // dispatch on the form here — the op name also keys the trace and the
            // routing table's per-form rows.
            match form {
                GroupedForm::Contiguous { m_indices } => {
                    const OP: &str = "quant_grouped_gemm_contiguous";
                    let stream = raw_stream(OP, lc)?;
                    crate::ffi::deepgemm::grouped_contiguous(
                        OP, self.device, out, a, b, m_indices, stream,
                    )?;
                }
                GroupedForm::Masked { masked_m, expected_m } => {
                    const OP: &str = "quant_grouped_gemm_masked";
                    let stream = raw_stream(OP, lc)?;
                    crate::ffi::deepgemm::grouped_masked(
                        OP, self.device, out, a, b, masked_m, expected_m, stream,
                    )?;
                }
                GroupedForm::Offsets { .. } => {
                    return Err(wrong_form("quant_grouped_gemm", "contiguous or masked"));
                }
            }
            Ok(LaunchInfo::default())
        }
        #[cfg(not(feature = "deepgemm"))]
        {
            let _ = (out, a, b, form, lc);
            Err(KernelError::Unsupported {
                op: "quant_grouped_gemm",
                backend: BACKEND_NAME,
            })
        }
    }

    fn grouped_gemm(
        &self,
        out: TensorMut<'_>,
        a: TensorRef<'_>,
        b: TensorRef<'_>,
        form: GroupedForm<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "grouped_gemm";
        let GroupedForm::Offsets { expert_offsets } = form else {
            return Err(wrong_form(OP, "offsets"));
        };
        #[cfg(feature = "cutlass_moe")]
        {
            use crate::ffi::cutlass_moe;
            use hal_api::ops::moe::validation as check;
            let d = check::grouped_gemm(
                self.device,
                (&out.desc, out.device),
                (&a.desc, a.device),
                (&b.desc, b.device),
                (&expert_offsets.desc, expert_offsets.device),
            )?;
            // CUTLASS loads whole 16-byte vectors along k and stores them along n.
            let aligned = [out.ptr, a.ptr, b.ptr].into_iter().all(|p| (p.base + p.byte_offset as u64) % 16 == 0);
            if d.n % 8 != 0 || d.k % 8 != 0 || !aligned {
                return Err(KernelError::UnsupportedConfig {
                    op: OP,
                    detail: format!("needs n, k multiples of 8 and 16-byte aligned operands (n {}, k {})", d.n, d.k),
                });
            }
            super::moe::workspace(OP, lc, cutlass_moe::workspace_size(d.experts))?;
            let stream = raw_stream(OP, lc)?;
            let partition_sms = lc.stream.as_any().downcast_ref::<crate::stream::CudaStreamHandle>()
                .and_then(crate::stream::CudaStreamHandle::green)
                .map_or(0, |green| green.units as i32);
            let ws = (lc.workspace.ptr, lc.workspace.size);
            cutlass_moe::grouped_gemm(OP, out.ptr, a.ptr, b.ptr, expert_offsets.ptr, d, out.desc.dtype,
                                      ws, stream, partition_sms)?;
            Ok(LaunchInfo::with_variant("cutlass_moe_mm"))
        }
        #[cfg(not(feature = "cutlass_moe"))]
        {
            let _ = (out, a, b, expert_offsets, lc);
            Err(KernelError::Unsupported { op: OP, backend: BACKEND_NAME })
        }
    }

    fn grouped_gemm_workspace_size(&self, groups: usize) -> usize {
        #[cfg(feature = "cutlass_moe")]
        return crate::ffi::cutlass_moe::workspace_size(groups);
        #[cfg(not(feature = "cutlass_moe"))]
        {
            let _ = groups;
            0
        }
    }

    fn quant_gemm(
        &self,
        out: TensorMut<'_>,
        a: QuantizedTensorRef<'_>,
        b: QuantizedTensorRef<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        #[cfg(feature = "deepgemm")]
        {
            const OP: &str = "quant_gemm";
            let stream = raw_stream(OP, lc)?;
            crate::ffi::deepgemm::dense(OP, self.device, out, a, b, stream)?;
            Ok(LaunchInfo::default())
        }
        #[cfg(not(feature = "deepgemm"))]
        {
            let _ = (out, a, b, lc);
            Err(KernelError::Unsupported {
                op: "quant_gemm",
                backend: BACKEND_NAME,
            })
        }
    }

    fn gemm_workspace_size(&self) -> usize {
        #[cfg(feature = "cuda")]
        {
            crate::ffi::cublas::WORKSPACE_BYTES
        }
        #[cfg(not(feature = "cuda"))]
        {
            0
        }
    }

    fn gemm(
        &self,
        out: TensorMut<'_>,
        a: TensorRef<'_>,
        b: TensorRef<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        // No `deepgemm` gate: cuBLAS is dlopen'd via cudarc's dynamic-loading
        // bindings, so the real path compiles whenever the backend does.
        #[cfg(feature = "cuda")]
        {
            const OP: &str = "gemm";
            if let Some(stream) = lc.stream.as_any().downcast_ref::<crate::stream::CudaStreamHandle>()
                && let Some(green) = stream.green()
            {
                let _binding = green.enter(OP)?;
                green.cublas.as_ref().expect("live Green Context owns its cuBLAS handle")
                    .gemm(out, a, b, stream.raw(), lc.workspace)?;
                return Ok(LaunchInfo::with_variant("cublas"));
            }
            let stream = raw_stream(OP, lc)?;
            self.cublas.gemm(out, a, b, stream, lc.workspace)?;
            Ok(LaunchInfo::with_variant("cublas"))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (out, a, b, lc);
            Err(KernelError::Unsupported {
                op: "gemm",
                backend: BACKEND_NAME,
            })
        }
    }
}
