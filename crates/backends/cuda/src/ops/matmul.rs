//! `Matmul` group: CUDA launch sites.
//!
//! Two backends sit behind this one trait. The FP8 quantized entry points
//! (`grouped_gemm`, `quant_gemm`) are wired to the DeepGEMM FFI
//! (`crate::ffi::deepgemm`) under the `deepgemm` feature — the SM90 (Hopper)
//! m-grouped FP8 GEMM in its two forms plus the dense one. Without that feature
//! (so without the offline-compiled `libdeepgemm_ffi.a`) they are `Unsupported`
//! stubs. The float dense GEMM (`gemm`) instead goes through cuBLAS
//! (`crate::ffi::cublas`), which links no offline archive — it dlopens
//! `libcublas` — so it is available whenever the backend is built. That is why
//! `context.rs` advertises [`OpGroup::Matmul`](hal_api::device::OpGroup::Matmul)
//! under `cuda` and only gates the FP8 *schemes* on `deepgemm`.

use hal_api::error::Result;
use hal_api::ops::matmul::{GroupedForm, MatmulOps};
use hal_api::quant::QuantizedTensorRef;
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::{TensorMut, TensorRef};

use super::CudaKernels;
#[cfg(feature = "cuda")]
use super::raw_stream;

// Only the `Unsupported` stub arms below need these; gated so a build where the
// stubs are compiled out stays warning-clean. (`not(deepgemm)` also covers the
// featureless skeleton, since `deepgemm` implies `cuda`.)
#[cfg(not(feature = "deepgemm"))]
use crate::BACKEND_NAME;
#[cfg(not(feature = "deepgemm"))]
use hal_api::error::KernelError;

impl MatmulOps for CudaKernels {
    fn grouped_gemm(
        &self,
        out: TensorMut<'_>,
        a: QuantizedTensorRef<'_>,
        b: QuantizedTensorRef<'_>,
        form: GroupedForm<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        #[cfg(feature = "deepgemm")]
        {
            // HAL merges the two forms at the trait; the FFI stays split, so
            // dispatch on the form here — the op name also keys the trace and the
            // routing table's per-form rows.
            match form {
                GroupedForm::Contiguous { m_indices } => {
                    const OP: &str = "grouped_gemm_contiguous";
                    let stream = raw_stream(OP, lc)?;
                    crate::ffi::deepgemm::grouped_contiguous(
                        OP, self.device, out, a, b, m_indices, stream,
                    )?;
                }
                GroupedForm::Masked { masked_m, expected_m } => {
                    const OP: &str = "grouped_gemm_masked";
                    let stream = raw_stream(OP, lc)?;
                    crate::ffi::deepgemm::grouped_masked(
                        OP, self.device, out, a, b, masked_m, expected_m, stream,
                    )?;
                }
            }
            Ok(LaunchInfo::default())
        }
        #[cfg(not(feature = "deepgemm"))]
        {
            let _ = (out, a, b, form, lc);
            Err(KernelError::Unsupported {
                op: "grouped_gemm",
                backend: BACKEND_NAME,
            })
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
