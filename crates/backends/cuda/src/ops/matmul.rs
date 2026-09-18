//! `Matmul` group: CUDA launch sites.
//!
//! Wired to the DeepGEMM FFI (`crate::deepgemm`) under the `deepgemm` feature —
//! the SM90 (Hopper) m-grouped FP8 GEMM in its two forms (contiguous + masked).
//! Without the feature (so without the offline-compiled `libdeepgemm_ffi.a`
//! linked in) every entry point is an `Unsupported` stub, and `context.rs`
//! correspondingly omits [`OpGroup::Matmul`](hal_api::device::OpGroup::Matmul)
//! from its capability report.

use hal_api::error::{KernelError, Result};
use hal_api::ops::matmul::{GroupedForm, MatmulOps};
use hal_api::quant::QuantizedTensorRef;
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::TensorMut;

use super::CudaKernels;
use crate::BACKEND_NAME;

#[cfg(feature = "deepgemm")]
use crate::stream::CudaStreamHandle;

/// Recovers this backend's raw `CUstream` from the launch context, so it can be
/// handed to the DeepGEMM FFI. (Mirrors the helper in `ops/attention.rs`; kept
/// per-file to match the one-group-per-file layout.)
#[cfg(feature = "deepgemm")]
fn raw_stream(op: &'static str, lc: &LaunchCtx<'_>) -> Result<cudarc::driver::sys::CUstream> {
    lc.stream
        .as_any()
        .downcast_ref::<CudaStreamHandle>()
        .map(CudaStreamHandle::raw)
        .ok_or(KernelError::ForeignHandle {
            op,
            backend: BACKEND_NAME,
        })
}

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
                    crate::deepgemm::grouped_contiguous(
                        OP, self.device, out, a, b, m_indices, stream,
                    )?;
                }
                GroupedForm::Masked { masked_m, expected_m } => {
                    const OP: &str = "grouped_gemm_masked";
                    let stream = raw_stream(OP, lc)?;
                    crate::deepgemm::grouped_masked(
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
}
