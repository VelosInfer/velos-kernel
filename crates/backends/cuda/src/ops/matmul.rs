//! `Matmul` group: CUDA launch sites.
//!
//! Wired to the DeepGEMM FFI (`crate::ffi::deepgemm`) under the `deepgemm` feature —
//! the SM90 (Hopper) m-grouped FP8 GEMM in its two forms (contiguous + masked).
//! Without the feature (so without the offline-compiled `libdeepgemm_ffi.a`
//! linked in) every entry point is an `Unsupported` stub, and `context.rs`
//! correspondingly omits [`OpGroup::Matmul`](hal_api::device::OpGroup::Matmul)
//! from its capability report.

use hal_api::error::Result;
use hal_api::ops::matmul::{GroupedForm, MatmulOps};
use hal_api::quant::QuantizedTensorRef;
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::TensorMut;

use super::CudaKernels;

#[cfg(feature = "deepgemm")]
use super::raw_stream;
// Only the `Unsupported` stub arm below needs these; gated so the deepgemm
// build (where the stub is compiled out) stays warning-clean.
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
}
