//! `Matmul` group: not implemented by the reference backend.
//!
//! The GEMMs landing first are FP8 block-scale grouped kernels tuned for
//! Hopper tensor cores — there is no useful scalar oracle for them on the CPU,
//! so the reference backend declines the whole group. `context.rs`
//! correspondingly omits
//! [`OpGroup::Matmul`](hal_api::device::OpGroup::Matmul) from its capability
//! report, and the engine never reaches these methods. Plain dense GEMM may get
//! a reference implementation here later.

use hal_api::error::{KernelError, Result};
use hal_api::ops::matmul::{GroupedForm, MatmulOps};
use hal_api::quant::QuantizedTensorRef;
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::TensorMut;

use super::CpuKernels;
use crate::BACKEND_NAME;

impl MatmulOps for CpuKernels {
    fn grouped_gemm(
        &self,
        _out: TensorMut<'_>,
        _a: QuantizedTensorRef<'_>,
        _b: QuantizedTensorRef<'_>,
        _form: GroupedForm<'_>,
        _lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        Err(KernelError::Unsupported {
            op: "grouped_gemm",
            backend: BACKEND_NAME,
        })
    }
}
