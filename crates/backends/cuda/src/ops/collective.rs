//! `Collective` group: CUDA launch sites.
//!
//! Wired to the NCCL FFI (`crate::ffi::nccl`) under the `nccl` feature — `all_reduce`
//! over a tensor-parallel group, dispatching straight to `ncclAllReduce`.
//! Without the feature (so without `libnccl` linked in) the entry point is an
//! `Unsupported` stub, and `context.rs` correspondingly omits
//! [`OpGroup::Collective`](hal_api::device::OpGroup::Collective) from its
//! capability report and returns `None` from `comm_provider`.

use hal_api::error::{KernelError, Result};
use hal_api::ops::collective::{CollectiveOps, Communicator, ReduceOp};
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::{TensorMut, TensorRef};

use super::CudaKernels;
use crate::BACKEND_NAME;

#[cfg(feature = "nccl")]
use super::{check_operands, raw_stream, Operand};

impl CollectiveOps for CudaKernels {
    fn all_reduce(
        &self,
        comm: &dyn Communicator,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        op: ReduceOp,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "all_reduce";
        #[cfg(feature = "nccl")]
        {
            check_operands(
                OP,
                self.device,
                &[
                    Operand { desc: &input.desc, device: input.device },
                    Operand { desc: &out.desc, device: out.device },
                ],
            )?;
            if out.desc.shape != input.desc.shape {
                return Err(KernelError::ShapeMismatch {
                    op: OP,
                    expected: format!("{:?}", &input.desc.shape.dims[..input.desc.shape.rank as usize]),
                    actual: format!("{:?}", &out.desc.shape.dims[..out.desc.shape.rank as usize]),
                });
            }
            let count: usize = input.desc.shape.dims[..input.desc.shape.rank as usize]
                .iter()
                .product();

            // Recover this backend's live communicator from the opaque handle.
            let comm = comm
                .as_any()
                .downcast_ref::<crate::ffi::nccl::CudaCommunicator>()
                .ok_or(KernelError::ForeignHandle {
                    op: OP,
                    backend: BACKEND_NAME,
                })?;

            let stream = raw_stream(OP, lc)?;
            crate::ffi::nccl::all_reduce(
                OP,
                comm,
                out.ptr,
                input.ptr,
                count,
                input.desc.dtype,
                op,
                stream,
            )?;
            Ok(LaunchInfo::with_variant("nccl_all_reduce"))
        }
        #[cfg(not(feature = "nccl"))]
        {
            let _ = (comm, out, input, op, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }
}
