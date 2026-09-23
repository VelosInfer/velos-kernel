//! `Collective` group: CUDA launch sites.
//!
//! Wired to the NCCL FFI (`crate::ffi::nccl`) under the `nccl` feature — `all_reduce`
//! over a tensor-parallel group, dispatching straight to `ncclAllReduce`.
//! Without the feature (so without `libnccl` linked in) the entry point is an
//! `Unsupported` stub, and `context.rs` correspondingly omits
//! [`OpGroup::Collective`](hal_api::device::OpGroup::Collective) from its
//! capability report and returns `None` from `comm_provider`.

use hal_api::error::{KernelError, Result};
use hal_api::ops::collective::{CollectiveBatch, CollectiveOps, Communicator, ReduceOp};
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::{TensorMut, TensorRef};

use super::CudaKernels;
use crate::BACKEND_NAME;

#[cfg(feature = "nccl")]
use super::{check_operands, raw_stream, Operand};
#[cfg(feature = "nccl")]
use hal_api::ops::collective::GroupCall;
#[cfg(feature = "nccl")]
use hal_api::tensor::TensorDesc;

/// Element count of a contiguous descriptor: the product of its extents, which
/// is what NCCL counts in (it is dtype-agnostic and layout-flat).
#[cfg(feature = "nccl")]
fn elem_count(desc: &TensorDesc) -> usize {
    desc.shape.dims[..desc.shape.rank as usize].iter().product()
}

/// Rejects a dtype NCCL cannot carry. Shared tail of every operand check so the
/// grouped and single-op paths report the identical error.
#[cfg(feature = "nccl")]
fn check_dtype(op: &'static str, dtype: hal_api::dtype::DType) -> Result<()> {
    if crate::ffi::nccl::supported_dtype(dtype) {
        Ok(())
    } else {
        Err(KernelError::UnsupportedConfig {
            op,
            detail: format!("{dtype:?} is not a dtype NCCL can carry (f16/bf16/f32/f64)"),
        })
    }
}

/// Validates the operand pair of one all-reduce: right device, contiguous,
/// consistent + NCCL-carriable dtype, and matching `out`/`input` shapes.
///
/// The single source of truth for the reduce contract, shared by the standalone
/// [`all_reduce`](CudaKernels::all_reduce) and the grouped
/// [`GroupCall::AllReduce`], so both reject identical inputs.
#[cfg(feature = "nccl")]
fn validate_all_reduce(
    op: &'static str,
    device: hal_api::device::DeviceId,
    out: &TensorMut<'_>,
    input: &TensorRef<'_>,
) -> Result<()> {
    check_operands(
        op,
        device,
        &[
            Operand { desc: &input.desc, device: input.device },
            Operand { desc: &out.desc, device: out.device },
        ],
    )?;
    if out.desc.shape != input.desc.shape {
        return Err(KernelError::ShapeMismatch {
            op,
            expected: format!("{:?}", &input.desc.shape.dims[..input.desc.shape.rank as usize]),
            actual: format!("{:?}", &out.desc.shape.dims[..out.desc.shape.rank as usize]),
        });
    }
    check_dtype(op, input.desc.dtype)
}

/// Validates a single point-to-point buffer (right device, contiguous,
/// NCCL-carriable dtype), shared by [`GroupCall::Send`] and [`GroupCall::Recv`].
#[cfg(feature = "nccl")]
fn validate_p2p_buf(
    op: &'static str,
    device: hal_api::device::DeviceId,
    desc: &TensorDesc,
    buf_device: hal_api::device::DeviceId,
) -> Result<()> {
    check_operands(op, device, &[Operand { desc, device: buf_device }])?;
    check_dtype(op, desc.dtype)
}

/// Validates one [`GroupCall`] before the group is opened, so a bad call never
/// leaves a half-open group. Delegates to the same checks the single-op path
/// uses, per call kind.
#[cfg(feature = "nccl")]
fn validate_group_call(
    op: &'static str,
    device: hal_api::device::DeviceId,
    call: &GroupCall<'_>,
) -> Result<()> {
    match call {
        GroupCall::AllReduce { out, input, .. } => validate_all_reduce(op, device, out, input),
        GroupCall::Send { buf, .. } => validate_p2p_buf(op, device, &buf.desc, buf.device),
        GroupCall::Recv { buf, .. } => validate_p2p_buf(op, device, &buf.desc, buf.device),
    }
}

/// Issues one all-reduce onto `stream` with no group bracket — the shared
/// lowering the standalone [`all_reduce`](CudaKernels::all_reduce) runs directly
/// and the grouped [`GroupCall::AllReduce`] runs between `group_start`/`group_end`.
/// Assumes the operands were already validated by [`validate_all_reduce`].
#[cfg(feature = "nccl")]
fn issue_all_reduce(
    op: &'static str,
    comm: &crate::ffi::nccl::CudaCommunicator,
    out: &TensorMut<'_>,
    input: &TensorRef<'_>,
    reduce: ReduceOp,
    stream: cudarc::driver::sys::CUstream,
) -> Result<()> {
    crate::ffi::nccl::all_reduce(
        op,
        comm,
        out.ptr,
        input.ptr,
        elem_count(&input.desc),
        input.desc.dtype,
        reduce,
        stream,
    )
}

/// Recovers this backend's live communicator from the opaque HAL handle.
#[cfg(feature = "nccl")]
fn downcast_comm<'a>(
    op: &'static str,
    comm: &'a dyn Communicator,
) -> Result<&'a crate::ffi::nccl::CudaCommunicator> {
    comm.as_any()
        .downcast_ref::<crate::ffi::nccl::CudaCommunicator>()
        .ok_or(KernelError::ForeignHandle { op, backend: BACKEND_NAME })
}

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
            // The hot TP-forward collective: a direct launch, no group bracket
            // and no batch allocation. It shares its validation and lowering with
            // the grouped `AllReduce` (a bare `ncclAllReduce` is its own group of
            // one), so the two can never drift apart.
            validate_all_reduce(OP, self.device, &out, &input)?;
            let comm = downcast_comm(OP, comm)?;
            let stream = raw_stream(OP, lc)?;
            issue_all_reduce(OP, comm, &out, &input, op, stream)?;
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

    fn submit_group(
        &self,
        comm: &dyn Communicator,
        batch: &CollectiveBatch<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "submit_group";
        #[cfg(feature = "nccl")]
        {
            // An empty group is a no-op; nothing to enqueue and no rendezvous.
            if batch.is_empty() {
                return Ok(LaunchInfo::default());
            }

            let comm = downcast_comm(OP, comm)?;
            let stream = raw_stream(OP, lc)?;

            // Pass 1 — validate every call before opening the group. Argument
            // errors are reported synchronously (kernel-api.md §3.4), and doing
            // it here means we never have to abort a half-open group: nothing
            // between group_start and group_end can fail on our side.
            for call in batch.calls() {
                validate_group_call(OP, self.device, call)?;
            }

            // Pass 2 — issue every call inside one group. group_end is where the
            // fused work is actually enqueued and where a late NCCL error would
            // surface, so group_start is always balanced by a group_end even when
            // an issue call errors; the first error of the two is returned.
            crate::ffi::nccl::group_start(OP)?;
            let issued = (|| -> Result<()> {
                for call in batch.calls() {
                    match call {
                        GroupCall::AllReduce { out, input, op } => {
                            issue_all_reduce(OP, comm, out, input, *op, stream)?
                        }
                        GroupCall::Send { buf, peer } => crate::ffi::nccl::send(
                            OP,
                            comm,
                            buf.ptr,
                            elem_count(&buf.desc),
                            buf.desc.dtype,
                            *peer,
                            stream,
                        )?,
                        GroupCall::Recv { buf, peer } => crate::ffi::nccl::recv(
                            OP,
                            comm,
                            buf.ptr,
                            elem_count(&buf.desc),
                            buf.desc.dtype,
                            *peer,
                            stream,
                        )?,
                    }
                }
                Ok(())
            })();
            let ended = crate::ffi::nccl::group_end(OP);
            issued.and(ended)?;
            Ok(LaunchInfo::with_variant("nccl_group"))
        }
        #[cfg(not(feature = "nccl"))]
        {
            let _ = (comm, batch, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }
}
