//! `Collective` group: a trivial single-rank stub on the CPU reference backend.
//!
//! The CPU reference is single-device: there is no tensor-parallel group to
//! reduce across, so it still does not report
//! [`OpGroup::Collective`](hal_api::device::OpGroup::Collective) nor expose a
//! [`CommProvider`](hal_api::ops::collective::CommProvider) from its
//! [`DeviceContext`](hal_api::backend::DeviceContext) — a capability-checking
//! engine never routes an all-reduce here.
//!
//! This method exists only because [`CollectiveOps`] is a supertrait of
//! [`Kernels`](hal_api::backend::Kernels). Rather than fail with
//! [`KernelError::Unsupported`], it succeeds as a no-op: an all-reduce across a
//! single rank is the identity, so there is nothing to sum. Note it does **not**
//! touch `out` — the stub assumes the single-rank in-place convention (`out`
//! aliases `input`); a caller that passes a distinct `out` buffer gets it left
//! untouched.

use hal_api::error::Result;
use hal_api::ops::collective::{CollectiveOps, CollectiveBatch, Communicator, ReduceOp};
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::{TensorMut, TensorRef};

use super::CpuKernels;

impl CollectiveOps for CpuKernels {
    fn all_reduce(
        &self,
        _comm: &dyn Communicator,
        _out: TensorMut<'_>,
        _input: TensorRef<'_>,
        _op: ReduceOp,
        _lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        // Single rank: the reduction is the identity, so this is a no-op.
        Ok(LaunchInfo::default())
    }

    fn submit_group(
        &self,
        _comm: &dyn Communicator,
        _batch: &CollectiveBatch<'_>,
        _lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        // Single rank: an all-reduce is the identity and there is no peer to
        // send to or receive from, so the whole group is a no-op — same spirit
        // as `all_reduce` above, and never reached by a capability-checking
        // engine (the CPU reference does not report `OpGroup::Collective`).
        Ok(LaunchInfo::default())
    }
}
