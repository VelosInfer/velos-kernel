//! `Collective` group forwarding methods on [`Executor`].
//!
//! The communicator is not bound to the executor: it belongs to the TP group,
//! not to a single stream, so it is passed per call. Everything else (stream,
//! workspace, tracing) is the bound state, as for every other group.

use super::Executor;
use crate::error::Result;
use crate::ops::collective::{CollectiveBatch, Communicator, GroupCall, ReduceOp};
use crate::stream::LaunchInfo;
use crate::tensor::{TensorMut, TensorRef};
use crate::trace::Operand;

impl Executor {
    /// Forwards to
    /// [`CollectiveOps::all_reduce`](crate::ops::collective::CollectiveOps::all_reduce)
    /// on the bound stream, reducing `input` across `comm` into `out`.
    pub fn all_reduce(
        &self,
        comm: &dyn Communicator,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        op: ReduceOp,
    ) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "out", desc: out.desc },
            Operand { name: "input", desc: input.desc },
        ];
        self.intercept("all_reduce", &operands, || {
            self.kernels()
                .all_reduce(comm, out, input, op, &self.launch_ctx())
        })
    }

    /// Forwards to
    /// [`CollectiveOps::submit_group`](crate::ops::collective::CollectiveOps::submit_group)
    /// on the bound stream, submitting `batch` as one group across `comm`.
    ///
    /// Traces as a single `submit_group` op whose operands are every queued
    /// call's tensors, flattened in submission order — consistent with the
    /// one-op-per-launch model, since the group *is* the launch.
    pub fn submit_group(
        &self,
        comm: &dyn Communicator,
        batch: &CollectiveBatch<'_>,
    ) -> Result<LaunchInfo> {
        let mut operands = Vec::with_capacity(batch.calls().len() * 2);
        for call in batch.calls() {
            match call {
                GroupCall::AllReduce { out, input, .. } => {
                    operands.push(Operand { name: "group.out", desc: out.desc });
                    operands.push(Operand { name: "group.in", desc: input.desc });
                }
                GroupCall::Send { buf, .. } => {
                    operands.push(Operand { name: "group.send", desc: buf.desc });
                }
                GroupCall::Recv { buf, .. } => {
                    operands.push(Operand { name: "group.recv", desc: buf.desc });
                }
            }
        }
        self.intercept("submit_group", &operands, || {
            self.kernels().submit_group(comm, batch, &self.launch_ctx())
        })
    }
}
