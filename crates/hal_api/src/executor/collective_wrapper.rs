//! `Collective` group forwarding methods on [`Executor`].
//!
//! The communicator is not bound to the executor: it belongs to the TP group,
//! not to a single stream, so it is passed per call. Everything else (stream,
//! workspace, tracing) is the bound state, as for every other group.

use super::Executor;
use crate::error::Result;
use crate::ops::collective::{Communicator, ReduceOp};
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
}
