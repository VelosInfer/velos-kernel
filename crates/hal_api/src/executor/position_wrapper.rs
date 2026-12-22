//! `Position` group forwarding methods on [`Executor`].

use super::Executor;
use crate::error::Result;
use crate::ops::position::RopeParams;
use crate::stream::LaunchInfo;
use crate::tensor::{TensorMut, TensorRef};
use crate::trace::Operand;

impl Executor {
    /// Forwards to [`PositionOps::rope`](crate::ops::position::PositionOps::rope)
    /// on the bound stream and workspace.
    pub fn rope(
        &self,
        q_out: TensorMut<'_>,
        k_out: TensorMut<'_>,
        q: TensorRef<'_>,
        k: TensorRef<'_>,
        pos_ids: TensorRef<'_>,
        params: RopeParams,
    ) -> Result<LaunchInfo> {
        // `RopeParams` is `Copy` and the descriptors are copied out before the
        // operands move into the launch closure, so this borrows nothing.
        let operands = [
            Operand { name: "q_out", desc: q_out.desc },
            Operand { name: "k_out", desc: k_out.desc },
            Operand { name: "q", desc: q.desc },
            Operand { name: "k", desc: k.desc },
            Operand { name: "pos_ids", desc: pos_ids.desc },
        ];
        self.intercept("rope", &operands, || {
            self.kernels()
                .rope(q_out, k_out, q, k, pos_ids, params, &self.launch_ctx())
        })
    }

    /// Forwards to
    /// [`PositionOps::rope_single`](crate::ops::position::PositionOps::rope_single)
    /// on the bound stream and workspace.
    pub fn rope_single(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        pos_ids: TensorRef<'_>,
        params: RopeParams,
    ) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "out", desc: out.desc },
            Operand { name: "input", desc: input.desc },
            Operand { name: "pos_ids", desc: pos_ids.desc },
        ];
        self.intercept("rope_single", &operands, || {
            self.kernels()
                .rope_single(out, input, pos_ids, params, &self.launch_ctx())
        })
    }
}
