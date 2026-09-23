//! `Elementwise` group forwarding methods on [`Executor`].

use super::Executor;
use crate::error::Result;
use crate::stream::LaunchInfo;
use crate::tensor::{TensorMut, TensorRef};
use crate::trace::Operand;

impl Executor {
    /// Forwards to
    /// [`ElementwiseOps::add`](crate::ops::elementwise::ElementwiseOps::add) on
    /// the bound stream and workspace.
    pub fn add(
        &self,
        out: TensorMut<'_>,
        a: TensorRef<'_>,
        b: TensorRef<'_>,
    ) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "out", desc: out.desc },
            Operand { name: "a", desc: a.desc },
            Operand { name: "b", desc: b.desc },
        ];
        self.intercept("add", &operands, || {
            self.kernels().add(out, a, b, &self.launch_ctx())
        })
    }
}
