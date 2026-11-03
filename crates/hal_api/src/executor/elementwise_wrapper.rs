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

    /// Forwards to
    /// [`ElementwiseOps::sigmoid_and_mul`](crate::ops::elementwise::ElementwiseOps::sigmoid_and_mul)
    /// on the bound stream and workspace. Computes `out = sigmoid(gate) * x`.
    pub fn sigmoid_and_mul(
        &self,
        out: TensorMut<'_>,
        gate: TensorRef<'_>,
        x: TensorRef<'_>,
    ) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "out", desc: out.desc },
            Operand { name: "gate", desc: gate.desc },
            Operand { name: "x", desc: x.desc },
        ];
        self.intercept("sigmoid_and_mul", &operands, || {
            self.kernels().sigmoid_and_mul(out, gate, x, &self.launch_ctx())
        })
    }

    /// Forwards to
    /// [`ElementwiseOps::silu_and_mul`](crate::ops::elementwise::ElementwiseOps::silu_and_mul)
    /// on the bound stream and workspace. Computes
    /// `out = silu(x[.., :d]) * x[.., d:]`.
    pub fn silu_and_mul(&self, out: TensorMut<'_>, x: TensorRef<'_>) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "out", desc: out.desc },
            Operand { name: "x", desc: x.desc },
        ];
        self.intercept("silu_and_mul", &operands, || {
            self.kernels().silu_and_mul(out, x, &self.launch_ctx())
        })
    }
}
