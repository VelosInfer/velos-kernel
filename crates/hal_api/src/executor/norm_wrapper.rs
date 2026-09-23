//! `Norm` group forwarding methods on [`Executor`].

use super::Executor;
use crate::error::Result;
use crate::stream::LaunchInfo;
use crate::tensor::{TensorMut, TensorRef};
use crate::trace::Operand;

impl Executor {
    /// Forwards to [`NormOps::rms_norm`](crate::ops::norm::NormOps::rms_norm)
    /// on the bound stream and workspace.
    pub fn rms_norm(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        weight: TensorRef<'_>,
        eps: f32,
    ) -> Result<LaunchInfo> {
        // Descriptors are copied out before the operands move into the launch:
        // `Operand` is `Copy`, so this borrows nothing from the tensors, which
        // the closure below is then free to consume.
        let operands = [
            Operand { name: "out", desc: out.desc },
            Operand { name: "input", desc: input.desc },
            Operand { name: "weight", desc: weight.desc },
        ];
        self.intercept("rms_norm", &operands, || {
            self.kernels()
                .rms_norm(out, input, weight, eps, &self.launch_ctx())
        })
    }

    /// Forwards to
    /// [`NormOps::gemma_rms_norm`](crate::ops::norm::NormOps::gemma_rms_norm)
    /// on the bound stream and workspace.
    pub fn gemma_rms_norm(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        weight: TensorRef<'_>,
        eps: f32,
    ) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "out", desc: out.desc },
            Operand { name: "input", desc: input.desc },
            Operand { name: "weight", desc: weight.desc },
        ];
        self.intercept("gemma_rms_norm", &operands, || {
            self.kernels()
                .gemma_rms_norm(out, input, weight, eps, &self.launch_ctx())
        })
    }
}
