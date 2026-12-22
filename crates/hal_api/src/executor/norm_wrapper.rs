//! `Norm` group forwarding methods on [`Executor`].

use super::Executor;
use crate::error::Result;
use crate::ops::norm::GateActivation;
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

    /// Forwards to [`NormOps::l2_norm`](crate::ops::norm::NormOps::l2_norm)
    /// on the bound stream and workspace.
    pub fn l2_norm(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        eps: f32,
        scale: f32,
    ) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "out", desc: out.desc },
            Operand { name: "input", desc: input.desc },
        ];
        self.intercept("l2_norm", &operands, || {
            self.kernels()
                .l2_norm(out, input, eps, scale, &self.launch_ctx())
        })
    }

    /// Forwards to
    /// [`NormOps::rms_norm_gated`](crate::ops::norm::NormOps::rms_norm_gated)
    /// on the bound stream and workspace.
    pub fn rms_norm_gated(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        gate: TensorRef<'_>,
        weight: TensorRef<'_>,
        eps: f32,
    ) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "out", desc: out.desc },
            Operand { name: "input", desc: input.desc },
            Operand { name: "gate", desc: gate.desc },
            Operand { name: "weight", desc: weight.desc },
        ];
        self.intercept("rms_norm_gated", &operands, || {
            self.kernels()
                .rms_norm_gated(out, input, gate, weight, eps, &self.launch_ctx())
        })
    }

    /// Forwards to
    /// [`NormOps::gemma_rms_norm_grouped`](crate::ops::norm::NormOps::gemma_rms_norm_grouped)
    /// on the bound stream and workspace.
    pub fn gemma_rms_norm_grouped(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        weight: TensorRef<'_>,
        group_size: usize,
        eps: f32,
    ) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "out", desc: out.desc },
            Operand { name: "input", desc: input.desc },
            Operand { name: "weight", desc: weight.desc },
        ];
        self.intercept("gemma_rms_norm_grouped", &operands, || {
            self.kernels().gemma_rms_norm_grouped(
                out,
                input,
                weight,
                group_size,
                eps,
                &self.launch_ctx(),
            )
        })
    }

    /// Forwards to
    /// [`NormOps::rms_norm_gated_with_act`](crate::ops::norm::NormOps::rms_norm_gated_with_act)
    /// on the bound stream and workspace.
    pub fn rms_norm_gated_with_act(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        gate: TensorRef<'_>,
        weight: TensorRef<'_>,
        eps: f32,
        act: GateActivation,
    ) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "out", desc: out.desc },
            Operand { name: "input", desc: input.desc },
            Operand { name: "gate", desc: gate.desc },
            Operand { name: "weight", desc: weight.desc },
        ];
        self.intercept("rms_norm_gated_with_act", &operands, || {
            self.kernels().rms_norm_gated_with_act(
                out,
                input,
                gate,
                weight,
                eps,
                act,
                &self.launch_ctx(),
            )
        })
    }
}
