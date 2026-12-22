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

    /// Forwards to
    /// [`ElementwiseOps::scaled_silu`](crate::ops::elementwise::ElementwiseOps::scaled_silu)
    /// on the bound stream and workspace.
    pub fn scaled_silu(
        &self,
        out: TensorMut<'_>,
        x: TensorRef<'_>,
        scale: f32,
    ) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "out", desc: out.desc },
            Operand { name: "x", desc: x.desc },
        ];
        self.intercept("scaled_silu", &operands, || {
            self.kernels().scaled_silu(out, x, scale, &self.launch_ctx())
        })
    }

    /// Forwards to
    /// [`ElementwiseOps::hc_widen`](crate::ops::elementwise::ElementwiseOps::hc_widen)
    /// on the bound stream and workspace.
    pub fn hc_widen(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        hc_count: usize,
    ) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "out", desc: out.desc },
            Operand { name: "input", desc: input.desc },
        ];
        self.intercept("hc_widen", &operands, || {
            self.kernels().hc_widen(out, input, hc_count, &self.launch_ctx())
        })
    }

    /// Forwards to
    /// [`ElementwiseOps::hc_mix_reduce`](crate::ops::elementwise::ElementwiseOps::hc_mix_reduce)
    /// on the bound stream and workspace.
    pub fn hc_mix_reduce(
        &self,
        out: TensorMut<'_>,
        normed: TensorRef<'_>,
        mix_logits: TensorRef<'_>,
        hc_count: usize,
    ) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "out", desc: out.desc },
            Operand { name: "normed", desc: normed.desc },
            Operand { name: "mix_logits", desc: mix_logits.desc },
        ];
        self.intercept("hc_mix_reduce", &operands, || {
            self.kernels()
                .hc_mix_reduce(out, normed, mix_logits, hc_count, &self.launch_ctx())
        })
    }

    /// Forwards to
    /// [`ElementwiseOps::hc_combine`](crate::ops::elementwise::ElementwiseOps::hc_combine)
    /// on the bound stream and workspace.
    pub fn hc_combine(
        &self,
        out: TensorMut<'_>,
        residual: TensorRef<'_>,
        branch_out: TensorRef<'_>,
        inject_logits: TensorRef<'_>,
        hc_count: usize,
    ) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "out", desc: out.desc },
            Operand { name: "residual", desc: residual.desc },
            Operand { name: "branch_out", desc: branch_out.desc },
            Operand { name: "inject_logits", desc: inject_logits.desc },
        ];
        self.intercept("hc_combine", &operands, || {
            self.kernels()
                .hc_combine(out, residual, branch_out, inject_logits, hc_count, &self.launch_ctx())
        })
    }

    /// Forwards to
    /// [`ElementwiseOps::ple_gate_mul`](crate::ops::elementwise::ElementwiseOps::ple_gate_mul)
    /// on the bound stream and workspace.
    pub fn ple_gate_mul(
        &self,
        out: TensorMut<'_>,
        key_normed: TensorRef<'_>,
        query_normed: TensorRef<'_>,
        value: TensorRef<'_>,
        hc_count: usize,
    ) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "out", desc: out.desc },
            Operand { name: "key_normed", desc: key_normed.desc },
            Operand { name: "query_normed", desc: query_normed.desc },
            Operand { name: "value", desc: value.desc },
        ];
        self.intercept("ple_gate_mul", &operands, || {
            self.kernels()
                .ple_gate_mul(out, key_normed, query_normed, value, hc_count, &self.launch_ctx())
        })
    }
}
