//! `Matmul` group forwarding methods on [`Executor`].

use super::Executor;
use crate::error::Result;
use crate::memory::Workspace;
use crate::ops::matmul::GroupedForm;
use crate::quant::QuantizedTensorRef;
use crate::stream::{LaunchCtx, LaunchInfo};
use crate::tensor::{TensorMut, TensorRef};
use crate::trace::Operand;

/// The operand that carries a form's grouping metadata, for the trace.
fn grouping_operand(form: &GroupedForm<'_>) -> Operand {
    match form {
        GroupedForm::Contiguous { m_indices } => Operand { name: "m_indices", desc: m_indices.desc },
        GroupedForm::Masked { masked_m, .. } => Operand { name: "masked_m", desc: masked_m.desc },
        GroupedForm::Offsets { expert_offsets } => Operand { name: "expert_offsets", desc: expert_offsets.desc },
    }
}

impl Executor {
    /// Forwards to
    /// [`MatmulOps::quant_grouped_gemm`](crate::ops::matmul::MatmulOps::quant_grouped_gemm)
    /// on the bound stream, in the contiguous or masked form selected by `form`.
    pub fn quant_grouped_gemm(
        &self,
        out: TensorMut<'_>,
        a: QuantizedTensorRef<'_>,
        b: QuantizedTensorRef<'_>,
        form: GroupedForm<'_>,
    ) -> Result<LaunchInfo> {
        // The op name and grouping operand are the only thing the form changes in
        // the trace; the rest of the payload is shared. Descriptors are `Copy`, so
        // the operands borrow nothing the launch closure needs.
        let op = match &form {
            GroupedForm::Contiguous { .. } => "quant_grouped_gemm_contiguous",
            GroupedForm::Masked { .. } => "quant_grouped_gemm_masked",
            GroupedForm::Offsets { .. } => "quant_grouped_gemm",
        };
        let operands = [
            Operand { name: "out", desc: out.desc },
            Operand { name: "a", desc: a.packed.desc },
            Operand { name: "b", desc: b.packed.desc },
            grouping_operand(&form),
        ];
        self.intercept(op, &operands, || {
            self.kernels()
                .quant_grouped_gemm(out, a, b, form, &self.launch_ctx())
        })
    }

    /// Forwards to
    /// [`MatmulOps::grouped_gemm`](crate::ops::matmul::MatmulOps::grouped_gemm) on
    /// the bound stream: the floating-point grouped GEMM over
    /// [`GroupedForm::Offsets`], one launch for every group. `workspace` is the
    /// op's scratch, sized by
    /// [`grouped_gemm_workspace_size`](Executor::grouped_gemm_workspace_size).
    pub fn grouped_gemm(
        &self,
        out: TensorMut<'_>,
        a: TensorRef<'_>,
        b: TensorRef<'_>,
        form: GroupedForm<'_>,
        workspace: Workspace<'_>,
    ) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "out", desc: out.desc },
            Operand { name: "a", desc: a.desc },
            Operand { name: "b", desc: b.desc },
            grouping_operand(&form),
        ];
        self.intercept("grouped_gemm", &operands, || {
            let lc = LaunchCtx { stream: &*self.stream, workspace };
            self.kernels().grouped_gemm(out, a, b, form, &lc)
        })
    }

    /// Scratch bytes [`grouped_gemm`](Executor::grouped_gemm) needs for `groups`
    /// groups on the bound backend.
    pub fn grouped_gemm_workspace_size(&self, groups: usize) -> usize {
        self.kernels().grouped_gemm_workspace_size(groups)
    }

    /// Forwards to [`MatmulOps::quant_gemm`](crate::ops::matmul::MatmulOps::quant_gemm)
    /// on the bound stream: quantized (FP8) dense `out = a @ bᵀ`.
    pub fn quant_gemm(
        &self,
        out: TensorMut<'_>,
        a: QuantizedTensorRef<'_>,
        b: QuantizedTensorRef<'_>,
    ) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "out", desc: out.desc },
            Operand { name: "a", desc: a.packed.desc },
            Operand { name: "b", desc: b.packed.desc },
        ];
        self.intercept("quant_gemm", &operands, || {
            self.kernels().quant_gemm(out, a, b, &self.launch_ctx())
        })
    }

    /// Queries the scratch [`gemm`](Executor::gemm) can use; no launch or
    /// allocation.
    pub fn gemm_workspace_size(&self) -> usize {
        self.kernels().gemm_workspace_size()
    }

    /// Forwards to [`MatmulOps::gemm`](crate::ops::matmul::MatmulOps::gemm) on the
    /// bound stream: plain floating-point dense `out = a @ bᵀ` over `TensorRef`
    /// operands (bf16/f16), backed by cuBLAS on CUDA. `workspace` is the caller's
    /// scratch, sized by [`gemm_workspace_size`](Executor::gemm_workspace_size);
    /// it may be shared by consecutive GEMMs on this stream.
    pub fn gemm(
        &self,
        out: TensorMut<'_>,
        a: TensorRef<'_>,
        b: TensorRef<'_>,
        workspace: Workspace<'_>,
    ) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "out", desc: out.desc },
            Operand { name: "a", desc: a.desc },
            Operand { name: "b", desc: b.desc },
        ];
        self.intercept("gemm", &operands, || {
            self.kernels().gemm(
                out,
                a,
                b,
                &LaunchCtx {
                    stream: &*self.stream,
                    workspace,
                },
            )
        })
    }
}
