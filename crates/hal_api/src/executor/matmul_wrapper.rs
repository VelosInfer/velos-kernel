//! `Matmul` group forwarding methods on [`Executor`].

use super::Executor;
use crate::error::Result;
use crate::memory::Workspace;
use crate::ops::matmul::GroupedForm;
use crate::quant::QuantizedTensorRef;
use crate::stream::{LaunchCtx, LaunchInfo};
use crate::tensor::{TensorMut, TensorRef};
use crate::trace::Operand;

impl Executor {
    /// Forwards to
    /// [`MatmulOps::grouped_gemm`](crate::ops::matmul::MatmulOps::grouped_gemm)
    /// on the bound stream, in the contiguous or masked form selected by `form`.
    pub fn grouped_gemm(
        &self,
        out: TensorMut<'_>,
        a: QuantizedTensorRef<'_>,
        b: QuantizedTensorRef<'_>,
        form: GroupedForm<'_>,
    ) -> Result<LaunchInfo> {
        // The op name and grouping operand are the only thing the form changes in
        // the trace; the rest of the payload is shared. Descriptors are `Copy`, so
        // the operands borrow nothing the launch closure needs.
        let (op, grouping) = match &form {
            GroupedForm::Contiguous { m_indices } => (
                "grouped_gemm_contiguous",
                Operand { name: "m_indices", desc: m_indices.desc },
            ),
            GroupedForm::Masked { masked_m, .. } => (
                "grouped_gemm_masked",
                Operand { name: "masked_m", desc: masked_m.desc },
            ),
        };
        let operands = [
            Operand { name: "out", desc: out.desc },
            Operand { name: "a", desc: a.packed.desc },
            Operand { name: "b", desc: b.packed.desc },
            grouping,
        ];
        self.intercept(op, &operands, || {
            self.kernels()
                .grouped_gemm(out, a, b, form, &self.launch_ctx())
        })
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
