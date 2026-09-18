//! `Matmul` group forwarding methods on [`Executor`].

use super::Executor;
use crate::error::Result;
use crate::ops::matmul::GroupedForm;
use crate::quant::QuantizedTensorRef;
use crate::stream::LaunchInfo;
use crate::tensor::TensorMut;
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
        let device = out.device;
        self.traced(op, device, &operands, || {
            self.kernels()
                .grouped_gemm(out, a, b, form, &self.launch_ctx())
        })
    }
}
