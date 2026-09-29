//! `Quant` group forwarding methods on [`Executor`].

use super::Executor;
use crate::error::Result;
use crate::quant::QuantizedTensorMut;
use crate::stream::LaunchInfo;
use crate::tensor::TensorRef;
use crate::trace::Operand;

impl Executor {
    /// Forwards to [`QuantOps::quantize`](crate::ops::quant::QuantOps::quantize)
    /// on the bound stream and workspace — the runtime pack of a floating `src`
    /// into `out`'s quantized (FP8 e4m3 block-scaled) payload.
    pub fn quantize(&self, out: QuantizedTensorMut<'_>, src: TensorRef<'_>) -> Result<LaunchInfo> {
        // Descriptors are copied out before the operands move into the launch:
        // `Operand` is `Copy`, so this borrows nothing from the tensors, which
        // the closure below is then free to consume.
        let operands = [
            Operand { name: "out.packed", desc: out.packed.desc },
            Operand { name: "out.scales", desc: out.scales.desc },
            Operand { name: "src", desc: src.desc },
        ];
        self.intercept("quantize", &operands, || {
            self.kernels().quantize(out, src, &self.launch_ctx())
        })
    }
}
