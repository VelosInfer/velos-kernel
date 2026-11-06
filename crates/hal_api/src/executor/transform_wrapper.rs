//! `Transform` group forwarding methods on [`Executor`].

use super::Executor;
use crate::error::Result;
use crate::stream::LaunchInfo;
use crate::tensor::{TensorMut, TensorRef};
use crate::trace::Operand;

impl Executor {
    /// Forwards to
    /// [`TransformOps::materialize`](crate::ops::transform::TransformOps::materialize) on the
    /// bound stream and workspace — the physical repack of a (possibly strided)
    /// `src` into a contiguous `out`.
    pub fn materialize(&self, out: TensorMut<'_>, src: TensorRef<'_>) -> Result<LaunchInfo> {
        // Descriptors are copied out before the operands move into the launch:
        // `Operand` is `Copy`, so this borrows nothing from the tensors, which
        // the closure below is then free to consume.
        let operands = [
            Operand { name: "out", desc: out.desc },
            Operand { name: "src", desc: src.desc },
        ];
        self.intercept("materialize", &operands, || {
            self.kernels().materialize(out, src, &self.launch_ctx())
        })
    }

    /// Forwards to
    /// [`TransformOps::cast`](crate::ops::transform::TransformOps::cast) on the
    /// bound stream — an elementwise dtype conversion of `src` into `out`.
    pub fn cast(&self, out: TensorMut<'_>, src: TensorRef<'_>) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "out", desc: out.desc },
            Operand { name: "src", desc: src.desc },
        ];
        self.intercept("cast", &operands, || self.kernels().cast(out, src, &self.launch_ctx()))
    }
}
