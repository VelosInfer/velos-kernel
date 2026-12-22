//! `Transform` group forwarding methods on [`Executor`].

use super::Executor;
use crate::error::Result;
use crate::ops::transform::PagedKvAppend;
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

    /// Forwards to
    /// [`TransformOps::embedding`](crate::ops::transform::TransformOps::embedding)
    /// on the bound stream — gathers `table`'s rows named by the device-resident
    /// `ids` into `out`, with zero rows for ids outside the table's slice of the
    /// vocabulary starting at `vocab_start`.
    pub fn embedding(
        &self,
        out: TensorMut<'_>,
        table: TensorRef<'_>,
        ids: TensorRef<'_>,
        vocab_start: u32,
    ) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "out", desc: out.desc },
            Operand { name: "table", desc: table.desc },
            Operand { name: "ids", desc: ids.desc },
        ];
        self.intercept("embedding", &operands, || {
            self.kernels().embedding(out, table, ids, vocab_start, &self.launch_ctx())
        })
    }

    /// Forwards to
    /// [`TransformOps::paged_kv_append`](crate::ops::transform::TransformOps::paged_kv_append)
    /// on the bound stream — writes the new K/V rows into the paged cache at the
    /// device-resident `(page, slot)` pairs.
    pub fn paged_kv_append(&self, append: PagedKvAppend<'_>) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "k", desc: append.k.desc },
            Operand { name: "v", desc: append.v.desc },
            Operand { name: "slots", desc: append.slots.desc },
        ];
        self.intercept("paged_kv_append", &operands, || {
            self.kernels().paged_kv_append(append, &self.launch_ctx())
        })
    }

    /// Forwards to
    /// [`TransformOps::embedding_fp8`](crate::ops::transform::TransformOps::embedding_fp8)
    /// on the bound stream — gathers and dequantises rows from an OCP FP8
    /// `E4M3` table using a per-tensor scale.
    pub fn embedding_fp8(
        &self,
        out: TensorMut<'_>,
        table: TensorRef<'_>,
        scale: TensorRef<'_>,
        ids: TensorRef<'_>,
        vocab_start: u32,
    ) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "out", desc: out.desc },
            Operand { name: "table", desc: table.desc },
            Operand { name: "scale", desc: scale.desc },
            Operand { name: "ids", desc: ids.desc },
        ];
        self.intercept("embedding_fp8", &operands, || {
            self.kernels()
                .embedding_fp8(out, table, scale, ids, vocab_start, &self.launch_ctx())
        })
    }
}
