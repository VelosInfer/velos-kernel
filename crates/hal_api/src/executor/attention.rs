//! `Attention` group forwarding methods on [`Executor`], plus the caller-facing
//! [`PreparedAttn`] handle they produce and consume.

use super::Executor;
use crate::error::Result;
use crate::ops::attention::{
    AttentionPrepared, PagedAttnWorkspace, PagedAttnWorkspaceSizes, PagedPrefillData,
    PagedPrefillShape, PagedRagged, ShapeFingerprint,
};
use crate::stream::LaunchInfo;
use crate::trace::Operand;


// TODO 三阶段算子怎么把变体功能加进去
impl Executor {
    /// Forwards to
    /// [`AttentionOps::prepare_paged_prefill_workspace_size`](crate::ops::attention::AttentionOps::prepare_paged_prefill_workspace_size).
    ///
    /// Pure host computation — enqueues nothing, so there is no launch to trace.
    pub fn prepare_paged_prefill_workspace_size(
        &self,
        shape: &PagedPrefillShape,
        ragged: &PagedRagged<'_>,
    ) -> Result<PagedAttnWorkspaceSizes> {
        self.kernels()
            .prepare_paged_prefill_workspace_size(shape, ragged)
    }

    /// Prepares a reusable [`PreparedAttn`] handle for one batch shape.
    ///
    /// Runs the scheduler once (forwarding to
    /// [`AttentionOps::prepare_paged_prefill`](crate::ops::attention::AttentionOps::prepare_paged_prefill)
    /// on the bound stream) and folds the resulting backend handle together with
    /// `ws` into one opaque object. The caller allocates `ws` — sized by
    /// [`Self::prepare_paged_prefill_workspace_size`] — and keeps it alive by
    /// holding the returned [`PreparedAttn`]; from then on the launch site
    /// never names a workspace or a raw handle again.
    ///
    /// Rebuild only when the batch shape changes.
    pub fn prepare_paged_prefill<'w>(
        &self,
        shape: &PagedPrefillShape,
        ragged: &PagedRagged<'_>,
        ws: PagedAttnWorkspace<'w>,
    ) -> Result<PreparedAttn<'w>> {
        let inner = self
            .kernels()
            .prepare_paged_prefill(shape, ragged, ws, &self.launch_ctx())?;
        Ok(PreparedAttn { inner, ws })
    }

    /// Launches paged-prefill attention against a prepared handle.
    ///
    /// This is the whole steady-state surface: one call, no workspace and no
    /// backend handle in sight — both live inside `prepared` — and a
    /// `debug_assert` checks the handle was prepared for this shape. The caller
    /// allocates the workspace, prepares once with
    /// [`Self::prepare_paged_prefill`], and reuses the resulting
    /// [`PreparedAttn`] across every launch while the batch shape is
    /// unchanged; rebuild it when the shape changes.
    ///
    /// Forwards to
    /// [`AttentionOps::paged_prefill`](crate::ops::attention::AttentionOps::paged_prefill)
    /// and reports the launch to [`trace`](crate::trace) like every other method.
    pub fn paged_prefill(
        &self,
        shape: &PagedPrefillShape,
        ragged: &PagedRagged<'_>,
        data: &PagedPrefillData<'_>,
        prepared: &PreparedAttn<'_>,
    ) -> Result<LaunchInfo> {
        debug_assert_eq!(
            prepared.inner.fingerprint(),
            ShapeFingerprint::of(shape, ragged),
            "paged_prefill handle prepared for a different shape",
        );
        self.launch_paged_prefill(shape, ragged, data, &*prepared.inner, prepared.ws)
    }

    /// Shared launch + trace body.
    fn launch_paged_prefill(
        &self,
        shape: &PagedPrefillShape,
        ragged: &PagedRagged<'_>,
        data: &PagedPrefillData<'_>,
        prepared: &dyn AttentionPrepared,
        ws: PagedAttnWorkspace<'_>,
    ) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "q", desc: data.q.desc },
            Operand { name: "k", desc: data.k.desc },
            Operand { name: "v", desc: data.v.desc },
            Operand { name: "out", desc: data.out.desc },
        ];
        let device = data.out.device;
        self.traced("paged_prefill", device, &operands, || {
            self.kernels()
                .paged_prefill(shape, ragged, data, prepared, ws, &self.launch_ctx())
        })
    }
}

/// A paged-attention preparation handle bound to the scratch it was prepared
/// against.
///
/// Opaque on purpose. It bundles the backend's [`AttentionPrepared`] handle with
/// the [`PagedAttnWorkspace`] buffers the prepare → launch pair shares, so the
/// steady-state call site is just
/// `exec.paged_prefill(&shape, &ragged, &data, &prepared)` — neither the
/// workspace nor the backend handle type appears there. The name is deliberately
/// variant-neutral: the handle is type-erased and the workspace triple is the
/// one every paged-attention variant uses, so a future paged op (a second
/// kernel, a decode-specialised path) reuses this wrapper rather than growing a
/// near-identical `Prepared*` twin.
///
/// Produced by [`Executor::prepare_paged_prefill`] and reused across launches
/// while the batch shape is unchanged; the borrowed `ws` (and thus the
/// allocations behind it) must outlive it.
pub struct PreparedAttn<'a> {
    /// The backend's opaque preparation handle.
    inner: Box<dyn AttentionPrepared>,
    /// The scratch prepare populated and the launch reads back.
    ws: PagedAttnWorkspace<'a>,
}
