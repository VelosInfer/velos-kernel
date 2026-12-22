//! `Attention` group forwarding methods on [`Executor`], plus the caller-facing
//! [`PreparedAttn`] handle they produce and consume.

use core::any::Any;

use super::Executor;
use crate::error::Result;
use crate::ops::attention::{
    AttentionPrepared, PagedAttnWorkspace, PagedAttnWorkspaceSizes, PagedPrefillData,
    PagedPrefillLimits, PagedPrefillShape, PagedRagged, QsaCompressKArgs, QsaIndexerSelectArgs,
    QsaSparseAttentionArgs, ShapeFingerprint,
};
use crate::stream::LaunchInfo;
use crate::trace::Operand;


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

    /// Forwards to
    /// [`AttentionOps::paged_prefill_workspace_bound`](crate::ops::attention::AttentionOps::paged_prefill_workspace_bound).
    ///
    /// Pure host computation, like the size query.
    pub fn paged_prefill_workspace_bound(&self, limits: &PagedPrefillLimits) -> Result<PagedAttnWorkspaceSizes> {
        self.kernels().paged_prefill_workspace_bound(limits)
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
    /// Like every other op it funnels through the executor's hook chains: post
    /// hooks (and the trace sink) observe it as `prepare_paged_prefill` with no
    /// tensor operands but a real [`LaunchInfo`] variant, and a pre hook in
    /// dry-run (sizing) mode skips the real prepare — no scheduling, no H2D copy
    /// — for a null handle that carries only the shape fingerprint so the
    /// launch-time check still passes.
    ///
    /// Returns the handle **and** the plan's [`LaunchInfo`], mirroring
    /// [`Self::paged_prefill`] so both phases flow through `dispatch` the same
    /// way. Rebuild only when the batch shape changes.
    pub fn prepare_paged_prefill<'w>(
        &self,
        shape: &PagedPrefillShape,
        ragged: &PagedRagged<'_>,
        ws: PagedAttnWorkspace<'w>,
    ) -> Result<(PreparedAttn<'w>, LaunchInfo)> {
        // Dry-run (sizing) stand-in: a null handle carrying only the shape
        // fingerprint, behind the same workspace, plus an empty `LaunchInfo`
        // (nothing ran, so no variant).
        let stand_in = || {
            let handle = PreparedAttn {
                inner: Box::new(NullPrepared {
                    fingerprint: ShapeFingerprint::of(shape, ragged),
                }),
                ws,
            };
            (handle, LaunchInfo::default())
        };

        // The real prepare: run the scheduler on the bound stream, then bundle
        // the backend handle with its workspace and the plan's `LaunchInfo`.
        let run_prepare = || {
            let (inner, info) =
                self.kernels()
                    .prepare_paged_prefill(shape, ragged, ws, &self.launch_ctx())?;
            Ok((PreparedAttn { inner, ws }, info))
        };

        // Same interceptor path as a launch; the variant is read off the
        // `LaunchInfo` inside `intercept_prepared`.
        self.intercept_prepared("prepare_paged_prefill", &[], stand_in, run_prepare)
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
        self.intercept("paged_prefill", &operands, || {
            self.kernels()
                .paged_prefill(shape, ragged, data, prepared, ws, &self.launch_ctx())
        })
    }

    /// Forwards to
    /// [`AttentionOps::qsa_compress_k_append`](crate::ops::attention::AttentionOps::qsa_compress_k_append)
    /// on the bound stream and workspace.
    pub fn qsa_compress_k_append(&self, args: QsaCompressKArgs<'_>) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "k_raw", desc: args.k_raw.desc },
            Operand { name: "positions", desc: args.positions.desc },
            Operand { name: "k_norm_weight", desc: args.k_norm_weight.desc },
            Operand { name: "comp_k_cache", desc: args.comp_k_cache.desc },
            Operand { name: "tail_k_pool", desc: args.tail_k_pool.desc },
            Operand { name: "tail_pos_pool", desc: args.tail_pos_pool.desc },
        ];
        self.intercept("qsa_compress_k_append", &operands, || {
            self.kernels()
                .qsa_compress_k_append(args, &self.launch_ctx())
        })
    }

    /// Forwards to
    /// [`AttentionOps::qsa_indexer_select`](crate::ops::attention::AttentionOps::qsa_indexer_select)
    /// on the bound stream and workspace.
    pub fn qsa_indexer_select(&self, args: QsaIndexerSelectArgs<'_>) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "q", desc: args.q.desc },
            Operand { name: "positions", desc: args.positions.desc },
            Operand { name: "comp_k_cache", desc: args.comp_k_cache.desc },
            Operand { name: "out_blocks", desc: args.out_blocks.desc },
        ];
        self.intercept("qsa_indexer_select", &operands, || {
            self.kernels().qsa_indexer_select(args, &self.launch_ctx())
        })
    }

    /// Forwards to
    /// [`AttentionOps::qsa_sparse_paged_attention`](crate::ops::attention::AttentionOps::qsa_sparse_paged_attention)
    /// on the bound stream and workspace.
    pub fn qsa_sparse_paged_attention(
        &self,
        args: QsaSparseAttentionArgs<'_>,
    ) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "q", desc: args.q.desc },
            Operand { name: "positions", desc: args.positions.desc },
            Operand { name: "selected_blocks", desc: args.selected_blocks.desc },
            Operand { name: "k_cache", desc: args.k_cache.desc },
            Operand { name: "v_cache", desc: args.v_cache.desc },
            Operand { name: "out", desc: args.out.desc },
        ];
        self.intercept("qsa_sparse_paged_attention", &operands, || {
            self.kernels()
                .qsa_sparse_paged_attention(args, &self.launch_ctx())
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

/// Null preparation handle used in dry-run (sizing) mode: carries only the shape
/// fingerprint, with no scheduling state behind it.
#[derive(Debug)]
struct NullPrepared {
    fingerprint: ShapeFingerprint,
}

impl AttentionPrepared for NullPrepared {
    fn fingerprint(&self) -> ShapeFingerprint {
        self.fingerprint
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}
