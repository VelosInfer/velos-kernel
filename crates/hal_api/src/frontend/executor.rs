//! The per-stream, long-lived binding and its forwarding methods.

use std::sync::Arc;

use crate::backend::{DeviceContext, Kernels};
use crate::error::Result;
use crate::memory::Workspace;
use crate::ops::attention::{
    AttentionPrepared, PagedPrefillData, PagedPrefillShape, PagedPrefillWorkspace,
    PagedPrefillWorkspaceSizes, PagedRagged, ShapeFingerprint,
};
use crate::stream::{LaunchCtx, LaunchInfo, Stream};
use crate::tensor::{DevicePtr, TensorMut, TensorRef};
use crate::trace::{self, OpCall, Operand};

/// A per-stream execution context: everything a launch needs besides its
/// operands, bound once and held for the stream's lifetime.
///
/// Built by a worker after it creates a stream and held until the process winds
/// down (one per stream — a compute stream and a KV-offload stream get one
/// each). Steady-state engine code calls operations on it without ever
/// mentioning streams, workspaces, or plan handles. See the
/// [module docs](crate::frontend) and `docs/design/exec-layer.md` §3.4 for the
/// lifetime model and the no-globals / no-TLS red line it preserves.
///
/// This struct gains one forwarding method per operation as groups land on
/// [`Kernels`]; see the module documentation for the growth rule.
pub struct Executor {
    /// Device context this executor drives; source of its kernels and allocator.
    ctx: Arc<dyn DeviceContext>,
    /// Stream every method enqueues on. Must belong to `ctx`'s device.
    stream: Arc<dyn Stream>,
    /// Per-launch scratch lent to each launch. Zero-sized until an operation's
    /// `*_workspace_size` query asks for more; every group that has landed so
    /// far needs none.
    launch_scratch: Workspace<'static>,
}

impl Executor {
    /// Binds an executor to `stream` on `ctx`. Cheap; do it once per stream.
    ///
    /// `stream` must belong to `ctx`'s device — a mismatch surfaces as
    /// [`KernelError::DeviceMismatch`](crate::KernelError::DeviceMismatch) from
    /// the underlying operations, not here.
    pub fn new(ctx: Arc<dyn DeviceContext>, stream: Arc<dyn Stream>) -> Self {
        Self {
            ctx,
            stream,
            launch_scratch: Workspace {
                ptr: DevicePtr {
                    base: 0,
                    byte_offset: 0,
                },
                size: 0,
                lifetime: core::marker::PhantomData,
            },
        }
    }

    /// Operation surface of the bound device.
    fn kernels(&self) -> &dyn Kernels {
        self.ctx.kernels()
    }

    /// The per-launch context forwarded to every underlying operation.
    fn launch_ctx(&self) -> LaunchCtx<'_> {
        LaunchCtx {
            stream: &*self.stream,
            workspace: self.launch_scratch,
        }
    }

    // ── Norm group ──────────────────────────────────────────────────────

    /// Forwards to [`NormOps::rms_norm`](crate::ops::norm::NormOps::rms_norm)
    /// on the bound stream and workspace.
    pub fn rms_norm(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        weight: TensorRef<'_>,
        eps: f32,
    ) -> Result<LaunchInfo> {
        let Some(hook) = trace::active() else {
            return self
                .kernels()
                .rms_norm(out, input, weight, eps, &self.launch_ctx());
        };
        // Descriptors are copied out before the operands move into the launch,
        // and the line is emitted after it: what the backend reports about the
        // launch is only known once the call returns.
        let operands = [
            Operand { name: "out", desc: out.desc },
            Operand { name: "input", desc: input.desc },
            Operand { name: "weight", desc: weight.desc },
        ];
        let (backend, device) = (self.kernels().backend_name(), out.device);
        let launched = self
            .kernels()
            .rms_norm(out, input, weight, eps, &self.launch_ctx());
        hook.on_launch(&OpCall {
            op: "rms_norm",
            backend,
            device,
            operands: &operands,
            variant: launched.as_ref().ok().and_then(|info| info.variant),
        });
        launched
    }

    // ── Attention group ─────────────────────────────────────────────────

    /// Forwards to
    /// [`AttentionOps::prepare_paged_prefill_workspace_size`](crate::ops::attention::AttentionOps::prepare_paged_prefill_workspace_size).
    ///
    /// Pure host computation — enqueues nothing, so there is no launch to trace.
    pub fn prepare_paged_prefill_workspace_size(
        &self,
        shape: &PagedPrefillShape,
        ragged: &PagedRagged<'_>,
    ) -> Result<PagedPrefillWorkspaceSizes> {
        self.kernels()
            .prepare_paged_prefill_workspace_size(shape, ragged)
    }

    /// Prepares a reusable [`PreparedPrefill`] handle for one batch shape.
    ///
    /// Runs the scheduler once (forwarding to
    /// [`AttentionOps::prepare_paged_prefill`](crate::ops::attention::AttentionOps::prepare_paged_prefill)
    /// on the bound stream) and folds the resulting backend handle together with
    /// `ws` into one opaque object. The caller allocates `ws` — sized by
    /// [`Self::prepare_paged_prefill_workspace_size`] — and keeps it alive by
    /// holding the returned [`PreparedPrefill`]; from then on the launch site
    /// never names a workspace or a raw handle again.
    ///
    /// Rebuild only when the batch shape changes.
    pub fn prepare_paged_prefill<'w>(
        &self,
        shape: &PagedPrefillShape,
        ragged: &PagedRagged<'_>,
        ws: PagedPrefillWorkspace<'w>,
    ) -> Result<PreparedPrefill<'w>> {
        let inner = self
            .kernels()
            .prepare_paged_prefill(shape, ragged, ws, &self.launch_ctx())?;
        Ok(PreparedPrefill { inner, ws })
    }

    /// Launches paged-prefill attention against a prepared handle.
    ///
    /// This is the whole steady-state surface: one call, no workspace and no
    /// backend handle in sight — both live inside `prepared` — and a
    /// `debug_assert` checks the handle was prepared for this shape. The caller
    /// allocates the workspace, prepares once with
    /// [`Self::prepare_paged_prefill`], and reuses the resulting
    /// [`PreparedPrefill`] across every launch while the batch shape is
    /// unchanged; rebuild it when the shape changes.
    ///
    /// Forwards to
    /// [`AttentionOps::paged_prefill`](crate::ops::attention::AttentionOps::paged_prefill)
    /// and reports the launch to [`trace`] like every other method here.
    pub fn paged_prefill(
        &self,
        shape: &PagedPrefillShape,
        ragged: &PagedRagged<'_>,
        data: &PagedPrefillData<'_>,
        prepared: &PreparedPrefill<'_>,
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
        ws: PagedPrefillWorkspace<'_>,
    ) -> Result<LaunchInfo> {
        let Some(hook) = trace::active() else {
            return self
                .kernels()
                .paged_prefill(shape, ragged, data, prepared, ws, &self.launch_ctx());
        };
        let operands = [
            Operand { name: "q", desc: data.q.desc },
            Operand { name: "k", desc: data.k.desc },
            Operand { name: "v", desc: data.v.desc },
            Operand { name: "out", desc: data.out.desc },
        ];
        let (backend, device) = (self.kernels().backend_name(), data.out.device);
        let launched = self
            .kernels()
            .paged_prefill(shape, ragged, data, prepared, ws, &self.launch_ctx());
        hook.on_launch(&OpCall {
            op: "paged_prefill",
            backend,
            device,
            operands: &operands,
            variant: launched.as_ref().ok().and_then(|info| info.variant),
        });
        launched
    }
}

/// A paged-prefill preparation handle bound to the scratch it was prepared
/// against.
///
/// Opaque on purpose. It bundles the backend's handle with the three workspace
/// buffers the prepare → launch pair shares, so the steady-state call site is
/// just `exec.paged_prefill(&shape, &ragged, &data, &prepared)` — neither the
/// workspace nor the backend handle type appears there. Produced by
/// [`Executor::prepare_paged_prefill`] and reused across launches while the batch
/// shape is unchanged; the borrowed `ws` (and thus the allocations behind it)
/// must outlive it.
pub struct PreparedPrefill<'a> {
    /// The backend's opaque preparation handle.
    inner: Box<dyn AttentionPrepared>,
    /// The scratch prepare populated and the launch reads back.
    ws: PagedPrefillWorkspace<'a>,
}
