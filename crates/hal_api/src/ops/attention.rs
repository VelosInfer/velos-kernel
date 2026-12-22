//! `Attention` group: fused scaled-dot-product attention over a paged KV cache
//! with a ragged query layout — the shape a serving engine actually issues.
//!
//! # Why prepare / execute, and not one call
//!
//! A batch mixes requests of wildly different query and context lengths (a
//! 4k-token chunked-prefill next to a single decode row), so the work has to be
//! partitioned across CTAs before the kernel launches. That partitioning is a
//! host-side computation over the batch's `indptr` arrays; redoing it on every
//! launch would put a host loop on the critical path of every decode step.
//!
//! So the surface is split into a **capability-neutral** two-phase shape,
//! mirroring how the underlying attention libraries (FlashInfer,
//! FlashAttention) expose themselves — but without leaking "plan-ness" to the
//! caller (see `docs/design/exec-layer.md` §4.4):
//!
//! - [`AttentionOps::prepare_paged_prefill`] runs the scheduler once for a batch
//!   *shape* and returns an opaque [`AttentionPrepared`] handle. A backend with
//!   no scheduler returns a no-op handle (empty, size-0 workspace); the caller
//!   sees the same lifecycle either way.
//! - [`AttentionOps::paged_prefill`] consumes that handle plus the device
//!   operands and launches the kernel. It may run many times against one handle
//!   as long as the shape is unchanged (only the pointers/values move).
//!
//! The caller drives this through [`Executor`](crate::executor::Executor),
//! which additionally offers a *handle-less* path: when no prepared handle is
//! supplied it prepares on the fly into its own persistent scratch. The engine
//! never names a workspace or a raw plan handle.
//!
//! # Shape vs. data
//!
//! The operands split into two groups. [`PagedRagged`] is the batch's ragged
//! structure — the `indptr` arrays and page table — needed *both* on the host
//! (the scheduler partitions from them) and on the device (the kernel addresses
//! the KV cache through them), so it carries both forms. [`PagedPrefillData`] is
//! everything else: the Q/K/V/out tensors, their strides, and the softmax scale.
//! Scheduling depends only on the shape and [`PagedRagged`]; a handle prepared
//! for one shape is checked against the execute-time shape with a
//! [`ShapeFingerprint`], turning a stale-handle mismatch from silent UB into a
//! catchable assertion.
//!
//! # Workspace model
//!
//! Unlike a fused norm, attention scheduling needs scratch that **outlives a
//! single launch**: prepare writes CTA work-assignment arrays that the launch
//! reads back. The single per-launch [`LaunchCtx::workspace`](crate::stream::LaunchCtx)
//! cannot express that, so the persistent buffers are passed explicitly as a
//! [`PagedAttnWorkspace`], sized up front by
//! [`AttentionOps::prepare_paged_prefill_workspace_size`]. Whoever prepares
//! allocates them, keeps them alive across the prepare → launch boundary, and
//! must hand the *same* buffers to both calls.

use core::any::Any;

use crate::error::Result;
use crate::memory::Workspace;
use crate::ops::position::RopeParams;
use crate::stream::{LaunchCtx, LaunchInfo};
use crate::tensor::{DevicePtr, TensorMut, TensorRef};

/// Physical layout of a paged KV-cache tensor.
///
/// The page dimension is outermost either way; these name where the head and
/// intra-page-token axes sit relative to each other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvLayout {
    /// `[num_pages, page_size, num_kv_heads, head_dim]`.
    Nhd,
    /// `[num_pages, num_kv_heads, page_size, head_dim]`.
    Hnd,
}

/// How a batch is planned so that a CUDA-graph launch of it stays valid when it
/// is re-planned for the next step.
///
/// An ordinary plan is tuned to the batch in front of it: how many CTAs to
/// launch and how to cut each request's KV depends on the actual lengths, so a
/// launch captured against one plan is wrong once the lengths move. With a
/// graph mode the plan depends only on the batch *shape*: batch size, total
/// query rows, head counts, page size and [`uniform_q_len`](Self::uniform_q_len).
/// The per-step work assignment is still recomputed by
/// [`AttentionOps::prepare_paged_prefill`], but it lands in the same workspace
/// at the same addresses and the kernel reads it at run time, so the captured
/// launch picks it up. Re-prepare outside the capture, before each replay.
///
/// What the caller must hold fixed between captures and replays: `batch_size`,
/// `total_qo_rows` and the workspace buffers. Rows that pad a batch up to a
/// bucket size must be real requests as far as the scheduler is concerned (a
/// page table pointing at a scratch page), since the plan counts them.
///
/// A backend may select its kernel family from the fixed shape. FA2 plans
/// reserve split-KV scratch and a merge step. Hopper plans use fixed-capacity
/// persistent work lists without split-KV scratch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedGraphMode {
    /// Every request has exactly this many query rows in every plan replayed
    /// through the graph (decode: `1`), which lets the scheduler size its tiles
    /// for that instead of for a ragged worst case. `0` means requests may
    /// differ, and tiles are sized for the batch's longest possible request.
    /// A plan whose `qo_indptr` disagrees with a non-zero value is rejected.
    pub uniform_q_len: u32,
}

/// The static shape of one paged-prefill batch — everything the scheduler needs
/// to partition work, none of the device pointers.
///
/// A decode row is not special: it is a request whose query length (the span
/// `qo_indptr[i+1] - qo_indptr[i]`) is 1. A batch may freely mix chunked-prefill
/// and decode rows, which is what lets the engine run continuous batching
/// through this one entry point.
#[derive(Debug, Clone, Copy)]
pub struct PagedPrefillShape {
    /// Total query rows across the batch, i.e. `qo_indptr[batch_size]`.
    pub total_qo_rows: u32,
    /// Number of requests in the batch.
    pub batch_size: u32,
    /// Query/output attention heads.
    pub num_qo_heads: u32,
    /// Key/value heads. Must divide `num_qo_heads` (GQA group size is the ratio).
    pub num_kv_heads: u32,
    /// Per-head dimension, shared by Q, K and V in this configuration.
    pub head_dim: u32,
    /// Tokens per KV-cache page.
    pub page_size: u32,
    /// Causal masking. `false` attends bidirectionally within each request.
    pub causal: bool,
    /// Plan so a captured launch survives re-planning, or `None` for the
    /// ordinary plan. See [`PagedGraphMode`]. Backends without a scheduler
    /// ignore it.
    pub graph: Option<PagedGraphMode>,
}

/// The bounds of every batch a plan's scratch must serve: what
/// [`AttentionOps::paged_prefill_workspace_bound`] sizes it for.
///
/// Only the attention shape and the limits of a step; no lengths. The bound holds
/// for any batch of at most [`max_batch_size`](Self::max_batch_size) requests and
/// [`max_qo_rows`](Self::max_qo_rows) query rows in all, each holding at most
/// [`max_context`](Self::max_context) tokens, planned in the ordinary mode.
#[derive(Debug, Clone, Copy)]
pub struct PagedPrefillLimits {
    /// Most query rows across a batch.
    pub max_qo_rows: u32,
    /// Most requests in a batch.
    pub max_batch_size: u32,
    /// Most tokens (cached and new) one request holds.
    pub max_context: u32,
    /// Query/output attention heads.
    pub num_qo_heads: u32,
    /// Key/value heads.
    pub num_kv_heads: u32,
    /// Per-head dimension.
    pub head_dim: u32,
    /// Tokens per KV-cache page.
    pub page_size: u32,
}

/// A cheap, `Copy` summary of a batch's ragged structure, used to catch a
/// prepared handle applied to the wrong shape.
///
/// [`AttentionOps::paged_prefill`] compares the handle's fingerprint against one
/// freshly derived from the execute-time shape (a `debug_assert`, so it costs
/// nothing in release). The three fields are the parts a scheduler partitions
/// on; equal fingerprints mean the handle's CTA assignment is still valid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShapeFingerprint {
    /// `qo_indptr[batch_size]`.
    pub total_qo_rows: u32,
    /// Number of requests.
    pub batch_size: u32,
    /// `kv_page_indptr[batch_size]` — total pages across the batch.
    pub num_pages: u32,
}

impl ShapeFingerprint {
    /// Derives the fingerprint from a shape and its ragged structure.
    ///
    /// `num_pages` is read from the host page-offset array's last entry, which is
    /// why [`PagedRagged`] carries the host slices even when only the device
    /// pointers are used for the launch.
    pub fn of(shape: &PagedPrefillShape, ragged: &PagedRagged<'_>) -> Self {
        let num_pages = ragged
            .kv_page_indptr_host
            .last()
            .copied()
            .unwrap_or(0)
            .max(0) as u32;
        Self {
            total_qo_rows: shape.total_qo_rows,
            batch_size: shape.batch_size,
            num_pages,
        }
    }
}

/// Byte sizes of the three persistent scratch buffers a prepare / launch pair
/// share, as reported by [`AttentionOps::prepare_paged_prefill_workspace_size`].
///
/// The three-buffer split (device int, device float, pinned host int) is the
/// shape FlashInfer uses for *every* paged-attention entry point, prefill and
/// decode alike — which is why this type and [`PagedAttnWorkspace`] are named for
/// the family, not for `paged_prefill` specifically: a second paged variant
/// reuses them unchanged.
///
/// Any of these may be zero — a no-op (schedulerless) backend reports all zeros,
/// and even FlashInfer reports `device_float_bytes == 0` when the scheduler
/// decides no split-KV reduction is needed for this shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedAttnWorkspaceSizes {
    /// Device buffer holding the scheduler's CTA work-assignment arrays.
    pub device_int_bytes: usize,
    /// Device buffer for split-KV partial outputs and their scales.
    pub device_float_bytes: usize,
    /// Page-locked host buffer the scheduler stages the int arrays through
    /// before a single H2D copy. Only touched during prepare.
    pub host_int_bytes: usize,
}

/// The three scratch buffers a [`AttentionOps::prepare_paged_prefill`] /
/// [`AttentionOps::paged_prefill`] pair share.
///
/// `device_int` and `device_float` carry state from prepare to launch and must
/// be the *same* allocations across both calls; `host_int` is prepare-time-only
/// staging and is ignored at launch. Sizes come from
/// [`PagedAttnWorkspaceSizes`]; a buffer shorter than reported yields
/// [`KernelError::WorkspaceTooSmall`](crate::KernelError::WorkspaceTooSmall).
#[derive(Clone, Copy)]
pub struct PagedAttnWorkspace<'a> {
    /// Device scratch for the scheduler's work-assignment arrays.
    pub device_int: Workspace<'a>,
    /// Device scratch for split-KV partials; may be zero-sized.
    pub device_float: Workspace<'a>,
    /// Page-locked host staging buffer. Unused at launch.
    pub host_int: Workspace<'a>,
}

/// The ragged structure of one paged-prefill batch: the `indptr` arrays and the
/// block table that maps each request to its KV pages.
///
/// This is needed in two forms and carries both. The **host** slices drive the
/// scheduler ([`AttentionOps::prepare_paged_prefill`] partitions the batch from
/// them, and the handle-less launch path re-derives scheduling on the fly). The
/// **device** pointers are what the kernel dereferences to walk each request's
/// query rows and KV pages. The engine builds the host arrays and copies them to
/// device anyway, so supplying both is free.
///
/// Each KV stride triple is `(page, dim1, dim2)` in *elements*, matching the
/// outer three axes of the layout in [`KvLayout`]; those live on
/// [`PagedPrefillData`] next to the tensors they describe.
pub struct PagedRagged<'a> {
    /// `[batch_size + 1]` query-row offsets, host copy. Drives scheduling.
    pub qo_indptr_host: &'a [i32],
    /// `[batch_size + 1]` page offsets (units of pages), host copy. Drives
    /// scheduling and yields the batch's total page count.
    pub kv_page_indptr_host: &'a [i32],
    /// `[batch_size]` count of valid tokens in each request's last page, host copy
    /// of [`last_page_len`](Self::last_page_len). Gives a backend whose scheduler
    /// wants token counts the KV length of every request.
    pub kv_last_page_len_host: &'a [i32],
    /// `[batch_size + 1]` query-row offsets. Device buffer of `i32`.
    pub qo_indptr: DevicePtr,
    /// `[batch_size + 1]` offsets into `page_indices`, in units of pages. Device
    /// buffer of `i32`.
    pub page_indptr: DevicePtr,
    /// `[nnz_pages]` flat page ids, indexed by `page_indptr`. Device buffer of
    /// `i32`.
    pub page_indices: DevicePtr,
    /// `[batch_size]` count of valid tokens in each request's last page. Device
    /// buffer of `i32`.
    pub last_page_len: DevicePtr,
    /// Tokens per page.
    pub page_size: u32,
    /// Physical layout of the KV cache.
    pub layout: KvLayout,
}

/// Device-side operands for one [`AttentionOps::paged_prefill`] call, minus the
/// ragged structure (that is [`PagedRagged`]).
///
/// The shape these describe must match the [`PagedPrefillShape`] the handle was
/// prepared for; only addresses and values may differ between launches sharing a
/// handle.
pub struct PagedPrefillData<'a> {
    /// Ragged query `[total_qo_rows, num_qo_heads, head_dim]`, partitioned by
    /// [`PagedRagged::qo_indptr`].
    pub q: TensorRef<'a>,
    /// Element stride between query rows.
    pub q_stride_row: i64,
    /// Element stride between query heads.
    pub q_stride_head: i64,
    /// Key cache. `ptr` addresses page 0; pages are indexed through
    /// [`PagedRagged::page_indices`].
    pub k: TensorRef<'a>,
    /// Value cache, same layout and strides shape as `k`.
    pub v: TensorRef<'a>,
    /// `(page, dim1, dim2)` strides of `k` in elements; innermost `head_dim`
    /// stride is fixed at 1.
    pub k_strides: [i64; 3],
    /// `(page, dim1, dim2)` strides of `v` in elements.
    pub v_strides: [i64; 3],
    /// Output `[total_qo_rows, num_qo_heads, head_dim]`, same layout as `q`.
    pub out: TensorMut<'a>,
    /// Optional `[total_qo_rows, num_qo_heads]` log-sum-exp, `f32`. `None` skips
    /// writing it.
    pub lse: Option<DevicePtr>,
    /// Softmax scale. A non-positive value defaults to `1/sqrt(head_dim)`.
    pub sm_scale: f32,
}

/// An opaque, backend-owned preparation handle produced by
/// [`AttentionOps::prepare_paged_prefill`].
///
/// For a backend with a scheduler it encodes how the batch's work was
/// partitioned across CTAs, tied to the device workspace prepare populated. A
/// backend without one returns a no-op handle — the caller cannot tell the
/// difference, which is the point (capability-neutral prepare/execute). Its
/// contents are backend-private (downcast via [`Any`] inside the backend),
/// exactly like [`ExecutableGraph`](crate::stream::ExecutableGraph) or an
/// [`Event`](crate::stream::Event).
pub trait AttentionPrepared: Send + Sync {
    /// Summary of the batch shape this handle was prepared for, so a launch can
    /// cheaply reject a handle applied to the wrong shape.
    fn fingerprint(&self) -> ShapeFingerprint;

    /// Escape hatch for the producing backend to recover its concrete type.
    fn as_any(&self) -> &dyn Any;
}

/// Operands for [`AttentionOps::qsa_compress_k_append`].
///
/// Compresses completed groups of `compress_ratio` raw indexer keys into the
/// paged compressed-K cache (f32 mean rounded to activation dtype, then
/// GemmaRMSNorm with `1 + k_norm_weight`, then RoPE at the group's first token
/// position), carrying partial group tails in `tail_k_pool` / `tail_pos_pool`.
pub struct QsaCompressKArgs<'a> {
    /// Raw indexer keys, contiguous `[T, D_idx]`, `F32`, `F16`, or `Bf16`.
    pub k_raw: TensorRef<'a>,
    /// Sequence-local / RoPE token positions, contiguous `[T]`, `I32`.
    pub positions: TensorRef<'a>,
    /// GemmaRMSNorm weight (`1 + w`), contiguous `[D_idx]`, same dtype as `k_raw`.
    pub k_norm_weight: TensorRef<'a>,
    /// Variance epsilon for GemmaRMSNorm.
    pub eps: f32,
    /// RoPE configuration applied to each compressed key at its group start position.
    pub rope: RopeParams,
    /// Number of tokens compressed into one block (`G >= 2`, e.g. `4` in Qwen4).
    pub compress_ratio: u32,
    /// Ragged batch and compressed-K pool block table (`page_size = units_per_page`).
    pub ragged: PagedRagged<'a>,
    /// Compressed-K pool base tensor (same dtype as `k_raw`; indexed via `comp_k_strides`).
    pub comp_k_cache: TensorMut<'a>,
    /// `[page_stride, slot_stride]` in elements for `comp_k_cache`.
    pub comp_k_strides: [i64; 2],
    /// Pending tail key buffer `[pool_size, G - 1, D_idx]`, same dtype as `k_raw`.
    pub tail_k_pool: TensorMut<'a>,
    /// Pending tail position buffer `[pool_size, G - 1]`, `I32`.
    pub tail_pos_pool: TensorMut<'a>,
    /// `[num_sequences]` tail slot indices, device buffer of `I32` (`PAD_STATE_SLOT = -1` skipped).
    pub tail_slots: DevicePtr,
    /// Host copy of `tail_slots`.
    pub tail_slots_host: &'a [i32],
    /// Number of slabs in `tail_k_pool` / `tail_pos_pool`.
    pub pool_size: u32,
}

/// Operands for [`AttentionOps::qsa_indexer_select`].
///
/// Scores completed compressed-K blocks for each query token and writes the
/// top `block_budget` block indices (or `0..num_complete` padded with `-1` when
/// `num_complete <= block_budget`). Ties are broken by smaller block index.
pub struct QsaIndexerSelectArgs<'a> {
    /// Normed and RoPE-rotated indexer queries, contiguous `[T, H_idx, D_idx]`, `F32`, `F16`, or `Bf16`.
    pub q: TensorRef<'a>,
    /// Sequence-local token positions, contiguous `[T]`, `I32`.
    pub positions: TensorRef<'a>,
    /// Ragged batch and compressed-K pool block table (`page_size = units_per_page`).
    pub ragged: PagedRagged<'a>,
    /// Compressed-K pool base tensor (same dtype as `q`; indexed via `comp_k_strides`).
    pub comp_k_cache: TensorRef<'a>,
    /// `[page_stride, slot_stride]` in elements for `comp_k_cache`.
    pub comp_k_strides: [i64; 2],
    /// Output selected block indices, contiguous `[T, block_budget]`, `I32` (`-1` = invalid).
    pub out_blocks: TensorMut<'a>,
    /// Number of tokens per compressed block (`G >= 2`).
    pub compress_ratio: u32,
    /// Maximum number of compressed blocks selected per query token (`>= 1`).
    pub block_budget: u32,
}

/// Operands for [`AttentionOps::qsa_sparse_paged_attention`].
///
/// Computes online-softmax GQA in f32 over the tokens belonging to each query's
/// `selected_blocks` (each expanding to `compress_ratio` consecutive tokens)
/// plus the incomplete causal tail `[num_complete * G, positions[t] + 1)`.
pub struct QsaSparseAttentionArgs<'a> {
    /// Queries, contiguous `[T, H_q, D]`, `F32`, `F16`, or `Bf16`.
    pub q: TensorRef<'a>,
    /// Sequence-local token positions, contiguous `[T]`, `I32`.
    pub positions: TensorRef<'a>,
    /// Selected compressed block indices, contiguous `[T, block_budget]`, `I32` (`-1` = invalid).
    pub selected_blocks: TensorRef<'a>,
    /// Ragged batch and full KV pool block table.
    pub ragged: PagedRagged<'a>,
    /// Full KV key cache base tensor (same dtype as `q`).
    pub k_cache: TensorRef<'a>,
    /// Full KV value cache base tensor (same dtype as `q`).
    pub v_cache: TensorRef<'a>,
    /// `[page, slot, head]` element strides of `k_cache`.
    pub k_strides: [i64; 3],
    /// `[page, slot, head]` element strides of `v_cache`.
    pub v_strides: [i64; 3],
    /// Attention output, contiguous `[T, H_q, D]`, same dtype as `q`.
    pub out: TensorMut<'a>,
    /// Number of tokens per compressed block (`G >= 2`).
    pub compress_ratio: u32,
    /// Softmax scale; `0.0` (or non-positive) defaults to `1 / sqrt(D)`.
    pub sm_scale: f32,
}

/// Fused attention operations.
///
/// Backends that do not implement the group still implement these methods and
/// return [`KernelError::Unsupported`](crate::KernelError::Unsupported); engines
/// rule that out at start-up by checking
/// [`Capabilities::op_groups`](crate::device::Capabilities::op_groups) for
/// [`OpGroup::Attention`](crate::device::OpGroup::Attention).
pub trait AttentionOps {
    /// Reports the persistent scratch a prepare / launch pair needs for `shape`.
    ///
    /// The scheduler's footprint depends on how the batch partitions, so the
    /// host `indptr` arrays in `ragged` are required here, not just the scalar
    /// dimensions. Pure host computation; enqueues nothing. A schedulerless
    /// backend reports all zeros.
    fn prepare_paged_prefill_workspace_size(
        &self,
        shape: &PagedPrefillShape,
        ragged: &PagedRagged<'_>,
    ) -> Result<PagedAttnWorkspaceSizes>;

    /// Reports scratch that is enough for **every** batch within `limits`, found
    /// without enumerating batches: the size of the scratch an ordinary plan
    /// needs depends on how the scheduler partitions the batch, which is not
    /// monotonic in its size (the largest batch needs no split-KV scratch, a few
    /// short requests over a long context need the most), so the maximum over
    /// shapes cannot be read off the largest one. The backend, which knows its
    /// scheduler, answers with a bound it can justify; a caller sizing a
    /// persistent buffer once uses this instead of sweeping
    /// [`Self::prepare_paged_prefill_workspace_size`]. Pure host computation. A
    /// schedulerless backend reports all zeros.
    fn paged_prefill_workspace_bound(&self, limits: &PagedPrefillLimits) -> Result<PagedAttnWorkspaceSizes>;

    /// Runs the scheduler for `shape` and returns a handle bound to `ws`, plus a
    /// [`LaunchInfo`] describing the plan (e.g. the scheduling variant chosen) —
    /// so the prepare phase reports through the executor's trace/variant path
    /// exactly like a launch does.
    ///
    /// Partitions the batch on the host from `ragged`'s host `indptr` arrays,
    /// writes the work-assignment arrays into `ws.device_int` (staged through
    /// `ws.host_int`), and enqueues that one H2D copy on `lc.stream`.
    /// `ws.device_int` / `ws.device_float` must stay alive and be passed
    /// unchanged to [`Self::paged_prefill`].
    ///
    /// Re-run only when the batch shape changes.
    fn prepare_paged_prefill(
        &self,
        shape: &PagedPrefillShape,
        ragged: &PagedRagged<'_>,
        ws: PagedAttnWorkspace<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<(Box<dyn AttentionPrepared>, LaunchInfo)>;

    /// Launches the attention kernel for `prepared` over `data`.
    ///
    /// `prepared` must have come from this backend and describe the same shape as
    /// `data` (checked cheaply against [`ShapeFingerprint`]); `ws` must be the
    /// workspace it was prepared against. Enqueues on `lc.stream` and returns
    /// once submitted — completion is observed through stream synchronisation.
    /// Argument-validation errors are reported eagerly.
    ///
    /// Unlike the caller-facing [`Executor`](crate::executor::Executor) surface,
    /// this takes an explicit, non-optional handle and workspace: the backend is
    /// stateless and holds no allocator, so resolving the handle-less path and
    /// owning the scratch are the executor's job.
    ///
    /// Returns [`ForeignHandle`](crate::KernelError::ForeignHandle) if `prepared`
    /// belongs to another backend.
    fn paged_prefill(
        &self,
        shape: &PagedPrefillShape,
        ragged: &PagedRagged<'_>,
        data: &PagedPrefillData<'_>,
        prepared: &dyn AttentionPrepared,
        ws: PagedAttnWorkspace<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;

    /// Compresses completed `compress_ratio`-token blocks of raw indexer keys
    /// into the paged compressed-K cache and updates each sequence's pending
    /// tail state pool. Sequences with `PAD_STATE_SLOT` are skipped.
    fn qsa_compress_k_append(
        &self,
        args: QsaCompressKArgs<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;

    /// Scores completed compressed-K blocks for each query token and selects
    /// up to `block_budget` block indices into `args.out_blocks`.
    fn qsa_indexer_select(
        &self,
        args: QsaIndexerSelectArgs<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;

    /// Sparse grouped-query attention over the tokens in `args.selected_blocks`
    /// plus each token's incomplete causal tail.
    fn qsa_sparse_paged_attention(
        &self,
        args: QsaSparseAttentionArgs<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;
}
