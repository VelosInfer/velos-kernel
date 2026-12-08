//! Rust side of the FlashInfer FFI — the three C symbols in
//! `csrc/flashinfer_ffi.cu` and thin, `Result`-returning wrappers over them.
//!
//! Compiled only under the `flashinfer` feature, which is exactly when
//! `build.rs` links the offline-nvcc-compiled `libflashinfer_ffi.a` that
//! provides these symbols. Everything here is the paged-prefill (full-attention)
//! path: bf16 core, `head_dim == 256`, GQA, causal or non-causal. See the `.cu`
//! header for the operator's scope.
//!
//! The C ABI returns a `cudaError_t` as `int`, with two negative sentinels the
//! wrapper turns into typed errors: `-1` (head_dim must be 256), `-2` (bad
//! head grouping). Any positive value is a driver error.

use core::ffi::c_void;
use core::ptr;

use cudarc::driver::sys;
use hal_api::dtype::DType;
use hal_api::error::{KernelError, Result};
use hal_api::ops::attention::{
    AttentionPrepared, KvLayout, PagedGraphMode, PagedPrefillData, PagedPrefillLimits, PagedPrefillShape, PagedAttnWorkspace,
    PagedAttnWorkspaceSizes, PagedRagged, ShapeFingerprint,
};
use hal_api::tensor::DevicePtr;

/// `PrefillPlanInfo` serialises to exactly this many `int64`s
/// (`scheduler.cuh`: `ToVector`/`FromVector`). The plan handle carries the blob.
/// The Hopper scheduler's `PrefillPlanSM90Info` is 9 of them and uses the front of
/// the same array.
const PLAN_INFO_LEN: usize = 15;

/// Query rows per request at or above which the Hopper (FA3-style) kernel is used.
///
/// It processes a 128-row query tile per (request, query head) and does not fuse
/// the heads of a KV group, so a request with fewer rows pays for a whole tile and
/// re-reads its KV once per query head: at 32 rows over 8k of KV it is about 9x
/// slower than the FA2 kernel, at 1024 rows about 1.4x faster, and from several
/// thousand rows it reaches 130+ TFLOPS against FA2's 85. Requests with fewer rows
/// (decode, short chunks) stay on FA2.
const HOPPER_MIN_QO_LEN: i32 = 128;

/// Alignment of the Hopper scheduler's region inside the shared int workspace.
const REGION_ALIGN: usize = 256;

/// First request of the Hopper group. The batch is cut in two contiguous runs:
/// requests `0..cut` go to FA2 (launched on the unchanged device `indptr` arrays,
/// whose prefix is already relative to row 0) and `cut..batch` to Hopper (its
/// schedule stores absolute row and page offsets, so it needs no rebasing). Only a
/// batch of short requests followed by long ones splits (the order the scheduler
/// produces when decodes were admitted first); any other mix stays whole on FA2.
fn hopper_cut(qo_indptr_host: &[i32], batch: usize, have_kv_tails: bool) -> usize {
    let long = |w: &[i32]| w[1] - w[0] >= HOPPER_MIN_QO_LEN;
    let lens = qo_indptr_host.windows(2).take(batch);
    let Some(first) = lens.clone().position(long) else { return batch };
    if have_kv_tails && lens.skip(first).all(long) { first } else { batch }
}

/// First request of the Hopper group for `shape`'s batch.
///
/// Large single-request buckets include a second request for padding. Their
/// whole batch uses Hopper, including the padding, so kernel selection depends
/// only on the capture's fixed shape. Uniform and short graph shapes use FA2.
fn hopper_graph(shape: &PagedPrefillShape, supported: bool) -> bool {
    supported
        && shape.graph.is_some_and(|mode| mode.uniform_q_len == 0)
        && shape.batch_size == 2
        && shape.total_qo_rows > 2 * HOPPER_MIN_QO_LEN as u32
}

fn split_point(
    shape: &PagedPrefillShape,
    qo_indptr_host: &[i32],
    have_kv_tails: bool,
    supported: bool,
) -> usize {
    let batch = shape.batch_size as usize;
    if shape.graph.is_some() {
        if hopper_graph(shape, supported) { 0 } else { batch }
    } else {
        hopper_cut(qo_indptr_host, batch, have_kv_tails)
    }
}

/// The FA2 scheduler's `(enable_cuda_graph, uniform_q_len)` for `shape`.
fn graph_args(shape: &PagedPrefillShape) -> (i32, i64) {
    shape.graph.map_or((0, 0), |g| (1, i64::from(g.uniform_q_len)))
}

/// One family's share of a batch: the serialised plan of its `count` requests and
/// where its region starts in the int workspace (the layouts of the two families
/// differ, so each gets its own).
#[derive(Clone, Copy)]
struct SubPlan {
    plan_info: [i64; PLAN_INFO_LEN],
    count: usize,
    int_offset: usize,
}

unsafe extern "C" {
    fn flashinfer_prefill_workspace_size(
        qo_indptr_h: *const i32,
        kv_page_indptr_h: *const i32,
        total_num_rows: u32,
        batch_size: u32,
        num_qo_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        page_size: u32,
        stream: *mut c_void,
        enable_cuda_graph: i32,
        uniform_q_len: i64,
        out_float_ws_bytes: *mut usize,
        out_int_ws_bytes: *mut usize,
    ) -> i32;
}

unsafe extern "C" {
    fn flashinfer_sm90_workspace_size(
        qo_indptr_h: *const i32,
        batch_size: u32,
        total_num_rows: u32,
        num_qo_heads: u32,
        head_dim: u32,
        out_int_ws_bytes: *mut usize,
    ) -> i32;

    fn flashinfer_sm90_graph_workspace_size(
        total_num_rows: u32,
        batch_size: u32,
        num_qo_heads: u32,
        head_dim: u32,
        out_int_ws_bytes: *mut usize,
    ) -> i32;

    fn flashinfer_sm90_plan(
        int_ws: *mut c_void,
        pinned_int_ws: *mut c_void,
        int_ws_bytes: usize,
        qo_indptr_h: *const i32,
        kv_page_indptr_h: *const i32,
        kv_len_h: *const i32,
        total_num_rows: u32,
        batch_size: u32,
        num_qo_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        page_size: u32,
        causal: i32,
        stream: *mut c_void,
        plan_info_out: *mut i64,
    ) -> i32;

    fn flashinfer_sm90_graph_plan(
        int_ws: *mut c_void,
        pinned_int_ws: *mut c_void,
        int_ws_bytes: usize,
        qo_indptr_h: *const i32,
        kv_page_indptr_h: *const i32,
        kv_len_h: *const i32,
        total_num_rows: u32,
        batch_size: u32,
        num_qo_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        page_size: u32,
        causal: i32,
        stream: *mut c_void,
        plan_info_out: *mut i64,
    ) -> i32;

    fn flashinfer_sm90_run(
        int_ws: *mut c_void,
        plan_info_vec: *const i64,
        q: *const c_void,
        k_data: *const c_void,
        v_data: *const c_void,
        k_strides: *const i64,
        v_strides: *const i64,
        kv_page_indices_d: *const i32,
        o: *mut c_void,
        lse: *mut f32,
        num_qo_heads: u32,
        num_kv_heads: u32,
        page_size: u32,
        head_dim: u32,
        q_stride_n: i64,
        q_stride_h: i64,
        layout: i32,
        sm_scale: f32,
        causal: i32,
        total_num_rows: u32,
        stream: *mut c_void,
    ) -> i32;
}

unsafe extern "C" {
    fn flashinfer_prefill_plan(
        float_ws: *mut c_void,
        float_ws_bytes: usize,
        int_ws: *mut c_void,
        pinned_int_ws: *mut c_void,
        int_ws_bytes: usize,
        qo_indptr_h: *const i32,
        kv_page_indptr_h: *const i32,
        total_num_rows: u32,
        batch_size: u32,
        num_qo_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        page_size: u32,
        stream: *mut c_void,
        enable_cuda_graph: i32,
        uniform_q_len: i64,
        plan_info_out: *mut i64,
    ) -> i32;
}

unsafe extern "C" {
    fn flashinfer_prefill_run(
        float_ws: *mut c_void,
        int_ws: *mut c_void,
        plan_info_vec: *const i64,
        q: *const c_void,
        k_data: *const c_void,
        v_data: *const c_void,
        k_strides: *const i64,
        v_strides: *const i64,
        qo_indptr_d: *const i32,
        kv_page_indptr_d: *const i32,
        kv_page_indices_d: *const i32,
        kv_last_page_len_d: *const i32,
        o: *mut c_void,
        lse: *mut f32,
        batch_size: u32,
        num_qo_heads: u32,
        num_kv_heads: u32,
        page_size: u32,
        head_dim: u32,
        q_stride_n: i64,
        q_stride_h: i64,
        layout: i32,
        sm_scale: f32,
        causal: i32,
        stream: *mut c_void,
    ) -> i32;
}

/// Backend-private preparation handle: the serialised plans of the FA2 and Hopper
/// shares of the batch (either may be empty) plus the fingerprint of the batch
/// shape they were built for, so the launch needs only device pointers and can
/// cheaply reject a mismatched shape.
pub(crate) struct CudaPrefillPlan {
    fa2: Option<SubPlan>,
    hopper: Option<SubPlan>,
    fingerprint: ShapeFingerprint,
}

impl AttentionPrepared for CudaPrefillPlan {
    fn fingerprint(&self) -> ShapeFingerprint {
        self.fingerprint
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
}

/// Absolute device (or pinned-host) address behind a [`DevicePtr`]. Valid
/// because this backend stores raw addresses in `base` (`alloc.rs`).
fn addr(p: DevicePtr) -> u64 {
    p.base + p.byte_offset as u64
}

/// Maps the C ABI's `int` status onto a [`KernelError`].
fn check_ffi(op: &'static str, status: i32) -> Result<()> {
    match status {
        0 => Ok(()),
        -1 => Err(KernelError::UnsupportedConfig {
            op,
            detail: "flashinfer full_attention is compiled only for head_dim == 256".into(),
        }),
        -2 => Err(KernelError::InvalidArgument {
            op,
            detail: "num_qo_heads must be a positive multiple of num_kv_heads".into(),
        }),
        -3 => Err(KernelError::InvalidArgument {
            op,
            detail: "invalid Hopper graph shape, metadata or workspace".into(),
        }),
        -4 => Err(KernelError::UnsupportedConfig {
            op,
            detail: "the Hopper prefill kernel needs K and V caches with the same page and row strides".into(),
        }),
        -5 => Err(KernelError::InvalidArgument {
            op,
            detail: "the attention scheduler rejected the batch (for a graph-stable plan: a \
                     request's query length differs from `uniform_q_len`, or the batch no longer \
                     fits the padded grid)"
                .into(),
        }),
        code => Err(KernelError::Driver {
            op,
            code: code as i64,
            message: "flashinfer kernel returned a non-zero cudaError_t".into(),
        }),
    }
}

/// Validates that a host `indptr` slice has the `batch_size + 1` entries the
/// scheduler indexes.
fn check_indptr(op: &'static str, name: &str, indptr: &[i32], batch_size: u32) -> Result<()> {
    let expected = batch_size as usize + 1;
    if indptr.len() != expected {
        return Err(KernelError::InvalidArgument {
            op,
            detail: format!("{name} must have batch_size + 1 = {expected} entries, got {}", indptr.len()),
        });
    }
    Ok(())
}

/// Guards a caller buffer against the size the scheduler reported.
fn require_ws(op: &'static str, have: usize, need: usize) -> Result<()> {
    if have < need {
        return Err(KernelError::WorkspaceTooSmall {
            op,
            required: need,
            provided: have,
        });
    }
    Ok(())
}

/// Int/float scratch the two shares of a batch need: FA2 for requests `0..cut`,
/// Hopper for `cut..batch`. Returns `(fa2_int, fa2_float, hopper_int)` in bytes,
/// a share that is empty needing none. Pure host computation.
fn share_sizes(
    op: &'static str,
    shape: &PagedPrefillShape,
    qo_indptr_host: &[i32],
    kv_page_indptr_host: &[i32],
    cut: usize,
) -> Result<(usize, usize, usize)> {
    let batch = shape.batch_size as usize;
    let (graph, uniform_q_len) = graph_args(shape);
    let (mut fa2_int, mut fa2_float, mut hopper_int) = (0usize, 0usize, 0usize);
    // An empty batch is sized (and planned) as FA2, as before the split existed.
    if cut > 0 || batch == 0 {
        let rows = if cut == batch { shape.total_qo_rows } else { qo_indptr_host[cut] as u32 };
        let status = unsafe {
            flashinfer_prefill_workspace_size(
                qo_indptr_host.as_ptr(),
                kv_page_indptr_host.as_ptr(),
                rows,
                cut as u32,
                shape.num_qo_heads,
                shape.num_kv_heads,
                shape.head_dim,
                shape.page_size,
                ptr::null_mut(),
                graph,
                uniform_q_len,
                &mut fa2_float,
                &mut fa2_int,
            )
        };
        check_ffi(op, status)?;
    }
    if cut < batch {
        let status = unsafe {
            if shape.graph.is_some() {
                flashinfer_sm90_graph_workspace_size(
                    shape.total_qo_rows,
                    shape.batch_size,
                    shape.num_qo_heads,
                    shape.head_dim,
                    &mut hopper_int,
                )
            } else {
                flashinfer_sm90_workspace_size(
                    qo_indptr_host[cut..].as_ptr(),
                    (batch - cut) as u32,
                    (qo_indptr_host[batch] - qo_indptr_host[cut]) as u32,
                    shape.num_qo_heads,
                    shape.head_dim,
                    &mut hopper_int,
                )
            }
        };
        check_ffi(op, status)?;
    }
    Ok((fa2_int, fa2_float, hopper_int))
}

/// Sizes the plan/run scratch. Pure host computation — passes a null stream, as
/// the sizing path never enqueues. The int buffer holds the FA2 share's region
/// first and the Hopper share's after it, at an aligned offset.
pub(crate) fn workspace_size(
    op: &'static str,
    shape: &PagedPrefillShape,
    qo_indptr_host: &[i32],
    kv_page_indptr_host: &[i32],
    have_kv_tails: bool,
    hopper_supported: bool,
) -> Result<PagedAttnWorkspaceSizes> {
    check_indptr(op, "qo_indptr_host", qo_indptr_host, shape.batch_size)?;
    check_indptr(op, "kv_page_indptr_host", kv_page_indptr_host, shape.batch_size)?;
    if hopper_graph(shape, hopper_supported) && !have_kv_tails {
        return Err(KernelError::InvalidArgument {
            op,
            detail: "Hopper graph planning requires batch_size host KV tail lengths".into(),
        });
    }
    let cut = split_point(shape, qo_indptr_host, have_kv_tails, hopper_supported);
    let (fa2_int, fa2_float, hopper_int) = share_sizes(op, shape, qo_indptr_host, kv_page_indptr_host, cut)?;
    let int_ws = fa2_int.next_multiple_of(REGION_ALIGN) + hopper_int;
    Ok(PagedAttnWorkspaceSizes {
        device_int_bytes: int_ws,
        device_float_bytes: fa2_float,
        // The pinned staging buffer mirrors the device int buffer 1:1 (`plan`
        // copies one into the other).
        host_int_bytes: int_ws,
    })
}

/// Query-row counts of the single-request graph-stable plans that bound the float
/// scratch: they span the scheduler's tile choices (16, 64 or 128 packed rows per
/// tile), and a graph-stable plan of a small batch reserves the most split-KV
/// scratch any plan can, so the largest of them bounds all.
const FLOAT_BOUND_ROWS: [u32; 3] = [32, 64, 128];

/// Slack on the int bound for the rounding of each region the real plans make and
/// the synthetic batch below does not.
const INT_BOUND_SLACK: usize = 64 << 10;

/// Scratch enough for every batch within `limits` (see
/// [`AttentionOps::paged_prefill_workspace_bound`]), asked of FlashInfer's
/// graph-stable planning, whose sizes depend on the batch shape alone and never on
/// its lengths.
///
/// - **Float** (split-KV partials). An ordinary plan splits only when the batch has
///   too few tiles to fill the device, and then holds at most as many work items
///   as the device has CTA slots. A graph-stable plan of a small batch reserves
///   exactly that many, always split, so the largest of a few small ones is the
///   bound. (Sizing a graph-stable plan at the limits instead would reserve
///   scratch for a split that a batch that large never makes.)
/// - **Int** (work-assignment arrays). They grow with the number of tiles, so
///   the bound is the graph-stable plan at the limits' rows and requests, for the
///   FA2 share, plus the Hopper share's arrays for the same batch (a batch may
///   put its requests in either, so each is sized for all of them).
pub(crate) fn workspace_bound(op: &'static str, l: &PagedPrefillLimits) -> Result<PagedAttnWorkspaceSizes> {
    let pages = |tokens: u32| tokens.max(1).div_ceil(l.page_size.max(1)) as i32;
    let shape = |rows: u32, batch: u32| PagedPrefillShape {
        total_qo_rows: rows,
        batch_size: batch,
        num_qo_heads: l.num_qo_heads,
        num_kv_heads: l.num_kv_heads,
        head_dim: l.head_dim,
        page_size: l.page_size,
        causal: true,
        graph: Some(PagedGraphMode { uniform_q_len: 0 }),
    };
    let (mut float, mut fa2_int) = (0usize, 0usize);
    for rows in FLOAT_BOUND_ROWS {
        let kv_pages = pages(l.max_context.max(rows));
        let (int, f, _) = share_sizes(op, &shape(rows, 1), &[0, rows as i32], &[0, kv_pages], 1)?;
        (float, fa2_int) = (float.max(f), fa2_int.max(int));
    }
    // The limits' batch: one request takes the rows the others leave.
    let batch = l.max_batch_size.clamp(1, l.max_qo_rows.max(1));
    let rows = l.max_qo_rows.max(batch);
    let qo: Vec<i32> = std::iter::once(0).chain((0..batch).map(|i| (rows - (batch - 1) + i) as i32)).collect();
    let kvp: Vec<i32> = (0..=batch as i32).map(|i| i * pages(l.max_context)).collect();
    let (int, _, _) = share_sizes(op, &shape(rows, batch), &qo, &kvp, batch as usize)?;
    fa2_int = fa2_int.max(int);
    let mut hopper_int = 0usize;
    check_ffi(op, unsafe { flashinfer_sm90_graph_workspace_size(rows, batch, l.num_qo_heads, l.head_dim, &mut hopper_int) })?;
    let int_ws = fa2_int.next_multiple_of(REGION_ALIGN) + hopper_int + INT_BOUND_SLACK;
    Ok(PagedAttnWorkspaceSizes { device_int_bytes: int_ws, device_float_bytes: float, host_int_bytes: int_ws })
}

/// Runs the host scheduler of each share into its region of `ws` and returns the
/// plan blobs.
pub(crate) fn plan(
    op: &'static str,
    shape: &PagedPrefillShape,
    qo_indptr_host: &[i32],
    kv_page_indptr_host: &[i32],
    kv_last_page_len_host: &[i32],
    ws: PagedAttnWorkspace<'_>,
    stream: sys::CUstream,
    hopper_supported: bool,
) -> Result<CudaPrefillPlan> {
    let batch = shape.batch_size as usize;
    let have_kv_tails = kv_last_page_len_host.len() == batch;
    let sizes = workspace_size(op, shape, qo_indptr_host, kv_page_indptr_host, have_kv_tails, hopper_supported)?;
    require_ws(op, ws.device_int.size, sizes.device_int_bytes)?;
    require_ws(op, ws.device_float.size, sizes.device_float_bytes)?;
    require_ws(op, ws.host_int.size, sizes.host_int_bytes)?;

    let num_pages = kv_page_indptr_host
        .last()
        .copied()
        .unwrap_or(0)
        .max(0) as u32;
    let fingerprint = ShapeFingerprint {
        total_qo_rows: shape.total_qo_rows,
        batch_size: shape.batch_size,
        num_pages,
    };
    let cut = split_point(shape, qo_indptr_host, have_kv_tails, hopper_supported);
    let (graph, uniform_q_len) = graph_args(shape);
    let (fa2_int, _, _) = share_sizes(op, shape, qo_indptr_host, kv_page_indptr_host, cut)?;
    let hopper_offset = fa2_int.next_multiple_of(REGION_ALIGN);
    let (mut fa2, mut hopper) = (None, None);

    if cut > 0 || batch == 0 {
        let rows = if cut == batch { shape.total_qo_rows } else { qo_indptr_host[cut] as u32 };
        let mut plan_info = [0i64; PLAN_INFO_LEN];
        let status = unsafe {
            flashinfer_prefill_plan(
                addr(ws.device_float.ptr) as *mut c_void,
                ws.device_float.size,
                addr(ws.device_int.ptr) as *mut c_void,
                addr(ws.host_int.ptr) as *mut c_void,
                hopper_offset.max(fa2_int),
                qo_indptr_host.as_ptr(),
                kv_page_indptr_host.as_ptr(),
                rows,
                cut as u32,
                shape.num_qo_heads,
                shape.num_kv_heads,
                shape.head_dim,
                shape.page_size,
                stream as *mut c_void,
                graph,
                uniform_q_len,
                plan_info.as_mut_ptr(),
            )
        };
        check_ffi(op, status)?;
        fa2 = Some(SubPlan { plan_info, count: cut, int_offset: 0 });
    }

    if cut < batch {
        // Token KV length per request: whole pages plus the filled part of the last.
        let kv_len: Vec<i32> = (cut..batch)
            .map(|i| {
                let pages = kv_page_indptr_host[i + 1] - kv_page_indptr_host[i];
                if pages <= 0 { 0 } else { (pages - 1) * shape.page_size as i32 + kv_last_page_len_host[i] }
            })
            .collect();
        let mut plan_info = [0i64; PLAN_INFO_LEN];
        let planner = if shape.graph.is_some() { flashinfer_sm90_graph_plan } else { flashinfer_sm90_plan };
        let rows = if shape.graph.is_some() {
            shape.total_qo_rows
        } else {
            (qo_indptr_host[batch] - qo_indptr_host[cut]) as u32
        };
        let status = unsafe {
            planner(
                (addr(ws.device_int.ptr) + hopper_offset as u64) as *mut c_void,
                (addr(ws.host_int.ptr) + hopper_offset as u64) as *mut c_void,
                ws.device_int.size - hopper_offset,
                qo_indptr_host[cut..].as_ptr(),
                kv_page_indptr_host[cut..].as_ptr(),
                kv_len.as_ptr(),
                rows,
                (batch - cut) as u32,
                shape.num_qo_heads,
                shape.num_kv_heads,
                shape.head_dim,
                shape.page_size,
                i32::from(shape.causal),
                stream as *mut c_void,
                plan_info.as_mut_ptr(),
            )
        };
        check_ffi(op, status)?;
        hopper = Some(SubPlan { plan_info, count: batch - cut, int_offset: hopper_offset });
    }
    Ok(CudaPrefillPlan { fa2, hopper, fingerprint })
}

/// Launches the attention kernels for a previously computed `plan`: FA2 over the
/// leading requests, then Hopper over the rest, in stream order.
pub(crate) fn run(
    op: &'static str,
    plan: &CudaPrefillPlan,
    shape: &PagedPrefillShape,
    ragged: &PagedRagged<'_>,
    data: &PagedPrefillData<'_>,
    ws: PagedAttnWorkspace<'_>,
    stream: sys::CUstream,
) -> Result<()> {
    let layout = match ragged.layout {
        KvLayout::Nhd => 0,
        KvLayout::Hnd => 1,
    };
    let causal = if shape.causal { 1 } else { 0 };
    let lse = data.lse.map_or(ptr::null_mut(), |p| addr(p) as *mut f32);

    if let Some(fa2) = &plan.fa2 {
        let status = unsafe {
            flashinfer_prefill_run(
                addr(ws.device_float.ptr) as *mut c_void,
                (addr(ws.device_int.ptr) + fa2.int_offset as u64) as *mut c_void,
                fa2.plan_info.as_ptr(),
                addr(data.q.ptr) as *const c_void,
                addr(data.k.ptr) as *const c_void,
                addr(data.v.ptr) as *const c_void,
                data.k_strides.as_ptr(),
                data.v_strides.as_ptr(),
                addr(ragged.qo_indptr) as *const i32,
                addr(ragged.page_indptr) as *const i32,
                addr(ragged.page_indices) as *const i32,
                addr(ragged.last_page_len) as *const i32,
                addr(data.out.ptr) as *mut c_void,
                lse,
                fa2.count as u32,
                shape.num_qo_heads,
                shape.num_kv_heads,
                ragged.page_size,
                shape.head_dim,
                data.q_stride_row,
                data.q_stride_head,
                layout,
                data.sm_scale,
                causal,
                stream as *mut c_void,
            )
        };
        check_ffi(op, status)?;
    }

    if let Some(hopper) = &plan.hopper {
        // The schedule holds absolute row and page offsets, so the whole batch's
        // `q`, `out` and page table are passed as they are.
        let status = unsafe {
            flashinfer_sm90_run(
                (addr(ws.device_int.ptr) + hopper.int_offset as u64) as *mut c_void,
                hopper.plan_info.as_ptr(),
                addr(data.q.ptr) as *const c_void,
                addr(data.k.ptr) as *const c_void,
                addr(data.v.ptr) as *const c_void,
                data.k_strides.as_ptr(),
                data.v_strides.as_ptr(),
                addr(ragged.page_indices) as *const i32,
                addr(data.out.ptr) as *mut c_void,
                lse,
                shape.num_qo_heads,
                shape.num_kv_heads,
                ragged.page_size,
                shape.head_dim,
                data.q_stride_row,
                data.q_stride_head,
                layout,
                data.sm_scale,
                causal,
                shape.total_qo_rows,
                stream as *mut c_void,
            )
        };
        check_ffi(op, status)?;
    }
    Ok(())
}

#[cfg(test)]
mod graph_selection_tests {
    use super::*;

    fn shape(rows: u32, uniform_q_len: u32) -> PagedPrefillShape {
        PagedPrefillShape {
            total_qo_rows: rows,
            batch_size: 2,
            num_qo_heads: 4,
            num_kv_heads: 1,
            head_dim: 256,
            page_size: 16,
            causal: true,
            graph: Some(PagedGraphMode { uniform_q_len }),
        }
    }

    #[test]
    fn graph_family_is_fixed_across_query_and_padding_lengths() {
        let batch = shape(257, 0);
        for queries in [[0, 256, 257], [0, 129, 257], [0, 255, 257]] {
            assert_eq!(split_point(&batch, &queries, true, true), 0);
            assert_eq!(split_point(&batch, &queries, true, false), 2);
        }
        assert_eq!(split_point(&shape(129, 0), &[0, 128, 129], true, true), 2);
        assert_eq!(split_point(&shape(2, 1), &[0, 1, 2], true, true), 2);
    }

    #[test]
    fn hopper_graph_requires_host_kv_tail_metadata() {
        let result = workspace_size("test", &shape(257, 0), &[0, 256, 257], &[0, 32, 33], false, true);
        assert!(matches!(result, Err(KernelError::InvalidArgument { .. })));
    }
}


// ── norm: FlashInfer's RMSNorm / GemmaRMSNorm, plain C ABI ──────────────────
//
// The `velos_rmsnorm` / `velos_gemma_rmsnorm` symbols come from the same
// `csrc/flashinfer_ffi.cu` (they wrap `flashinfer::norm` and so share the
// FlashInfer include tree). Byte-typed pointers, an `int` dtype selector
// (0=f32, 1=f16, 2=bf16) and a `cudaError_t`-as-int return, with `-3` meaning
// "not one of the compiled dtypes". (The hand-written elementwise `add` lives in
// its own archive — see `crate::ffi::velos_kernels`.)

unsafe extern "C" {
    fn velos_rmsnorm(
        input: *const c_void,
        weight: *const c_void,
        output: *mut c_void,
        batch_size: u32,
        d: u32,
        eps: f32,
        dtype: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_gemma_rmsnorm(
        input: *const c_void,
        weight: *const c_void,
        output: *mut c_void,
        batch_size: u32,
        d: u32,
        eps: f32,
        dtype: i32,
        stream: *mut c_void,
    ) -> i32;
}

/// Maps a floating storage dtype to the C ABI's selector, or `None` when the
/// archive carries no instantiation for it.
fn dtype_code(dtype: DType) -> Option<i32> {
    match dtype {
        DType::F32 => Some(0),
        DType::F16 => Some(1),
        DType::Bf16 => Some(2),
        _ => None,
    }
}

/// Maps the norm/add C ABI status onto a [`KernelError`]. `-3` is the shim's
/// unsupported-dtype sentinel; any other non-zero is a driver error.
fn check_norm_ffi(op: &'static str, dtype: DType, status: i32) -> Result<()> {
    match status {
        0 => Ok(()),
        -3 => Err(KernelError::UnsupportedConfig {
            op,
            detail: format!("{dtype:?} is not one of the compiled dtypes (f32/f16/bf16)"),
        }),
        code => Err(KernelError::Driver {
            op,
            code: code as i64,
            message: "cuda kernel returned a non-zero cudaError_t".into(),
        }),
    }
}

/// Enqueues RMSNorm (`gemma == false`) or GemmaRMSNorm (`gemma == true`) over
/// `rows` contiguous rows of width `hidden`.
pub(crate) fn rms_norm(
    op: &'static str,
    gemma: bool,
    out: DevicePtr,
    input: DevicePtr,
    weight: DevicePtr,
    rows: usize,
    hidden: usize,
    eps: f32,
    dtype: DType,
    stream: sys::CUstream,
) -> Result<()> {
    let Some(code) = dtype_code(dtype) else {
        return check_norm_ffi(op, dtype, -3);
    };
    let ffi = if gemma { velos_gemma_rmsnorm } else { velos_rmsnorm };
    let status = unsafe {
        ffi(
            addr(input) as *const c_void,
            addr(weight) as *const c_void,
            addr(out) as *mut c_void,
            rows as u32,
            hidden as u32,
            eps,
            code,
            stream as *mut c_void,
        )
    };
    check_norm_ffi(op, dtype, status)
}

// ── position: FlashInfer's RoPE, plain C ABI ────────────────────────────────
//
// `velos_apply_rope` comes from the same `csrc/flashinfer_ffi.cu` and wraps
// `flashinfer::BatchQKApplyRotaryPosIds` (on-the-fly cos/sin from `rope_theta`).
// Q/K are contiguous `[nnz, num_heads, head_dim]`, so the shim derives the
// row/head strides itself; `pos_ids` is `i32`. Same dtype selector (0/1/2) and
// `-3`-means-unsupported convention as the norm shim, so it reuses
// `dtype_code` / `check_norm_ffi`.

unsafe extern "C" {
    fn velos_apply_rope(
        q: *const c_void,
        k: *const c_void,
        q_rope: *mut c_void,
        k_rope: *mut c_void,
        pos_ids: *const i32,
        nnz: u32,
        num_qo_heads: u32,
        num_kv_heads: u32,
        rotary_dim: u32,
        head_dim: u32,
        interleave: i32,
        rope_scale: f32,
        rope_theta: f32,
        dtype: i32,
        stream: *mut c_void,
    ) -> i32;
}

/// Enqueues RoPE over `num_tokens` tokens, rotating both Q and K in one launch.
/// `q_out`/`k_out` may alias `q`/`k` for in-place operation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_rope(
    op: &'static str,
    q_out: DevicePtr,
    k_out: DevicePtr,
    q: DevicePtr,
    k: DevicePtr,
    pos_ids: DevicePtr,
    num_tokens: usize,
    num_qo_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    interleave: bool,
    rope_scale: f32,
    rope_theta: f32,
    dtype: DType,
    stream: sys::CUstream,
) -> Result<()> {
    let Some(code) = dtype_code(dtype) else {
        return check_norm_ffi(op, dtype, -3);
    };
    let status = unsafe {
        velos_apply_rope(
            addr(q) as *const c_void,
            addr(k) as *const c_void,
            addr(q_out) as *mut c_void,
            addr(k_out) as *mut c_void,
            addr(pos_ids) as *const i32,
            num_tokens as u32,
            num_qo_heads as u32,
            num_kv_heads as u32,
            rotary_dim as u32,
            head_dim as u32,
            interleave as i32,
            rope_scale,
            rope_theta,
            code,
            stream as *mut c_void,
        )
    };
    check_norm_ffi(op, dtype, status)
}
