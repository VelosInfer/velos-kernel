//! Rust side of the hand-written Velos CUDA kernels (`csrc/velos_kernels.cu`) —
//! our own ops, kept out of the FlashInfer archive.
//!
//! Compiled only under the `velos_kernels` feature, which is exactly when
//! `build.rs` links the offline-nvcc-compiled `libvelos_kernels.a` that provides
//! these symbols. Today that is just the vectorised elementwise `add`; more
//! hand-written pointwise kernels can join it in the same translation unit.
//!
//! The C ABI matches the other shims: byte-typed pointers, an `int` dtype
//! selector (0=f32, 1=f16, 2=bf16) and a `cudaError_t`-as-int return, with `-3`
//! meaning "not one of the compiled dtypes".

use core::ffi::c_void;

use cudarc::driver::sys;
use hal_api::dtype::DType;
use hal_api::error::{KernelError, Result};
use hal_api::quant::ScaleLayout;
use hal_api::tensor::DevicePtr;

unsafe extern "C" {
    fn velos_argmax(
        x: *const c_void,
        row_index: *const i32,
        out: *mut i32,
        valid: *mut u8,
        rows: i32,
        vocab: i32,
        samples: i32,
        dtype: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_elementwise_add(
        a: *const c_void,
        b: *const c_void,
        out: *mut c_void,
        n: usize,
        dtype: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_sigmoid_and_mul(
        gate: *const c_void,
        x: *const c_void,
        out: *mut c_void,
        n: usize,
        dtype: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_silu_and_mul(
        x: *const c_void,
        out: *mut c_void,
        rows: usize,
        d: usize,
        dtype: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_materialize(
        src: *const c_void,
        out: *mut c_void,
        dims: *const i64,
        strides: *const i64,
        rank: i32,
        n: usize,
        dtype: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_cast(
        src: *const c_void,
        out: *mut c_void,
        n: usize,
        src_dtype: i32,
        dst_dtype: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_embedding_gather(
        table: *const c_void,
        ids: *const i32,
        out: *mut c_void,
        rows: i64,
        row_bytes: i64,
        tokens: i64,
        vocab_start: i64,
        stream: *mut c_void,
    ) -> i32;

    fn velos_paged_kv_append(
        k: *const c_void,
        v: *const c_void,
        slots: *const i32,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        tokens: i64,
        row_bytes: i64,
        k_page_bytes: i64,
        k_slot_bytes: i64,
        v_page_bytes: i64,
        v_slot_bytes: i64,
        stream: *mut c_void,
    ) -> i32;

    fn velos_quantize_fp8(
        src: *const c_void,
        packed_out: *mut c_void,
        scale_out: *mut c_void,
        m: i32,
        k: i32,
        block_rows: i32,
        block_cols: i32,
        scale_layout: i32,
        dtype: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_vllm_topk_softmax_workspace_size(tokens: i32, experts: i32) -> usize;

    fn velos_vllm_topk_softmax(
        weights: *mut f32,
        ids: *mut i32,
        logits: *const c_void,
        dtype: i32,
        tokens: i32,
        experts: i32,
        k: i32,
        renormalize: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: *mut c_void,
    ) -> i32;

    fn velos_moe_permute(
        ids: *const i32,
        token_mask: *const i32,
        offsets: *mut i32,
        row_tokens: *mut i32,
        row_experts: *mut i32,
        slot_rows: *mut i32,
        tokens: i32,
        k: i32,
        experts: i32,
        align: i32,
        rows: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: *mut c_void,
    ) -> i32;

    fn velos_moe_permute_workspace_size(tokens: i32, k: i32, experts: i32) -> usize;

    fn velos_moe_gather(
        x: *const c_void,
        row_tokens: *const i32,
        out: *mut c_void,
        rows: i32,
        tokens: i32,
        row_bytes: usize,
        vec: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_moe_permute_gather_small(
        ids: *const i32,
        token_mask: *const i32,
        offsets: *mut i32,
        row_tokens: *mut i32,
        row_experts: *mut i32,
        slot_rows: *mut i32,
        x: *const c_void,
        out: *mut c_void,
        tokens: i32,
        k: i32,
        experts: i32,
        rows: i32,
        row_bytes: usize,
        stream: *mut c_void,
    ) -> i32;

    fn velos_moe_unpermute(
        expert_out: *const c_void,
        weights: *const f32,
        slot_rows: *const i32,
        shared: *const c_void,
        gate: *const c_void,
        residual: *const c_void,
        out: *mut c_void,
        tokens: i32,
        k: i32,
        hidden: i32,
        rows: i32,
        vec: i32,
        dtype: i32,
        stream: *mut c_void,
    ) -> i32;

    // ── Qwen4 kernels (`csrc/qwen4_kernels.cu`) ─────────────────────────────

    fn velos_gemma_rms_norm_grouped(
        x: *const c_void,
        weight: *const c_void,
        out: *mut c_void,
        rows: i64,
        num_groups: i32,
        group_size: i32,
        eps: f32,
        dtype: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_scaled_silu(
        x: *const c_void,
        out: *mut c_void,
        n: i64,
        scale: f32,
        dtype: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_hc_widen(
        input: *const c_void,
        out: *mut c_void,
        tokens: i64,
        hc_count: i32,
        hidden: i32,
        dtype: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_hc_mix_reduce(
        normed: *const c_void,
        mix_logits: *const c_void,
        out: *mut c_void,
        tokens: i64,
        hc_count: i32,
        hidden: i32,
        dtype: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_hc_combine(
        residual: *const c_void,
        branch_out: *const c_void,
        inject_logits: *const c_void,
        out: *mut c_void,
        tokens: i64,
        hc_count: i32,
        hidden: i32,
        dtype: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_ple_gate_mul(
        key_normed: *const c_void,
        query_normed: *const c_void,
        value: *const c_void,
        out: *mut c_void,
        tokens: i64,
        hc_count: i32,
        hidden: i32,
        dtype: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_embedding_fp8(
        table: *const u8,
        scale: *const c_void,
        scale_is_bf16: i32,
        ids: *const i32,
        out: *mut c_void,
        rows: i64,
        width: i64,
        tokens: i64,
        vocab_start: i64,
        out_dtype: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_ple_ngram_hash(
        token_ids: *const i32,
        layer_multipliers: *const i64,
        head_vocab_sizes: *const i64,
        head_offsets: *const i64,
        out_ids: *mut i32,
        pool: *mut i32,
        cu_seqlens: *const i32,
        state_indices: *const i32,
        num_sequences: i32,
        eos_token_id: i32,
        ngram_size: i32,
        heads_per_ngram: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_rope_single(
        input: *const c_void,
        pos_ids: *const i32,
        out: *mut c_void,
        num_tokens: i64,
        num_heads: i32,
        head_dim: i32,
        rotary_dim: i32,
        rope_theta: f32,
        rope_scale: f32,
        interleave: i32,
        dtype: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_qsa_compress_k_append(
        k_raw: *const c_void,
        positions: *const i32,
        k_norm_weight: *const c_void,
        eps: f32,
        rotary_dim: i32,
        rope_theta: f32,
        rope_scale: f32,
        interleave: i32,
        compress_ratio: i32,
        units_per_page: i32,
        qo_indptr: *const i32,
        page_indptr: *const i32,
        page_indices: *const i32,
        comp_k_cache: *mut c_void,
        comp_k_page_stride: i64,
        comp_k_slot_stride: i64,
        tail_k_pool: *mut c_void,
        tail_pos_pool: *mut i32,
        tail_slots: *const i32,
        num_sequences: i32,
        head_dim: i32,
        dtype: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_qsa_indexer_select(
        q: *const c_void,
        positions: *const i32,
        qo_indptr: *const i32,
        page_indptr: *const i32,
        page_indices: *const i32,
        comp_k_cache: *const c_void,
        comp_k_page_stride: i64,
        comp_k_slot_stride: i64,
        out_blocks: *mut i32,
        num_tokens: i32,
        num_sequences: i32,
        h_idx: i32,
        d_idx: i32,
        compress_ratio: i32,
        units_per_page: i32,
        block_budget: i32,
        dtype: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_qsa_sparse_paged_attention(
        q: *const c_void,
        positions: *const i32,
        selected_blocks: *const i32,
        qo_indptr: *const i32,
        kv_page_indptr: *const i32,
        kv_page_indices: *const i32,
        k_cache: *const c_void,
        v_cache: *const c_void,
        k_page_stride: i64,
        k_slot_stride: i64,
        k_head_stride: i64,
        v_page_stride: i64,
        v_slot_stride: i64,
        v_head_stride: i64,
        out: *mut c_void,
        num_tokens: i32,
        num_sequences: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        block_budget: i32,
        compress_ratio: i32,
        page_size: i32,
        sm_scale: f32,
        dtype: i32,
        stream: *mut c_void,
    ) -> i32;
}

/// Absolute device address behind a [`DevicePtr`]. Valid because this backend
/// stores raw addresses in `base` (`alloc.rs`).
fn addr(p: DevicePtr) -> u64 {
    p.base + p.byte_offset as u64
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

/// Maps the C ABI status onto a [`KernelError`]. `-3` is the shim's
/// unsupported-dtype sentinel; any other non-zero is a driver error.
fn check_ffi(op: &'static str, dtype: DType, status: i32) -> Result<()> {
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

/// Enqueues the element-wise `out = a + b` over `n` elements of `dtype`.
/// `out` may alias `a` or `b` exactly (residual add).
pub(crate) fn add(
    op: &'static str,
    out: DevicePtr,
    a: DevicePtr,
    b: DevicePtr,
    n: usize,
    dtype: DType,
    stream: sys::CUstream,
) -> Result<()> {
    let Some(code) = dtype_code(dtype) else {
        return check_ffi(op, dtype, -3);
    };
    let status = unsafe {
        velos_elementwise_add(
            addr(a) as *const c_void,
            addr(b) as *const c_void,
            addr(out) as *mut c_void,
            n,
            code,
            stream as *mut c_void,
        )
    };
    check_ffi(op, dtype, status)
}

/// Enqueues the sigmoid-gated product `out = sigmoid(gate) * x` over `n`
/// elements of `dtype`. `out` may alias `gate` or `x` exactly (in-place gating).
pub(crate) fn sigmoid_and_mul(
    op: &'static str,
    out: DevicePtr,
    gate: DevicePtr,
    x: DevicePtr,
    n: usize,
    dtype: DType,
    stream: sys::CUstream,
) -> Result<()> {
    let Some(code) = dtype_code(dtype) else {
        return check_ffi(op, dtype, -3);
    };
    let status = unsafe {
        velos_sigmoid_and_mul(
            addr(gate) as *const c_void,
            addr(x) as *const c_void,
            addr(out) as *mut c_void,
            n,
            code,
            stream as *mut c_void,
        )
    };
    check_ffi(op, dtype, status)
}

/// Enqueues the SwiGLU activation `out[r, j] = silu(x[r, j]) * x[r, d + j]`
/// over a `[rows, 2d]` merged gate/up `x` into `[rows, d]` `out`.
pub(crate) fn silu_and_mul(
    op: &'static str,
    out: DevicePtr,
    x: DevicePtr,
    rows: usize,
    d: usize,
    dtype: DType,
    stream: sys::CUstream,
) -> Result<()> {
    let Some(code) = dtype_code(dtype) else {
        return check_ffi(op, dtype, -3);
    };
    let status = unsafe {
        velos_silu_and_mul(addr(x) as *const c_void, addr(out) as *mut c_void, rows, d, code, stream as *mut c_void)
    };
    check_ffi(op, dtype, status)
}

/// Enqueues a strided→contiguous repack: `out[o] = src[Σ idx[d]·strides[d]]`
/// over `n = Π dims` output elements, `out` written densely row-major. `dims`
/// and `strides` are the source's per-axis extents and element strides (same
/// length = rank). Moves elements only — `dtype` fixes the element width, never
/// a cast.
pub(crate) fn materialize(
    op: &'static str,
    out: DevicePtr,
    src: DevicePtr,
    dims: &[i64],
    strides: &[i64],
    n: usize,
    dtype: DType,
    stream: sys::CUstream,
) -> Result<()> {
    let Some(code) = dtype_code(dtype) else {
        return check_ffi(op, dtype, -3);
    };
    let status = unsafe {
        velos_materialize(
            addr(src) as *const c_void,
            addr(out) as *mut c_void,
            dims.as_ptr(),
            strides.as_ptr(),
            dims.len() as i32,
            n,
            code,
            stream as *mut c_void,
        )
    };
    check_ffi(op, dtype, status)
}

/// Enqueues the greedy row argmax over the `[rows, vocab]` matrix `input`: for
/// each of `samples` outputs, the lowest index of the largest value of row
/// `indices[i]` (row `i` without `indices`) into `out`, and whether that value is
/// finite into `valid`. f32/f16/bf16 logits, read as they are.
pub(crate) fn argmax(
    op: &'static str,
    (out, valid): (DevicePtr, DevicePtr),
    input: DevicePtr,
    indices: Option<DevicePtr>,
    (rows, vocab, samples): (usize, usize, usize),
    dtype: DType,
    stream: sys::CUstream,
) -> Result<()> {
    let Some(code) = dtype_code(dtype) else {
        return check_ffi(op, dtype, -3);
    };
    let status = unsafe {
        velos_argmax(
            addr(input) as *const c_void,
            indices.map_or(core::ptr::null(), |t| addr(t) as *const i32),
            addr(out) as *mut i32,
            addr(valid) as *mut u8,
            rows as i32,
            vocab as i32,
            samples as i32,
            code,
            stream as *mut c_void,
        )
    };
    check_ffi(op, dtype, status)
}

/// Enqueues the elementwise dtype conversion `out[i] = cast(src[i])` over `n`
/// contiguous elements (f32/f16/bf16 in any pairing; narrowing rounds to
/// nearest even).
pub(crate) fn cast(
    op: &'static str,
    out: DevicePtr,
    out_dtype: DType,
    src: DevicePtr,
    src_dtype: DType,
    n: usize,
    stream: sys::CUstream,
) -> Result<()> {
    let (Some(src_code), Some(dst_code)) = (dtype_code(src_dtype), dtype_code(out_dtype)) else {
        return check_ffi(op, src_dtype, -3);
    };
    let status = unsafe {
        velos_cast(
            addr(src) as *const c_void,
            addr(out) as *mut c_void,
            n,
            src_code,
            dst_code,
            stream as *mut c_void,
        )
    };
    check_ffi(op, src_dtype, status)
}

/// Enqueues the embedding row gather: `out[t, :] = table[ids[t] - vocab_start, :]`
/// for `t` in `0..tokens`, and a zero row where the id is outside
/// `[vocab_start, vocab_start + rows)`. `table` is `[rows, row_bytes]` bytes,
/// `ids` `tokens` device-resident `i32`s, `out` `[tokens, row_bytes]` bytes; the
/// ids are read when the kernel runs, not when it is enqueued.
pub(crate) fn embedding_gather(
    op: &'static str,
    out: DevicePtr,
    table: DevicePtr,
    ids: DevicePtr,
    rows: usize,
    row_bytes: usize,
    tokens: usize,
    vocab_start: u32,
    dtype: DType,
    stream: sys::CUstream,
) -> Result<()> {
    let status = unsafe {
        velos_embedding_gather(
            addr(table) as *const c_void,
            addr(ids) as *const i32,
            addr(out) as *mut c_void,
            rows as i64,
            row_bytes as i64,
            tokens as i64,
            i64::from(vocab_start),
            stream as *mut c_void,
        )
    };
    check_ffi(op, dtype, status)
}

/// Enqueues the paged KV append: token `t`'s key and value rows go to the
/// `(page, slot)` pair `slots[t]` of the two caches, at byte offset
/// `page * *_page_bytes + slot * *_slot_bytes` from each cache's page 0.
pub(crate) fn paged_kv_append(
    op: &'static str,
    a: &hal_api::ops::transform::PagedKvAppend<'_>,
    tokens: usize,
    row: usize,
    stream: sys::CUstream,
) -> Result<()> {
    let dtype = a.k.desc.dtype;
    let elem = dtype.size_bytes() as i64;
    let status = unsafe {
        velos_paged_kv_append(
            addr(a.k.ptr) as *const c_void,
            addr(a.v.ptr) as *const c_void,
            addr(a.slots.ptr) as *const i32,
            addr(a.k_cache.ptr) as *mut c_void,
            addr(a.v_cache.ptr) as *mut c_void,
            tokens as i64,
            (row as i64) * elem,
            a.k_strides[0] * elem,
            a.k_strides[1] * elem,
            a.v_strides[0] * elem,
            a.v_strides[1] * elem,
            stream as *mut c_void,
        )
    };
    check_ffi(op, dtype, status)
}

/// Maps a [`ScaleLayout`] to the C ABI's `scale_layout` selector (0 = row-major,
/// 1 = MN-major TMA-aligned), or `None` for a layout the kernel cannot emit.
fn scale_layout_code(layout: ScaleLayout) -> Option<i32> {
    match layout {
        ScaleLayout::RowMajor => Some(0),
        ScaleLayout::MnMajorTmaAligned => Some(1),
        _ => None,
    }
}

/// Enqueues the dynamic activation quantizer: packs `src[m,k]` of `dtype` into
/// FP8 e4m3 `packed` (byte storage) plus one f32 scale per `rows × cols` block
/// in `scales`, arranged per `layout` (`RowMajor` = `⌈m/rows⌉·⌈k/cols⌉` entries
/// row-major over the block grid; `MnMajorTmaAligned` = the DeepGEMM SM90 `sfa`
/// layout, `⌈k/cols⌉·align(⌈m/rows⌉,4)` entries m-contiguous with the pad
/// zeroed). `scale = block_amax / 448`; elements are rounded to nearest-even and
/// saturated to ±448 — the CPU reference semantics. `dtype` selects the *source*
/// element type (`packed`/`scales` are always F8E4M3/F32).
pub(crate) fn quantize_fp8(
    op: &'static str,
    packed: DevicePtr,
    scales: DevicePtr,
    src: DevicePtr,
    m: usize,
    k: usize,
    rows: usize,
    cols: usize,
    layout: ScaleLayout,
    src_dtype: DType,
    stream: sys::CUstream,
) -> Result<()> {
    let Some(code) = dtype_code(src_dtype) else {
        return check_ffi(op, src_dtype, -3);
    };
    let Some(layout_code) = scale_layout_code(layout) else {
        return Err(KernelError::UnsupportedConfig {
            op,
            detail: format!("velos_quantize_fp8 cannot emit {layout:?} scales"),
        });
    };
    let status = unsafe {
        velos_quantize_fp8(
            addr(src) as *const c_void,
            addr(packed) as *mut c_void,
            addr(scales) as *mut c_void,
            m as i32,
            k as i32,
            rows as i32,
            cols as i32,
            layout_code,
            code,
            stream as *mut c_void,
        )
    };
    check_ffi(op, src_dtype, status)
}

// ── mixture of experts (`csrc/moe.cu`) ──────────────────────────────────────
//
// These shims return `-1` for a dtype they have no instantiation for and `-2`
// for an expert count, top-k or tile outside their compiled limits; the
// operands themselves are validated by the caller (`ops/moe.rs`).

/// Maps a MoE shim status onto a [`KernelError`].
fn check_moe(op: &'static str, dtype: DType, status: i32) -> Result<()> {
    match status {
        0 => Ok(()),
        -1 => Err(KernelError::UnsupportedConfig { op, detail: format!("{dtype:?} has no {op} instantiation") }),
        -2 => Err(KernelError::UnsupportedConfig {
            op,
            detail: "expert count, top-k or tile outside the compiled limits".into(),
        }),
        code => Err(KernelError::Driver { op, code: code as i64, message: "cuda kernel returned a non-zero cudaError_t".into() }),
    }
}

/// Dtype selector for the MoE shims (`-1`, the unknown-dtype sentinel, for a
/// dtype with no code).
fn moe_dtype(dtype: DType) -> i32 {
    dtype_code(dtype).unwrap_or(-1)
}

/// Scratch bytes vLLM's top-k needs for `tokens × experts` logits (0 when its
/// fused warp kernel covers `experts`).
pub(crate) fn moe_topk_softmax_workspace_size(tokens: usize, experts: usize) -> usize {
    // SAFETY: a pure size query, no device access.
    unsafe { velos_vllm_topk_softmax_workspace_size(tokens as i32, experts as i32) }
}

/// Enqueues vLLM's router top-k over `[tokens, experts]` logits of `dtype` into
/// `[tokens, k]` f32 weights and i32 ids; `workspace` as sized above.
#[expect(clippy::too_many_arguments, reason = "one raw operand per kernel input")]
pub(crate) fn moe_topk_softmax(
    op: &'static str,
    weights: DevicePtr,
    ids: DevicePtr,
    logits: DevicePtr,
    dtype: DType,
    (tokens, experts, k): (usize, usize, usize),
    renormalize: bool,
    workspace: (DevicePtr, usize),
    stream: sys::CUstream,
) -> Result<()> {
    let status = unsafe {
        velos_vllm_topk_softmax(
            addr(weights) as *mut f32,
            addr(ids) as *mut i32,
            addr(logits) as *const c_void,
            moe_dtype(dtype),
            tokens as i32,
            experts as i32,
            k as i32,
            renormalize as i32,
            addr(workspace.0) as *mut c_void,
            workspace.1,
            stream as *mut c_void,
        )
    };
    check_moe(op, dtype, status)
}

/// Device pointers of one slot permutation.
pub(crate) struct MoePermutePtrs {
    pub(crate) ids: DevicePtr,
    /// `[tokens]` i32: a negative entry drops the token's slots.
    pub(crate) token_mask: Option<DevicePtr>,
    pub(crate) offsets: DevicePtr,
    pub(crate) row_tokens: DevicePtr,
    pub(crate) row_experts: Option<DevicePtr>,
    pub(crate) slot_rows: DevicePtr,
}

/// Scratch bytes the slot permutation needs for `tokens × k` slots (0 for the
/// small batches one block sorts).
pub(crate) fn moe_permute_workspace_size(tokens: usize, k: usize, experts: usize) -> usize {
    // SAFETY: a pure size query, no device access.
    unsafe { velos_moe_permute_workspace_size(tokens as i32, k as i32, experts as i32) }
}

/// Enqueues the slot permutation of `[tokens, k]` expert ids over `experts`
/// into `rows` rows with `align`-aligned segments; `workspace` as sized above.
pub(crate) fn moe_permute(
    op: &'static str,
    p: &MoePermutePtrs,
    (tokens, k, experts, rows): (usize, usize, usize, usize),
    align: usize,
    workspace: (DevicePtr, usize),
    stream: sys::CUstream,
) -> Result<()> {
    let status = unsafe {
        velos_moe_permute(
            addr(p.ids) as *const i32,
            p.token_mask.map_or(core::ptr::null(), |m| addr(m) as *const i32),
            addr(p.offsets) as *mut i32,
            addr(p.row_tokens) as *mut i32,
            p.row_experts.map_or(core::ptr::null_mut(), |r| addr(r) as *mut i32),
            addr(p.slot_rows) as *mut i32,
            tokens as i32,
            k as i32,
            experts as i32,
            align as i32,
            rows as i32,
            addr(workspace.0) as *mut c_void,
            workspace.1,
            stream as *mut c_void,
        )
    };
    check_moe(op, DType::I32, status)
}

/// Enqueues the gather of `row_bytes`-wide rows from `[tokens]` rows of `x` into
/// `rows` permuted rows of `out`; `vec` selects the 16-byte path.
#[expect(clippy::too_many_arguments, reason = "one raw operand per kernel input")]
pub(crate) fn moe_gather(
    op: &'static str,
    out: DevicePtr,
    x: DevicePtr,
    row_tokens: DevicePtr,
    (rows, tokens): (usize, usize),
    row_bytes: usize,
    vec: bool,
    stream: sys::CUstream,
) -> Result<()> {
    let status = unsafe {
        velos_moe_gather(
            addr(x) as *const c_void,
            addr(row_tokens) as *const i32,
            addr(out) as *mut c_void,
            rows as i32,
            tokens as i32,
            row_bytes,
            vec as i32,
            stream as *mut c_void,
        )
    };
    check_moe(op, DType::U8, status)
}

/// Largest batch [`moe_permute_gather_small`] takes, mirroring `kFusedMax*` in
/// `csrc/moe.cu`: slots, permuted rows and experts one block holds.
const FUSED_MAX_SLOTS: usize = 32;
const FUSED_MAX_ROWS: usize = 32;
const FUSED_MAX_EXPERTS: usize = 1024;

/// Whether the permutation of `slots` slots over `experts` experts into `rows`
/// rows with `align`-aligned segments can run as the single fused launch of
/// [`moe_permute_gather_small`]: the tight layout and a small batch.
pub(crate) fn permute_gather_small_fits(slots: usize, experts: usize, rows: usize, align: usize) -> bool {
    align == 1
        && (1..=FUSED_MAX_SLOTS).contains(&slots)
        && (1..=FUSED_MAX_EXPERTS).contains(&experts)
        && (slots..=FUSED_MAX_ROWS).contains(&rows)
}

/// The slot permutation and the activation gather in one launch, for the batches
/// [`permute_gather_small_fits`] accepts, with 16-byte-aligned `out` / `x` rows of
/// `row_bytes` (a multiple of 16). The same outputs as [`moe_permute`] then
/// [`moe_gather`].
#[expect(clippy::too_many_arguments, reason = "one raw operand per kernel input")]
pub(crate) fn moe_permute_gather_small(
    op: &'static str,
    p: &MoePermutePtrs,
    (out, x): (DevicePtr, DevicePtr),
    (tokens, k, experts, rows): (usize, usize, usize, usize),
    row_bytes: usize,
    stream: sys::CUstream,
) -> Result<()> {
    let status = unsafe {
        velos_moe_permute_gather_small(
            addr(p.ids) as *const i32,
            p.token_mask.map_or(core::ptr::null(), |m| addr(m) as *const i32),
            addr(p.offsets) as *mut i32,
            addr(p.row_tokens) as *mut i32,
            p.row_experts.map_or(core::ptr::null_mut(), |r| addr(r) as *mut i32),
            addr(p.slot_rows) as *mut i32,
            addr(x) as *const c_void,
            addr(out) as *mut c_void,
            tokens as i32,
            k as i32,
            experts as i32,
            rows as i32,
            row_bytes,
            stream as *mut c_void,
        )
    };
    check_moe(op, DType::U8, status)
}

/// Device pointers of one unpermute.
pub(crate) struct MoeUnpermutePtrs {
    pub(crate) out: DevicePtr,
    pub(crate) expert_out: DevicePtr,
    pub(crate) weights: DevicePtr,
    pub(crate) slot_rows: DevicePtr,
    pub(crate) shared: Option<DevicePtr>,
    pub(crate) gate: Option<DevicePtr>,
    pub(crate) residual: Option<DevicePtr>,
}

/// Enqueues the unpermute of `[tokens, k]` slots over `[rows, hidden]` expert
/// outputs; `vec` selects the 16-byte path.
pub(crate) fn moe_unpermute(
    op: &'static str,
    p: &MoeUnpermutePtrs,
    (tokens, k, hidden, rows): (usize, usize, usize, usize),
    vec: bool,
    dtype: DType,
    stream: sys::CUstream,
) -> Result<()> {
    let opt = |q: Option<DevicePtr>| q.map_or(core::ptr::null(), |q| addr(q) as *const c_void);
    let status = unsafe {
        velos_moe_unpermute(
            addr(p.expert_out) as *const c_void,
            addr(p.weights) as *const f32,
            addr(p.slot_rows) as *const i32,
            opt(p.shared),
            opt(p.gate),
            opt(p.residual),
            addr(p.out) as *mut c_void,
            tokens as i32,
            k as i32,
            hidden as i32,
            rows as i32,
            vec as i32,
            moe_dtype(dtype),
            stream as *mut c_void,
        )
    };
    check_moe(op, dtype, status)
}

/// Whether `p` meets the 16-byte alignment the vectorised MoE paths load at.
pub(crate) fn aligned16(p: DevicePtr) -> bool {
    addr(p) % 16 == 0
}

// ── Qwen4 kernels (`csrc/qwen4_kernels.cu`) ─────────────────────────────────

/// Maximum `ngram_size` supported by `velos_ple_ngram_hash` (`kMaxNgramSize`).
pub(crate) const MAX_NGRAM_SIZE: usize = 16;
/// Maximum `block_budget` supported by `velos_qsa_indexer_select` (`kMaxQsaBudget`).
pub(crate) const MAX_QSA_BUDGET: u32 = 2048;
/// Maximum `head_dim` supported by `velos_qsa_sparse_paged_attention` (`kMaxQsaHeadDim`).
pub(crate) const MAX_QSA_HEAD_DIM: usize = 256;

/// Maps the `qwen4_kernels.cu` status (`-1` dtype, `-2` config) onto a [`KernelError`].
fn check_qwen4(op: &'static str, dtype: DType, status: i32) -> Result<()> {
    match status {
        0 => Ok(()),
        -1 => Err(KernelError::UnsupportedConfig {
            op,
            detail: format!("{dtype:?} is not one of the compiled dtypes (f32/f16/bf16)"),
        }),
        -2 => Err(KernelError::UnsupportedConfig {
            op,
            detail: format!("{op} shape or configuration exceeds kernel limits"),
        }),
        code => Err(KernelError::Driver {
            op,
            code: code as i64,
            message: "cuda kernel returned a non-zero cudaError_t".into(),
        }),
    }
}

/// Enqueues grouped GemmaRMSNorm (`(1 + weight)`) on `stream`; `out` may alias `x`.
#[expect(clippy::too_many_arguments, reason = "one raw operand per kernel parameter")]
pub(crate) fn gemma_rms_norm_grouped(
    op: &'static str,
    out: DevicePtr,
    x: DevicePtr,
    weight: DevicePtr,
    rows: usize,
    num_groups: usize,
    group_size: usize,
    eps: f32,
    dtype: DType,
    stream: sys::CUstream,
) -> Result<()> {
    let Some(code) = dtype_code(dtype) else {
        return check_qwen4(op, dtype, -1);
    };
    let status = unsafe {
        velos_gemma_rms_norm_grouped(
            addr(x) as *const c_void,
            addr(weight) as *const c_void,
            addr(out) as *mut c_void,
            rows as i64,
            num_groups as i32,
            group_size as i32,
            eps,
            code,
            stream as *mut c_void,
        )
    };
    check_qwen4(op, dtype, status)
}

/// Enqueues `out = silu(x * scale)` on `stream`; `out` may alias `x`.
pub(crate) fn scaled_silu(
    op: &'static str,
    out: DevicePtr,
    x: DevicePtr,
    n: usize,
    scale: f32,
    dtype: DType,
    stream: sys::CUstream,
) -> Result<()> {
    let Some(code) = dtype_code(dtype) else {
        return check_qwen4(op, dtype, -1);
    };
    let status = unsafe {
        velos_scaled_silu(
            addr(x) as *const c_void,
            addr(out) as *mut c_void,
            n as i64,
            scale,
            code,
            stream as *mut c_void,
        )
    };
    check_qwen4(op, dtype, status)
}

/// Enqueues `[T, H] -> [T, C * H]` stream widening on `stream`.
pub(crate) fn hc_widen(
    op: &'static str,
    out: DevicePtr,
    input: DevicePtr,
    tokens: usize,
    hc_count: usize,
    hidden: usize,
    dtype: DType,
    stream: sys::CUstream,
) -> Result<()> {
    let Some(code) = dtype_code(dtype) else {
        return check_qwen4(op, dtype, -1);
    };
    let status = unsafe {
        velos_hc_widen(
            addr(input) as *const c_void,
            addr(out) as *mut c_void,
            tokens as i64,
            hc_count as i32,
            hidden as i32,
            code,
            stream as *mut c_void,
        )
    };
    check_qwen4(op, dtype, status)
}

/// Enqueues hyper-connection input mix reduction on `stream`.
#[expect(clippy::too_many_arguments, reason = "one raw operand per kernel parameter")]
pub(crate) fn hc_mix_reduce(
    op: &'static str,
    out: DevicePtr,
    normed: DevicePtr,
    mix_logits: DevicePtr,
    tokens: usize,
    hc_count: usize,
    hidden: usize,
    dtype: DType,
    stream: sys::CUstream,
) -> Result<()> {
    let Some(code) = dtype_code(dtype) else {
        return check_qwen4(op, dtype, -1);
    };
    let status = unsafe {
        velos_hc_mix_reduce(
            addr(normed) as *const c_void,
            addr(mix_logits) as *const c_void,
            addr(out) as *mut c_void,
            tokens as i64,
            hc_count as i32,
            hidden as i32,
            code,
            stream as *mut c_void,
        )
    };
    check_qwen4(op, dtype, status)
}

/// Enqueues hyper-connection residual combine on `stream`; `out` may alias `residual`.
#[expect(clippy::too_many_arguments, reason = "one raw operand per kernel parameter")]
pub(crate) fn hc_combine(
    op: &'static str,
    out: DevicePtr,
    residual: DevicePtr,
    branch_out: DevicePtr,
    inject_logits: DevicePtr,
    tokens: usize,
    hc_count: usize,
    hidden: usize,
    dtype: DType,
    stream: sys::CUstream,
) -> Result<()> {
    let Some(code) = dtype_code(dtype) else {
        return check_qwen4(op, dtype, -1);
    };
    let status = unsafe {
        velos_hc_combine(
            addr(residual) as *const c_void,
            addr(branch_out) as *const c_void,
            addr(inject_logits) as *const c_void,
            addr(out) as *mut c_void,
            tokens as i64,
            hc_count as i32,
            hidden as i32,
            code,
            stream as *mut c_void,
        )
    };
    check_qwen4(op, dtype, status)
}

/// Enqueues PLE signed-sqrt dot gate modulation on `stream`.
#[expect(clippy::too_many_arguments, reason = "one raw operand per kernel parameter")]
pub(crate) fn ple_gate_mul(
    op: &'static str,
    out: DevicePtr,
    key_normed: DevicePtr,
    query_normed: DevicePtr,
    value: DevicePtr,
    tokens: usize,
    hc_count: usize,
    hidden: usize,
    dtype: DType,
    stream: sys::CUstream,
) -> Result<()> {
    let Some(code) = dtype_code(dtype) else {
        return check_qwen4(op, dtype, -1);
    };
    let status = unsafe {
        velos_ple_gate_mul(
            addr(key_normed) as *const c_void,
            addr(query_normed) as *const c_void,
            addr(value) as *const c_void,
            addr(out) as *mut c_void,
            tokens as i64,
            hc_count as i32,
            hidden as i32,
            code,
            stream as *mut c_void,
        )
    };
    check_qwen4(op, dtype, status)
}

/// Enqueues per-tensor FP8 E4M3 embedding gather + dequantisation on `stream`.
#[expect(clippy::too_many_arguments, reason = "one raw operand per kernel parameter")]
pub(crate) fn embedding_fp8(
    op: &'static str,
    out: DevicePtr,
    table: DevicePtr,
    scale: DevicePtr,
    scale_is_bf16: bool,
    ids: DevicePtr,
    rows: usize,
    width: usize,
    tokens: usize,
    vocab_start: u32,
    out_dtype: DType,
    stream: sys::CUstream,
) -> Result<()> {
    let Some(code) = dtype_code(out_dtype) else {
        return check_qwen4(op, out_dtype, -1);
    };
    let status = unsafe {
        velos_embedding_fp8(
            addr(table) as *const u8,
            addr(scale) as *const c_void,
            i32::from(scale_is_bf16),
            addr(ids) as *const i32,
            addr(out) as *mut c_void,
            rows as i64,
            width as i64,
            tokens as i64,
            i64::from(vocab_start),
            code,
            stream as *mut c_void,
        )
    };
    check_qwen4(op, out_dtype, status)
}

/// Device operands of [`ple_ngram_hash`].
pub(crate) struct PleNgramHashArgs {
    pub(crate) token_ids: DevicePtr,
    pub(crate) layer_multipliers: DevicePtr,
    pub(crate) head_vocab_sizes: DevicePtr,
    pub(crate) head_offsets: DevicePtr,
    pub(crate) out_ids: DevicePtr,
    pub(crate) pool: DevicePtr,
    pub(crate) cu_seqlens: DevicePtr,
    pub(crate) state_indices: DevicePtr,
    pub(crate) num_sequences: usize,
    pub(crate) eos_token_id: i32,
    pub(crate) ngram_size: usize,
    pub(crate) heads_per_ngram: usize,
}

/// Enqueues the EOS-ignoring PLE n-gram hash and rolling state update on `stream`.
pub(crate) fn ple_ngram_hash(
    op: &'static str,
    a: &PleNgramHashArgs,
    stream: sys::CUstream,
) -> Result<()> {
    let status = unsafe {
        velos_ple_ngram_hash(
            addr(a.token_ids) as *const i32,
            addr(a.layer_multipliers) as *const i64,
            addr(a.head_vocab_sizes) as *const i64,
            addr(a.head_offsets) as *const i64,
            addr(a.out_ids) as *mut i32,
            addr(a.pool) as *mut i32,
            addr(a.cu_seqlens) as *const i32,
            addr(a.state_indices) as *const i32,
            a.num_sequences as i32,
            a.eos_token_id,
            a.ngram_size as i32,
            a.heads_per_ngram as i32,
            stream as *mut c_void,
        )
    };
    check_qwen4(op, DType::I32, status)
}

/// Enqueues single-tensor partial RoPE on `stream`; `out` may alias `input`.
#[expect(clippy::too_many_arguments, reason = "one raw operand per kernel parameter")]
pub(crate) fn rope_single(
    op: &'static str,
    out: DevicePtr,
    input: DevicePtr,
    pos_ids: DevicePtr,
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f32,
    rope_scale: f32,
    interleave: bool,
    dtype: DType,
    stream: sys::CUstream,
) -> Result<()> {
    let Some(code) = dtype_code(dtype) else {
        return check_qwen4(op, dtype, -1);
    };
    let status = unsafe {
        velos_rope_single(
            addr(input) as *const c_void,
            addr(pos_ids) as *const i32,
            addr(out) as *mut c_void,
            num_tokens as i64,
            num_heads as i32,
            head_dim as i32,
            rotary_dim as i32,
            rope_theta,
            rope_scale,
            i32::from(interleave),
            code,
            stream as *mut c_void,
        )
    };
    check_qwen4(op, dtype, status)
}

/// Device operands of [`qsa_compress_k_append`].
pub(crate) struct QsaCompressKLaunchArgs {
    pub(crate) k_raw: DevicePtr,
    pub(crate) positions: DevicePtr,
    pub(crate) k_norm_weight: DevicePtr,
    pub(crate) eps: f32,
    pub(crate) rotary_dim: usize,
    pub(crate) rope_theta: f32,
    pub(crate) rope_scale: f32,
    pub(crate) interleave: bool,
    pub(crate) compress_ratio: u32,
    pub(crate) units_per_page: u32,
    pub(crate) qo_indptr: DevicePtr,
    pub(crate) page_indptr: DevicePtr,
    pub(crate) page_indices: DevicePtr,
    pub(crate) comp_k_cache: DevicePtr,
    pub(crate) comp_k_strides: [i64; 2],
    pub(crate) tail_k_pool: DevicePtr,
    pub(crate) tail_pos_pool: DevicePtr,
    pub(crate) tail_slots: DevicePtr,
    pub(crate) num_sequences: usize,
    pub(crate) head_dim: usize,
    pub(crate) dtype: DType,
}

/// Enqueues QSA key compression, tail update, and paged append on `stream`.
pub(crate) fn qsa_compress_k_append(
    op: &'static str,
    a: &QsaCompressKLaunchArgs,
    stream: sys::CUstream,
) -> Result<()> {
    let Some(code) = dtype_code(a.dtype) else {
        return check_qwen4(op, a.dtype, -1);
    };
    let status = unsafe {
        velos_qsa_compress_k_append(
            addr(a.k_raw) as *const c_void,
            addr(a.positions) as *const i32,
            addr(a.k_norm_weight) as *const c_void,
            a.eps,
            a.rotary_dim as i32,
            a.rope_theta,
            a.rope_scale,
            i32::from(a.interleave),
            a.compress_ratio as i32,
            a.units_per_page as i32,
            addr(a.qo_indptr) as *const i32,
            addr(a.page_indptr) as *const i32,
            addr(a.page_indices) as *const i32,
            addr(a.comp_k_cache) as *mut c_void,
            a.comp_k_strides[0],
            a.comp_k_strides[1],
            addr(a.tail_k_pool) as *mut c_void,
            addr(a.tail_pos_pool) as *mut i32,
            addr(a.tail_slots) as *const i32,
            a.num_sequences as i32,
            a.head_dim as i32,
            code,
            stream as *mut c_void,
        )
    };
    check_qwen4(op, a.dtype, status)
}

/// Device operands of [`qsa_indexer_select`].
pub(crate) struct QsaIndexerSelectLaunchArgs {
    pub(crate) q: DevicePtr,
    pub(crate) positions: DevicePtr,
    pub(crate) qo_indptr: DevicePtr,
    pub(crate) page_indptr: DevicePtr,
    pub(crate) page_indices: DevicePtr,
    pub(crate) comp_k_cache: DevicePtr,
    pub(crate) comp_k_strides: [i64; 2],
    pub(crate) out_blocks: DevicePtr,
    pub(crate) num_tokens: usize,
    pub(crate) num_sequences: usize,
    pub(crate) h_idx: usize,
    pub(crate) d_idx: usize,
    pub(crate) compress_ratio: u32,
    pub(crate) units_per_page: u32,
    pub(crate) block_budget: u32,
    pub(crate) dtype: DType,
}

/// Enqueues QSA indexer scoring and streaming bitonic top-k selection on `stream`.
pub(crate) fn qsa_indexer_select(
    op: &'static str,
    a: &QsaIndexerSelectLaunchArgs,
    stream: sys::CUstream,
) -> Result<()> {
    let Some(code) = dtype_code(a.dtype) else {
        return check_qwen4(op, a.dtype, -1);
    };
    let status = unsafe {
        velos_qsa_indexer_select(
            addr(a.q) as *const c_void,
            addr(a.positions) as *const i32,
            addr(a.qo_indptr) as *const i32,
            addr(a.page_indptr) as *const i32,
            addr(a.page_indices) as *const i32,
            addr(a.comp_k_cache) as *const c_void,
            a.comp_k_strides[0],
            a.comp_k_strides[1],
            addr(a.out_blocks) as *mut i32,
            a.num_tokens as i32,
            a.num_sequences as i32,
            a.h_idx as i32,
            a.d_idx as i32,
            a.compress_ratio as i32,
            a.units_per_page as i32,
            a.block_budget as i32,
            code,
            stream as *mut c_void,
        )
    };
    check_qwen4(op, a.dtype, status)
}

/// Device operands of [`qsa_sparse_paged_attention`].
pub(crate) struct QsaSparseAttentionLaunchArgs {
    pub(crate) q: DevicePtr,
    pub(crate) positions: DevicePtr,
    pub(crate) selected_blocks: DevicePtr,
    pub(crate) qo_indptr: DevicePtr,
    pub(crate) kv_page_indptr: DevicePtr,
    pub(crate) kv_page_indices: DevicePtr,
    pub(crate) k_cache: DevicePtr,
    pub(crate) v_cache: DevicePtr,
    pub(crate) k_strides: [i64; 3],
    pub(crate) v_strides: [i64; 3],
    pub(crate) out: DevicePtr,
    pub(crate) num_tokens: usize,
    pub(crate) num_sequences: usize,
    pub(crate) num_q_heads: usize,
    pub(crate) num_kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) block_budget: usize,
    pub(crate) compress_ratio: u32,
    pub(crate) page_size: u32,
    pub(crate) sm_scale: f32,
    pub(crate) dtype: DType,
}

/// Enqueues QSA sparse paged GQA attention on `stream`.
pub(crate) fn qsa_sparse_paged_attention(
    op: &'static str,
    a: &QsaSparseAttentionLaunchArgs,
    stream: sys::CUstream,
) -> Result<()> {
    let Some(code) = dtype_code(a.dtype) else {
        return check_qwen4(op, a.dtype, -1);
    };
    let status = unsafe {
        velos_qsa_sparse_paged_attention(
            addr(a.q) as *const c_void,
            addr(a.positions) as *const i32,
            addr(a.selected_blocks) as *const i32,
            addr(a.qo_indptr) as *const i32,
            addr(a.kv_page_indptr) as *const i32,
            addr(a.kv_page_indices) as *const i32,
            addr(a.k_cache) as *const c_void,
            addr(a.v_cache) as *const c_void,
            a.k_strides[0],
            a.k_strides[1],
            a.k_strides[2],
            a.v_strides[0],
            a.v_strides[1],
            a.v_strides[2],
            addr(a.out) as *mut c_void,
            a.num_tokens as i32,
            a.num_sequences as i32,
            a.num_q_heads as i32,
            a.num_kv_heads as i32,
            a.head_dim as i32,
            a.block_budget as i32,
            a.compress_ratio as i32,
            a.page_size as i32,
            a.sm_scale,
            code,
            stream as *mut c_void,
        )
    };
    check_qwen4(op, a.dtype, status)
}
