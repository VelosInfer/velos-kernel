//! Rust side of the hand-written Velos CUDA kernel FFI — the C symbols in the `csrc/`
//! translation units and thin, `Result`-returning wrappers over them.
//!
//! Compiled only under the `velos_kernels` feature, which is exactly when
//! `build.rs` links the offline-nvcc-compiled `libvelos_kernels.a` that
//! provides these symbols. It contains the gated delta rule (`LinearAttention`)
//! prefill/decode kernels alongside the other custom kernels; their `.cu` header
//! documents their scope, and
//! the declarations below mirror their argument order.
//!
//! The C ABI returns a `cudaError_t` as `int`, with one negative sentinel the
//! wrapper turns into a typed error: `-1` (a storage dtype no instantiation
//! covers). Any positive value is a driver error. This is the same convention
//! `crate::flashinfer` uses — the two differ only in their sentinels, because
//! the validation that would produce the others happens on this side.

use core::ffi::c_void;

use cudarc::driver::sys;
use hal_api::dtype::DType;
use hal_api::error::{KernelError, Result};
use hal_api::tensor::DevicePtr;

unsafe extern "C" {
    fn velos_gated_delta_decode(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        a: *const c_void,
        b: *const c_void,
        a_stride: i64,
        b_stride: i64,
        a_log: *const f32,
        dt_bias: *const f32,
        pool: *mut f32,
        state_indices: *const i32,
        batch: i32,
        hv: i32,
        num_q_heads: i32,
        num_k_heads: i32,
        num_v_heads: i32,
        k_dim: i32,
        v_dim: i32,
        dtype: i32,
        gates_f32: i32,
        vblocks: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_gated_delta_chunk_scratch_bytes(total_tokens: i64, hv: i32) -> usize;

    fn velos_gated_delta_prefill_chunked(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        g: *const f32,
        beta: *const f32,
        out: *mut c_void,
        pool: *mut f32,
        cu_seqlens: *const i32,
        state_indices: *const i32,
        num_sequences: i32,
        total_tokens: i32,
        max_seq_len: i32,
        hv: i32,
        num_q_heads: i32,
        num_k_heads: i32,
        num_v_heads: i32,
        k_dim: i32,
        v_dim: i32,
        use_initial_state: i32,
        dtype: i32,
        scratch: *mut c_void,
        scratch_bytes: usize,
        stream: *mut c_void,
    ) -> i32;

    fn velos_l2_norm(
        x: *const c_void,
        out: *mut c_void,
        rows: i64,
        hidden: i32,
        eps: f32,
        scale: f32,
        dtype: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_rms_norm_gated(
        x: *const c_void,
        gate: *const c_void,
        weight: *const c_void,
        out: *mut c_void,
        rows: i64,
        hidden: i32,
        heads: i32,
        gate_stride: i64,
        eps: f32,
        dtype: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_rms_norm_gated_act(
        x: *const c_void,
        gate: *const c_void,
        weight: *const c_void,
        out: *mut c_void,
        rows: i64,
        hidden: i32,
        heads: i32,
        gate_stride: i64,
        eps: f32,
        use_sigmoid: i32,
        dtype: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_gdn_gating(
        a: *const c_void,
        b: *const c_void,
        a_stride: i64,
        b_stride: i64,
        a_log: *const f32,
        dt_bias: *const f32,
        g: *mut f32,
        beta: *mut f32,
        rows: i64,
        hv: i32,
        dtype: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_causal_conv1d(
        x: *const c_void,
        x_stride: i64,
        weight: *const c_void,
        out_q: *mut c_void,
        out_k: *mut c_void,
        out_v: *mut c_void,
        cq: i32,
        ck: i32,
        pool: *mut c_void,
        cu_seqlens: *const i32,
        state_indices: *const i32,
        num_sequences: i32,
        max_seq_len: i32,
        channels: i32,
        width: i32,
        use_initial_state: i32,
        silu: i32,
        dtype: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_causal_conv1d_dilated(
        x: *const c_void,
        x_stride: i64,
        weight: *const c_void,
        out_q: *mut c_void,
        out_k: *mut c_void,
        out_v: *mut c_void,
        cq: i32,
        ck: i32,
        pool: *mut c_void,
        cu_seqlens: *const i32,
        state_indices: *const i32,
        num_sequences: i32,
        max_seq_len: i32,
        channels: i32,
        width: i32,
        dilation: i32,
        use_initial_state: i32,
        silu: i32,
        dtype: i32,
        stream: *mut c_void,
    ) -> i32;
}

/// Selects the decode instantiation for `dtype`: its C ABI code, and the variant
/// name the launch reports.
///
/// One place maps a dtype to both, because they are the same fact — which
/// template the kernel dispatch takes — expressed to two audiences. The match is
/// explicit rather than a cast: the two sides' orderings are an interface, and
/// `as i32` would silently renumber the kernel's dispatch if either enum gained a
/// variant.
fn dispatch(op: &'static str, dtype: DType) -> Result<(i32, &'static str)> {
    match dtype {
        DType::F32 => Ok((0, "recurrent_f32")),
        DType::F16 => Ok((1, "recurrent_f16")),
        DType::Bf16 => Ok((2, "recurrent_bf16")),
        other => Err(KernelError::UnsupportedConfig {
            op,
            detail: format!("{other:?} is not a storage dtype these kernels instantiate"),
        }),
    }
}

/// Absolute device address behind a [`DevicePtr`]. Valid because this backend
/// stores raw addresses in `base` (`alloc.rs`).
fn addr(p: DevicePtr) -> u64 {
    p.base + p.byte_offset as u64
}

/// Widest `head_k_dim` the kernels take, mirroring `kMaxHeadDim` in
/// `csrc/gated_delta.cu`: the per-lane register slices are sized at compile time
/// so the unrolled loops carry no dead iterations, which bounds a head at eight
/// `f32` per lane. Named here only to phrase the error; the kernel is what
/// enforces it.
const MAX_HEAD_DIM: u32 = 256;

/// Maps the C ABI's `int` status onto a [`KernelError`].
///
/// The negative sentinels are conditions that survive the Rust entry point's own
/// validation — which is why there are only two: everything the caller can get
/// wrong about an operand is reported there, with a better message.
fn check_ffi(op: &'static str, status: i32) -> Result<()> {
    match status {
        0 => Ok(()),
        -1 => Err(KernelError::UnsupportedConfig {
            op,
            detail: "the kernel has no instantiation for this storage dtype".into(),
        }),
        -2 => Err(KernelError::UnsupportedConfig {
            op,
            detail: format!("head_k_dim must be in 1..={MAX_HEAD_DIM} for these kernels"),
        }),
        code => Err(KernelError::Driver {
            op,
            code: code as i64,
            message: "gated_delta kernel returned a non-zero cudaError_t".into(),
        }),
    }
}

/// Validated decode operands, mirroring the kernel's parameter list.
///
/// Grouped into a struct so the call site in
/// [`ops::gated_delta`](crate::ops::gated_delta) reads as one hand-off rather
/// than nineteen positional arguments whose order would be easy to get wrong.
pub(crate) struct DecodeArgs {
    pub(crate) q: DevicePtr,
    pub(crate) k: DevicePtr,
    pub(crate) v: DevicePtr,
    pub(crate) out: DevicePtr,
    pub(crate) a: DevicePtr,
    pub(crate) b: DevicePtr,
    pub(crate) a_log: DevicePtr,
    pub(crate) dt_bias: DevicePtr,
    pub(crate) pool: DevicePtr,
    pub(crate) state_indices: DevicePtr,
    pub(crate) batch: u32,
    /// Elements between the starts of consecutive batch rows of `a` / `b`: the
    /// row width when they are packed, more when they are windows of a wider matrix.
    pub(crate) a_stride: usize,
    pub(crate) b_stride: usize,
    pub(crate) hv: u32,
    pub(crate) num_q_heads: u32,
    pub(crate) num_k_heads: u32,
    pub(crate) num_v_heads: u32,
    pub(crate) k_dim: u32,
    pub(crate) v_dim: u32,
    /// How many slices of `v` the grid is split into; see
    /// [`ops::gated_delta::v_blocks_for`](crate::ops::gated_delta).
    pub(crate) vblocks: u32,
    pub(crate) dtype: DType,
    /// Whether `a`/`b` are `f32`; otherwise they are stored as `dtype`.
    pub(crate) gates_f32: bool,
}

/// Enqueues the recurrent-update decode kernel on `stream`, returning the name
/// of the instantiation it ran. Does not synchronise: the caller's stream
/// ordering is what closes the async contract (`docs/design/exec-layer.md` §3.4).
pub(crate) fn gated_delta_decode(
    op: &'static str,
    args: &DecodeArgs,
    stream: sys::CUstream,
) -> Result<&'static str> {
    let (dtype, variant) = dispatch(op, args.dtype)?;
    // SAFETY: every pointer is an absolute device address taken from a
    // caller-owned allocation the entry point has already bounds- and
    // shape-checked; the kernel writes only `out` and the pool slab `slot`
    // selects, both of which the caller holds mutably for the launch.
    let status = unsafe {
        velos_gated_delta_decode(
            addr(args.q) as *const c_void,
            addr(args.k) as *const c_void,
            addr(args.v) as *const c_void,
            addr(args.out) as *mut c_void,
            addr(args.a) as *const c_void,
            addr(args.b) as *const c_void,
            args.a_stride as i64,
            args.b_stride as i64,
            addr(args.a_log) as *const f32,
            addr(args.dt_bias) as *const f32,
            addr(args.pool) as *mut f32,
            addr(args.state_indices) as *const i32,
            args.batch as i32,
            args.hv as i32,
            args.num_q_heads as i32,
            args.num_k_heads as i32,
            args.num_v_heads as i32,
            args.k_dim as i32,
            args.v_dim as i32,
            dtype,
            args.gates_f32 as i32,
            args.vblocks as i32,
            stream as *mut c_void,
        )
    };
    check_ffi(op, status)?;
    Ok(variant)
}

/// Validated prefill operands, mirroring the kernel's parameter list.
///
/// The ragged layout is `cu_seqlens` alone: the kernel derives each sequence's
/// token range from it, so the per-sequence bounds are a device-side concern and
/// travel as one pointer rather than as a host slice
/// [`ops::gated_delta`](crate::ops::gated_delta) has already checked.
pub(crate) struct PrefillArgs {
    pub(crate) q: DevicePtr,
    pub(crate) k: DevicePtr,
    pub(crate) v: DevicePtr,
    pub(crate) g: DevicePtr,
    pub(crate) beta: DevicePtr,
    pub(crate) out: DevicePtr,
    pub(crate) pool: DevicePtr,
    pub(crate) cu_seqlens: DevicePtr,
    pub(crate) state_indices: DevicePtr,
    pub(crate) num_sequences: u32,
    pub(crate) hv: u32,
    pub(crate) num_q_heads: u32,
    pub(crate) num_k_heads: u32,
    pub(crate) num_v_heads: u32,
    pub(crate) k_dim: u32,
    pub(crate) v_dim: u32,
    /// Seed each sequence's scan from its pool slot instead of from zero.
    pub(crate) use_initial_state: bool,
    pub(crate) dtype: DType,
    /// Longest sequence in the launch; sizes the grid of the first stage.
    pub(crate) max_seq_len: u32,
    pub(crate) total_tokens: u32,
    /// Device scratch for the intermediates (address, bytes), at least
    /// [`chunked_workspace_bytes`] for this launch.
    pub(crate) scratch: (u64, usize),
}

/// Whether the prefill kernels cover this dtype and head width (bf16 with 128-wide
/// keys and values, which is all the model uses).
pub(crate) fn chunked_supported(dtype: DType, k_dim: u32, v_dim: u32) -> bool {
    dtype == DType::Bf16 && k_dim == 128 && v_dim == 128
}

/// Scratch the prefill kernels need for `total_tokens` rows, or 0 when they do not
/// cover this dtype and head width. Independent of how the rows split into
/// sequences, so it is what the sizing pass and the real launch agree on.
pub(crate) fn chunked_workspace_bytes(
    dtype: DType,
    k_dim: u32,
    v_dim: u32,
    hv: u32,
    total_tokens: u32,
) -> usize {
    if !chunked_supported(dtype, k_dim, v_dim) {
        return 0;
    }
    // SAFETY: a pure size computation.
    unsafe { velos_gated_delta_chunk_scratch_bytes(total_tokens as i64, hv as i32) }
}

/// Status the chunk-parallel kernel returns, before launching anything, for a
/// configuration it does not cover (`csrc/gated_delta_chunk.cu`).
const CHUNKED_UNSUPPORTED: i32 = -3;

/// Enqueues the chunk-parallel prefill (two kernels, `csrc/gated_delta_chunk.cu` and
/// `csrc/gated_delta_scan_sm90.cu`) on `stream`, returning the name of the variant
/// it ran. It covers bf16 with 128-wide keys and values, which is all the model
/// uses; any other configuration is reported as `UnsupportedConfig`. Does not
/// synchronise, for the same reason decode does not: the caller's stream ordering
/// is what closes the async contract.
pub(crate) fn gated_delta_prefill(
    op: &'static str,
    args: &PrefillArgs,
    stream: sys::CUstream,
) -> Result<&'static str> {
    // SAFETY: every pointer is an absolute device address from a caller-owned
    // allocation the entry point has already checked, and the kernels write only
    // `out`, the pool slabs `state_indices` names, and `scratch`, which the caller
    // holds mutably for the launch. The `cu_seqlens` bounds the kernels index rows
    // with were validated on the host copy before this; the entry point declines
    // unsupported shapes with `CHUNKED_UNSUPPORTED` before it touches any memory.
    let status = unsafe {
        velos_gated_delta_prefill_chunked(
            addr(args.q) as *const c_void,
            addr(args.k) as *const c_void,
            addr(args.v) as *const c_void,
            addr(args.g) as *const f32,
            addr(args.beta) as *const f32,
            addr(args.out) as *mut c_void,
            addr(args.pool) as *mut f32,
            addr(args.cu_seqlens) as *const i32,
            addr(args.state_indices) as *const i32,
            args.num_sequences as i32,
            args.total_tokens as i32,
            args.max_seq_len as i32,
            args.hv as i32,
            args.num_q_heads as i32,
            args.num_k_heads as i32,
            args.num_v_heads as i32,
            args.k_dim as i32,
            args.v_dim as i32,
            if args.use_initial_state { 1 } else { 0 },
            if args.dtype == DType::Bf16 { 2 } else { -1 },
            args.scratch.0 as *mut c_void,
            args.scratch.1,
            stream as *mut c_void,
        )
    };
    if status == CHUNKED_UNSUPPORTED {
        return Err(KernelError::UnsupportedConfig {
            op,
            detail: "GDN prefill runs bf16 with 128-wide keys and values on 16-byte aligned q/k/v/out"
                .into(),
        });
    }
    check_ffi(op, status)?;
    Ok("chunked_bf16")
}

/// Widest causal-conv kernel `csrc/gdn_aux.cu` holds in registers
/// (`kMaxConvWidth`).
pub(crate) const MAX_CONV_WIDTH: usize = 8;

/// Largest rolling state `(width - 1) * dilation` the dilated conv kernel
/// supports (`kMaxDilatedStateLen`).
pub(crate) const MAX_DILATED_STATE_LEN: usize = 64;

/// Selects the C ABI dtype code and variant name for the auxiliary kernels in
/// `csrc/gdn_aux.cu`, which instantiate the same three storage dtypes.
fn aux_dtype(
    op: &'static str,
    dtype: DType,
    names: [&'static str; 3],
) -> Result<(i32, &'static str)> {
    match dtype {
        DType::F32 => Ok((0, names[0])),
        DType::F16 => Ok((1, names[1])),
        DType::Bf16 => Ok((2, names[2])),
        other => Err(KernelError::UnsupportedConfig {
            op,
            detail: format!("{other:?} is not a storage dtype these kernels instantiate"),
        }),
    }
}

/// [`check_ffi`] for the auxiliary kernels, whose `-2` sentinel is the conv
/// width rather than the scan's head width.
fn check_aux(op: &'static str, status: i32) -> Result<()> {
    match status {
        -2 => Err(KernelError::UnsupportedConfig {
            op,
            detail: format!("conv width must be in 1..={MAX_CONV_WIDTH} for this kernel"),
        }),
        other => check_ffi(op, other),
    }
}

/// Validated operands of [`l2_norm`].
pub(crate) struct L2NormArgs {
    pub(crate) x: DevicePtr,
    pub(crate) out: DevicePtr,
    pub(crate) rows: usize,
    pub(crate) hidden: usize,
    pub(crate) eps: f32,
    pub(crate) scale: f32,
    pub(crate) dtype: DType,
}

/// Enqueues the per-row L2 norm on `stream`; `out` may alias `x` exactly.
pub(crate) fn l2_norm(
    op: &'static str,
    a: &L2NormArgs,
    stream: sys::CUstream,
) -> Result<&'static str> {
    let (dtype, variant) =
        aux_dtype(op, a.dtype, ["warp_row_f32", "warp_row_f16", "warp_row_bf16"])?;
    // SAFETY: the pointers are absolute device addresses of caller-owned
    // tensors whose shapes the entry point checked against `rows`/`hidden`.
    let status = unsafe {
        velos_l2_norm(
            addr(a.x) as *const c_void,
            addr(a.out) as *mut c_void,
            a.rows as i64,
            a.hidden as i32,
            a.eps,
            a.scale,
            dtype,
            stream as *mut c_void,
        )
    };
    check_aux(op, status)?;
    Ok(variant)
}

/// Validated operands of [`rms_norm_gated`].
pub(crate) struct GatedNormArgs {
    pub(crate) x: DevicePtr,
    pub(crate) gate: DevicePtr,
    pub(crate) weight: DevicePtr,
    pub(crate) out: DevicePtr,
    pub(crate) rows: usize,
    pub(crate) hidden: usize,
    /// Rows come in groups of `heads` (one token's heads); a group of `gate` starts
    /// `gate_stride` elements after the previous one. A packed gate is `1` head and a
    /// stride of `hidden`.
    pub(crate) heads: usize,
    pub(crate) gate_stride: usize,
    pub(crate) eps: f32,
    pub(crate) dtype: DType,
}

/// Enqueues `rms_norm(x) * w * silu(gate)` on `stream`; `out` may alias `x`.
pub(crate) fn rms_norm_gated(
    op: &'static str,
    a: &GatedNormArgs,
    stream: sys::CUstream,
) -> Result<&'static str> {
    let (dtype, variant) =
        aux_dtype(op, a.dtype, ["warp_row_f32", "warp_row_f16", "warp_row_bf16"])?;
    // SAFETY: as for `l2_norm`; `weight` is `[hidden]`, `gate` shaped like `x`.
    let status = unsafe {
        velos_rms_norm_gated(
            addr(a.x) as *const c_void,
            addr(a.gate) as *const c_void,
            addr(a.weight) as *const c_void,
            addr(a.out) as *mut c_void,
            a.rows as i64,
            a.hidden as i32,
            a.heads as i32,
            a.gate_stride as i64,
            a.eps,
            dtype,
            stream as *mut c_void,
        )
    };
    check_aux(op, status)?;
    Ok(variant)
}

/// Enqueues `rms_norm(x) * w * act(gate)` (`act = silu | sigmoid`) on `stream`;
/// `out` may alias `x`.
pub(crate) fn rms_norm_gated_with_act(
    op: &'static str,
    a: &GatedNormArgs,
    use_sigmoid: bool,
    stream: sys::CUstream,
) -> Result<&'static str> {
    let (dtype, variant) =
        aux_dtype(op, a.dtype, ["warp_row_f32", "warp_row_f16", "warp_row_bf16"])?;
    // SAFETY: as for `rms_norm_gated`; `use_sigmoid` selects logistic sigmoid vs SiLU.
    let status = unsafe {
        velos_rms_norm_gated_act(
            addr(a.x) as *const c_void,
            addr(a.gate) as *const c_void,
            addr(a.weight) as *const c_void,
            addr(a.out) as *mut c_void,
            a.rows as i64,
            a.hidden as i32,
            a.heads as i32,
            a.gate_stride as i64,
            a.eps,
            i32::from(use_sigmoid),
            dtype,
            stream as *mut c_void,
        )
    };
    check_aux(op, status)?;
    Ok(variant)
}

/// Validated operands of [`gdn_gating`].
pub(crate) struct GatingArgs {
    pub(crate) a: DevicePtr,
    pub(crate) b: DevicePtr,
    /// Elements between the starts of consecutive rows of `a` / `b`.
    pub(crate) a_stride: usize,
    pub(crate) b_stride: usize,
    pub(crate) a_log: DevicePtr,
    pub(crate) dt_bias: DevicePtr,
    pub(crate) g: DevicePtr,
    pub(crate) beta: DevicePtr,
    pub(crate) rows: usize,
    pub(crate) hv: usize,
    pub(crate) dtype: DType,
}

/// Enqueues the gate computation (`g`, `beta` in f32) on `stream`.
pub(crate) fn gdn_gating(
    op: &'static str,
    a: &GatingArgs,
    stream: sys::CUstream,
) -> Result<&'static str> {
    let (dtype, variant) = aux_dtype(
        op,
        a.dtype,
        ["elementwise_f32", "elementwise_f16", "elementwise_bf16"],
    )?;
    // SAFETY: `a`/`b` are `[rows, hv]` in `dtype`; `a_log`/`dt_bias` are `[hv]`
    // f32; `g`/`beta` are `[rows, hv]` f32 — all checked by the entry point.
    let status = unsafe {
        velos_gdn_gating(
            addr(a.a) as *const c_void,
            addr(a.b) as *const c_void,
            a.a_stride as i64,
            a.b_stride as i64,
            addr(a.a_log) as *const f32,
            addr(a.dt_bias) as *const f32,
            addr(a.g) as *mut f32,
            addr(a.beta) as *mut f32,
            a.rows as i64,
            a.hv as i32,
            dtype,
            stream as *mut c_void,
        )
    };
    check_aux(op, status)?;
    Ok(variant)
}

/// Validated operands of [`causal_conv1d`].
pub(crate) struct ConvArgs {
    pub(crate) x: DevicePtr,
    /// Elements between the starts of consecutive token rows of `x`.
    pub(crate) x_stride: usize,
    pub(crate) weight: DevicePtr,
    /// The destinations by channel: `[0, c_q)` to `out_q`, the next `c_k` to `out_k`,
    /// the rest to `out_v`, each a contiguous `[T, its width]`. A packed output is
    /// `out_q` alone with `c_q == channels` (the other two unused).
    pub(crate) out_q: DevicePtr,
    pub(crate) out_k: DevicePtr,
    pub(crate) out_v: DevicePtr,
    pub(crate) c_q: usize,
    pub(crate) c_k: usize,
    pub(crate) pool: DevicePtr,
    pub(crate) cu_seqlens: DevicePtr,
    pub(crate) state_indices: DevicePtr,
    pub(crate) num_sequences: usize,
    /// Longest sequence in the launch; sizes the grid's token-tile axis.
    pub(crate) max_seq_len: usize,
    pub(crate) channels: usize,
    pub(crate) width: usize,
    pub(crate) dilation: usize,
    pub(crate) use_initial_state: bool,
    pub(crate) silu: bool,
    pub(crate) dtype: DType,
}

/// Enqueues the depthwise causal conv on `stream`, updating the pool slots
/// `state_indices` names. `out` must not alias `x`.
pub(crate) fn causal_conv1d(
    op: &'static str,
    a: &ConvArgs,
    stream: sys::CUstream,
) -> Result<&'static str> {
    let (dtype, variant) =
        aux_dtype(op, a.dtype, ["window_f32", "window_f16", "window_bf16"])?;
    // SAFETY: the entry point validated `cu_seqlens` and the distinct, in-range
    // `state_indices` on their host copies, so each (sequence, channel) owns its
    // state column and its token rows exclusively.
    let status = if a.dilation == 1 {
        unsafe {
            velos_causal_conv1d(
                addr(a.x) as *const c_void,
                a.x_stride as i64,
                addr(a.weight) as *const c_void,
                addr(a.out_q) as *mut c_void,
                addr(a.out_k) as *mut c_void,
                addr(a.out_v) as *mut c_void,
                a.c_q as i32,
                a.c_k as i32,
                addr(a.pool) as *mut c_void,
                addr(a.cu_seqlens) as *const i32,
                addr(a.state_indices) as *const i32,
                a.num_sequences as i32,
                a.max_seq_len as i32,
                a.channels as i32,
                a.width as i32,
                i32::from(a.use_initial_state),
                i32::from(a.silu),
                dtype,
                stream as *mut c_void,
            )
        }
    } else {
        unsafe {
            velos_causal_conv1d_dilated(
                addr(a.x) as *const c_void,
                a.x_stride as i64,
                addr(a.weight) as *const c_void,
                addr(a.out_q) as *mut c_void,
                addr(a.out_k) as *mut c_void,
                addr(a.out_v) as *mut c_void,
                a.c_q as i32,
                a.c_k as i32,
                addr(a.pool) as *mut c_void,
                addr(a.cu_seqlens) as *const i32,
                addr(a.state_indices) as *const i32,
                a.num_sequences as i32,
                a.max_seq_len as i32,
                a.channels as i32,
                a.width as i32,
                a.dilation as i32,
                i32::from(a.use_initial_state),
                i32::from(a.silu),
                dtype,
                stream as *mut c_void,
            )
        }
    };
    check_aux(op, status)?;
    Ok(variant)
}
