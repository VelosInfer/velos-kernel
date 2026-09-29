//! Rust side of the hand-written CUDA kernel FFI — the C symbols in the `csrc/`
//! translation units and thin, `Result`-returning wrappers over them.
//!
//! Compiled only under the `native-kernels` feature, which is exactly when
//! `build.rs` links the offline-nvcc-compiled `libvelos_kernels.a` that provides
//! these symbols. Two operators live there today, the gated delta rule
//! (`LinearAttention`) and rms_norm (`Norm`); each `.cu` header documents its
//! kernel's scope and the declarations below mirror its argument order.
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
        a: *const f32,
        b: *const f32,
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
        vblocks: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_gated_delta_prefill(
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
        hv: i32,
        num_q_heads: i32,
        num_k_heads: i32,
        num_v_heads: i32,
        k_dim: i32,
        v_dim: i32,
        use_initial_state: i32,
        dtype: i32,
        vblocks: i32,
        stream: *mut c_void,
    ) -> i32;

    fn velos_rms_norm(
        out: *mut c_void,
        input: *const c_void,
        weight: *const c_void,
        rows: i32,
        hidden: i32,
        eps: f32,
        dtype: i32,
        stream: *mut c_void,
    ) -> i32;
}

/// Which entry point a launch belongs to, for naming the instantiation it ran.
///
/// The entry points share a dtype→code mapping but not a set of names — decode's
/// template is the recurrent update, prefill's the ragged scan, norm's the
/// warp-per-row normaliser — so the family is what [`dispatch`] needs to answer
/// both halves in one place.
#[derive(Clone, Copy)]
enum Family {
    Decode,
    Prefill,
    Norm,
}

/// Selects the instantiation for `family`/`dtype`: its C ABI code, and the
/// variant name the launch reports.
///
/// One place maps a dtype to both, because they are the same fact — which
/// template the kernel dispatch takes — expressed to two audiences. The match is
/// explicit rather than a cast: the two sides' orderings are an interface, and
/// `as i32` would silently renumber the kernel's dispatch if either enum gained a
/// variant.
fn dispatch(op: &'static str, family: Family, dtype: DType) -> Result<(i32, &'static str)> {
    match (family, dtype) {
        (Family::Decode, DType::F32) => Ok((0, "recurrent_f32")),
        (Family::Decode, DType::F16) => Ok((1, "recurrent_f16")),
        (Family::Decode, DType::Bf16) => Ok((2, "recurrent_bf16")),
        (Family::Prefill, DType::F32) => Ok((0, "scan_f32")),
        (Family::Prefill, DType::F16) => Ok((1, "scan_f16")),
        (Family::Prefill, DType::Bf16) => Ok((2, "scan_bf16")),
        (Family::Norm, DType::F32) => Ok((0, "warprow_f32")),
        (Family::Norm, DType::F16) => Ok((1, "warprow_f16")),
        (Family::Norm, DType::Bf16) => Ok((2, "warprow_bf16")),
        (_, other) => Err(KernelError::UnsupportedConfig {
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
}

/// Enqueues the recurrent-update decode kernel on `stream`, returning the name
/// of the instantiation it ran. Does not synchronise: the caller's stream
/// ordering is what closes the async contract (`docs/design/exec-layer.md` §3.4).
pub(crate) fn gated_delta_decode(
    op: &'static str,
    args: &DecodeArgs,
    stream: sys::CUstream,
) -> Result<&'static str> {
    let (dtype, variant) = dispatch(op, Family::Decode, args.dtype)?;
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
            addr(args.a) as *const f32,
            addr(args.b) as *const f32,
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
    /// How many slices of `v` the grid is split into; see
    /// [`ops::gated_delta::v_blocks_for`](crate::ops::gated_delta).
    pub(crate) vblocks: u32,
    /// Seed each sequence's scan from its pool slot instead of from zero.
    pub(crate) use_initial_state: bool,
    pub(crate) dtype: DType,
}

/// Enqueues the ragged-scan prefill kernel on `stream`, returning the name of the
/// instantiation it ran. Does not synchronise, for the same reason decode does
/// not: the caller's stream ordering is what closes the async contract.
pub(crate) fn gated_delta_prefill(
    op: &'static str,
    args: &PrefillArgs,
    stream: sys::CUstream,
) -> Result<&'static str> {
    let (dtype, variant) = dispatch(op, Family::Prefill, args.dtype)?;
    // SAFETY: as for decode — every pointer is an absolute device address from a
    // caller-owned allocation the entry point has already checked, and the
    // kernel writes only `out` plus the pool slabs `state_indices` names, which
    // the caller holds mutably for the launch. The `cu_seqlens` bounds the
    // kernel indexes rows with were validated on the host copy before this.
    let status = unsafe {
        velos_gated_delta_prefill(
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
            args.hv as i32,
            args.num_q_heads as i32,
            args.num_k_heads as i32,
            args.num_v_heads as i32,
            args.k_dim as i32,
            args.v_dim as i32,
            if args.use_initial_state { 1 } else { 0 },
            dtype,
            args.vblocks as i32,
            stream as *mut c_void,
        )
    };
    check_ffi(op, status)?;
    Ok(variant)
}

/// Enqueues the row-wise RMS normaliser on `stream`, returning the name of the
/// instantiation it ran. Does not synchronise, as with the gated delta entry
/// points.
///
/// `rows` is the product of every leading extent and `hidden` the innermost one;
/// flattening is the caller's, which is why there is no descriptor here — the
/// kernel only ever sees a `[rows, hidden]` grid of rows.
pub(crate) fn rms_norm(
    op: &'static str,
    out: DevicePtr,
    input: DevicePtr,
    weight: DevicePtr,
    rows: u32,
    hidden: u32,
    eps: f32,
    dtype: DType,
    stream: sys::CUstream,
) -> Result<&'static str> {
    let (code, variant) = dispatch(op, Family::Norm, dtype)?;
    // SAFETY: `out` is a caller-owned mutable allocation and `input`/`weight` are
    // caller-owned reads, all shape- and dtype-checked by the entry point before
    // this call — including that `weight` is exactly `hidden` long, which is what
    // bounds the kernel's read of it. Exact aliasing of `out` onto `input` is
    // permitted by the contract and handled by the kernel's lane assignment.
    let status = unsafe {
        velos_rms_norm(
            addr(out) as *mut c_void,
            addr(input) as *const c_void,
            addr(weight) as *const c_void,
            rows as i32,
            hidden as i32,
            eps,
            code,
            stream as *mut c_void,
        )
    };
    check_ffi(op, status)?;
    Ok(variant)
}
