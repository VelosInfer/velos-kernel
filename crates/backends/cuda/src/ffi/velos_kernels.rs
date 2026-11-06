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
