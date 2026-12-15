//! Rust side of the CUTLASS grouped expert GEMM in `csrc/cutlass_moe.cu`: the
//! bf16/f16 port of vLLM's (v0.27.1) `cutlass_moe_mm`, behind thin
//! `Result`-returning wrappers.
//!
//! Compiled only under the `cutlass_moe` feature, which is exactly when
//! `build.rs` links the offline-compiled `libcutlass_moe.a` that provides the
//! two C symbols. The shim turns the device-side expert offsets into per-expert
//! problem shapes and pointer arrays inside the caller's workspace, then runs the
//! grouped GEMM with device-side shapes only, so no routing data reaches the host.
//!
//! The C ABI returns a `cudaError_t` as `int`, with two negative sentinels:
//! `-1` (a dtype with no instantiation) and `-2` (a shape, alignment or
//! workspace the kernels cannot take).

use core::ffi::c_void;

use cudarc::driver::sys;
use hal_api::dtype::DType;
use hal_api::error::{KernelError, Result};
use hal_api::ops::moe::validation::GemmDims;
use hal_api::tensor::DevicePtr;

unsafe extern "C" {
    fn velos_cutlass_moe_gemm_workspace_size(experts: i32) -> usize;

    fn velos_cutlass_moe_gemm(
        out: *mut c_void,
        a: *const c_void,
        b: *const c_void,
        expert_offsets: *const i32,
        experts: i32,
        rows_cap: i32,
        n: i32,
        k: i32,
        m_hint: i32,
        dtype: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: *mut c_void,
        partition_sms: i32,
    ) -> i32;
}

/// Absolute device address behind a [`DevicePtr`]. Valid because this backend
/// stores raw addresses in `base` (`alloc.rs`).
fn addr(p: DevicePtr) -> u64 {
    p.base + p.byte_offset as u64
}

/// Scratch bytes [`grouped_gemm`] needs for `experts` experts.
pub(crate) fn workspace_size(experts: usize) -> usize {
    // SAFETY: a pure size query, no device access.
    unsafe { velos_cutlass_moe_gemm_workspace_size(experts as i32) }
}

/// Enqueues the grouped GEMM `out[p] = a[p] · b[e]ᵀ` over each expert's rows
/// `offsets[e]..offsets[e + 1]`, every expert in one launch; the rows of `a`
/// pick the tile configuration.
#[expect(clippy::too_many_arguments, reason = "one raw operand per GEMM input")]
pub(crate) fn grouped_gemm(
    op: &'static str,
    out: DevicePtr,
    a: DevicePtr,
    b: DevicePtr,
    offsets: DevicePtr,
    d: GemmDims,
    dtype: DType,
    workspace: (DevicePtr, usize),
    stream: sys::CUstream,
    partition_sms: i32,
) -> Result<()> {
    let code = match dtype {
        DType::F16 => 1,
        DType::Bf16 => 2,
        other => return Err(KernelError::UnsupportedConfig { op, detail: format!("{op} supports F16/Bf16, got {other:?}") }),
    };
    let status = unsafe {
        velos_cutlass_moe_gemm(
            addr(out) as *mut c_void,
            addr(a) as *const c_void,
            addr(b) as *const c_void,
            addr(offsets) as *const i32,
            d.experts as i32,
            d.rows as i32,
            d.n as i32,
            d.k as i32,
            d.rows as i32,
            code,
            addr(workspace.0) as *mut c_void,
            workspace.1,
            stream as *mut c_void,
            partition_sms,
        )
    };
    match status {
        0 => Ok(()),
        -1 => Err(KernelError::UnsupportedConfig { op, detail: format!("{dtype:?} has no {op} instantiation") }),
        -2 => Err(KernelError::UnsupportedConfig {
            op,
            detail: format!("shape (n {}, k {}), alignment or workspace outside what the CUTLASS kernels take", d.n, d.k),
        }),
        code => Err(KernelError::Driver { op, code: code as i64, message: "cutlass grouped gemm returned a non-zero cudaError_t".into() }),
    }
}
