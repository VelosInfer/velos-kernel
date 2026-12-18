//! Rust side of the cuBLAS FFI — the float dense GEMM (`out = a @ bᵀ`) backing
//! [`MatmulOps::gemm`](hal_api::ops::matmul::MatmulOps::gemm).
//!
//! Unlike its sibling [`crate::ffi::deepgemm`], this module links **no offline
//! archive**: cuBLAS reaches the device through cudarc's dynamic-loading
//! `cublas` bindings, which dlopen `libcublas` at run time. So it compiles
//! whenever the `cuda` feature is on — no nvcc, no toolkit at build time — and
//! keeps the zero-toolkit default build intact. It is the non-quantized path:
//! plain bf16/f16 `TensorRef` operands, f32 accumulation, same-dtype output; the
//! FP8 block-scale GEMMs stay in `deepgemm`.
//!
//! # cuBLAS is column-major
//!
//! Our tensors are **row-major** `a [m,k]`, `b [n,k]`, `out [m,n]` and we want
//! `out = a · bᵀ`. cuBLAS reads column-major, i.e. it would see our buffers
//! transposed. The standard trick is to compute the transpose of the result:
//! `outᵀ [n,m] = b · aᵀ` in cuBLAS's world equals our row-major `out`. Feeding
//! `b` (row-major `[n,k]`, seen by cuBLAS as column-major `[k,n]`) with
//! `transa = T` and `a` (row-major `[m,k]`, seen as `[k,m]`) with `transb = N`,
//! and swapping the output extents to `M = n, N = m`, produces exactly that:
//!
//! ```text
//!   cublasGemmEx(T, N, /*M*/ n, /*N*/ m, /*K*/ k,
//!                B, lda = k,  A, ldb = k,  C, ldc = n)
//! ```
//!
//! No operand is physically transposed; only the leading dimensions and the
//! op-flags encode it. This is the one spot easy to get wrong, so it is pinned
//! by the `tests/gemm.rs` bf16-vs-f32 numeric check.

use core::ffi::{c_int, c_void};
use std::sync::{Arc, Mutex, PoisonError};

use cudarc::cublas::{result as cublas, sys as cublas_sys};
use cudarc::driver::{sys, CudaContext};
use hal_api::dtype::DType;
use hal_api::error::{KernelError, Result};
use hal_api::memory::Workspace;
use hal_api::shape::{Layout, Shape};
use hal_api::tensor::{DevicePtr, TensorMut, TensorRef};

use crate::error::map_driver;

/// Absolute device address of a tensor operand (base + byte offset), the form
/// cuBLAS wants as a raw pointer. Mirrors `ffi::deepgemm::addr`.
fn addr(p: DevicePtr) -> u64 {
    p.base + p.byte_offset as u64
}

/// Reads a shape as exactly `N` dimensions, most-significant first. Mirrors
/// `ffi::deepgemm::dims` — kept local so this module stays self-contained.
fn dims<const N: usize>(op: &'static str, name: &str, shape: &Shape) -> Result<[usize; N]> {
    if shape.rank as usize != N {
        return Err(KernelError::InvalidArgument {
            op,
            detail: format!("{name} must be rank {N}, got rank {}", shape.rank),
        });
    }
    let mut out = [0usize; N];
    out.copy_from_slice(&shape.dims[..N]);
    Ok(out)
}

/// Every operand must live on the launching device.
fn check_device(op: &'static str, expected: hal_api::device::DeviceId, operands: &[hal_api::device::DeviceId]) -> Result<()> {
    for &actual in operands {
        if actual != expected {
            return Err(KernelError::DeviceMismatch { op, expected, actual });
        }
    }
    Ok(())
}

/// A contract check reported eagerly as `InvalidArgument` (`kernel-api.md`
/// §3.4). Mirrors `ffi::deepgemm::require`.
fn require(op: &'static str, cond: bool, detail: impl Into<String>) -> Result<()> {
    if cond {
        Ok(())
    } else {
        Err(KernelError::InvalidArgument { op, detail: detail.into() })
    }
}

/// Maps a cuBLAS status onto a [`KernelError`]. cuBLAS carries no per-shape
/// "unsupported" sentinel the way DeepGEMM's shim does, so any non-success is a
/// driver-level error tagged with the numeric `cublasStatus_t`.
fn check_cublas(op: &'static str, r: std::result::Result<(), cublas::CublasError>) -> Result<()> {
    r.map_err(|e| KernelError::Driver {
        op,
        code: e.0 as i64,
        message: format!("cuBLAS returned {:?}", e.0),
    })
}

/// Scratch handed to cuBLAS through [`Cublas::gemm`]'s workspace: the size NVIDIA
/// recommends for Hopper, which is also cuBLAS's own default there. Split-K
/// style algorithms are only offered to GEMMs when it fits.
pub(crate) const WORKSPACE_BYTES: usize = 32 << 20;

/// `cublasSetWorkspace` requires this alignment.
const WORKSPACE_ALIGN: u64 = 256;

/// The backend's cuBLAS handle: created on the first GEMM, rebound to the
/// calling stream and caller-owned workspace only when those change, and
/// destroyed with the backend. `cublasCreate`/`cublasDestroy` allocate and free
/// device memory (with device-wide syncs), so neither belongs on the per-GEMM
/// path.
pub(crate) struct Cublas {
    ctx: Option<Arc<CudaContext>>,
    // Green Contexts share the physical device but own only a subset of its SMs.
    sm_target: Option<u32>,
    state: Mutex<Option<State>>,
}

struct State {
    handle: cublas_sys::cublasHandle_t,
    /// Stream the handle is bound to; `None` until the first GEMM.
    stream: Option<sys::CUstream>,
    /// `(address, bytes)` of the caller workspace the handle was given, or
    /// `(0, 0)` while it holds none of the caller's.
    workspace: (u64, usize),
}

// SAFETY: the handle is only touched under the `Mutex`, and cuBLAS handles may
// be used from any thread as long as calls do not overlap.
unsafe impl Send for State {}

impl Cublas {
    pub(crate) fn new(ctx: Arc<CudaContext>) -> Self {
        Self { ctx: Some(ctx), sm_target: None, state: Mutex::new(None) }
    }

    /// Owned by a Green Context. Every call and destruction occurs while that
    /// context is current on the stream's worker thread.
    pub(crate) fn for_current_context(units: u32) -> Self {
        Self { ctx: None, sm_target: Some(units), state: Mutex::new(None) }
    }
}

impl Drop for Cublas {
    fn drop(&mut self) {
        let state = self.state.get_mut().unwrap_or_else(PoisonError::into_inner);
        if let Some(st) = state.take() {
            // Best effort: nothing useful can be done with a failure here.
            if self.ctx.as_ref().is_none_or(|ctx| ctx.bind_to_thread().is_ok()) {
                // SAFETY: `st.handle` came from `create_handle` and is not used again.
                let _ = unsafe { cublas::destroy_handle(st.handle) };
            }
        }
    }
}

impl Cublas {
    /// Float dense GEMM `out[m,n] = a[m,k] · b[n,k]ᵀ`, bf16/f16 operands, f32
    /// accumulation, same-dtype output. Enqueues on `stream` and returns;
    /// validation errors are reported eagerly before any cuBLAS call.
    ///
    /// A non-empty `workspace` becomes the handle's scratch and must stay
    /// allocated until a GEMM with a different (or empty) one has been enqueued.
    /// An empty workspace takes the handle off any earlier one, so a freed
    /// region is never left behind; cuBLAS then runs scratch-free algorithms.
    pub(crate) fn gemm(
        &self,
        out: TensorMut<'_>,
        a: TensorRef<'_>,
        b: TensorRef<'_>,
        stream: sys::CUstream,
        workspace: Workspace<'_>,
    ) -> Result<()> {
        const OP: &str = "gemm";

        let [m, n] = dims::<2>(OP, "out", &out.desc.shape)?;
        let [a_m, a_k] = dims::<2>(OP, "a", &a.desc.shape)?;
        let [n_b, k] = dims::<2>(OP, "b", &b.desc.shape)?;

        check_device(OP, out.device, &[out.device, a.device, b.device])?;

        // One float dtype across all three operands; only bf16/f16 are wired.
        let dtype = out.desc.dtype;
        require(
            OP,
            a.desc.dtype == dtype && b.desc.dtype == dtype,
            format!(
                "a/b/out must share one dtype, got a={:?} b={:?} out={:?}",
                a.desc.dtype, b.desc.dtype, dtype
            ),
        )?;
        let cuda_dtype = match dtype {
            DType::Bf16 => cublas_sys::cudaDataType_t::CUDA_R_16BF,
            DType::F16 => cublas_sys::cudaDataType_t::CUDA_R_16F,
            other => {
                return Err(KernelError::UnsupportedConfig {
                    op: OP,
                    detail: format!("gemm supports bf16/f16 operands, got {other:?}"),
                });
            }
        };

        require(
            OP,
            out.desc.layout == Layout::Contiguous
                && a.desc.layout == Layout::Contiguous
                && b.desc.layout == Layout::Contiguous,
            "gemm requires row-major contiguous operands",
        )?;
        require(OP, a_m == m, format!("a rows {a_m} must equal out rows {m}"))?;
        require(OP, a_k == k, format!("a K {a_k} must equal b K {k}"))?;
        require(OP, n == n_b, format!("out N {n} must equal b N {n_b}"))?;

        let ws = if workspace.size == 0 { (0, 0) } else { (addr(workspace.ptr), workspace.size) };
        if ws.1 != 0 {
            require(
                OP,
                ws.0 % WORKSPACE_ALIGN == 0,
                format!("gemm workspace must be {WORKSPACE_ALIGN}-byte aligned, got {:#x}", ws.0),
            )?;
        }

        let to_i = |name: &str, v: usize| {
            c_int::try_from(v).map_err(|_| KernelError::InvalidArgument {
                op: OP,
                detail: format!("dimension out of range for cuBLAS: {name}={v}"),
            })
        };
        let (m_i, n_i, k_i) = (to_i("m", m)?, to_i("n", n)?, to_i("k", k)?);

        // cuBLAS binds to the calling thread's current context, so pin ours first
        // (matches alloc.rs / vmem.rs).
        if let Some(ctx) = &self.ctx {
            ctx.bind_to_thread().map_err(|e| map_driver(OP, e))?;
        }

        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.is_none() {
            let handle = cublas::create_handle().map_err(|e| cublas_error(OP, e))?;
            if let Some(units) = self.sm_target {
                // Set once per partition, before algorithm selection or graph capture.
                // SAFETY: this new handle belongs to the current Green Context. The
                // driver returned its SM count, bounded by the device's int attribute.
                let status = unsafe { cublas_sys::cublasSetSmCountTarget(handle, units as c_int) };
                if let Err(err) = check_cublas("cublasSetSmCountTarget", status.result()) {
                    // SAFETY: the handle has not been published or used for a launch.
                    let _ = unsafe { cublas::destroy_handle(handle) };
                    return Err(err);
                }
            }
            *guard = Some(State { handle, stream: None, workspace: (0, 0) });
        }
        let st = guard.as_mut().expect("created above");

        // SAFETY: `st.handle` is this backend's live handle; `stream` is the
        // backend's live `CUstream` (a raw pointer cuBLAS accepts as
        // `cudaStream_t`); a non-empty workspace is a live, aligned device
        // region the caller keeps allocated while GEMMs run.
        unsafe {
            if st.stream != Some(stream) {
                check_cublas(OP, cublas::set_stream(st.handle, stream as cublas_sys::cudaStream_t))?;
                st.stream = Some(stream);
                // `cublasSetStream` drops a user workspace back to the default pool.
                st.workspace = (0, 0);
            }
            if ws != st.workspace {
                let status = cublas_sys::cublasSetWorkspace_v2(st.handle, ws.0 as *mut c_void, ws.1);
                check_cublas(OP, status.result())?;
                st.workspace = ws;
            }
        }

        // Row-major `out = a·bᵀ` computed as its column-major transpose
        // `outᵀ = b·aᵀ`; see the module header for the ld/op-flag derivation.
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;

        // SAFETY: the device pointers are valid device addresses of the
        // validated operands, whose extents match the m/n/k passed.
        let launch = unsafe {
            cublas::gemm_ex(
                st.handle,
                cublas_sys::cublasOperation_t::CUBLAS_OP_T,
                cublas_sys::cublasOperation_t::CUBLAS_OP_N,
                n_i, // M = n  (rows of outᵀ)
                m_i, // N = m  (cols of outᵀ)
                k_i, // K = k
                (&alpha as *const f32).cast::<c_void>(),
                addr(b.ptr) as *const c_void,
                cuda_dtype,
                k_i, // lda: b is [n,k] row-major → leading dim k
                addr(a.ptr) as *const c_void,
                cuda_dtype,
                k_i, // ldb: a is [m,k] row-major → leading dim k
                (&beta as *const f32).cast::<c_void>(),
                addr(out.ptr) as *mut c_void,
                cuda_dtype,
                n_i, // ldc: outᵀ is [n,m] column-major → leading dim n
                cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };

        check_cublas(OP, launch)
    }
}

fn cublas_error(op: &'static str, e: cublas::CublasError) -> KernelError {
    KernelError::Driver { op, code: e.0 as i64, message: format!("cuBLAS returned {:?}", e.0) }
}
