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
//!
//! # One persistent handle and workspace per stream
//!
//! [`CublasHandles`] keeps, for every stream a GEMM has been issued on, one
//! cuBLAS handle and one device workspace bound to it with
//! `cublasSetWorkspace`, created on that stream's first GEMM and released with
//! the context. Per call there is no allocation, no `cublasCreate` and no
//! `cublasDestroy` — the latter synchronises the device and frees the
//! handle's internal workspace, both fatal to a GEMM recorded into a graph,
//! which keeps referencing that workspace on every replay. An explicit,
//! long-lived workspace is what makes the recorded GEMM node replayable.
//!
//! Per stream rather than per context because cuBLAS uses the workspace as
//! scratch: two streams sharing one would race on it.

use core::ffi::{c_int, c_void};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use cudarc::cublas::{result as cublas, sys as cublas_sys};
use cudarc::driver::{result as driver, sys, CudaContext};
use hal_api::dtype::DType;
use hal_api::error::{KernelError, Result};
use hal_api::shape::{Layout, Shape};
use hal_api::stream::{CaptureStatus, Stream};
use hal_api::tensor::{DevicePtr, TensorMut, TensorRef};

use crate::error::map_driver;

/// Bytes of device workspace bound to each stream's handle: cuBLAS's own
/// recommendation for Hopper, and ample for every earlier architecture.
const WORKSPACE_BYTES: usize = 32 << 20;

/// One stream's cuBLAS handle and the workspace bound to it.
struct Slot {
    /// Bound before teardown: both the handle and the allocation belong to it.
    ctx: Arc<CudaContext>,
    handle: cublas_sys::cublasHandle_t,
    workspace: sys::CUdeviceptr,
}

// SAFETY: the handle and the device pointer are opaque driver values usable
// from any thread; every use goes through the slot's `Mutex`, so a handle is
// never reconfigured by two threads at once.
unsafe impl Send for Slot {}

impl Slot {
    /// Creates a handle with its own workspace. Allocates, so it must run
    /// outside any capture. Bind the context before calling.
    fn new(op: &'static str, ctx: &Arc<CudaContext>) -> Result<Self> {
        let handle = cublas::create_handle().map_err(|e| cublas_error(op, "cublasCreate_v2", e))?;
        // SAFETY: plain device allocation on the bound context.
        let workspace = match unsafe { driver::malloc_sync(WORKSPACE_BYTES) } {
            Ok(ptr) => ptr,
            Err(e) => {
                // SAFETY: `handle` was just created and is not used again.
                let _ = unsafe { cublas::destroy_handle(handle) };
                return Err(map_driver(op, e));
            }
        };
        // From here `slot` owns both, so a failure below releases them on drop.
        let slot = Self { ctx: ctx.clone(), handle, workspace };
        // SAFETY: `workspace` is a live allocation of `WORKSPACE_BYTES` that
        // outlives the handle (both are released together in `Drop`).
        check_cublas(op, unsafe {
            cublas_sys::cublasSetWorkspace_v2(handle, workspace as *mut c_void, WORKSPACE_BYTES)
                .result()
        })?;
        Ok(slot)
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        // Teardown, so failures can only leak. The handle goes first: it is the
        // workspace's only user.
        let _ = self.ctx.bind_to_thread();
        // SAFETY: both were created in `Slot::new` and are released exactly once.
        unsafe {
            let _ = cublas::destroy_handle(self.handle);
            let _ = driver::free_sync(self.workspace);
        }
    }
}

/// The per-stream cuBLAS state of one context; see the module docs.
///
/// Keyed by the raw `CUstream`. A slot outlives its stream: it is not bound to
/// it beyond the `cublasSetStream` each call repeats, so a later stream that
/// happens to reuse the address simply inherits a ready slot.
pub(crate) struct CublasHandles {
    ctx: Arc<CudaContext>,
    slots: Mutex<HashMap<usize, Arc<Mutex<Slot>>>>,
}

impl CublasHandles {
    pub(crate) fn new(ctx: Arc<CudaContext>) -> Self {
        Self { ctx, slots: Mutex::new(HashMap::new()) }
    }

    /// `stream`'s slot, created on first use. Creation allocates, which a
    /// capture cannot record, so a stream's first GEMM must run outside a
    /// capture — the warm-up run every caller does before capturing.
    fn slot(
        &self,
        op: &'static str,
        raw: sys::CUstream,
        stream: &dyn Stream,
    ) -> Result<Arc<Mutex<Slot>>> {
        let mut slots = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(slot) = slots.get(&(raw as usize)) {
            return Ok(slot.clone());
        }
        if stream.capture_status()? != CaptureStatus::Idle {
            return Err(KernelError::CaptureViolation {
                op,
                reason: "the first gemm on a stream allocates its cuBLAS workspace; \
                         run one outside the capture first",
            });
        }
        let slot = Arc::new(Mutex::new(Slot::new(op, &self.ctx)?));
        slots.insert(raw as usize, slot.clone());
        Ok(slot)
    }
}

fn cublas_error(op: &'static str, call: &str, e: cublas::CublasError) -> KernelError {
    KernelError::Driver { op, code: e.0 as i64, message: format!("{call} returned {:?}", e.0) }
}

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

/// Float dense GEMM `out[m,n] = a[m,k] · b[n,k]ᵀ`, bf16/f16 operands, f32
/// accumulation, same-dtype output. Enqueues on `raw` (the CUDA stream behind
/// `stream`) through that stream's persistent handle and returns; validation
/// errors are reported eagerly before any cuBLAS call.
pub(crate) fn gemm(
    handles: &CublasHandles,
    out: TensorMut<'_>,
    a: TensorRef<'_>,
    b: TensorRef<'_>,
    raw: sys::CUstream,
    stream: &dyn Stream,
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

    // cuBLAS binds to the calling thread's current context, so pin ours first
    // (matches alloc.rs / vmem.rs).
    handles.ctx.bind_to_thread().map_err(|e| map_driver(OP, e))?;

    // Row-major `out = a·bᵀ` computed as its column-major transpose
    // `outᵀ = b·aᵀ`; see the module header for the ld/op-flag derivation.
    let alpha: f32 = 1.0;
    let beta: f32 = 0.0;
    let m_i = c_int::try_from(m).map_err(|_| KernelError::InvalidArgument {
        op: OP,
        detail: format!("dimension out of range for cuBLAS: m={m}"),
    })?;
    let n_i = c_int::try_from(n).map_err(|_| KernelError::InvalidArgument {
        op: OP,
        detail: format!("dimension out of range for cuBLAS: n={n}"),
    })?;
    let k_i = c_int::try_from(k).map_err(|_| KernelError::InvalidArgument {
        op: OP,
        detail: format!("dimension out of range for cuBLAS: k={k}"),
    })?;

    let slot = handles.slot(OP, raw, stream)?;
    // Held across set-stream + launch, so no other thread reconfigures the
    // handle in between.
    let slot: MutexGuard<'_, Slot> = slot.lock().unwrap_or_else(PoisonError::into_inner);
    let handle = slot.handle;

    // SAFETY: `handle` is this stream's live cuBLAS handle, its workspace
    // bound; `raw` is this backend's live `CUstream` (a raw pointer cuBLAS
    // accepts as `cudaStream_t`); the device pointers are valid device
    // addresses of the validated operands, whose extents match the m/n/k
    // passed.
    let launch = unsafe {
        cublas::set_stream(handle, raw as cublas_sys::cudaStream_t)
            .and_then(|()| {
                cublas::gemm_ex(
                    handle,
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
            })
    };

    check_cublas(OP, launch)
}
