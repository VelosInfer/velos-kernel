//! Rust side of the NCCL FFI — the collective library that backs the
//! [`Collective`](hal_api::device::OpGroup::Collective) op group.
//!
//! Compiled only under the `nccl` feature, which is exactly when `build.rs`
//! links `libnccl.so.2`. NCCL exposes a plain C ABI, so unlike the attention /
//! norm kernels there is no `.cu` shim to compile offline — these are direct
//! `extern "C"` declarations against the shared library.
//!
//! # Ownership
//!
//! velos-kernel owns the communicator lifecycle (see
//! [`hal_api::ops::collective`]): [`CudaCommProvider`] mints a [`CommId`] and
//! joins a rank to the group, handing back a [`CudaCommunicator`] that destroys
//! its `ncclComm_t` on drop. One communicator belongs to one rank on one
//! device; the engine threads it into each [`all_reduce`] launch.

use core::any::Any;
use core::ffi::{c_char, c_void};
use std::ffi::CStr;
use std::sync::Arc;

use cudarc::driver::{sys, CudaContext};
use hal_api::dtype::DType;
use hal_api::error::{KernelError, Result};
use hal_api::ops::collective::{CommId, CommProvider, Communicator, ReduceOp};
use hal_api::tensor::DevicePtr;

use crate::error::map_driver;

/// Opaque `ncclComm_t` (`struct ncclComm*`).
type NcclComm = *mut c_void;

/// Mirrors `ncclUniqueId` (`nccl.h`: `struct { char internal[128]; }`), passed
/// by value into `ncclCommInitRank`. `#[repr(C)]` so the 128-byte struct is
/// laid out and passed exactly as the C ABI expects.
#[repr(C)]
#[derive(Clone, Copy)]
struct NcclUniqueId {
    internal: [c_char; 128],
}

unsafe extern "C" {
    fn ncclGetUniqueId(unique_id: *mut NcclUniqueId) -> i32;
    fn ncclCommInitRank(comm: *mut NcclComm, nranks: i32, comm_id: NcclUniqueId, rank: i32) -> i32;
    fn ncclAllReduce(
        sendbuff: *const c_void,
        recvbuff: *mut c_void,
        count: usize,
        datatype: i32,
        op: i32,
        comm: NcclComm,
        stream: *mut c_void,
    ) -> i32;
    fn ncclCommDestroy(comm: NcclComm) -> i32;
    fn ncclGetErrorString(result: i32) -> *const c_char;
}

/// Absolute device address behind a [`DevicePtr`] (this backend stores raw
/// addresses in `base`; mirrors `flashinfer::addr`).
fn addr(p: DevicePtr) -> u64 {
    p.base + p.byte_offset as u64
}

/// Maps `ncclResult_t` onto a [`KernelError`]. `0` is `ncclSuccess`; any other
/// value is turned into a [`KernelError::Driver`] carrying NCCL's own message.
fn check_nccl(op: &'static str, status: i32) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    // SAFETY: ncclGetErrorString returns a static NUL-terminated string for any
    // ncclResult_t value.
    let message = unsafe { CStr::from_ptr(ncclGetErrorString(status)) }
        .to_string_lossy()
        .into_owned();
    Err(KernelError::Driver {
        op,
        code: status as i64,
        message,
    })
}

/// Maps a storage dtype to NCCL's `ncclDataType_t`, or `None` when NCCL has no
/// matching type for it (the collective then reports `UnsupportedConfig`).
fn dtype_code(dtype: DType) -> Option<i32> {
    match dtype {
        DType::F32 => Some(7),  // ncclFloat32
        DType::F16 => Some(6),  // ncclFloat16
        DType::Bf16 => Some(9), // ncclBfloat16
        DType::F64 => Some(8),  // ncclFloat64
        _ => None,
    }
}

/// Maps [`ReduceOp`] onto NCCL's `ncclRedOp_t`.
fn redop_code(op: ReduceOp) -> i32 {
    match op {
        ReduceOp::Sum => 0,
        ReduceOp::Prod => 1,
        ReduceOp::Max => 2,
        ReduceOp::Min => 3,
    }
}

/// A live NCCL communicator: one rank's membership in a tensor-parallel group.
pub(crate) struct CudaCommunicator {
    comm: NcclComm,
    rank: i32,
    world_size: i32,
}

// A communicator is a raw handle bound to one rank; NCCL requires callers to
// serialise operations on a single communicator, which the engine does by
// threading it through one rank's launches. The handle itself is safe to move
// and share across threads.
unsafe impl Send for CudaCommunicator {}
unsafe impl Sync for CudaCommunicator {}

impl Communicator for CudaCommunicator {
    fn rank(&self) -> i32 {
        self.rank
    }

    fn world_size(&self) -> i32 {
        self.world_size
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for CudaCommunicator {
    fn drop(&mut self) {
        // Best effort: a destroy error at teardown has nowhere useful to go.
        // SAFETY: `comm` was returned by ncclCommInitRank and not yet destroyed.
        unsafe {
            let _ = ncclCommDestroy(self.comm);
        }
    }
}

/// Mints and joins communicators for one device context.
///
/// Holds the primary context so [`create_communicator`](CommProvider::create_communicator)
/// can bind this device to the calling thread before `ncclCommInitRank` (which
/// joins the thread's *current* CUDA device).
pub(crate) struct CudaCommProvider {
    ctx: Arc<CudaContext>,
}

impl CudaCommProvider {
    pub(crate) fn new(ctx: Arc<CudaContext>) -> Self {
        Self { ctx }
    }
}

impl CommProvider for CudaCommProvider {
    fn new_comm_id(&self) -> Result<CommId> {
        const OP: &str = "new_comm_id";
        let mut uid = NcclUniqueId { internal: [0; 128] };
        // SAFETY: `uid` is a valid out-param for the 128-byte id.
        let status = unsafe { ncclGetUniqueId(&mut uid) };
        check_nccl(OP, status)?;
        let mut bytes = [0u8; 128];
        for (dst, src) in bytes.iter_mut().zip(uid.internal.iter()) {
            *dst = *src as u8;
        }
        Ok(CommId(bytes))
    }

    fn create_communicator(
        &self,
        world_size: i32,
        rank: i32,
        id: &CommId,
    ) -> Result<Arc<dyn Communicator>> {
        const OP: &str = "create_communicator";
        // ncclCommInitRank joins the *current* CUDA device; bind this context's
        // primary context to the calling thread first.
        self.ctx.bind_to_thread().map_err(|e| map_driver(OP, e))?;

        let mut internal = [0 as c_char; 128];
        for (dst, src) in internal.iter_mut().zip(id.0.iter()) {
            *dst = *src as c_char;
        }
        let comm_id = NcclUniqueId { internal };

        let mut comm: NcclComm = core::ptr::null_mut();
        // SAFETY: `comm` is a valid out-param; `comm_id` is a full 128-byte id.
        // The call rendezvouses with the other ranks and returns once all
        // `world_size` ranks have joined.
        let status = unsafe { ncclCommInitRank(&mut comm, world_size, comm_id, rank) };
        check_nccl(OP, status)?;

        Ok(Arc::new(CudaCommunicator {
            comm,
            rank,
            world_size,
        }))
    }
}

/// Enqueues an all-reduce of `count` elements of `dtype` from `input` into
/// `out` across every rank of `comm`, reduced with `op`. `out` may alias
/// `input` exactly for an in-place reduction.
pub(crate) fn all_reduce(
    op: &'static str,
    comm: &CudaCommunicator,
    out: DevicePtr,
    input: DevicePtr,
    count: usize,
    dtype: DType,
    reduce: ReduceOp,
    stream: sys::CUstream,
) -> Result<()> {
    let Some(code) = dtype_code(dtype) else {
        return Err(KernelError::UnsupportedConfig {
            op,
            detail: format!("{dtype:?} is not a dtype NCCL can reduce (f16/bf16/f32/f64)"),
        });
    };
    // SAFETY: pointers are valid device addresses for `count` elements of
    // `dtype`; `comm.comm` is a live communicator; `stream` is this backend's
    // raw stream (CUstream and cudaStream_t are the same handle).
    let status = unsafe {
        ncclAllReduce(
            addr(input) as *const c_void,
            addr(out) as *mut c_void,
            count,
            code,
            redop_code(reduce),
            comm.comm,
            stream as *mut c_void,
        )
    };
    check_nccl(op, status)
}
