//! Cross-process sharing of device allocations via CUDA legacy IPC.
//!
//! Implements [`IpcMemory`] over `cuIpcGetMemHandle` / `cuIpcOpenMemHandle` /
//! `cuIpcCloseMemHandle`. The handle is the driver's 64 opaque bytes.
//!
//! Scope, deliberately narrow:
//! - Covers `cuMemAlloc` allocations, which is what `CudaAllocator` hands out
//!   for `MemoryKind::Device`. It does **not** cover `cuMemCreate`/VMM memory
//!   (that needs fd/fabric handles, which cannot ride an opaque byte handle).
//! - Exporter and importer must be on the same physical device; the importing
//!   process opens the handle in its own primary context for that device.
//! - Where the platform does not support legacy IPC the driver fails at
//!   `export`, which surfaces as an ordinary driver error.

use std::sync::Arc;

use cudarc::driver::{CudaContext, sys};
use hal_api::device::DeviceId;
use hal_api::error::{KernelError, Result};
use hal_api::memory::{Allocation, ImportedMemory, IpcMemHandle, IpcMemory, IpcScope, MemoryKind};
use hal_api::tensor::DevicePtr;

use crate::error::{check, map_driver};

/// Size of the driver's opaque `CUipcMemHandle`.
const HANDLE_BYTES: usize = 64;

pub(crate) struct CudaIpcMemory {
    device: DeviceId,
    /// Kept so raw driver calls run against the right primary context: they act
    /// on the calling thread's current context, so we bind first.
    ctx: Arc<CudaContext>,
}

impl CudaIpcMemory {
    pub(crate) fn new(device: DeviceId, ctx: Arc<CudaContext>) -> Self {
        Self { device, ctx }
    }

    fn bind(&self, op: &'static str) -> Result<()> {
        self.ctx.bind_to_thread().map_err(|e| map_driver(op, e))
    }
}

impl IpcMemory for CudaIpcMemory {
    fn device(&self) -> DeviceId {
        self.device
    }

    fn scope(&self) -> IpcScope {
        IpcScope::CrossProcess
    }

    fn export(&self, alloc: &Allocation) -> Result<IpcMemHandle> {
        const OP: &str = "ipc_export";
        if alloc.kind != MemoryKind::Device || alloc.device != self.device {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!(
                    "expected a device allocation on {:?}, got {:?} on {:?}",
                    self.device, alloc.kind, alloc.device
                ),
            });
        }
        // The driver exports the whole allocation containing the pointer and
        // the importer gets its *base*, so a sub-range would silently shift
        // every offset the importer computes.
        if alloc.ptr.byte_offset != 0 {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: "export needs the allocation's base (byte_offset == 0)".into(),
            });
        }
        self.bind(OP)?;
        // SAFETY: `CUipcMemHandle` is a plain byte array; the driver fills it.
        let mut handle: sys::CUipcMemHandle = unsafe { std::mem::zeroed() };
        // SAFETY: `alloc.ptr.base` is a live `cuMemAlloc` pointer per the
        // `Allocation` contract.
        check(OP, unsafe {
            sys::cuIpcGetMemHandle(&mut handle, alloc.ptr.base as sys::CUdeviceptr)
        })?;
        // SAFETY: `reserved` is `HANDLE_BYTES` contiguous `c_char`s, initialised
        // by the driver above; `c_char` and `u8` have the same size and every bit
        // pattern is valid for both, so this is a plain byte copy.
        let bytes = unsafe {
            std::slice::from_raw_parts(handle.reserved.as_ptr().cast::<u8>(), HANDLE_BYTES)
        }
        .to_vec();
        Ok(IpcMemHandle(bytes))
    }

    unsafe fn import(&self, handle: &IpcMemHandle) -> Result<ImportedMemory> {
        const OP: &str = "ipc_import";
        if handle.0.len() != HANDLE_BYTES {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!("cuda IPC handle is {HANDLE_BYTES} bytes, got {}", handle.0.len()),
            });
        }
        self.bind(OP)?;
        // SAFETY: plain byte array, filled below.
        let mut raw: sys::CUipcMemHandle = unsafe { std::mem::zeroed() };
        // SAFETY: `reserved` is `HANDLE_BYTES` contiguous `c_char`s that `raw`
        // owns exclusively; `c_char` and `u8` have the same size and every bit
        // pattern is valid for both, so viewing them as bytes is sound. The
        // length check above makes the copy exactly `HANDLE_BYTES` long.
        unsafe {
            std::slice::from_raw_parts_mut(raw.reserved.as_mut_ptr().cast::<u8>(), HANDLE_BYTES)
        }
        .copy_from_slice(&handle.0);
        let mut dptr: sys::CUdeviceptr = 0;
        // LAZY_ENABLE_PEER_ACCESS: peers this process has enabled access to can
        // touch the mapping without an explicit per-peer call.
        // SAFETY: `raw` is a handle produced by `cuIpcGetMemHandle` per this
        // method's contract.
        check(OP, unsafe {
            sys::cuIpcOpenMemHandle_v2(
                &mut dptr,
                raw,
                sys::CUipcMem_flags::CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS as std::ffi::c_uint,
            )
        })?;
        Ok(ImportedMemory { ptr: DevicePtr { base: dptr as u64, byte_offset: 0 }, device: self.device })
    }

    unsafe fn close(&self, mapping: ImportedMemory) -> Result<()> {
        const OP: &str = "ipc_close";
        self.bind(OP)?;
        // SAFETY: `mapping` came from `cuIpcOpenMemHandle` above (contract).
        check(OP, unsafe { sys::cuIpcCloseMemHandle(mapping.ptr.base as sys::CUdeviceptr) })
    }
}
