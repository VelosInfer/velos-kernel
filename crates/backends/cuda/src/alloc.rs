//! Raw device/pinned memory behind the `DevicePtr` contract.
//!
//! **Deliberately bypasses cudarc's `CudaSlice`.** The interface's
//! [`Allocation`] is plain data with no `Drop`: the engine's pool owns the
//! lifetime and frees through [`DeviceAllocator::deallocate`]
//! (`memory.rs`). cudarc's typed `CudaSlice<T>` is RAII and would free
//! itself, fighting that pool. So this allocator talks to the lowest, most
//! stable layer — `cudarc::driver::result` (a thin safe wrapper over
//! `cuMemAlloc`/`cuMemFree`/`cuMemGetInfo`) — and hands the raw `CUdeviceptr`
//! straight into `DevicePtr::base` (CUDA is pointer-addressable, so
//! `byte_offset` starts at zero, per `tensor.rs`).

use std::sync::Arc;

use cudarc::driver::{CudaContext, result, sys};
use hal_api::device::DeviceId;
use hal_api::error::{KernelError, Result};
use hal_api::memory::{Allocation, DeviceAllocator, MemoryInfo, MemoryKind};
use hal_api::tensor::DevicePtr;

use crate::error::{check, map_driver};

/// cuMemAlloc guarantees at least this alignment (texture/base alignment).
const CUDA_BASE_ALIGN: usize = 256;

pub(crate) struct CudaAllocator {
    device: DeviceId,
    /// Kept so raw `result::*` calls run against the right primary context:
    /// they act on the calling thread's current context, so we bind first.
    ctx: Arc<CudaContext>,
}

impl CudaAllocator {
    pub(crate) fn new(device: DeviceId, ctx: Arc<CudaContext>) -> Self {
        Self { device, ctx }
    }

    /// Makes this context current on the calling thread before a raw driver
    /// call. The engine may allocate from any worker thread, so we never
    /// assume the context is already bound.
    fn bind(&self, op: &'static str) -> Result<()> {
        self.ctx.bind_to_thread().map_err(|e| map_driver(op, e))
    }
}

impl DeviceAllocator for CudaAllocator {
    fn device(&self) -> DeviceId {
        self.device
    }

    fn allocate(&self, size: usize, align: usize, kind: MemoryKind) -> Result<Allocation> {
        const OP: &str = "allocate";
        // cuMemAlloc only promises 256-byte alignment. Anything stricter would
        // need over-allocate-and-align; the engine's pool asks for
        // `preferred_alignment` (256), so reject the rare stricter request
        // loudly rather than hand back memory that violates the contract.
        if align > CUDA_BASE_ALIGN {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!("cuda allocator guarantees {CUDA_BASE_ALIGN}-byte alignment, {align} requested"),
            });
        }
        self.bind(OP)?;
        let bytes = size.max(1);
        let base: u64 = match kind {
            MemoryKind::Device => {
                // SAFETY: returns a fresh device pointer we own until free.
                unsafe { result::malloc_sync(bytes) }.map_err(|e| map_driver(OP, e))?
            }
            MemoryKind::HostPinned => {
                // Page-locked, DMA-capable host memory mapped into the device UVA
                // address space so kernels can gather directly (e.g. offloaded PLE).
                let ptr = unsafe {
                    result::malloc_host(
                        bytes,
                        sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP,
                    )
                }
                .map_err(|e| map_driver(OP, e))?;
                let mut dptr: sys::CUdeviceptr = 0;
                if let Err(err) = check(OP, unsafe {
                    sys::cuMemHostGetDevicePointer_v2(&mut dptr, ptr, 0)
                }) {
                    let _ = unsafe { result::free_host(ptr) };
                    return Err(err);
                }
                if dptr as u64 != ptr as u64 {
                    let _ = unsafe { result::free_host(ptr) };
                    return Err(KernelError::UnsupportedConfig {
                        op: OP,
                        detail: format!(
                            "host-pinned allocation is not UVA-identical (host={:#x}, device={:#x})",
                            ptr as u64, dptr as u64
                        ),
                    });
                }
                ptr as u64
            }
            // `MemoryKind` is non-exhaustive; anything we do not explicitly
            // back (pageable, unified, future kinds) is rejected honestly.
            _ => {
                return Err(KernelError::UnsupportedConfig {
                    op: OP,
                    detail: format!("{kind:?} allocation is not offered by this backend yet"),
                });
            }
        };
        Ok(Allocation {
            ptr: DevicePtr { base, byte_offset: 0 },
            size: bytes,
            align: CUDA_BASE_ALIGN,
            kind,
            device: self.device,
        })
    }

    unsafe fn deallocate(&self, alloc: Allocation) -> Result<()> {
        const OP: &str = "deallocate";
        self.bind(OP)?;
        match alloc.kind {
            MemoryKind::Device => {
                // SAFETY: `alloc` came from `allocate` above and, by the
                // trait's contract, is neither freed already nor still
                // referenced by in-flight stream work.
                unsafe { result::free_sync(alloc.ptr.base as sys::CUdeviceptr) }
                    .map_err(|e| map_driver(OP, e))?;
            }
            MemoryKind::HostPinned => {
                unsafe { result::free_host(alloc.ptr.base as *mut _) }
                    .map_err(|e| map_driver(OP, e))?;
            }
            // Never handed out by `allocate`, so never freed here.
            _ => {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: format!("{:?} allocation did not originate from this backend", alloc.kind),
                });
            }
        }
        Ok(())
    }

    unsafe fn register_host_memory(&self, ptr: *mut u8, size: usize) -> Result<DevicePtr> {
        const OP: &str = "register_host_memory";
        if ptr.is_null() || size == 0 {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!(
                    "host memory range must be non-null and non-empty (ptr={ptr:p}, size={size})"
                ),
            });
        }
        self.bind(OP)?;
        // SAFETY: caller guarantees `[ptr, ptr + size)` is valid, OS-page-aligned
        // host memory kept mapped until `unregister_host_memory` succeeds.
        check(OP, unsafe {
            sys::cuMemHostRegister_v2(
                ptr.cast(),
                size,
                sys::CU_MEMHOSTREGISTER_PORTABLE | sys::CU_MEMHOSTREGISTER_DEVICEMAP,
            )
        })?;
        let mut dptr: sys::CUdeviceptr = 0;
        if let Err(err) = check(OP, unsafe {
            sys::cuMemHostGetDevicePointer_v2(&mut dptr, ptr.cast(), 0)
        }) {
            let _ = unsafe { sys::cuMemHostUnregister(ptr.cast()) };
            return Err(err);
        }
        if dptr as u64 != ptr as u64 {
            let _ = unsafe { sys::cuMemHostUnregister(ptr.cast()) };
            return Err(KernelError::UnsupportedConfig {
                op: OP,
                detail: format!(
                    "registered host memory is not UVA-identical (host={:#x}, device={:#x})",
                    ptr as u64, dptr as u64
                ),
            });
        }
        Ok(DevicePtr { base: ptr as u64, byte_offset: 0 })
    }

    unsafe fn unregister_host_memory(&self, ptr: *mut u8) -> Result<()> {
        const OP: &str = "unregister_host_memory";
        if ptr.is_null() {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: "host memory pointer must be non-null".into(),
            });
        }
        self.bind(OP)?;
        // SAFETY: caller guarantees `ptr` was registered with this allocator and
        // no in-flight stream operation still references it.
        check(OP, unsafe { sys::cuMemHostUnregister(ptr.cast()) })
    }

    fn preferred_alignment(&self) -> usize {
        CUDA_BASE_ALIGN
    }

    fn allocation_granularity(&self, _kind: MemoryKind) -> usize {
        // Driver rounds device allocations up internally; 512 is a safe mirror
        // for the engine's pool to avoid internal fragmentation.
        512
    }

    fn memory_info(&self) -> Result<MemoryInfo> {
        const OP: &str = "memory_info";
        self.bind(OP)?;
        // (free, total) as reported by the driver for the current context.
        let (available, total) = result::mem_get_info().map_err(|e| map_driver(OP, e))?;
        Ok(MemoryInfo {
            available: available as u64,
            total: total as u64,
            // The driver reports device-wide free/total, not our own tally;
            // per-allocator accounting belongs to the engine's pool.
            allocated_by_us: 0,
        })
    }
}
