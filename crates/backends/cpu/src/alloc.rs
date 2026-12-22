//! Host allocation behind the `DevicePtr` contract.
//!
//! The CPU is pointer-addressable, so `DevicePtr::base` carries the virtual
//! address directly and `byte_offset` starts at zero (`tensor.rs` docs).
//!
//! `MemoryKind::Device` is backed by a named shared-memory block (`shm.rs`) so
//! another process can map it through `IpcMemory`; it is page-aligned and
//! zero-filled. Every other kind is ordinary heap memory.

use hal_api::device::DeviceId;
use hal_api::error::{KernelError, Result};
use hal_api::memory::{Allocation, DeviceAllocator, MemoryInfo, MemoryKind};
use hal_api::tensor::DevicePtr;

use crate::shm;

pub(crate) struct CpuAllocator {
    device: DeviceId,
}

impl CpuAllocator {
    pub(crate) fn new(device: DeviceId) -> Self {
        Self { device }
    }

    /// Ordinary heap allocation, whatever the `kind`. For memory no other
    /// process can map and that must not occupy shared memory, e.g. a virtual
    /// memory slab (`vmem.rs`); `deallocate` frees it like any other.
    pub(crate) fn allocate_heap(
        &self,
        size: usize,
        align: usize,
        kind: MemoryKind,
    ) -> Result<Allocation> {
        let layout = std::alloc::Layout::from_size_align(size.max(1), align.max(1)).map_err(
            |e| KernelError::InvalidArgument {
                op: "allocate",
                detail: e.to_string(),
            },
        )?;
        let ptr = unsafe { std::alloc::alloc(layout) };
        if ptr.is_null() {
            return Err(KernelError::OutOfMemory {
                device: self.device,
                requested: size,
                available: 0,
            });
        }
        Ok(Allocation {
            ptr: DevicePtr {
                base: ptr as u64,
                byte_offset: 0,
            },
            size: layout.size(),
            align: layout.align(),
            kind,
            device: self.device,
        })
    }
}

impl DeviceAllocator for CpuAllocator {
    fn device(&self) -> DeviceId {
        self.device
    }

    fn allocate(&self, size: usize, align: usize, kind: MemoryKind) -> Result<Allocation> {
        if kind != MemoryKind::Device {
            return self.allocate_heap(size, align, kind);
        }
        let align = align.max(1);
        let base = shm::create(self.device, size, align)?;
        Ok(Allocation {
            ptr: DevicePtr {
                base,
                byte_offset: 0,
            },
            size: size.max(1),
            align,
            kind,
            device: self.device,
        })
    }

    unsafe fn deallocate(&self, alloc: Allocation) -> Result<()> {
        // SAFETY: the caller guarantees the allocation is dead (trait contract).
        if unsafe { shm::destroy(alloc.ptr.base) }? {
            return Ok(());
        }
        let layout = std::alloc::Layout::from_size_align(alloc.size, alloc.align)
            .expect("allocation carries a valid layout");
        unsafe { std::alloc::dealloc(alloc.ptr.base as *mut u8, layout) };
        Ok(())
    }

    fn preferred_alignment(&self) -> usize {
        64 // cache line
    }

    fn allocation_granularity(&self, _kind: MemoryKind) -> usize {
        1
    }

    fn memory_info(&self) -> Result<MemoryInfo> {
        // Host memory is not tracked by this backend; report "unknown/plenty".
        Ok(MemoryInfo {
            available: u64::MAX,
            total: u64::MAX,
            allocated_by_us: 0,
        })
    }

    unsafe fn register_host_memory(&self, ptr: *mut u8, size: usize) -> Result<DevicePtr> {
        if ptr.is_null() {
            return Err(KernelError::InvalidArgument {
                op: "register_host_memory",
                detail: "host pointer must not be null".into(),
            });
        }
        if size == 0 {
            return Err(KernelError::InvalidArgument {
                op: "register_host_memory",
                detail: "host memory size must be > 0".into(),
            });
        }
        Ok(DevicePtr {
            base: ptr as u64,
            byte_offset: 0,
        })
    }

    unsafe fn unregister_host_memory(&self, ptr: *mut u8) -> Result<()> {
        if ptr.is_null() {
            return Err(KernelError::InvalidArgument {
                op: "unregister_host_memory",
                detail: "host pointer must not be null".into(),
            });
        }
        Ok(())
    }
}
