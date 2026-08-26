//! Heap allocation behind the `DevicePtr` contract.
//!
//! The CPU is pointer-addressable, so `DevicePtr::base` carries the virtual
//! address directly and `byte_offset` starts at zero (`tensor.rs` docs).

use hal_api::device::DeviceId;
use hal_api::error::{KernelError, Result};
use hal_api::memory::{Allocation, DeviceAllocator, MemoryInfo, MemoryKind};
use hal_api::tensor::DevicePtr;

pub(crate) struct CpuAllocator {
    device: DeviceId,
}

impl CpuAllocator {
    pub(crate) fn new(device: DeviceId) -> Self {
        Self { device }
    }
}

impl DeviceAllocator for CpuAllocator {
    fn device(&self) -> DeviceId {
        self.device
    }

    fn allocate(&self, size: usize, align: usize, kind: MemoryKind) -> Result<Allocation> {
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

    unsafe fn deallocate(&self, alloc: Allocation) -> Result<()> {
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
}
