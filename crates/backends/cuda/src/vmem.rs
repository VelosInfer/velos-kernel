//! CUDA virtual memory management: reserve address space, back it on demand.
//!
//! Implements [`VirtualMemory`] over the driver's VMM API (`cuMemAddressReserve`
//! / `cuMemCreate` / `cuMemMap` / `cuMemSetAccess`). cudarc has no safe wrapper
//! for these, so this file talks to `sys::` directly and converts through
//! [`check`](crate::error::check) — the same arrangement `stream.rs` already
//! uses for `cuStreamQuery`/`cuLaunchHostFunc`.
//!
//! Availability is a *device* property, not just a driver one:
//! `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` is checked in
//! `context.rs`, and `FeatureSet::virtual_memory` follows it, so the engine
//! never reaches this file on hardware that cannot do it.

use std::sync::Arc;

use cudarc::driver::{CudaContext, result, sys};
use hal_api::device::DeviceId;
use hal_api::error::{KernelError, Result};
use hal_api::memory::{PhysicalBlock, VirtualMemory, VirtualRange};
use hal_api::tensor::DevicePtr;

use crate::error::{check, map_driver};

pub(crate) struct CudaVirtualMemory {
    device: DeviceId,
    /// Kept so raw driver calls run against the right primary context: they act
    /// on the calling thread's current context, so we bind first.
    ctx: Arc<CudaContext>,
    cu_device: sys::CUdevice,
    granularity: usize,
}

/// The allocation shape every handle in here is created with: plain pinned
/// device memory on `cu_device`, no exportable OS handle.
fn allocation_prop(cu_device: sys::CUdevice) -> sys::CUmemAllocationProp {
    // SAFETY: `CUmemAllocationProp` is a plain C struct whose reserved fields
    // the driver requires to be zero.
    let mut prop: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
    prop.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = cu_device;
    prop
}

impl CudaVirtualMemory {
    pub(crate) fn new(
        device: DeviceId,
        ctx: Arc<CudaContext>,
        cu_device: sys::CUdevice,
    ) -> Result<Self> {
        const OP: &str = "virtual_memory";
        ctx.bind_to_thread().map_err(|e| map_driver(OP, e))?;
        let prop = allocation_prop(cu_device);
        let mut granularity: usize = 0;
        // MINIMUM, not RECOMMENDED: this value is the contract ("every size and
        // offset must be a multiple of it"), and reporting the larger
        // recommended figure would forbid mappings the driver accepts.
        check(OP, unsafe {
            sys::cuMemGetAllocationGranularity(
                &mut granularity,
                &prop,
                sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            )
        })?;
        Ok(Self {
            device,
            ctx,
            cu_device,
            granularity: granularity.max(1),
        })
    }

    fn bind(&self, op: &'static str) -> Result<()> {
        self.ctx.bind_to_thread().map_err(|e| map_driver(op, e))
    }

    /// Rejects a size or offset the driver would refuse, with a message that
    /// names the granularity instead of surfacing a bare `INVALID_VALUE`.
    fn check_granular(&self, op: &'static str, what: &str, value: usize) -> Result<()> {
        if value % self.granularity == 0 {
            Ok(())
        } else {
            Err(KernelError::InvalidArgument {
                op,
                detail: format!(
                    "{what} {value} is not a multiple of the {}-byte vmm granularity",
                    self.granularity
                ),
            })
        }
    }
}

impl VirtualMemory for CudaVirtualMemory {
    fn device(&self) -> DeviceId {
        self.device
    }

    fn granularity(&self) -> usize {
        self.granularity
    }

    fn reserve(&self, size: usize, align: usize) -> Result<VirtualRange> {
        const OP: &str = "vmm.reserve";
        self.check_granular(OP, "size", size)?;
        self.bind(OP)?;
        let mut base: sys::CUdeviceptr = 0;
        // `addr = 0` lets the driver pick the range; reserving costs no device
        // memory, only address space.
        check(OP, unsafe {
            sys::cuMemAddressReserve(&mut base, size, align, 0, 0)
        })?;
        Ok(VirtualRange {
            ptr: DevicePtr {
                base,
                byte_offset: 0,
            },
            size,
            device: self.device,
        })
    }

    unsafe fn release(&self, range: VirtualRange) -> Result<()> {
        const OP: &str = "vmm.release";
        self.bind(OP)?;
        // SAFETY: by the trait's contract `range` came from `reserve` and is
        // fully unmapped.
        check(OP, unsafe {
            sys::cuMemAddressFree(range.ptr.base, range.size)
        })
    }

    fn allocate_physical(&self, size: usize) -> Result<PhysicalBlock> {
        const OP: &str = "vmm.allocate_physical";
        self.check_granular(OP, "size", size)?;
        self.bind(OP)?;
        let prop = allocation_prop(self.cu_device);
        let mut handle: sys::CUmemGenericAllocationHandle = 0;
        let status = unsafe { sys::cuMemCreate(&mut handle, size, &prop, 0) };
        // The trait promises OOM as a recoverable error so the engine can evict
        // KV blocks and retry, rather than a generic driver failure.
        if status == sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY {
            let (available, _total) = result::mem_get_info().unwrap_or((0, 0));
            return Err(KernelError::OutOfMemory {
                device: self.device,
                requested: size,
                available,
            });
        }
        check(OP, status)?;
        Ok(PhysicalBlock {
            handle,
            size,
            device: self.device,
        })
    }

    unsafe fn free_physical(&self, block: PhysicalBlock) -> Result<()> {
        const OP: &str = "vmm.free_physical";
        self.bind(OP)?;
        // SAFETY: by the trait's contract `block` came from
        // `allocate_physical` and is no longer mapped anywhere.
        check(OP, unsafe { sys::cuMemRelease(block.handle) })
    }

    unsafe fn map(&self, range: VirtualRange, offset: usize, block: PhysicalBlock) -> Result<()> {
        const OP: &str = "vmm.map";
        self.check_granular(OP, "offset", offset)?;
        if offset + block.size > range.size {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!(
                    "mapping {} bytes at offset {offset} overruns the {}-byte reservation",
                    block.size, range.size
                ),
            });
        }
        self.bind(OP)?;
        let addr = range.ptr.base + offset as sys::CUdeviceptr;
        // SAFETY: caller guarantees the target pages are not already mapped.
        check(OP, unsafe {
            sys::cuMemMap(addr, block.size, 0, block.handle, 0)
        })?;
        // A mapping without access rights is unusable and would fail as an
        // illegal address at launch time, so the grant happens here (see the
        // trait docs). Roll the mapping back if it fails, to leave the range in
        // the state the caller passed it in.
        let desc = sys::CUmemAccessDesc {
            location: sys::CUmemLocation {
                type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
                id: self.cu_device,
            },
            flags: sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        if let Err(e) = check(OP, unsafe {
            sys::cuMemSetAccess(addr, block.size, &desc, 1)
        }) {
            let _ = unsafe { sys::cuMemUnmap(addr, block.size) };
            return Err(e);
        }
        Ok(())
    }

    unsafe fn unmap(&self, range: VirtualRange, offset: usize, size: usize) -> Result<()> {
        const OP: &str = "vmm.unmap";
        self.check_granular(OP, "offset", offset)?;
        self.check_granular(OP, "size", size)?;
        self.bind(OP)?;
        // SAFETY: caller guarantees the region is mapped and that no enqueued
        // work still reads it.
        check(OP, unsafe {
            sys::cuMemUnmap(range.ptr.base + offset as sys::CUdeviceptr, size)
        })
    }
}
