//! Raw device memory allocation.
//!
//! This layer intentionally offers only `allocate`/`deallocate`. Pooling,
//! arenas, defragmentation and the KV-cache block allocator all live in the
//! engine: they are policy, they need to be observable and tunable per
//! deployment, and duplicating them per backend would guarantee they diverge.

use core::marker::PhantomData;

use crate::device::DeviceId;
use crate::error::Result;
use crate::tensor::DevicePtr;

/// Which memory pool an allocation comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MemoryKind {
    /// Device-local memory. Not host-addressable in general.
    Device,
    /// Page-locked host memory: host-addressable and DMA-capable, so transfers
    /// to and from it can overlap with compute.
    HostPinned,
    /// Ordinary host memory. Transfers from it are synchronous on most backends.
    HostPageable,
    /// Memory addressable by both host and device, migrated on demand.
    Unified,
}

/// A live allocation returned by a [`DeviceAllocator`].
///
/// Plain data with no `Drop`: the engine's pool decides when memory is
/// released, and an implicit free here would fight with it. Leaking one leaks
/// device memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Allocation {
    /// Base of the allocation.
    pub ptr: DevicePtr,
    /// Usable size in bytes. May exceed the requested size after rounding.
    pub size: usize,
    /// Alignment the base is guaranteed to satisfy.
    pub align: usize,
    /// Pool the memory came from.
    pub kind: MemoryKind,
    /// Device the memory belongs to.
    pub device: DeviceId,
}

/// A snapshot of device memory occupancy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryInfo {
    /// Bytes still allocatable, as reported by the driver.
    pub available: u64,
    /// Total device memory.
    pub total: u64,
    /// Bytes currently handed out by this allocator, excluding other processes.
    pub allocated_by_us: u64,
}

/// Borrowed scratch memory lent to an operation for the duration of one launch.
///
/// Operations that need temporaries (split-K reductions, attention partials,
/// sort buffers) never allocate: they receive a workspace and fail with
/// [`KernelError::WorkspaceTooSmall`](crate::KernelError::WorkspaceTooSmall) if
/// it is short. That keeps the engine's peak memory a static, plannable number
/// instead of something that depends on which kernel variant got picked.
///
/// A zero-sized workspace is valid and is what most operations receive.
#[derive(Debug, Clone, Copy)]
pub struct Workspace<'a> {
    /// Base of the scratch region, or an arbitrary value when `size` is zero.
    pub ptr: DevicePtr,
    /// Number of bytes available.
    pub size: usize,
    /// Ties the workspace to the lifetime of the owning allocation.
    pub lifetime: PhantomData<&'a mut u8>,
}

/// Allocates and releases raw memory on one device.
pub trait DeviceAllocator: Send + Sync {
    /// Device this allocator serves.
    fn device(&self) -> DeviceId;

    /// Reserves `size` bytes with at least `align` alignment.
    ///
    /// Returns [`KernelError::OutOfMemory`](crate::KernelError::OutOfMemory)
    /// rather than aborting, so the engine can shed requests or evict KV blocks
    /// and retry.
    fn allocate(&self, size: usize, align: usize, kind: MemoryKind) -> Result<Allocation>;

    /// Releases an allocation.
    ///
    /// # Safety
    ///
    /// `alloc` must have come from this allocator, must not have been released
    /// already, and no enqueued-but-unfinished stream operation may still refer
    /// to its memory.
    unsafe fn deallocate(&self, alloc: Allocation) -> Result<()>;

    /// Smallest alignment that keeps loads on this device fully coalesced and
    /// legal for its widest vector instruction.
    fn preferred_alignment(&self) -> usize;

    /// Granularity allocations are rounded up to, which the engine's pool
    /// mirrors to avoid internal fragmentation.
    fn allocation_granularity(&self, kind: MemoryKind) -> usize;

    /// Current occupancy.
    fn memory_info(&self) -> Result<MemoryInfo>;
}
