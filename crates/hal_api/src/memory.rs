//! Raw device memory allocation.
//!
//! This layer intentionally offers only `allocate`/`deallocate`. Pooling,
//! arenas, defragmentation and the KV-cache block allocator all live in the
//! engine: they are policy, they need to be observable and tunable per
//! deployment, and duplicating them per backend would guarantee they diverge.

use core::marker::PhantomData;

use crate::device::DeviceId;
use crate::error::{KernelError, Result};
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

    /// Pins an existing host memory mapping `[ptr, ptr + size)` and maps it into
    /// this device's address space for zero-copy kernel access (e.g. CUDA
    /// `cuMemHostRegister` with `PORTABLE | DEVICEMAP`). Returns the
    /// device-addressable pointer (equal to `ptr` under UVA).
    ///
    /// # Safety
    /// `ptr` must point to `size` bytes of valid, OS-page-aligned host memory
    /// (`size` a multiple of OS page size) that remains mapped until
    /// [`unregister_host_memory`](Self::unregister_host_memory) succeeds.
    unsafe fn register_host_memory(&self, _ptr: *mut u8, _size: usize) -> Result<DevicePtr> {
        Err(KernelError::Unsupported {
            op: "register_host_memory",
            backend: "default",
        })
    }

    /// Reverses [`register_host_memory`](Self::register_host_memory).
    ///
    /// # Safety
    /// `ptr` must have been registered with this allocator and no in-flight
    /// stream operation may still access it.
    unsafe fn unregister_host_memory(&self, _ptr: *mut u8) -> Result<()> {
        Err(KernelError::Unsupported {
            op: "unregister_host_memory",
            backend: "default",
        })
    }
}

/// A reserved range of device virtual addresses with nothing behind it yet.
///
/// Plain data with no `Drop`, for the same reason as [`Allocation`]: the engine
/// decides when the reservation goes away. Leaking one leaks address space,
/// which is cheap — leaking a [`PhysicalBlock`] leaks memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VirtualRange {
    /// Base of the reserved range.
    pub ptr: DevicePtr,
    /// Size of the reservation in bytes.
    pub size: usize,
    /// Device whose address space this range belongs to.
    pub device: DeviceId,
}

/// One unit of physical device memory, mappable into a [`VirtualRange`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicalBlock {
    /// Backend-opaque handle; meaningless outside the [`VirtualMemory`] that
    /// produced it.
    pub handle: u64,
    /// Size in bytes. Always a multiple of [`VirtualMemory::granularity`].
    pub size: usize,
    /// Device the memory lives on.
    pub device: DeviceId,
}

/// Reserving address space separately from backing it with memory.
///
/// Offered only when [`FeatureSet::virtual_memory`](crate::device::FeatureSet::virtual_memory)
/// is set, via [`DeviceContext::virtual_memory`](crate::backend::DeviceContext::virtual_memory).
///
/// The reason this exists as its own trait rather than as another
/// [`MemoryKind`] is that it inverts who owns the address: with
/// [`DeviceAllocator::allocate`] the driver picks an address and the size is
/// fixed forever; here the engine reserves the worst-case range once and then
/// commits physical pages into it as load arrives. That is what makes a KV
/// cache growable **without moving anything** — tensor addresses stay put, so
/// captured graphs stay valid and no pointer fix-up pass is needed — and it is
/// also why the physical footprint no longer has to be sized for the worst case
/// at start-up.
///
/// Everything that changes a mapping is `unsafe`: the driver will happily
/// unmap pages that enqueued-but-unfinished work still reads.
pub trait VirtualMemory: Send + Sync {
    /// Device this operates on.
    fn device(&self) -> DeviceId;

    /// Unit every size and offset in this trait must be a multiple of.
    ///
    /// Typically far coarser than [`DeviceAllocator::allocation_granularity`]
    /// (megabytes, not bytes), because it is a page-table granularity. The
    /// engine sizes its KV blocks from this.
    fn granularity(&self) -> usize;

    /// Reserves `size` bytes of address space, aligned to `align`.
    ///
    /// Reserving costs no device memory, so the engine may reserve far more
    /// than the device has.
    fn reserve(&self, size: usize, align: usize) -> Result<VirtualRange>;

    /// Returns a reservation to the driver.
    ///
    /// # Safety
    ///
    /// `range` must come from this instance and must be fully unmapped.
    unsafe fn release(&self, range: VirtualRange) -> Result<()>;

    /// Allocates `size` bytes of physical memory, not yet visible at any
    /// address.
    ///
    /// Returns [`KernelError::OutOfMemory`](crate::KernelError::OutOfMemory)
    /// rather than aborting, so the engine can evict KV blocks and retry.
    fn allocate_physical(&self, size: usize) -> Result<PhysicalBlock>;

    /// Releases physical memory.
    ///
    /// # Safety
    ///
    /// `block` must come from this instance and must no longer be mapped
    /// anywhere.
    unsafe fn free_physical(&self, block: PhysicalBlock) -> Result<()>;

    /// Maps `block` at `range.ptr + offset` and grants the device read/write
    /// access to it, after which the range is usable as ordinary device memory.
    ///
    /// Access is granted here rather than in a separate call because a mapping
    /// without it is unusable, and forgetting the second step fails as an
    /// illegal address at launch time instead of here.
    ///
    /// # Safety
    ///
    /// `offset` and `block.size` must be multiples of [`Self::granularity`],
    /// `offset + block.size` must fit inside `range`, and the target pages must
    /// not already be mapped.
    unsafe fn map(&self, range: VirtualRange, offset: usize, block: PhysicalBlock) -> Result<()>;

    /// Unmaps `size` bytes at `range.ptr + offset`, leaving the address space
    /// reserved and the physical memory allocated.
    ///
    /// # Safety
    ///
    /// The region must be currently mapped, and no enqueued-but-unfinished
    /// work may still access it — normally established by waiting on an
    /// [`Event`](crate::stream::Event).
    unsafe fn unmap(&self, range: VirtualRange, offset: usize, size: usize) -> Result<()>;
}

/// Opaque, backend-defined token that lets another process map an allocation
/// exported with [`IpcMemory::export`] (e.g. the 64 bytes of a CUDA IPC handle).
///
/// Plain bytes on purpose: the owner can ship it over any channel (a socket, a
/// file) without the transport knowing the backend. It carries neither a size
/// nor a device; the exporter conveys the size out of band.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IpcMemHandle(pub Vec<u8>);

/// An allocation of another process, mapped into this one by
/// [`IpcMemory::import`].
///
/// Plain data with no `Drop`, like [`Allocation`]: the importer decides when the
/// mapping goes away, via [`IpcMemory::close`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImportedMemory {
    /// Address of the mapping **in this process**. Generally different from the
    /// exporter's address, so never exchange raw pointers between processes.
    pub ptr: DevicePtr,
    /// Device the mapping lives on.
    pub device: DeviceId,
}

/// How far an [`IpcMemory`] handle reaches.
///
/// A caller that decides how to launch workers (separate processes vs threads
/// of one process) reads this instead of naming a backend: a handle that cannot
/// leave the process must not be paired with a worker in another process.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum IpcScope {
    /// Handles can be imported by other processes on the same machine (the
    /// driver's IPC, e.g. CUDA legacy IPC).
    CrossProcess,
    /// Handles work only among threads of the exporting process. The contract
    /// is honoured for protocol testing on hosts with no such driver support;
    /// a handle from another process is refused.
    InProcess,
}

/// Sharing device allocations between processes.
///
/// Offered only when [`FeatureSet::ipc_memory`](crate::device::FeatureSet::ipc_memory)
/// is set, via [`DeviceContext::ipc_memory`](crate::backend::DeviceContext::ipc_memory).
///
/// This is what lets a long-lived process (a weight daemon) own device memory
/// while short-lived ones (engine workers) borrow it: the owner keeps the
/// allocation alive across a worker's restart, and the new worker maps it again
/// instead of reloading. The owner allocates through [`DeviceAllocator`] as
/// usual and exports the result; importers map it and address it by
/// `ptr + offset`.
///
/// Lifetime is the owner's: an import is valid only while the owner keeps the
/// allocation alive, and the owner must not deallocate it while an importer
/// still has it mapped.
pub trait IpcMemory: Send + Sync {
    /// Device this operates on. Exporter and importer must use the same
    /// physical device.
    fn device(&self) -> DeviceId;

    /// How far this implementation's handles reach; see [`IpcScope`].
    fn scope(&self) -> IpcScope;

    /// Produces a handle another process can [`import`](Self::import).
    ///
    /// `alloc` must be a [`MemoryKind::Device`] allocation from this device's
    /// [`DeviceAllocator`], and it must cover the **whole** allocation the
    /// backend handed out (`byte_offset == 0`); sub-ranges are addressed by the
    /// importer via offsets. Backends may reject allocations their sharing
    /// mechanism cannot cover with
    /// [`KernelError::InvalidArgument`](crate::KernelError::InvalidArgument).
    fn export(&self, alloc: &Allocation) -> Result<IpcMemHandle>;

    /// Maps the allocation behind `handle` into this process.
    ///
    /// # Safety
    ///
    /// `handle` must come from [`export`](Self::export) on the same physical
    /// device, and the exporting allocation must outlive the returned mapping.
    /// The mapping's size is not recorded in the handle; the caller must stay
    /// within the size the exporter reported.
    unsafe fn import(&self, handle: &IpcMemHandle) -> Result<ImportedMemory>;

    /// Unmaps an import. Does **not** free the owner's memory.
    ///
    /// # Safety
    ///
    /// `mapping` must come from [`import`](Self::import) on this instance, must
    /// not be closed twice, and no enqueued-but-unfinished stream work may still
    /// access it.
    unsafe fn close(&self, mapping: ImportedMemory) -> Result<()>;
}
