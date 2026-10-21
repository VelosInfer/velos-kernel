//! CPU `VirtualMemory`: one heap slab per reservation, plus accounting.
//!
//! The trait exists so a KV cache can grow without its addresses moving
//! (`memory.rs` docs); the host has no page-table API in `std`, and this
//! backend takes no dependencies. So this implements the *contract* with the
//! smallest mechanism that keeps the engine on one code path across backends:
//!
//! - `reserve` is one ordinary heap allocation covering the whole range: every
//!   address the engine will ever see exists the moment the range does and
//!   never moves. On the unix default allocator a large block is lazily backed
//!   by the OS, so untouched pages cost no physical memory — close to
//!   "reserving costs no device memory", but a weaker guarantee the engine
//!   must not lean on (a huge reservation can still fail with `OutOfMemory`).
//! - `allocate_physical` allocates nothing — the slabs already are the memory.
//!   It is bookkeeping against a budget of "total live reserved bytes", which
//!   is what makes the trait's promise of a *recoverable* `OutOfMemory` hold
//!   here: host overcommit never reports failure, it SIGKILLs.
//! - `map`/`unmap` only record which granularity-aligned extents are live.
//!   They enforce the checks the CUDA driver would make (offset alignment,
//!   fit within the range, no double mapping, full-cover unmapping), so an
//!   engine bug fails on this reference backend first instead of on hardware.
//!   One difference is not papered over: writing an unmapped-but-reserved page
//!   faults on CUDA and silently works here, because nothing revokes access —
//!   `mprotect` would need a `libc` dependency this backend refuses.
//!
//! Offered unconditionally (`FeatureSet::virtual_memory` is always true here,
//! nothing to probe), so the engine's growable-KV path is the same code on
//! both backends instead of growing a `virtual_memory().is_none()` branch.
//! Mirrors `crates/backends/cuda/src/vmem.rs` message-for-message where the
//! checks coincide, so a failure reads the same on either backend.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};

use hal_api::device::DeviceId;
use hal_api::error::{KernelError, Result};
use hal_api::memory::{
    Allocation, DeviceAllocator, MemoryKind, PhysicalBlock, VirtualMemory, VirtualRange,
};

use crate::alloc::CpuAllocator;

/// The contract unit: every size and offset must be a multiple of it.
///
/// A constant rather than a probe — `std` exposes no page-size query — and it
/// only sizes and validates here, nothing faults pages. 4 KiB is the base page
/// on every target this backend builds for, and coarse enough that the
/// engine's chunk arithmetic exercised against it has the same shape as the
/// 2 MiB it meets on CUDA.
const GRANULARITY: usize = 4096;

pub(crate) struct CpuVirtualMemory {
    device: DeviceId,
    /// The one allocation path this backend already has: reservations are
    /// ordinary heap blocks and are freed through it.
    alloc: CpuAllocator,
    state: Mutex<State>,
}

/// Everything that mutates across the trait's calls. Guarded because
/// `VirtualMemory: Send + Sync` hands the same instance to many streams.
struct State {
    /// Live reservations by base address; the slab is freed on `release` or on
    /// drop. Distinct live allocations have distinct bases, so the base is a
    /// sound key.
    reservations: HashMap<u64, Reservation>,
    /// Live physical blocks by handle: sizes only, the memory being the slabs.
    /// Handles start at 1, so a zero-initialised `PhysicalBlock` never
    /// matches a live one.
    physical: HashMap<u64, usize>,
    /// Bytes handed out by `allocate_physical` and not yet freed, checked
    /// against the total size of live reservations.
    committed: usize,
    next_handle: u64,
}

/// One live reservation and what is mapped into it.
struct Reservation {
    /// The heap block behind the range; freed exactly once.
    slab: Allocation,
    /// Granularity-aligned extents currently mapped: disjoint and sorted by
    /// offset. The handle records which physical block each came from, so
    /// `free_physical` can reject a block that is still mapped.
    mapped: Vec<(usize, usize, u64)>,
}

impl CpuVirtualMemory {
    pub(crate) fn new(device: DeviceId) -> Self {
        Self {
            device,
            alloc: CpuAllocator::new(device),
            state: Mutex::new(State {
                reservations: HashMap::new(),
                physical: HashMap::new(),
                committed: 0,
                next_handle: 0,
            }),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        // Nothing inside a critical section can panic, so a poisoned lock only
        // means an unwinding caller dropped the guard; the data is intact.
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Rejects a size or offset the CUDA driver would refuse, with a message
    /// that names the granularity instead of surfacing a bare `INVALID_VALUE`.
    fn check_granular(&self, op: &'static str, what: &str, value: usize) -> Result<()> {
        if value % GRANULARITY == 0 {
            Ok(())
        } else {
            Err(KernelError::InvalidArgument {
                op,
                detail: format!(
                    "{what} {value} is not a multiple of the {GRANULARITY}-byte vmm granularity"
                ),
            })
        }
    }
}

impl VirtualMemory for CpuVirtualMemory {
    fn device(&self) -> DeviceId {
        self.device
    }

    fn granularity(&self) -> usize {
        GRANULARITY
    }

    fn reserve(&self, size: usize, align: usize) -> Result<VirtualRange> {
        const OP: &str = "vmm.reserve";
        self.check_granular(OP, "size", size)?;
        if size == 0 {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: "size must be positive".into(),
            });
        }
        // Granularity-aligned at minimum, like the driver's reservations: a
        // base aligned below that would make the granularity-multiple offsets
        // of every later `map` unaligned addresses.
        let slab = self
            .alloc
            .allocate_heap(size, align.max(GRANULARITY), MemoryKind::Device)?;
        let range = VirtualRange {
            ptr: slab.ptr,
            size,
            device: self.device,
        };
        let mut state = self.lock();
        state
            .reservations
            .insert(range.ptr.base, Reservation { slab, mapped: Vec::new() });
        Ok(range)
    }

    unsafe fn release(&self, range: VirtualRange) -> Result<()> {
        const OP: &str = "vmm.release";
        let mut state = self.lock();
        let still_mapped = state
            .reservations
            .get(&range.ptr.base)
            .is_some_and(|r| !r.mapped.is_empty());
        if still_mapped {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: "reservation still has mapped extents; unmap them before releasing"
                    .into(),
            });
        }
        let Some(Reservation { slab, .. }) = state.reservations.remove(&range.ptr.base) else {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: "range was not reserved by this instance".into(),
            });
        };
        drop(state);
        // SAFETY: the slab came from this allocator and is freed exactly once
        // (removed from the map above); the contract guarantees no live
        // mappings, which `mapped` being empty just confirmed.
        unsafe { self.alloc.deallocate(slab) }
    }

    fn allocate_physical(&self, size: usize) -> Result<PhysicalBlock> {
        const OP: &str = "vmm.allocate_physical";
        self.check_granular(OP, "size", size)?;
        if size == 0 {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: "size must be positive".into(),
            });
        }
        let mut state = self.lock();
        // A physical block only ever exists to be mapped into reserved space,
        // so live physical never needs to exceed the total reserved bytes —
        // and checking against that is the only source of the *recoverable*
        // OOM the trait promises on a host (see the module docs).
        let budget: usize = state.reservations.values().map(|r| r.slab.size).sum();
        if state.committed.saturating_add(size) > budget {
            return Err(KernelError::OutOfMemory {
                device: self.device,
                requested: size,
                available: budget.saturating_sub(state.committed),
            });
        }
        state.next_handle += 1;
        let handle = state.next_handle;
        state.physical.insert(handle, size);
        state.committed += size;
        Ok(PhysicalBlock { handle, size, device: self.device })
    }

    unsafe fn free_physical(&self, block: PhysicalBlock) -> Result<()> {
        const OP: &str = "vmm.free_physical";
        let mut state = self.lock();
        if state
            .reservations
            .values()
            .any(|r| r.mapped.iter().any(|&(_, _, h)| h == block.handle))
        {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: "physical block is still mapped; unmap it everywhere first".into(),
            });
        }
        let Some(size) = state.physical.remove(&block.handle) else {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: "block was not allocated by this instance (or was already freed)".into(),
            });
        };
        state.committed = state.committed.saturating_sub(size);
        Ok(())
    }

    unsafe fn map(&self, range: VirtualRange, offset: usize, block: PhysicalBlock) -> Result<()> {
        const OP: &str = "vmm.map";
        self.check_granular(OP, "offset", offset)?;
        let end = offset.checked_add(block.size).ok_or_else(|| KernelError::InvalidArgument {
            op: OP,
            detail: "offset + block size overflows".into(),
        })?;
        let mut state = self.lock();
        let size = state
            .physical
            .get(&block.handle)
            .copied()
            .ok_or_else(|| KernelError::InvalidArgument {
                op: OP,
                detail: "block was not allocated by this instance".into(),
            })?;
        if size != block.size {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!(
                    "block size {} does not match the {size} bytes allocated under this handle",
                    block.size
                ),
            });
        }
        let res = state
            .reservations
            .get_mut(&range.ptr.base)
            .ok_or_else(|| KernelError::InvalidArgument {
                op: OP,
                detail: "range was not reserved by this instance".into(),
            })?;
        if end > range.size {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!(
                    "mapping {} bytes at offset {offset} overruns the {}-byte reservation",
                    block.size, range.size
                ),
            });
        }
        // No page tables to program — the slab is the memory — so a map is one
        // extent in the sorted, disjoint set, rejecting the overlap the driver
        // would reject at `cuMemMap`.
        let pos = res.mapped.partition_point(|&(s, _, _)| s < offset);
        let overlaps = (pos > 0 && res.mapped[pos - 1].1 > offset)
            || (pos < res.mapped.len() && res.mapped[pos].0 < end);
        if overlaps {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!("mapping at offset {offset} overlaps a live mapping"),
            });
        }
        res.mapped.insert(pos, (offset, end, block.handle));
        Ok(())
    }

    unsafe fn unmap(&self, range: VirtualRange, offset: usize, size: usize) -> Result<()> {
        const OP: &str = "vmm.unmap";
        self.check_granular(OP, "offset", offset)?;
        self.check_granular(OP, "size", size)?;
        if size == 0 {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: "size must be positive".into(),
            });
        }
        let end = offset.checked_add(size).ok_or_else(|| KernelError::InvalidArgument {
            op: OP,
            detail: "offset + size overflows".into(),
        })?;
        let mut state = self.lock();
        let res = state
            .reservations
            .get_mut(&range.ptr.base)
            .ok_or_else(|| KernelError::InvalidArgument {
                op: OP,
                detail: "range was not reserved by this instance".into(),
            })?;
        remove_extent(&mut res.mapped, offset, end)
            .map_err(|detail| KernelError::InvalidArgument { op: OP, detail })?;
        Ok(())
    }
}

/// Removes `[start, end)` from the sorted, disjoint extent set, allowing the
/// region to span several extents and to split one at either end — `cuMemUnmap`
/// unmaps page ranges, not the exact blocks `map` put in. Fails when any part
/// of the region is not currently mapped.
fn remove_extent(
    mapped: &mut Vec<(usize, usize, u64)>,
    start: usize,
    end: usize,
) -> std::result::Result<(), String> {
    // First extent that can intersect: every earlier one ends at or before
    // `start`. Ends are increasing because the set is disjoint and sorted.
    let mut i = mapped.partition_point(|&(_, e, _)| e <= start);
    let first = i;
    let mut covered = start;
    while i < mapped.len() && mapped[i].0 < end {
        if mapped[i].0 > covered {
            return Err(format!(
                "region [{start}, {end}) is not fully mapped: gap at [{covered}, {})",
                mapped[i].0
            ));
        }
        covered = mapped[i].1;
        i += 1;
    }
    if covered < end {
        return Err(format!(
            "region [{start}, {end}) is not fully mapped: nothing covers [{covered}, {end})"
        ));
    }
    // Only the first visited extent can begin before `start` and only the last
    // can end past `end` (disjointness); those edges survive as split pieces.
    // At least one extent was visited: `size == 0` is rejected at the door.
    let mut pieces: Vec<(usize, usize, u64)> = Vec::new();
    if mapped[first].0 < start {
        let (s, _, h) = mapped[first];
        pieces.push((s, start, h));
    }
    if mapped[i - 1].1 > end {
        let (_, e, h) = mapped[i - 1];
        pieces.push((end, e, h));
    }
    mapped.splice(first..i, pieces);
    Ok(())
}

impl Drop for CpuVirtualMemory {
    fn drop(&mut self) {
        let mut state = self.lock();
        // An engine that leaked its reservations must not leak the heap too.
        // SAFETY: each slab came from this allocator and is freed exactly once
        // here (the map is drained as we go); nothing can still borrow them —
        // the context handing out `&self` is being dropped.
        for (_, res) in state.reservations.drain() {
            let _ = unsafe { self.alloc.deallocate(res.slab) };
        }
    }
}

#[cfg(test)]
mod tests {
    use hal_api::device::{DeviceId, DeviceKind};

    use super::*;

    fn dev() -> DeviceId {
        DeviceId { kind: DeviceKind::Cpu, index: 0 }
    }

    fn vmem() -> CpuVirtualMemory {
        CpuVirtualMemory::new(dev())
    }

    #[test]
    fn reserve_is_granularity_aligned_and_validates_size() {
        let v = vmem();
        assert_eq!(v.granularity(), GRANULARITY);

        // A cache-line ask still yields a granularity-aligned base: the driver
        // behaves the same, and `map` offsets are multiples of it.
        let r = v.reserve(3 * GRANULARITY, 64).unwrap();
        assert_eq!(r.size, 3 * GRANULARITY);
        assert_eq!(r.ptr.byte_offset, 0);
        assert_eq!(r.device, dev());
        assert_eq!(r.ptr.base % GRANULARITY as u64, 0);

        // A larger ask is honoured too.
        let r2 = v.reserve(2 * GRANULARITY, 8192).unwrap();
        assert_eq!(r2.ptr.base % 8192, 0);
        assert_ne!(r2.ptr.base, r.ptr.base, "distinct reservations are distinct addresses");

        // Non-granular and zero sizes are refused, not rounded.
        assert!(matches!(
            v.reserve(4097, 64).unwrap_err(),
            KernelError::InvalidArgument { .. }
        ));
        assert!(matches!(
            v.reserve(0, 64).unwrap_err(),
            KernelError::InvalidArgument { .. }
        ));

        unsafe { v.release(r).unwrap() };
        unsafe { v.release(r2).unwrap() };
        // Releasing twice, or a range that was never reserved, is refused.
        assert!(matches!(
            unsafe { v.release(r) }.unwrap_err(),
            KernelError::InvalidArgument { .. }
        ));
    }

    #[test]
    fn physical_committs_against_the_reservation_budget_recoverably() {
        let v = vmem();
        // Nothing reserved: even one page cannot be committed.
        assert!(matches!(
            v.allocate_physical(GRANULARITY).unwrap_err(),
            KernelError::OutOfMemory { .. }
        ));

        let r = v.reserve(2 * GRANULARITY, GRANULARITY).unwrap();
        // Non-granular sizes are refused.
        assert!(matches!(
            v.allocate_physical(4097).unwrap_err(),
            KernelError::InvalidArgument { .. }
        ));

        let b0 = v.allocate_physical(GRANULARITY).unwrap();
        let b1 = v.allocate_physical(GRANULARITY).unwrap();
        assert_eq!(b0.device, dev());
        assert!(b0.handle > 0 && b1.handle > 0 && b0.handle != b1.handle);

        // The budget is the live reservation size: a third page does not fit.
        assert_eq!(
            v.allocate_physical(GRANULARITY).unwrap_err(),
            KernelError::OutOfMemory { device: dev(), requested: GRANULARITY, available: 0 }
        );

        // Freeing makes room again — the recoverable-OOM contract the engine
        // evicts and retries on.
        unsafe { v.free_physical(b0).unwrap() };
        v.allocate_physical(GRANULARITY).unwrap();

        // A second reservation widens the budget.
        let r2 = v.reserve(GRANULARITY, GRANULARITY).unwrap();
        let _ = v.allocate_physical(GRANULARITY).unwrap();
        let _ = v.allocate_physical(GRANULARITY).unwrap_err(); // committed == budget again

        unsafe { v.release(r).unwrap() };
        unsafe { v.release(r2).unwrap() };
        unsafe { v.free_physical(b1).unwrap() };
    }

    #[test]
    fn map_validates_granularity_fit_liveness_and_overlap() {
        let v = vmem();
        let r = v.reserve(3 * GRANULARITY, GRANULARITY).unwrap();
        let b = v.allocate_physical(2 * GRANULARITY).unwrap();

        // Unaligned offset, zero-sized and foreign blocks, foreign ranges.
        let bad_offset = VirtualRange { ptr: r.ptr, size: r.size, device: r.device };
        assert!(matches!(
            unsafe { v.map(bad_offset, 1, b) }.unwrap_err(),
            KernelError::InvalidArgument { .. }
        ));
        let forged = PhysicalBlock { handle: b.handle + 999, size: GRANULARITY, device: dev() };
        assert!(matches!(
            unsafe { v.map(r, 0, forged) }.unwrap_err(),
            KernelError::InvalidArgument { .. }
        ));
        let outside = VirtualRange {
            ptr: hal_api::tensor::DevicePtr { base: u64::MAX, byte_offset: 0 },
            size: 4 * GRANULARITY,
            device: dev(),
        };
        assert!(matches!(
            unsafe { v.map(outside, 0, b) }.unwrap_err(),
            KernelError::InvalidArgument { .. }
        ));

        // Mapping past the end of the reservation.
        assert!(unsafe { v.map(r, 2 * GRANULARITY, b) }.is_err());

        // The real mapping, then a second over the same pages.
        unsafe { v.map(r, 0, b).unwrap() };
        let c = v.allocate_physical(GRANULARITY).unwrap();
        assert!(matches!(
            unsafe { v.map(r, GRANULARITY, c) }.unwrap_err(),
            KernelError::InvalidArgument { .. }
        ));

        // A mapping must be unmapped before its block can be freed or the
        // range released.
        assert!(matches!(
            unsafe { v.free_physical(b) }.unwrap_err(),
            KernelError::InvalidArgument { .. }
        ));
        assert!(matches!(
            unsafe { v.release(r) }.unwrap_err(),
            KernelError::InvalidArgument { .. }
        ));

        unsafe { v.unmap(r, 0, 2 * GRANULARITY).unwrap() };
        unsafe { v.free_physical(b).unwrap() };
        // Double free is caught.
        assert!(matches!(
            unsafe { v.free_physical(b) }.unwrap_err(),
            KernelError::InvalidArgument { .. }
        ));
        unsafe { v.free_physical(c).unwrap() };
        unsafe { v.release(r).unwrap() };
    }

    #[test]
    fn unmap_splits_extents_and_requires_full_cover() {
        let v = vmem();
        // Five pages reserved, four used: the fifth exists so the budget has
        // room for a `d` block later in the test.
        let r = v.reserve(5 * GRANULARITY, GRANULARITY).unwrap();

        // Unaligned offset/size and zero size are refused.
        assert!(matches!(
            unsafe { v.unmap(r, 1, GRANULARITY).unwrap_err() },
            KernelError::InvalidArgument { .. }
        ));
        assert!(matches!(
            unsafe { v.unmap(r, 0, 0).unwrap_err() },
            KernelError::InvalidArgument { .. }
        ));
        // Nothing is mapped yet, and offsets past every mapping are too.
        assert!(matches!(
            unsafe { v.unmap(r, 0, GRANULARITY) }.unwrap_err(),
            KernelError::InvalidArgument { .. }
        ));

        // One 3-page block mapped at 0, a second block beside it.
        let b = v.allocate_physical(3 * GRANULARITY).unwrap();
        let c = v.allocate_physical(GRANULARITY).unwrap();
        unsafe { v.map(r, 0, b).unwrap() }; // [0, 3g)
        unsafe { v.map(r, 3 * GRANULARITY, c).unwrap() }; // [3g, 4g)

        // Unmap the middle of b: both edges survive as split pieces.
        unsafe { v.unmap(r, GRANULARITY, GRANULARITY).unwrap() };
        // b is still live through both pieces.
        assert!(matches!(
            unsafe { v.free_physical(b) }.unwrap_err(),
            KernelError::InvalidArgument { .. }
        ));

        // A region spanning a gap is refused: [0, 3g) includes the hole at [g, 2g).
        assert!(unsafe { v.unmap(r, 0, 3 * GRANULARITY).is_err() });

        // Fill the hole, then [0, 2g) spans two adjacent extents (b's head and
        // the new block) and removing it drops both in one call.
        let d = v.allocate_physical(GRANULARITY).unwrap();
        unsafe { v.map(r, GRANULARITY, d).unwrap() };
        unsafe { v.unmap(r, 0, 2 * GRANULARITY).unwrap() };
        unsafe { v.free_physical(d).unwrap() };

        // b's tail [2g, 3g) is all that remains of it.
        unsafe { v.unmap(r, 2 * GRANULARITY, GRANULARITY).unwrap() };
        unsafe { v.free_physical(b).unwrap() };
        unsafe { v.unmap(r, 3 * GRANULARITY, GRANULARITY).unwrap() };
        unsafe { v.free_physical(c).unwrap() };
        unsafe { v.release(r).unwrap() };
    }

    #[test]
    fn reservations_back_real_memory_at_stable_addresses() {
        // The point of the trait: addresses exist at reserve time and never
        // move, whatever is committed or mapped on top of them.
        let v = vmem();
        let r = v.reserve(2 * GRANULARITY, GRANULARITY).unwrap();
        let b = v.allocate_physical(GRANULARITY).unwrap();
        unsafe { v.map(r, GRANULARITY, b).unwrap() };

        // The CPU is host-addressable by contract (`alloc.rs`), so the test can
        // go through the raw pointer directly.
        let p = (r.ptr.base + GRANULARITY as u64) as *mut u8;
        unsafe { p.write_volatile(0xAB) };
        assert_eq!(unsafe { p.read_volatile() }, 0xAB);

        // Mapping more does not move the first mapping.
        let c = v.allocate_physical(GRANULARITY).unwrap();
        unsafe { v.map(r, 0, c).unwrap() };
        assert_eq!(unsafe { p.read_volatile() }, 0xAB);

        unsafe { v.unmap(r, GRANULARITY, GRANULARITY).unwrap() };
        unsafe { v.unmap(r, 0, GRANULARITY).unwrap() };
        unsafe { v.free_physical(b).unwrap() };
        unsafe { v.free_physical(c).unwrap() };
        unsafe { v.release(r).unwrap() };
    }
}
