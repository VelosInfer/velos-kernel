//! `IpcMemory` over the real CPU backend.
//!
//! The owner and the worker open their own contexts, as a weight daemon and an
//! engine would; here they share a process, which is all this backend can do.
//! The checks are the ones `crates/backends/cuda/src/ipc.rs` makes, so an
//! engine bug fails here first.

use hal_api::device::{DeviceId, DeviceKind};
use hal_api::error::{KernelError, Result};
use hal_api::memory::{IpcMemHandle, IpcMemory, IpcScope, MemoryKind};
use hal_api::{DeviceContext, KernelBackend};
use hal_api_cpu::CpuBackend;
use std::sync::Arc;

fn open(index: u32) -> Result<Arc<dyn DeviceContext>> {
    CpuBackend.open(DeviceId { kind: DeviceKind::Cpu, index })
}

fn ipc(ctx: &Arc<dyn DeviceContext>) -> &dyn IpcMemory {
    ctx.ipc_memory().expect("cpu backend offers ipc_memory")
}

fn is_invalid_argument<T>(r: Result<T>, op: &str) -> bool {
    matches!(r, Err(KernelError::InvalidArgument { op: o, .. }) if o == op)
}

#[test]
fn capability_matches_the_object() -> Result<()> {
    let ctx = open(0)?;
    assert!(ctx.capabilities().features.ipc_memory);
    assert!(ctx.ipc_memory().is_some());
    // The CPU handles never leave the process; callers pick thread launch on it.
    assert_eq!(ctx.ipc_memory().unwrap().scope(), IpcScope::InProcess);
    Ok(())
}

/// The owner writes through its pointer; a worker on a fresh context imports
/// the handle and reads the same bytes.
#[test]
fn worker_reads_what_the_owner_wrote() -> Result<()> {
    let owner = open(0)?;
    let worker = open(0)?;
    let alloc = owner.allocator().allocate(64, 64, MemoryKind::Device)?;
    // SAFETY: a live 64-byte heap block owned by this test.
    unsafe { std::slice::from_raw_parts_mut(alloc.ptr.base as *mut u8, 64) }.fill(0xAB);

    let handle = ipc(&owner).export(&alloc)?;
    // SAFETY: exported on the same device, and `alloc` outlives the mapping.
    let mapping = unsafe { ipc(&worker).import(&handle) }?;
    assert_eq!(mapping.device, alloc.device);
    // SAFETY: the mapping covers the 64 bytes written above.
    let seen = unsafe { std::slice::from_raw_parts(mapping.ptr.base as *const u8, 64) };
    assert!(seen.iter().all(|&b| b == 0xAB));

    // SAFETY: opened by `import` above, closed once, no work in flight.
    unsafe { ipc(&worker).close(mapping) }?;
    // SAFETY: the only importer has closed.
    unsafe { owner.allocator().deallocate(alloc) }
}

#[test]
fn export_rejects_what_cuda_rejects() -> Result<()> {
    let ctx = open(0)?;
    let other = open(1)?;
    let alloc = ctx.allocator().allocate(64, 64, MemoryKind::Device)?;

    let pinned = ctx.allocator().allocate(64, 64, MemoryKind::HostPinned)?;
    assert!(is_invalid_argument(ipc(&ctx).export(&pinned), "ipc_export"));
    // Allocated on cpu:0, exported through cpu:1.
    assert!(is_invalid_argument(ipc(&other).export(&alloc), "ipc_export"));
    let mut shifted = alloc;
    shifted.ptr.byte_offset = 8;
    assert!(is_invalid_argument(ipc(&ctx).export(&shifted), "ipc_export"));

    // SAFETY: nothing was exported successfully, so nothing is mapped.
    unsafe {
        ctx.allocator().deallocate(pinned)?;
        ctx.allocator().deallocate(alloc)
    }
}

#[test]
fn import_rejects_bad_handles() -> Result<()> {
    let ctx = open(0)?;
    let other = open(1)?;
    let alloc = ctx.allocator().allocate(64, 64, MemoryKind::Device)?;
    let handle = ipc(&ctx).export(&alloc)?;

    // SAFETY (all imports below): each is rejected before any mapping exists.
    assert!(is_invalid_argument(unsafe { ipc(&ctx).import(&IpcMemHandle(vec![0; 3])) }, "ipc_import"));
    // Wrong device: exported on cpu:0, imported on cpu:1.
    assert!(is_invalid_argument(unsafe { ipc(&other).import(&handle) }, "ipc_import"));
    // Another process's pid: flip the first byte of the pid.
    let mut foreign = handle.clone();
    foreign.0[0] ^= 0xFF;
    assert!(is_invalid_argument(unsafe { ipc(&ctx).import(&foreign) }, "ipc_import"));

    // SAFETY: nothing is mapped.
    unsafe { ctx.allocator().deallocate(alloc) }
}

#[test]
fn close_needs_an_open_import() -> Result<()> {
    let ctx = open(0)?;
    let alloc = ctx.allocator().allocate(64, 64, MemoryKind::Device)?;
    let handle = ipc(&ctx).export(&alloc)?;
    // SAFETY: same device, `alloc` outlives the mapping.
    let mapping = unsafe { ipc(&ctx).import(&handle) }?;

    // SAFETY: first close matches the import above; the second is the misuse
    // under test and is rejected without touching anything.
    unsafe { ipc(&ctx).close(mapping) }?;
    assert!(is_invalid_argument(unsafe { ipc(&ctx).close(mapping) }, "ipc_close"));

    // SAFETY: no import remains.
    unsafe { ctx.allocator().deallocate(alloc) }
}
