//! Centralized test for the `IpcMemory` capability, comparing backends.
//!
//! Two layers:
//!
//! 1. A backend-generic contract suite (`contract_*`) that runs on the CPU
//!    reference backend always, and on the CUDA backend with the `cuda` feature
//!    and a visible GPU. It covers what both backends promise: the capability
//!    flag matches the object, `export` rejects what it cannot cover, `import`
//!    rejects malformed handles.
//! 2. A real cross-process test, on both backends (the CPU one over POSIX shared
//!    memory, so it runs on Linux and macOS alike). CUDA legacy IPC refuses to
//!    open a handle in the exporting process, so the only honest check is a
//!    second process: this test binary re-executes itself as the "worker",
//!    imports the owner's allocation, verifies the owner's bytes, rewrites them,
//!    and exits. The owner then reads the worker's writes, and a second worker
//!    repeats the cycle against the same allocation (the worker-restart case that
//!    motivates the feature).
//!
//! Single-process CPU checks live next to the backend in
//! `crates/backends/cpu/tests/ipc.rs`.

use std::sync::Arc;

use hal_api::backend::{DeviceContext, KernelBackend};
use hal_api::device::DeviceId;
use hal_api::error::{KernelError, Result};
use hal_api::memory::{Allocation, IpcMemHandle, IpcMemory, MemoryKind};
use hal_api_cpu::CpuBackend;

fn ipc(ctx: &Arc<dyn DeviceContext>) -> &dyn IpcMemory {
    ctx.ipc_memory().expect("backend advertises ipc_memory")
}

fn is_invalid_argument<T>(r: Result<T>, op: &str) -> bool {
    matches!(r, Err(KernelError::InvalidArgument { op: o, .. }) if o == op)
}

/// Frees a device allocation on drop, so a failing assertion still releases it.
struct Owned<'a> {
    ctx: &'a Arc<dyn DeviceContext>,
    alloc: Option<Allocation>,
}

impl<'a> Owned<'a> {
    fn new(ctx: &'a Arc<dyn DeviceContext>, size: usize, kind: MemoryKind) -> Result<Self> {
        let alloc = ctx.allocator().allocate(size, 256, kind)?;
        Ok(Self { ctx, alloc: Some(alloc) })
    }

    fn get(&self) -> Allocation {
        self.alloc.expect("allocation is live until drop")
    }
}

impl Drop for Owned<'_> {
    fn drop(&mut self) {
        if let Some(a) = self.alloc.take() {
            // SAFETY: allocated from this context's allocator by `new`; every
            // test closes its imports and synchronises before the guard drops.
            unsafe {
                let _ = self.ctx.allocator().deallocate(a);
            }
        }
    }
}

/// The checks both backends make, run against one open context.
///
/// `other` is a second device of the same backend, when the host has one.
fn contract(ctx: &Arc<dyn DeviceContext>, other: Option<&Arc<dyn DeviceContext>>) -> Result<()> {
    let name = ctx.backend_name();

    // The flag and the accessor agree, and the object reports its own device.
    assert!(ctx.capabilities().features.ipc_memory, "[{name}] ipc_memory flag");
    assert_eq!(ipc(ctx).device(), ctx.device(), "[{name}] ipc device");

    let dev = Owned::new(ctx, 4096, MemoryKind::Device)?;
    let pinned = Owned::new(ctx, 4096, MemoryKind::HostPinned)?;

    // Only `Device` memory can be shared.
    assert!(
        is_invalid_argument(ipc(ctx).export(&pinned.get()), "ipc_export"),
        "[{name}] pinned host memory must be rejected"
    );
    // A sub-range would silently shift every offset the importer computes.
    let mut shifted = dev.get();
    shifted.ptr.byte_offset = 8;
    assert!(
        is_invalid_argument(ipc(ctx).export(&shifted), "ipc_export"),
        "[{name}] non-zero byte_offset must be rejected"
    );
    // Exported through a context of another device than it was allocated on.
    if let Some(other) = other {
        assert!(
            is_invalid_argument(ipc(other).export(&dev.get()), "ipc_export"),
            "[{name}] cross-device export must be rejected"
        );
    }

    // A handle of the wrong length is rejected before the driver sees it.
    for len in [0usize, 3, 63, 65] {
        // SAFETY: rejected on length, so nothing is mapped.
        let r = unsafe { ipc(ctx).import(&IpcMemHandle(vec![0; len])) };
        assert!(is_invalid_argument(r, "ipc_import"), "[{name}] {len}-byte handle must be rejected");
    }
    eprintln!("[{name}] ipc contract ok");
    Ok(())
}

#[cfg(feature = "cuda")]
fn second_device(backend: &dyn KernelBackend, first: DeviceId) -> Result<Option<Arc<dyn DeviceContext>>> {
    match backend.devices()?.into_iter().find(|d| *d != first) {
        Some(d) => Ok(Some(backend.open(d)?)),
        None => Ok(None),
    }
}

#[test]
fn contract_cpu() -> Result<()> {
    let backend = CpuBackend;
    let first = *backend.devices()?.first().expect("cpu backend always has a device");
    let ctx = backend.open(first)?;
    // The CPU backend can mint a second device at will, whatever `devices()` lists.
    let other = backend.open(DeviceId { index: first.index + 1, ..first })?;
    contract(&ctx, Some(&other))
}

#[cfg(feature = "cuda")]
#[test]
fn contract_cuda() -> Result<()> {
    use hal_api_cuda::CudaBackend;
    let backend = CudaBackend;
    let Some(&first) = backend.devices()?.first() else {
        eprintln!("[cuda] no CUDA device visible — skipping");
        return Ok(());
    };
    let ctx = backend.open(first)?;
    let other = second_device(&backend, first)?;
    contract(&ctx, other.as_ref())
}

/// Real cross-process sharing: CUDA legacy IPC, and POSIX shared memory on CPU.
mod cross_process {
    use std::process::Command;

    use hal_api::tensor::DevicePtr;

    use super::*;

    /// Large enough to span several pages, and not a power of two so an
    /// off-by-one in the mapping shows up.
    const SIZE: usize = (1 << 20) + 4096;

    /// Environment the owner hands to the worker; unset in a normal test run.
    const ENV_HANDLE: &str = "VELOS_IPC_HANDLE";
    const ENV_BACKEND: &str = "VELOS_IPC_BACKEND";
    const ENV_DEVICE: &str = "VELOS_IPC_DEVICE";
    const ENV_GENERATION: &str = "VELOS_IPC_GENERATION";

    /// Byte `i` of a generation: different per position and per generation.
    fn pattern(generation: u8, i: usize) -> u8 {
        ((i * 31 + generation as usize * 7) % 251) as u8
    }

    fn fill(generation: u8) -> Vec<u8> {
        (0..SIZE).map(|i| pattern(generation, i)).collect()
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()).collect()
    }

    /// Copies `data` into the device buffer at `dst` through pinned staging.
    fn upload(ctx: &Arc<dyn DeviceContext>, dst: DevicePtr, data: &[u8]) -> Result<()> {
        let stage = Owned::new(ctx, data.len(), MemoryKind::HostPinned)?;
        // SAFETY: a live pinned buffer of exactly `data.len()` bytes.
        unsafe { std::slice::from_raw_parts_mut(stage.get().ptr.base as *mut u8, data.len()) }
            .copy_from_slice(data);
        let stream = ctx.default_stream();
        stream.copy_h2d(dst, stage.get().ptr, data.len())?;
        stream.synchronize()
    }

    /// Reads `len` bytes of the device buffer at `src` back to the host.
    fn download(ctx: &Arc<dyn DeviceContext>, src: DevicePtr, len: usize) -> Result<Vec<u8>> {
        let stage = Owned::new(ctx, len, MemoryKind::HostPinned)?;
        let stream = ctx.default_stream();
        stream.copy_d2h(stage.get().ptr, src, len)?;
        stream.synchronize()?;
        // SAFETY: the copy has completed; the buffer holds `len` initialised bytes.
        Ok(unsafe { std::slice::from_raw_parts(stage.get().ptr.base as *const u8, len) }.to_vec())
    }

    /// Opens device `index` of the named backend; `None` when the host has no
    /// such device (a CUDA build on a machine without a GPU).
    fn open_device(backend: &str, index: u32) -> Result<Option<(DeviceId, Arc<dyn DeviceContext>)>> {
        let backend: Box<dyn KernelBackend> = match backend {
            "cpu" => Box::new(CpuBackend),
            #[cfg(feature = "cuda")]
            "cuda" => Box::new(hal_api_cuda::CudaBackend),
            other => panic!("backend `{other}` is not built into this test"),
        };
        let Some(device) = backend.devices()?.into_iter().find(|d| d.index == index) else {
            return Ok(None);
        };
        Ok(Some((device, backend.open(device)?)))
    }

    /// Runs this test binary again as the worker: `worker_main` below, selected
    /// by name, with the handle in its environment. Returns the worker's stderr.
    fn run_worker(backend: &str, device: DeviceId, handle: &IpcMemHandle, generation: u8) -> String {
        let out = Command::new(std::env::current_exe().expect("test binary path"))
            .args(["cross_process::worker_main", "--exact", "--nocapture", "--test-threads=1"])
            .env(ENV_HANDLE, hex(&handle.0))
            .env(ENV_BACKEND, backend)
            .env(ENV_DEVICE, device.index.to_string())
            .env(ENV_GENERATION, generation.to_string())
            .output()
            .expect("spawn worker process");
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "worker (generation {generation}) failed: {}\n{stderr}", out.status);
        stderr
    }

    /// Entry point of the worker process. A no-op in a normal run, where the
    /// owner's environment is absent.
    #[test]
    fn worker_main() -> Result<()> {
        let Ok(handle) = std::env::var(ENV_HANDLE) else { return Ok(()) };
        let index: u32 = std::env::var(ENV_DEVICE).unwrap().parse().unwrap();
        let generation: u8 = std::env::var(ENV_GENERATION).unwrap().parse().unwrap();
        let handle = IpcMemHandle(unhex(&handle));

        let backend = std::env::var(ENV_BACKEND).unwrap();
        let (_, ctx) = open_device(&backend, index)?.expect("device visible to the worker");
        // SAFETY: the handle was exported on this device by the owner process,
        // which keeps the allocation alive until this process has exited.
        let mapping = unsafe { ipc(&ctx).import(&handle) }?;
        assert_ne!(mapping.ptr.base, 0);

        // The owner's bytes, read through this process's own mapping.
        let seen = download(&ctx, mapping.ptr, SIZE)?;
        assert!(seen == fill(generation), "worker saw bytes other than generation {generation}");
        // The mapping is addressed by `ptr + offset`.
        let tail = DevicePtr { base: mapping.ptr.base, byte_offset: 4096 };
        assert_eq!(download(&ctx, tail, 64)?, fill(generation)[4096..4096 + 64]);

        // Writes through the mapping land in the owner's memory.
        upload(&ctx, mapping.ptr, &fill(generation + 1))?;
        // SAFETY: opened above, closed once, the upload was synchronised.
        unsafe { ipc(&ctx).close(mapping) }?;
        eprintln!("worker: verified generation {generation}, wrote generation {}", generation + 1);
        Ok(())
    }

    /// The owner allocates and fills; one worker process verifies and rewrites
    /// it; a second worker, started after the first has exited, sees that
    /// rewrite. The allocation survives both workers, as a weight daemon's does.
    fn share_across_restarts(backend: &str) -> Result<()> {
        let Some((device, owner)) = open_device(backend, 0)? else {
            eprintln!("[{backend}] no device visible — skipping");
            return Ok(());
        };
        assert_eq!(ipc(&owner).scope(), hal_api::memory::IpcScope::CrossProcess);

        let buf = Owned::new(&owner, SIZE, MemoryKind::Device)?;
        upload(&owner, buf.get().ptr, &fill(0))?;
        let handle = ipc(&owner).export(&buf.get())?;
        // Exporting again names the same allocation, with the same handle.
        assert_eq!(ipc(&owner).export(&buf.get())?, handle);

        let log = run_worker(backend, device, &handle, 0);
        assert!(log.contains("worker: verified generation 0"), "worker did not run its body:\n{log}");
        // The first worker's writes are visible to the owner.
        assert!(download(&owner, buf.get().ptr, SIZE)? == fill(1), "owner did not see gen 1");

        // Restart: a new process maps the same handle and finds the new data.
        let log = run_worker(backend, device, &handle, 1);
        assert!(log.contains("worker: verified generation 1"), "worker did not run its body:\n{log}");
        assert!(download(&owner, buf.get().ptr, SIZE)? == fill(2), "owner did not see gen 2");
        Ok(())
    }

    #[test]
    fn cpu_workers_share_the_owners_memory_across_restarts() -> Result<()> {
        share_across_restarts("cpu")
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_workers_share_the_owners_memory_across_restarts() -> Result<()> {
        share_across_restarts("cuda")
    }

    /// A 64-byte handle the driver never issued must come back as an error, not
    /// a mapping.
    #[cfg(feature = "cuda")]
    #[test]
    fn import_of_a_forged_handle_is_an_error() -> Result<()> {
        let Some((_, ctx)) = open_device("cuda", 0)? else { return Ok(()) };
        // SAFETY: a forged handle is the misuse under test; the driver must refuse it.
        let r = unsafe { ipc(&ctx).import(&IpcMemHandle(vec![0xA5; 64])) };
        assert!(r.is_err(), "forged handle was accepted");
        Ok(())
    }
}
