//! POSIX shared-memory blocks backing `MemoryKind::Device` on the CPU backend.
//!
//! `IpcMemory` needs memory another process can map, which the heap cannot give.
//! So a `Device` allocation is a named shared-memory object (`shm_open`) mapped
//! with `mmap`; its name is what an export hands out and an import opens. The
//! calls go through `rustix`, which is portable across Linux and macOS (the
//! only two hosts this backend targets).
//!
//! Lifetime: the name stays linked from allocate to deallocate, so a handle is
//! importable exactly as long as the owner keeps the allocation. If the owner
//! dies without deallocating, the name is left behind (`/dev/shm` on Linux, the
//! kernel's shm namespace on macOS) until reboot or manual removal.
//!
//! macOS limits shm names to 31 bytes including the leading `/` and allows
//! `ftruncate` on a fresh object once; names here stay within the former and the
//! code sizes each object exactly once.

use std::collections::HashMap;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use hal_api::device::DeviceId;
use hal_api::error::{KernelError, Result};
use rustix::fs::{fstat, ftruncate};
use rustix::io::Errno;
use rustix::mm::{MapFlags, ProtFlags, mmap, munmap};
use rustix::shm::{self, Mode, OFlags};

/// Every shm name this backend creates starts with this, and an import refuses
/// any name that does not, so a forged handle cannot open an unrelated object.
pub(crate) const NAME_PREFIX: &str = "/velos-";

/// macOS `PSHMNAMLEN`, the strictest limit among the supported hosts.
pub(crate) const MAX_NAME_LEN: usize = 31;

/// One shared-memory allocation made by this process.
#[derive(Clone)]
pub(crate) struct Block {
    pub(crate) name: String,
    /// Where the allocation starts inside the object. Non-zero only when the
    /// caller asked for more than page alignment, which the mapping gets by
    /// over-sizing; an importer applies the same offset.
    pub(crate) offset: usize,
    /// Start and length of the whole mapping (the allocation sits inside it).
    map_base: u64,
    len: usize,
}

/// Allocations of this process by base address. Global rather than per context
/// because an export may go through a different context than the allocation did.
fn registry() -> MutexGuard<'static, HashMap<u64, Block>> {
    static REGISTRY: OnceLock<Mutex<HashMap<u64, Block>>> = OnceLock::new();
    REGISTRY
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        // No critical section can panic, so poison only means an unwinding
        // caller dropped the guard; the map is intact.
        .unwrap_or_else(|e| e.into_inner())
}

fn driver_error(op: &'static str, e: Errno) -> KernelError {
    KernelError::Driver {
        op,
        code: i64::from(e.raw_os_error()),
        message: e.to_string(),
    }
}

/// Whether `name` is shaped like one this backend creates.
pub(crate) fn is_valid_name(name: &str) -> bool {
    name.len() <= MAX_NAME_LEN
        && name.strip_prefix(NAME_PREFIX).is_some_and(|rest| {
            !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-')
        })
}

/// Creates a zero-filled shared block of at least `size` bytes aligned to
/// `align`, and returns its base address.
pub(crate) fn create(device: DeviceId, size: usize, align: usize) -> Result<u64> {
    const OP: &str = "allocate";
    let page = rustix::param::page_size();
    if !align.is_power_of_two() {
        return Err(KernelError::InvalidArgument {
            op: OP,
            detail: format!("alignment {align} is not a power of two"),
        });
    }
    let oom = || KernelError::OutOfMemory {
        device,
        requested: size,
        available: 0,
    };
    // A mapping is page-aligned; a larger alignment is met by mapping `align`
    // extra bytes and starting the allocation at the first aligned address.
    let extra = if align > page { align } else { 0 };
    let len = size
        .max(1)
        .checked_add(extra)
        .and_then(|n| n.checked_next_multiple_of(page))
        .ok_or_else(oom)?;

    static NEXT: AtomicU64 = AtomicU64::new(0);
    let (fd, name) = (0..16)
        .find_map(|_| {
            let name = format!(
                "{NAME_PREFIX}{:x}-{:x}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            );
            match shm::open(
                &name,
                OFlags::CREATE | OFlags::EXCL | OFlags::RDWR,
                Mode::RUSR | Mode::WUSR,
            ) {
                Ok(fd) => Some(Ok((fd, name))),
                // A name left behind by an earlier process with the same pid.
                Err(Errno::EXIST) => None,
                Err(e) => Some(Err(e)),
            }
        })
        .ok_or_else(|| KernelError::Driver {
            op: OP,
            code: i64::from(Errno::EXIST.raw_os_error()),
            message: "no free shared-memory name".into(),
        })?
        .map_err(|e| {
            if e == Errno::NOMEM || e == Errno::NFILE {
                oom()
            } else {
                driver_error(OP, e)
            }
        })?;

    let mapped = ftruncate(&fd, len as u64).and_then(|()| {
        // SAFETY: a fresh mapping at a kernel-chosen address over a `len`-byte
        // object this call just sized; nothing else refers to it yet.
        unsafe {
            mmap(
                null_mut(),
                len,
                ProtFlags::READ | ProtFlags::WRITE,
                MapFlags::SHARED,
                &fd,
                0,
            )
        }
    });
    let map_base = match mapped {
        Ok(p) => p as u64,
        Err(e) => {
            let _ = shm::unlink(&name);
            return Err(if e == Errno::NOMEM {
                oom()
            } else {
                driver_error(OP, e)
            });
        }
    };
    // The mapping outlives the descriptor; the name keeps the object importable.
    drop(fd);
    let base = map_base.next_multiple_of(align as u64);
    let offset = (base - map_base) as usize;
    registry().insert(
        base,
        Block {
            name,
            offset,
            map_base,
            len,
        },
    );
    Ok(base)
}

/// The block whose base address is `base`, if this process allocated one there.
pub(crate) fn lookup(base: u64) -> Option<Block> {
    registry().get(&base).cloned()
}

/// Frees the block at `base`. `Ok(false)` means it is not a shared block (the
/// caller falls back to the heap path).
///
/// # Safety
///
/// No live reference may point into the block.
pub(crate) unsafe fn destroy(base: u64) -> Result<bool> {
    const OP: &str = "deallocate";
    let Some(block) = registry().remove(&base) else {
        return Ok(false);
    };
    // SAFETY: `map_base` is a mapping `create` made, of `block.len` bytes, now
    // unreferenced (caller contract).
    let unmapped = unsafe { munmap(block.map_base as *mut _, block.len) };
    let _ = shm::unlink(&block.name);
    unmapped.map_err(|e| driver_error(OP, e))?;
    Ok(true)
}

/// Maps the existing block `name` into this process, returning its base and
/// length. `Errno::NOENT` means no such block.
pub(crate) fn import(name: &str) -> std::result::Result<(u64, usize), Errno> {
    let fd = shm::open(name, OFlags::RDWR, Mode::empty())?;
    let len = fstat(&fd)?.st_size as usize;
    // SAFETY: a fresh mapping at a kernel-chosen address over the object's
    // current `len` bytes; the object cannot shrink (nothing truncates it).
    let ptr = unsafe {
        mmap(
            null_mut(),
            len,
            ProtFlags::READ | ProtFlags::WRITE,
            MapFlags::SHARED,
            &fd,
            0,
        )
    }?;
    Ok((ptr as u64, len))
}

/// Unmaps an import made by [`import`].
///
/// # Safety
///
/// `base`/`len` must be exactly what [`import`] returned, not yet unmapped.
pub(crate) unsafe fn unmap(base: u64, len: usize) -> std::result::Result<(), Errno> {
    // SAFETY: forwarded from the caller.
    unsafe { munmap(base as *mut _, len) }
}
