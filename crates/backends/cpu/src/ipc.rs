//! CPU `IpcMemory`: real cross-process sharing over POSIX shared memory.
//!
//! The trait exists so a long-lived owner (a weight daemon) can keep device
//! memory across a worker's restart while the worker maps it again
//! (`memory.rs` docs). `MemoryKind::Device` allocations on this backend are
//! named shared-memory blocks (`shm.rs`), so:
//!
//! - `export` looks the allocation up and returns a handle naming its block;
//! - `import` opens that name and `mmap`s it. The importer gets its **own**
//!   address, different from the owner's even inside one process, exactly as
//!   with CUDA, so code must never exchange raw pointers;
//! - `close` unmaps the importer's mapping and leaves the owner's memory alone.
//!
//! Works between processes on the same host, on Linux and macOS. Nothing
//! revokes an import when the owner deallocates: the importer's pages stay valid
//! until it closes them, but the owner contract ("outlive your importers") is
//! the caller's to keep, as on CUDA.
//!
//! Handle layout: the device index (`u32`, little endian), the allocation's
//! offset inside its block (`u64`, little endian; non-zero only for alignments
//! above a page), then the block name (ASCII, see `shm::is_valid_name`).
//!
//! Mirrors `crates/backends/cuda/src/ipc.rs` message-for-message where the
//! checks coincide, so a failure reads the same on either backend.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};

use hal_api::device::DeviceId;
use hal_api::error::{KernelError, Result};
use hal_api::memory::{Allocation, ImportedMemory, IpcMemHandle, IpcMemory, IpcScope, MemoryKind};
use hal_api::tensor::DevicePtr;
use rustix::io::Errno;

use crate::shm;

/// Bytes of the device index, then the offset, at the front of a handle.
const INDEX_BYTES: usize = 4;
const HEADER_BYTES: usize = INDEX_BYTES + 8;

pub(crate) struct CpuIpcMemory {
    device: DeviceId,
    /// Open imports of this context: returned address -> (mapping start, mapped
    /// length), so `close` can unmap and can reject a close that matches no
    /// import.
    imports: Mutex<HashMap<u64, (u64, usize)>>,
}

impl CpuIpcMemory {
    pub(crate) fn new(device: DeviceId) -> Self {
        Self {
            device,
            imports: Mutex::new(HashMap::new()),
        }
    }

    fn imports(&self) -> MutexGuard<'_, HashMap<u64, (u64, usize)>> {
        // No critical section can panic; poison only means an unwinding caller
        // dropped the guard, and the map is intact.
        self.imports.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl IpcMemory for CpuIpcMemory {
    fn device(&self) -> DeviceId {
        self.device
    }

    fn scope(&self) -> IpcScope {
        IpcScope::CrossProcess
    }

    fn export(&self, alloc: &Allocation) -> Result<IpcMemHandle> {
        const OP: &str = "ipc_export";
        if alloc.kind != MemoryKind::Device || alloc.device != self.device {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!(
                    "expected a device allocation on {:?}, got {:?} on {:?}",
                    self.device, alloc.kind, alloc.device
                ),
            });
        }
        if alloc.ptr.byte_offset != 0 {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: "export needs the allocation's base (byte_offset == 0)".into(),
            });
        }
        let Some(block) = shm::lookup(alloc.ptr.base) else {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: "allocation was not made by this backend's allocator".into(),
            });
        };
        // Exporting the same allocation twice yields the same handle, as the
        // driver does.
        let mut bytes = Vec::with_capacity(HEADER_BYTES + block.name.len());
        bytes.extend_from_slice(&self.device.index.to_le_bytes());
        bytes.extend_from_slice(&(block.offset as u64).to_le_bytes());
        bytes.extend_from_slice(block.name.as_bytes());
        Ok(IpcMemHandle(bytes))
    }

    unsafe fn import(&self, handle: &IpcMemHandle) -> Result<ImportedMemory> {
        const OP: &str = "ipc_import";
        let malformed = || KernelError::InvalidArgument {
            op: OP,
            detail: format!("cpu IPC handle is malformed ({} bytes)", handle.0.len()),
        };
        let (header, name) = handle
            .0
            .split_first_chunk::<HEADER_BYTES>()
            .ok_or_else(malformed)?;
        let name = std::str::from_utf8(name)
            .ok()
            .filter(|n| shm::is_valid_name(n))
            .ok_or_else(malformed)?;
        let index = u32::from_le_bytes(header[..INDEX_BYTES].try_into().expect("4-byte slice"));
        let offset = u64::from_le_bytes(header[INDEX_BYTES..].try_into().expect("8-byte slice"));
        if index != self.device.index {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!(
                    "handle was exported on {:?} index {index}, this context is {:?}",
                    self.device.kind, self.device
                ),
            });
        }
        let (map_base, len) = shm::import(name).map_err(|e| match e {
            Errno::NOENT => KernelError::InvalidArgument {
                op: OP,
                detail: "handle does not name an exported allocation".into(),
            },
            e => KernelError::Driver {
                op: OP,
                code: i64::from(e.raw_os_error()),
                message: e.to_string(),
            },
        })?;
        let base = match usize::try_from(offset) {
            Ok(off) if off < len => map_base + off as u64,
            _ => {
                // SAFETY: just mapped by `import` above, never handed out.
                let _ = unsafe { shm::unmap(map_base, len) };
                return Err(malformed());
            }
        };
        self.imports().insert(base, (map_base, len));
        Ok(ImportedMemory {
            ptr: DevicePtr {
                base,
                byte_offset: 0,
            },
            device: self.device,
        })
    }

    unsafe fn close(&self, mapping: ImportedMemory) -> Result<()> {
        const OP: &str = "ipc_close";
        let (map_base, len) = (mapping.device == self.device)
            .then(|| self.imports().remove(&mapping.ptr.base))
            .flatten()
            .ok_or_else(|| KernelError::InvalidArgument {
                op: OP,
                detail: "mapping is not an open import of this context".into(),
            })?;
        // SAFETY: `map_base`/`len` are what `import` recorded, and removing the entry
        // above makes this the only unmap of it.
        unsafe { shm::unmap(map_base, len) }.map_err(|e| KernelError::Driver {
            op: OP,
            code: i64::from(e.raw_os_error()),
            message: e.to_string(),
        })
    }
}
