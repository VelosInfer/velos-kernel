//! CPU `IpcMemory`: handle sharing inside one process, with the contract checks.
//!
//! The trait exists so a long-lived owner (a weight daemon) can keep device
//! memory across a worker's restart while the worker maps it again
//! (`memory.rs` docs). Host memory has no cross-process mapping in `std`, and
//! this backend takes no dependencies (see `vmem.rs`), so this implements the
//! *contract* the way `ops/collective.rs` does for ranks: "processes" are
//! threads of one process, which is enough to run the owner/worker protocol on a
//! host with no GPU.
//!
//! - `export` records the allocation in a process-global table and returns a
//!   handle naming it. The table is global, not per context, because the owner
//!   and the importer open their own contexts, exactly as two processes would.
//! - `import` resolves the handle and returns the same address. CUDA returns a
//!   different one, so code that works here by comparing exporter and importer
//!   pointers is already wrong there; do not rely on it.
//! - `close` only drops the importer's claim; the owner's memory is untouched.
//!
//! Two differences are not papered over. A handle exported by another process is
//! refused (the handle carries the exporter's pid) rather than silently
//! mapping nothing. And an import in the exporting process works here, whereas
//! CUDA's legacy IPC is understood to refuse it, so a same-process round trip
//! proves the protocol, not the driver. Nothing revokes an import when the
//! owner deallocates — the allocator does not know about this table, so the
//! "owner must outlive importers" rule stays the caller's to keep.
//!
//! Mirrors `crates/backends/cuda/src/ipc.rs` message-for-message where the
//! checks coincide, so a failure reads the same on either backend.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard, OnceLock};

use hal_api::device::DeviceId;
use hal_api::error::{KernelError, Result};
use hal_api::memory::{Allocation, ImportedMemory, IpcMemHandle, IpcMemory, IpcScope, MemoryKind};
use hal_api::tensor::DevicePtr;

/// Handle layout: the exporter's pid (`u32`, little endian) then the allocation
/// base (`u64`, little endian). Fixed width so a malformed handle is rejected by
/// length alone.
const HANDLE_BYTES: usize = 12;

/// One exported allocation, keyed by its base address in [`table`].
struct Exported {
    device: DeviceId,
    /// Imports currently open, so `close` can reject a close with no open.
    imports: usize,
}

/// The process-global export table. Every [`CpuIpcMemory`] shares it, which is
/// what stands in for the driver's cross-process handle namespace.
fn table() -> MutexGuard<'static, HashMap<u64, Exported>> {
    static TABLE: OnceLock<Mutex<HashMap<u64, Exported>>> = OnceLock::new();
    TABLE
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        // Nothing inside a critical section can panic, so a poisoned lock only
        // means an unwinding caller dropped the guard; the data is intact.
        .unwrap_or_else(|e| e.into_inner())
}

pub(crate) struct CpuIpcMemory {
    device: DeviceId,
}

impl CpuIpcMemory {
    pub(crate) fn new(device: DeviceId) -> Self {
        Self { device }
    }
}

impl IpcMemory for CpuIpcMemory {
    fn device(&self) -> DeviceId {
        self.device
    }

    fn scope(&self) -> IpcScope {
        // The export table is process-global and a foreign pid is refused.
        IpcScope::InProcess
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
        // Exporting the same allocation twice yields the same handle, as the
        // driver does; an existing entry keeps its open-import count.
        table()
            .entry(alloc.ptr.base)
            .or_insert(Exported { device: self.device, imports: 0 });
        let mut bytes = Vec::with_capacity(HANDLE_BYTES);
        bytes.extend_from_slice(&std::process::id().to_le_bytes());
        bytes.extend_from_slice(&alloc.ptr.base.to_le_bytes());
        Ok(IpcMemHandle(bytes))
    }

    unsafe fn import(&self, handle: &IpcMemHandle) -> Result<ImportedMemory> {
        const OP: &str = "ipc_import";
        let bytes: [u8; HANDLE_BYTES] =
            handle.0.as_slice().try_into().map_err(|_| KernelError::InvalidArgument {
                op: OP,
                detail: format!("cpu IPC handle is {HANDLE_BYTES} bytes, got {}", handle.0.len()),
            })?;
        let pid = u32::from_le_bytes(bytes[..4].try_into().expect("4-byte slice"));
        let base = u64::from_le_bytes(bytes[4..].try_into().expect("8-byte slice"));
        if pid != std::process::id() {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!(
                    "handle was exported by process {pid}; the cpu backend can only share \
                     within one process"
                ),
            });
        }
        let mut table = table();
        let Some(entry) = table.get_mut(&base) else {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: "handle does not name an exported allocation".into(),
            });
        };
        if entry.device != self.device {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!(
                    "handle was exported on {:?}, this context is {:?}",
                    entry.device, self.device
                ),
            });
        }
        entry.imports += 1;
        Ok(ImportedMemory { ptr: DevicePtr { base, byte_offset: 0 }, device: self.device })
    }

    unsafe fn close(&self, mapping: ImportedMemory) -> Result<()> {
        const OP: &str = "ipc_close";
        let mut table = table();
        match table.get_mut(&mapping.ptr.base) {
            Some(entry) if entry.device == self.device && entry.imports > 0 => {
                entry.imports -= 1;
                Ok(())
            }
            _ => Err(KernelError::InvalidArgument {
                op: OP,
                detail: "mapping is not an open import of this context".into(),
            }),
        }
    }
}
