//! Reference CPU backend for the `hal_api` interface.
//!
//! This backend exists to be *correct first*: every operation has a plain
//! scalar variant that serves as the semantics oracle other backends are
//! conformance-tested against. Faster variants (SIMD strips) may sit in
//! front of it, but they are held to the oracle by unit tests and are
//! selected through the same mechanism every backend uses: a compile-time
//! candidate set with cheap launch-time preconditions and the scalar variant
//! as the universal fallback (see `ops/norm.rs` for the pattern).
//!
//! # Execution model
//!
//! Enqueue equals run: every operation executes inline on the calling thread
//! before the entry point returns. That is a valid degenerate implementation
//! of the asynchrony contract (`kernel-api.md` §3.4) — all completion queries
//! trivially answer "done", and `FeatureSet::concurrent_streams` is reported
//! `false`.
//!
//! # Layout
//!
//! ```text
//! src/
//! ├── lib.rs      CpuBackend: discovery entry point (KernelBackend)
//! │               CpuPlugin:  registration record (BackendPlugin)
//! ├── context.rs  CpuContext: properties, capabilities, handle roots
//! ├── stream.rs   CpuStream / CpuEvent: inline-completion stream
//! ├── alloc.rs    CpuAllocator: heap / shared-memory allocation behind DevicePtr
//! ├── vmem.rs     CpuVirtualMemory: heap-slab VirtualMemory + accounting
//! ├── shm.rs      POSIX shared-memory blocks (rustix) behind Device memory
//! ├── ipc.rs      CpuIpcMemory: IpcMemory shared across processes
//! └── ops/        operator implementations, one file per group
//!     ├── norm.rs       NormOps: rms_norm (scalar oracle + NEON variant,
//!     │                 dispatched through hal_api::variant::VariantSet)
//!     ├── matmul.rs     MatmulOps: scalar FP8 grouped GEMM reference
//!     └── attention.rs  AttentionOps: scalar paged-prefill reference
//! ```
//!
//! Only [`CpuBackend`] and [`CpuPlugin`] are public: the engine drives
//! everything else through the trait objects returned by
//! [`KernelBackend::open`].

mod alloc;
mod context;
mod graph;
mod ipc;
mod ops;
mod shm;
mod stream;
mod vmem;

use std::sync::Arc;

use hal_api::backend::{BackendPlugin, DeviceContext, KernelBackend};
use hal_api::device::{DeviceId, DeviceKind, DeviceProperties};
use hal_api::error::{KernelError, Result};

pub(crate) const BACKEND_NAME: &str = "cpu";

/// Number of logical CPU "devices". Fixed at 4 for now, so a device-per-rank
/// tensor-parallel run — one rank bound to one device, exactly as on GPUs —
/// has several devices to bind to on a host with no GPU.
fn device_count() -> u32 {
    4
}

/// The reference CPU backend. Reports four logical devices (`cpu:0`..`cpu:3`)
/// so tensor-parallel code that binds one rank per device runs here.
#[derive(Debug, Default)]
pub struct CpuBackend;

impl KernelBackend for CpuBackend {
    fn name(&self) -> &'static str {
        BACKEND_NAME
    }

    fn devices(&self) -> Result<Vec<DeviceId>> {
        Ok((0..device_count())
            .map(|index| DeviceId {
                kind: DeviceKind::Cpu,
                index,
            })
            .collect())
    }

    fn device_properties(&self, device: DeviceId) -> Result<DeviceProperties> {
        context::properties_for(device)
    }

    fn open(&self, device: DeviceId) -> Result<Arc<dyn DeviceContext>> {
        if device.kind != DeviceKind::Cpu || device.index >= device_count() {
            return Err(KernelError::DeviceUnavailable(device));
        }
        Ok(Arc::new(context::CpuContext::new(device)?))
    }
}

/// Registration record for [`CpuBackend`].
///
/// Register this last-resort backend alongside every accelerator plugin: it is
/// available on every host, so `select_best` can always answer.
#[derive(Debug, Default)]
pub struct CpuPlugin;

impl BackendPlugin for CpuPlugin {
    fn name(&self) -> &'static str {
        BACKEND_NAME
    }

    /// Lowest possible weight: any accelerator that reports itself available
    /// outranks the reference backend.
    fn priority(&self) -> i32 {
        i32::MIN
    }

    /// A host always has a CPU.
    fn is_available(&self) -> bool {
        true
    }

    fn instantiate(&self) -> Result<Arc<dyn KernelBackend>> {
        Ok(Arc::new(CpuBackend))
    }
}
