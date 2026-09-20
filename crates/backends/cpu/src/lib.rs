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
//! ├── alloc.rs    CpuAllocator: heap allocation behind DevicePtr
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
mod ops;
mod stream;

use std::sync::Arc;

use hal_api::backend::{BackendPlugin, DeviceContext, KernelBackend};
use hal_api::device::{DeviceId, DeviceKind, DeviceProperties};
use hal_api::error::{KernelError, Result};

pub(crate) const BACKEND_NAME: &str = "cpu";

/// The reference CPU backend. Always reports exactly one device: `cpu:0`.
#[derive(Debug, Default)]
pub struct CpuBackend;

impl KernelBackend for CpuBackend {
    fn name(&self) -> &'static str {
        BACKEND_NAME
    }

    fn devices(&self) -> Result<Vec<DeviceId>> {
        Ok(vec![DeviceId {
            kind: DeviceKind::Cpu,
            index: 0,
        }])
    }

    fn device_properties(&self, device: DeviceId) -> Result<DeviceProperties> {
        context::properties_for(device)
    }

    fn open(&self, device: DeviceId) -> Result<Arc<dyn DeviceContext>> {
        if device.kind != DeviceKind::Cpu || device.index != 0 {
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
