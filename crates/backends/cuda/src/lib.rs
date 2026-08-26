//! CUDA backend for the `hal_api` interface.
//!
//! The vendor runtime (cudarc, driver API) lives **only inside this crate** and
//! **only behind the `cuda` cargo feature**:
//!
//! - **feature off (default)** — cudarc is not compiled. `CudaBackend` is a
//!   truthful skeleton: [`KernelBackend::devices`] returns an empty list and
//!   [`KernelBackend::open`] fails, so the crate builds on any host (macOS, CI
//!   without a toolkit) and an engine playing by the discovery rules never
//!   reaches it. This is the state `docs/design/kernel-api.md` calls for:
//!   compiling in the backend must not initialise CUDA on a GPU-less host.
//! - **feature on** — the real backend. `dynamic-loading` makes cudarc dlopen
//!   `libcuda` at run time, so even this build needs no toolkit present and a
//!   driverless host reports zero devices rather than failing to link.
//!
//! # Scope
//!
//! This is the **plumbing layer**: discovery, context, allocator, streams,
//! events — the parts that map cleanly onto cudarc's driver API. The `Norm`
//! group's `rms_norm` is still a stub, so [`DeviceContext::capabilities`]
//! honestly reports no op groups; the real kernel (and the matching capability
//! entry) lands next.
//!
//! # Layout (mirrors the CPU reference backend)
//!
//! ```text
//! src/
//! ├── lib.rs      CudaBackend: discovery entry point (KernelBackend)
//! ├── error.rs    DriverError -> KernelError mapping          (cuda feature)
//! ├── context.rs  CudaCtx: properties, capabilities, handles  (cuda feature)
//! ├── stream.rs   CudaStreamHandle / CudaEventHandle          (cuda feature)
//! ├── alloc.rs    CudaAllocator: raw cuMemAlloc behind DevicePtr (cuda feature)
//! └── ops/        operator implementations, one file per group
//!     └── norm.rs   NormOps: rms_norm — stub until the kernel lands
//! ```

mod ops;

#[cfg(feature = "cuda")]
mod alloc;
#[cfg(feature = "cuda")]
mod context;
#[cfg(feature = "cuda")]
mod error;
#[cfg(feature = "cuda")]
mod stream;

use std::sync::Arc;

use hal_api::backend::{DeviceContext, KernelBackend};
use hal_api::device::{DeviceId, DeviceProperties};
use hal_api::error::{KernelError, Result};

pub(crate) const BACKEND_NAME: &str = "cuda";

/// The CUDA backend. Cheap and side-effect-free to construct; everything that
/// touches the driver happens in [`KernelBackend::open`] (and discovery).
#[derive(Debug, Default)]
pub struct CudaBackend;

#[cfg(feature = "cuda")]
impl KernelBackend for CudaBackend {
    fn name(&self) -> &'static str {
        BACKEND_NAME
    }

    fn devices(&self) -> Result<Vec<DeviceId>> {
        use cudarc::driver::result;
        use hal_api::device::DeviceKind;

        // No driver / no GPU is not an error — it is "zero CUDA devices", which
        // keeps a CUDA-enabled build harmless on a host that has no CUDA.
        if result::init().is_err() {
            return Ok(Vec::new());
        }
        let count = result::device::get_count().unwrap_or(0);
        Ok((0..count.max(0) as u32)
            .map(|index| DeviceId {
                kind: DeviceKind::Cuda,
                index,
            })
            .collect())
    }

    fn device_properties(&self, device: DeviceId) -> Result<DeviceProperties> {
        use hal_api::device::DeviceKind;
        if device.kind != DeviceKind::Cuda {
            return Err(KernelError::DeviceUnavailable(device));
        }
        context::properties_for(device)
    }

    fn open(&self, device: DeviceId) -> Result<Arc<dyn DeviceContext>> {
        use hal_api::device::DeviceKind;
        if device.kind != DeviceKind::Cuda {
            return Err(KernelError::DeviceUnavailable(device));
        }
        // Explicit primary-context creation — the deliberate init point the
        // interface's `open()` shape asks for.
        let ctx = cudarc::driver::CudaContext::new(device.index as usize)
            .map_err(|e| error::map_driver("open", e))?;
        Ok(Arc::new(context::CudaCtx::new(device, ctx)?))
    }
}

#[cfg(not(feature = "cuda"))]
impl KernelBackend for CudaBackend {
    fn name(&self) -> &'static str {
        BACKEND_NAME
    }

    fn devices(&self) -> Result<Vec<DeviceId>> {
        // Skeleton build: no cudarc compiled in, so no devices to report.
        Ok(Vec::new())
    }

    fn device_properties(&self, device: DeviceId) -> Result<DeviceProperties> {
        Err(KernelError::DeviceUnavailable(device))
    }

    fn open(&self, device: DeviceId) -> Result<Arc<dyn DeviceContext>> {
        let _ = device;
        Err(KernelError::BackendUnavailable(
            "cuda backend requires the `cuda` cargo feature (skeleton build)".into(),
        ))
    }
}
