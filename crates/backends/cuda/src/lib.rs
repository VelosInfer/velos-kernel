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
//! events — the parts that map cleanly onto cudarc's driver API. The operator
//! groups layer on top behind their own features, each reported by
//! [`DeviceContext::capabilities`] only when its kernel is actually linked in:
//! `Attention`/`Norm`/`Position`/`Sampling` under `flashinfer`,
//! `Elementwise`/`Transform`/`Quant`/`LinearAttention` under `velos_kernels`,
//! `Matmul` under `deepgemm`, and `Collective` under `nccl`. A featureless
//! `cuda` build honestly reports no op groups.
//!
//! # What cudarc is here for
//!
//! **The `sys` bindings and `dynamic-loading`, not the safe wrappers.** Generating
//! our own bindings would mean either running bindgen at build time (which needs
//! CUDA headers on the build host, breaking the promise above) or hand-writing
//! FFI declarations — and a wrong struct layout (`CUmemAllocationProp` has
//! reserved fields, `CUdevResource` wraps a union behind 92 bytes of padding) is
//! silent memory corruption rather than a compile error. That is the part worth
//! depending on someone else for.
//!
//! Which layer to reach for, in order of preference:
//!
//! 1. **`CudaContext`** — context lifetime only. Nothing else pairs
//!    `cuDevicePrimaryCtxRetain`/`Release` for us, and `bind_to_thread` has to
//!    come from the same object that owns the `CUcontext`.
//! 2. **`result::`** — cudarc's thin wrappers, where one exists whose signature
//!    is sufficient: device attributes, `malloc_sync`/`free_sync`,
//!    `mem_get_info`.
//! 3. **`sys::` + [`error::check`]** — everything else. Three things justify
//!    dropping to it, and every site should be one of them: cudarc has no
//!    wrapper (virtual memory, green contexts), its wrapper is missing a
//!    parameter (`new_stream()` has no priority, hence
//!    `cuStreamCreateWithPriority`), or a non-blocking query is needed
//!    (`cuStreamQuery`, `cuEventQuery` — `synchronize()` only blocks).
//!
//! Streams and events sit entirely in tier 3 as a consequence: see `stream.rs`.
//!
//! # Layout (mirrors the CPU reference backend)
//!
//! ```text
//! src/
//! ├── lib.rs      CudaBackend: discovery entry point (KernelBackend)
//! │               CudaPlugin:  registration record (BackendPlugin)
//! ├── error.rs    DriverError / CUresult -> KernelError mapping (cuda feature)
//! ├── context.rs  CudaCtx: properties, capabilities, handles  (cuda feature)
//! ├── stream.rs   CudaStreamHandle / CudaEventHandle          (cuda feature)
//! ├── graph.rs    CudaGraphCapture: stream-capture CUDA graphs (cuda feature)
//! ├── alloc.rs    CudaAllocator: raw cuMemAlloc behind DevicePtr (cuda feature)
//! ├── vmem.rs     CudaVirtualMemory: VMM reserve/map          (cuda feature)
//! ├── green.rs    CudaRootPartition: green-context SM splits  (cuda feature)
//! ├── ffi/        raw extern "C" bindings, one file per kernel source,
//! │   │           each gated on the feature that links its artifact
//! │   ├── flashinfer.rs  attention + RMSNorm  (flashinfer feature)
//! │   ├── velos_kernels.rs  our hand-written CUDA ops (velos_kernels feature)
//! │   ├── deepgemm.rs      grouped FP8 GEMM   (deepgemm feature)
//! │   └── nccl.rs          collectives        (nccl feature)
//! └── ops/        operator trait impls, one file per group; each calls into
//!     └── norm.rs   the matching `ffi` binding (or a stub when unlinked)
//! ```

mod ops;

#[cfg(feature = "velos_kernels")]
mod kernels;

// Raw FFI bindings, one submodule per external kernel source; each is gated on
// the feature that links its artifact (see `ffi/mod.rs`).
mod ffi;

#[cfg(feature = "cuda")]
mod alloc;
#[cfg(feature = "cuda")]
mod context;
#[cfg(feature = "cuda")]
mod error;
#[cfg(feature = "cuda")]
mod graph;
#[cfg(feature = "cuda")]
mod green;
#[cfg(feature = "cuda")]
mod ipc;
#[cfg(feature = "cuda")]
mod stream;
#[cfg(feature = "cuda")]
mod vmem;

use std::sync::Arc;

use hal_api::backend::{BackendPlugin, DeviceContext, KernelBackend};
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

/// Registration record for [`CudaBackend`].
///
/// The interesting part is [`BackendPlugin::is_available`], which must answer
/// **without** calling `cuInit`: it runs for every registered plugin on every
/// host, and `kernel-api.md` §3.13 requires it not to leave the driver
/// initialised. So it is a driver-*presence* probe, not a CUDA query:
///
/// - **`cuda` feature off** — always `false`. The skeleton build cannot open a
///   device, so claiming availability would only make `select_best` pick a
///   backend that fails on first use.
/// - **Linux** — device nodes. `/dev/nvidiactl` exists only once the kernel
///   module is loaded. Containers can expose any subset of numbered GPU
///   nodes, retaining host indices even when CUDA renumbers them from zero.
/// - **other platforms** — assumed present; there is no equally cheap probe, so
///   the authoritative answers remain [`KernelBackend::devices`] (empty list)
///   and [`KernelBackend::open`] (error).
#[derive(Debug, Default)]
pub struct CudaPlugin;

impl BackendPlugin for CudaPlugin {
    fn name(&self) -> &'static str {
        BACKEND_NAME
    }

    /// Above the CPU reference backend, leaving room both below (other
    /// general-purpose accelerators) and above (a deployment-specific backend).
    fn priority(&self) -> i32 {
        100
    }

    fn is_available(&self) -> bool {
        driver_visible()
    }

    fn instantiate(&self) -> Result<Arc<dyn KernelBackend>> {
        Ok(Arc::new(CudaBackend))
    }
}

/// Skeleton build: nothing to drive.
#[cfg(not(feature = "cuda"))]
fn driver_visible() -> bool {
    false
}

/// Kernel module loaded *and* at least one device visible here.
#[cfg(all(feature = "cuda", target_os = "linux"))]
fn driver_visible() -> bool {
    use std::path::Path;

    Path::new("/dev/nvidiactl").exists()
        && std::fs::read_dir("/dev").is_ok_and(|entries| {
            entries.flatten().any(|entry| is_gpu_node(entry.file_name().as_encoded_bytes()))
        })
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
fn is_gpu_node(name: &[u8]) -> bool {
    name.strip_prefix(b"nvidia")
        .is_some_and(|index| !index.is_empty() && index.iter().all(u8::is_ascii_digit))
}

#[cfg(all(test, feature = "cuda", target_os = "linux"))]
#[test]
fn gpu_nodes_need_not_start_at_zero() {
    for name in ["nvidia0", "nvidia1", "nvidia12"] {
        assert!(is_gpu_node(name.as_bytes()));
    }
    for name in ["nvidia", "nvidiactl", "nvidia-uvm", "nvidia-caps", "nvidia0foo", "foo1"] {
        assert!(!is_gpu_node(name.as_bytes()));
    }
}

/// No cheap probe available; defer the verdict to `devices()` / `open()`.
#[cfg(all(feature = "cuda", not(target_os = "linux")))]
fn driver_visible() -> bool {
    true
}
