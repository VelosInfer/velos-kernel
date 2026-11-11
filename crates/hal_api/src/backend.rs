//! Entry points: how the engine discovers a backend, opens a device, and gets
//! at the kernels.
//!
//! The handle chain is deliberately three levels deep:
//!
//! ```text
//! Registry            -- process-wide, "which backends exist on this host"
//!   -> KernelBackend  -- one per vendor runtime, "which devices does it drive"
//!        -> DeviceContext  -- one per device, owns allocator/streams/kernels
//!             -> Kernels   -- the operation surface the engine calls
//! ```
//!
//! Only the traits are here; the top of that chain is concrete machinery and
//! lives in [`registry`](crate::registry) (with [`executor`](crate::executor)
//! as its steady-state companion).
//!
//! Splitting backend from device context is what makes tensor parallelism
//! straightforward: one `KernelBackend` hands out N independent
//! `DeviceContext`s, each with its own streams and allocator, and the engine
//! drives them from N worker threads without any shared mutable state.

use core::any::Any;
use std::sync::Arc;

use crate::device::{Capabilities, DeviceId, DeviceProperties};
use crate::error::Result;
use crate::memory::{DeviceAllocator, IpcMemory, VirtualMemory};
use crate::stream::{ComputePartition, GraphCapture, Stream, StreamPriority};

/// A vendor runtime that can drive zero or more devices.
///
/// Constructing one is expected to be cheap and side-effect-free; anything that
/// touches the driver belongs in [`KernelBackend::open`], so that merely having
/// a CUDA backend compiled in does not initialise CUDA on a host without a GPU.
pub trait KernelBackend: Send + Sync {
    /// Stable identifier, used in configuration and error messages.
    fn name(&self) -> &'static str;

    /// Every device this backend can drive, in a stable enumeration order.
    fn devices(&self) -> Result<Vec<DeviceId>>;

    /// Static properties of one device, without opening a context on it.
    ///
    /// Cheap enough for the engine to call over all devices at start-up while
    /// deciding how to shard a model.
    fn device_properties(&self, device: DeviceId) -> Result<DeviceProperties>;

    /// Opens a usable context on `device`.
    ///
    /// Contexts are reference-counted and may be shared across threads. Opening
    /// the same device twice is allowed and returns independent contexts with
    /// independent streams, though they share the underlying device memory.
    fn open(&self, device: DeviceId) -> Result<Arc<dyn DeviceContext>>;
}

/// Everything the engine needs in order to run on one device.
///
/// This is the object the engine passes around. It owns the device's allocator,
/// mints its streams, and exposes its kernels; nothing above this layer ever
/// names a vendor API.
pub trait DeviceContext: Send + Sync {
    /// Device this context drives.
    fn device(&self) -> DeviceId;

    /// Name of the backend that produced this context.
    fn backend_name(&self) -> &'static str;

    /// Static hardware facts.
    fn properties(&self) -> &DeviceProperties;

    /// What this backend can actually do on this device.
    ///
    /// Queried once and cached: the engine specialises its execution plan from
    /// this and must not probe by trial launch.
    fn capabilities(&self) -> &Capabilities;

    /// Raw memory allocator for this device.
    fn allocator(&self) -> &dyn DeviceAllocator;

    /// Creates a new stream.
    ///
    /// The engine typically creates one per pipeline stage — compute, weight
    /// prefetch, KV offload — so that transfers overlap with compute.
    fn create_stream(&self, priority: StreamPriority) -> Result<Arc<dyn Stream>>;

    /// The context's default stream, for callers with no concurrency needs.
    fn default_stream(&self) -> &Arc<dyn Stream>;

    /// Graph capture support, when
    /// [`FeatureSet::graph_capture`](crate::device::FeatureSet::graph_capture)
    /// is set.
    fn graph_capture(&self) -> Option<&dyn GraphCapture>;

    /// Virtual-memory support, when
    /// [`FeatureSet::virtual_memory`](crate::device::FeatureSet::virtual_memory)
    /// is set.
    fn virtual_memory(&self) -> Option<&dyn VirtualMemory>;

    /// Cross-process sharing of device allocations, when
    /// [`FeatureSet::ipc_memory`](crate::device::FeatureSet::ipc_memory) is set.
    ///
    /// `None` by default, so a backend that cannot share memory needs no code.
    fn ipc_memory(&self) -> Option<&dyn IpcMemory> {
        None
    }

    /// Compute-unit partitioning, when
    /// [`FeatureSet::compute_partitioning`](crate::device::FeatureSet::compute_partitioning)
    /// is set.
    ///
    /// Returns the whole device as the root partition; everything finer comes
    /// from [`ComputePartition::split_off`].
    fn root_partition(&self) -> Option<&dyn ComputePartition>;

    /// The operation surface.
    fn kernels(&self) -> &dyn Kernels;

    /// Communicator bootstrap for collective operations, when the backend
    /// reports [`OpGroup::Collective`](crate::device::OpGroup::Collective).
    ///
    /// `None` on a context that cannot do collectives (the default): the CPU
    /// reference backend, or a CUDA build without the NCCL feature. See
    /// [`CommProvider`](crate::ops::collective::CommProvider) for the bootstrap
    /// shape.
    fn comm_provider(&self) -> Option<&dyn crate::ops::collective::CommProvider> {
        None
    }

    /// Escape hatch for backend-specific downcasting.
    fn as_any(&self) -> &dyn Any;
}

/// The complete operation surface of a device.
///
/// This is the seam the engine codes against. It gains one supertrait per
/// [`OpGroup`](crate::device::OpGroup) as the groups are declared;
/// [`NormOps`](crate::ops::norm::NormOps) landed first as the end-to-end
/// pathfinder, [`AttentionOps`](crate::ops::attention::AttentionOps) next.
///
/// Aggregating instead of exposing `Option<&dyn SomeOps>` accessors keeps
/// engine call sites free of unwrapping. A backend that lacks a group still
/// implements its methods, returning
/// [`KernelError::Unsupported`](crate::KernelError::Unsupported); the engine is
/// expected to have ruled that out via [`DeviceContext::capabilities`] long
/// before it issues a launch.
pub trait Kernels:
    crate::ops::norm::NormOps
    + crate::ops::attention::AttentionOps
    + crate::ops::matmul::MatmulOps
    + crate::ops::elementwise::ElementwiseOps
    + crate::ops::collective::CollectiveOps
    + crate::ops::position::PositionOps
    + crate::ops::transform::TransformOps
    + crate::ops::quant::QuantOps
    + crate::ops::gated_delta::GatedDeltaOps
    + crate::ops::sampling::SamplingOps
    + crate::ops::moe::MoeOps
    + Send
    + Sync
{
    /// Name of the backend implementing these kernels, for error attribution.
    fn backend_name(&self) -> &'static str;
}

/// Registration record for a backend that may or may not be usable on this host.
///
/// Backends are registered rather than hard-coded so that adding hardware
/// support is a new crate plus one registration call, with no edit to the
/// engine or to this crate.
pub trait BackendPlugin: Send + Sync {
    /// Identifier the resulting backend will report.
    fn name(&self) -> &'static str;

    /// Selection weight for
    /// [`Registry::select_best`](crate::registry::Registry::select_best); higher
    /// wins. The CPU reference backend sits lowest so it acts as the fallback.
    fn priority(&self) -> i32;

    /// Whether the host can actually use this backend right now: driver
    /// present, at least one device visible, runtime version acceptable.
    ///
    /// Must not panic and must not leave the driver initialised, since it is
    /// called for every registered plugin on every host.
    fn is_available(&self) -> bool;

    /// Instantiates the backend. Only called when [`BackendPlugin::is_available`]
    /// returned `true`.
    fn instantiate(&self) -> Result<Arc<dyn KernelBackend>>;
}
