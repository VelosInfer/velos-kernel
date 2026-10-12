//! Device discovery and explicitly opened runtime contexts.

use std::time::Duration;

use crate::error::Result;
use crate::graph::GraphPool;
use crate::identity::{BackendId, ContextId, DeviceId};
use crate::memory::{BufferSlice, Region, RegionDesc};
use crate::module::{Module, ModuleBlob};
use crate::stream::{Stream, StreamDesc};

/// Runtime capability contract, independent of dtype and operator support.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct Capabilities {
    /// Reserved virtual ranges with explicit physical mapping.
    pub vmm: bool,
    /// Native graph lowering; absent means software replay of adapted commands.
    pub native_graph: bool,
    /// Priority hints can affect scheduling; absence preserves ordering semantics.
    pub stream_priority: bool,
    /// Timed event support.
    pub timestamp: bool,
    /// Host-coherent placement support.
    pub coherent_host: bool,
    /// Future graph-control extension; must be false until its API is implemented.
    pub conditional_nodes: ConditionalKinds,
    /// Future device-side node-update extension; initially false.
    pub device_updatable_nodes: bool,
}

/// Individually reported graph-control forms, reserved for a future extension.
#[derive(Debug, Clone, Copy, Default)]
pub struct ConditionalKinds {
    /// IF nodes.
    pub if_node: bool,
    /// WHILE nodes.
    pub while_node: bool,
    /// SWITCH nodes.
    pub switch_node: bool,
}

/// Queried device facts; do not infer runtime capabilities from architecture names.
#[derive(Debug, Clone)]
pub struct DeviceProperties {
    /// Human-readable name.
    pub name: String,
    /// Stable backend-defined hardware UUID, if available.
    pub uuid: Option<[u8; 16]>,
    /// Opaque architecture name interpreted by the kernel layer.
    pub arch: String,
    /// Total device memory in bytes.
    pub total_memory: u64,
    /// Number of compute units.
    pub compute_units: u32,
    /// SIMD width; CPU may report 1.
    pub simd_width: u32,
    /// Shared-memory limit per block, if the execution model has this concept.
    pub max_shared_memory_per_block: Option<u64>,
    /// Guaranteed allocation alignment, at least 256 bytes.
    pub min_alloc_alignment: u64,
    /// Mapping granularity when VMM is supported.
    pub vmm_granularity: Option<u64>,
    /// Measured or documented timestamp resolution, if known.
    pub timestamp_resolution: Option<Duration>,
    /// Native launch limits; `None` requires a command adapter for raw kernels.
    pub launch_limits: Option<LaunchLimits>,
}

/// Limits for the runtime's three-dimensional native kernel launch model.
#[derive(Debug, Clone, Copy)]
pub struct LaunchLimits {
    /// Per-dimension grid maxima.
    pub max_grid: [u32; 3],
    /// Per-dimension block maxima.
    pub max_block: [u32; 3],
    /// Maximum product of block dimensions.
    pub max_threads_per_block: u32,
}

/// Physical topology information; core operations still reject cross-context use.
#[derive(Debug, Clone)]
pub struct LinkInfo {
    /// Backend-defined link description.
    pub kind: String,
    /// Whether a future explicit peer-access extension can reach the peer.
    pub peer_access: bool,
}

/// A backend's device enumeration and runtime-open factory.
pub trait Platform: Send + Sync {
    /// Stable backend namespace.
    fn id(&self) -> BackendId;
    /// Enumerates visible devices without opening their runtime contexts.
    fn devices(&self) -> Result<Vec<DeviceId>>;
    /// Queries facts for a visible device.
    fn properties(&self, device: DeviceId) -> Result<DeviceProperties>;
    /// Opens a distinct context; must not silently return a process default.
    fn open(&self, device: DeviceId) -> Result<Device>;
    /// Returns topology information, or None when no relation is known.
    fn link(&self, a: DeviceId, b: DeviceId) -> Result<Option<LinkInfo>>;
}

shared_handle!(
    Device,
    DeviceBackend,
    "An explicitly opened runtime context on one physical device."
);

impl Device {
    /// Selected physical device.
    pub fn id(&self) -> DeviceId {
        self.0.id()
    }
    /// Resource ownership identity for this open instance.
    pub fn context(&self) -> ContextId {
        self.0.context()
    }
    /// Immutable queried properties.
    pub fn properties(&self) -> &DeviceProperties {
        self.0.properties()
    }
    /// Immutable runtime capability contract.
    pub fn capabilities(&self) -> &Capabilities {
        self.0.capabilities()
    }
    /// Creates an explicit stream; there is no default stream.
    pub fn create_stream(&self, desc: StreamDesc) -> Result<Stream> {
        self.0.create_stream(desc)
    }
    /// Cold-path region creation; forbidden during this context's recording.
    pub fn create_region(&self, desc: RegionDesc) -> Result<Region> {
        self.0.create_region(desc)
    }
    /// Creates a pool bound permanently to launch_stream; creation does not execute work.
    ///
    /// The backing must be mapped device-accessible storage in this context.
    /// Concurrent pools must have disjoint backing ranges; disjoint slices of
    /// one Region are allowed. Aliasing pools must never execute concurrently.
    pub fn create_graph_pool(
        &self,
        backing: BufferSlice,
        launch_stream: &Stream,
    ) -> Result<GraphPool> {
        self.0.create_graph_pool(backing, launch_stream)
    }
    /// Cold-path module load, forbidden during recording; unsupported formats fail explicitly.
    pub fn load_module(&self, blob: ModuleBlob<'_>) -> Result<Module> {
        self.0.load_module(blob)
    }
    /// Drains accepted work, including submissions lacking a public completion event.
    ///
    /// Concurrent new submission must be externally excluded. Success clears
    /// recoverable NeedsDrain states and finishes pending closes. Timeout leaves
    /// them pending, never cancels work. Forbidden during recording; DeviceLost
    /// is unrecoverable. None means an unbounded wait.
    pub fn drain(&self, timeout: Option<Duration>) -> Result<()> {
        self.0.drain(timeout)
    }
}
