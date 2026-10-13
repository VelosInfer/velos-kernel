//! Object-safe resource contracts implemented by the runtime execution engine.
//!
//! # Responsibility boundary for this interface milestone
//!
//! Public handles currently forward operations to these traits. Shared helpers
//! supply binding validation, static layout, recording lifecycle transitions,
//! pool coordination metadata, final recording dependency and address-range checks. Submission
//! locking, full context validation, native stream/recording integration, event
//! recycling and capture/replay are **not implemented yet**. Implementations must
//! supply the complete contract;
//! later a common engine should implement these traits and call smaller vendor
//! primitives underneath, without changing caller-visible handles.
//!
//! All resource identities and metadata are stable, accurately identify owners,
//! and never reuse local identities. Send + Sync implementations serialize
//! submissions, preserve device/host visibility, reject foreign contexts, and
//! enforce all recording/resource rules documented on the public handles. They
//! retain in-flight resources independently of public handle lifetime. DeviceLost
//! rejects operations except infallible immutable identity/metadata accessors.
//! Recorded dependencies and recording-owned slices retain session provenance.
//! Metadata observation (properties, identities, bindings) never synchronizes.
//!
//! Every fallible operation reports accurate SubmissionProgress. Preflight
//! failures are None; errors after enqueue cannot pretend to be preflight errors.
//! Partial/Unknown launch failure retains resources and blocks pool reuse until
//! drain. No default implementations simulate success or capability support.
//!
//! Traits are unsafe because false completion observations or premature resource
//! destruction can invalidate the safety assumptions of otherwise correct callers.

use std::any::Any;
use std::ptr::NonNull;
use std::sync::Arc;
use std::time::Duration;

use crate::device::{Capabilities, DeviceProperties};
use crate::error::Result;
use crate::event::{Event, EventPosition, TimedEvent};
use crate::graph::{
    BindingFingerprint, ExternalBinding, Graph, GraphExec, GraphMode, GraphPool, GraphRecording,
    RecordingState,
};
use crate::identity::{ContextId, DeviceId, RecordingId, RegionId, StreamId};
use crate::interop::{CommandResources, NativeStreamHandle, ReplayCommand};
use crate::memory::{
    BufferSlice, ByteRange, DeviceAddress, Placement, Region, RegionDesc, RegionState,
};
use crate::module::{Function, KernelArgs, LaunchCfg, Module, ModuleBlob};
use crate::stream::{Priority, Stream, StreamDesc};

/// Implementation-facing native resource resolution after a context check.
/// This is supplied automatically to concrete backend resource implementations.
pub trait BackendResource: Any {
    /// Concrete resource object; never use its type as a context identity.
    fn as_any(&self) -> &dyn Any;
}

impl<T: Any> BackendResource for T {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Complete implementation behind a Device handle.
///
/// # Safety
/// Must uphold this module's contracts and Device's creation/drain semantics;
/// factories return resources in this context and retain it for their lifetime.
pub unsafe trait DeviceBackend: BackendResource + Send + Sync + 'static {
    /// Physical selection.
    fn id(&self) -> DeviceId;
    /// Unique open-instance identity.
    fn context(&self) -> ContextId;
    /// Immutable queried facts.
    fn properties(&self) -> &DeviceProperties;
    /// Truthful capability contract.
    fn capabilities(&self) -> &Capabilities;
    /// Explicit stream factory; see Device::create_stream.
    fn create_stream(&self, desc: StreamDesc) -> Result<Stream>;
    /// Cold allocation factory; see Device::create_region.
    fn create_region(&self, desc: RegionDesc) -> Result<Region>;
    /// Fixed-stream pool factory; see Device::create_graph_pool.
    fn create_graph_pool(&self, backing: BufferSlice, launch_stream: &Stream) -> Result<GraphPool>;
    /// Owns any bytes needed after the call; see Device::load_module.
    fn load_module(&self, blob: ModuleBlob<'_>) -> Result<Module>;
    /// Covers private boundaries and pending closes; see Device::drain.
    fn drain(&self, timeout: Option<Duration>) -> Result<()>;
}

/// Stable virtual range and physical mapping implementation.
///
/// # Safety
/// Must uphold Region's bounds/state, mapping, close and last-owner Drop rules.
/// Drop cannot free storage before device uses complete, even if events were dropped.
pub unsafe trait RegionBackend: BackendResource + Send + Sync + 'static {
    /// Stable allocation identity.
    fn id(&self) -> RegionId;
    /// Immutable positive byte length.
    fn len(&self) -> u64;
    /// Whether the reserved range is empty; valid regions return false.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Immutable address origin.
    fn address(&self) -> DeviceAddress;
    /// Current lifecycle; failed device reports DeviceLost.
    fn state(&self) -> Result<RegionState>;
    /// Maps according to Region::map semantics.
    ///
    /// # Safety
    /// Caller excludes pending and concurrent accesses/close/mapping changes.
    unsafe fn map(&self, range: ByteRange, placement: Placement) -> Result<()>;
    /// Unmaps according to Region::unmap semantics.
    ///
    /// # Safety
    /// Caller excludes pending and concurrent accesses/close/mapping changes.
    unsafe fn unmap(&self, range: ByteRange) -> Result<()>;
    /// Accepts close according to Region::close_after semantics.
    ///
    /// # Safety
    /// Fence set covers all accesses and caller excludes future accesses.
    unsafe fn close_after(&self, after: &[Event]) -> Result<()>;
    /// Resolves a host-accessible fully mapped range, validating bounds and state.
    ///
    /// # Safety
    /// Caller upholds BufferSlice::host_address's pointer lifetime and aliasing rules.
    unsafe fn host_address(&self, range: ByteRange) -> Result<NonNull<u8>>;
}

/// Complete ordered submission gate; primitives and adapters enter the same gate.
///
/// # Safety
/// Must uphold Stream's ordering, context, retention, recording and interop rules.
/// Recycled events cannot change any already-submitted wait's meaning. Concurrent
/// submissions linearize under a lock; overlapping calls are not ordered by return.
pub unsafe trait StreamBackend: BackendResource + Send + Sync + 'static {
    /// Immutable queue identity.
    fn id(&self) -> StreamId;
    /// Requested hint.
    fn priority(&self) -> Priority;
    /// Copy contract from Stream::copy.
    ///
    /// # Safety
    /// Caller guarantees valid, non-overlapping, initialized and ordered ranges.
    unsafe fn copy(&self, dst: &BufferSlice, src: &BufferSlice) -> Result<()>;
    /// Byte-fill contract from Stream::fill_u8.
    ///
    /// # Safety
    /// Caller guarantees destination lifetime, mapping and conflict ordering.
    unsafe fn fill_u8(&self, dst: &BufferSlice, value: u8) -> Result<()>;
    /// Native-launch contract from Stream::launch; retain arguments and function.
    ///
    /// # Safety
    /// Caller guarantees ABI correctness, declared memory accesses and ordering.
    unsafe fn launch(&self, function: &Function, cfg: LaunchCfg, args: &KernelArgs) -> Result<()>;
    /// Adapter gate from Stream::submit; never encode during software recording.
    ///
    /// # Safety
    /// Caller guarantees resource validity, prepared state and conflict ordering.
    unsafe fn submit(&self, command: Arc<dyn ReplayCommand>) -> Result<()>;
    /// Fresh eager marker or recorded dependency; see Stream::record.
    fn record(&self) -> Result<Event>;
    /// Timestamp marker; forbidden during recording.
    fn record_timed(&self) -> Result<TimedEvent>;
    /// Safe dependency operation; see Stream::wait.
    fn wait(&self, event: &Event) -> Result<()>;
    /// Starts the owner-thread session, checking pool/context/stream/Busy.
    fn begin_record(&self, pool: &GraphPool) -> Result<GraphRecording>;
    /// Scoped interop contract from Stream::with_native_submission.
    ///
    /// # Safety
    /// Caller supplies complete resources and a callback obeying scoped restrictions.
    unsafe fn with_native_submission(
        &self,
        resources: CommandResources,
        callback: &mut dyn FnMut(NativeStreamHandle) -> Result<()>,
    ) -> Result<()>;
}

/// Immutable eager or recorded event implementation.
///
/// # Safety
/// Must uphold Event's completion, visibility and recording restrictions. Resource
/// reuse must synchronize with concurrent waits; false completion is never allowed.
pub unsafe trait EventBackend: BackendResource + Send + Sync + 'static {
    /// Immutable position, not a mutable native event record.
    fn position(&self) -> EventPosition;
    /// Non-blocking completion observation.
    fn query(&self) -> Result<bool>;
    /// Timeout-aware host wait; see Event::synchronize.
    fn synchronize(&self, timeout: Option<Duration>) -> Result<()>;
}

/// Timestamp resource implementation.
///
/// # Safety
/// Must uphold TimedEvent's completion and retention contract. Native timing
/// resources are not recycled merely because a public handle is dropped.
pub unsafe trait TimedEventBackend: BackendResource + Send + Sync + 'static {
    /// The immutable completion point associated with this timestamp.
    fn as_event(&self) -> &Event;
    /// Same-context completed-endpoint timing query.
    fn elapsed(&self, start: &TimedEvent) -> Result<Duration>;
}

/// Static shared storage metadata and internal launch/recording coordination.
///
/// # Safety
/// Must uphold GraphPool's fixed-stream and non-overlap contracts. Retain backing;
/// internal coordination must be shared by all graphs made from this pool.
/// `graph::GraphPoolCoordinator<Event>` supplies fixed-stream checks, recording
/// ownership, pending-boundary tracking and NeedsDrain metadata. It still requires
/// the implementation's submission gate, accurate completion and resource retention.
pub unsafe trait GraphPoolBackend: BackendResource + Send + Sync + 'static {
    /// Immutable backing range.
    fn backing(&self) -> &BufferSlice;
    /// Immutable launch-stream identity.
    fn launch_stream(&self) -> StreamId;
}

/// Owner-thread recording guard; implementations must provide abort cleanup in Drop.
///
/// # Safety
/// Must uphold GraphRecording's session, bump-layout, whitelist, invalidation,
/// join and cleanup semantics. end/abort consume the object but must also clean up
/// on failure; Drop releases all participant streams and recording-owned slices.
/// graph::RecordingLifecycle supplies transition/error-preservation logic; its
/// callbacks and the resource-owning guard still perform native/pool/stream cleanup.
/// graph::RecordingDependencies tracks runtime-visible stream tails and final joins;
/// recorded event implementations retain its immutable RecordingPoint privately.
/// graph::RecordingAddressSpace checks complete declared ranges and recording
/// provenance; the engine still retains owners and checks live mappings/resources.
/// A cleanup failure must be handled even when end preserves an earlier error.
pub unsafe trait RecordingBackend: BackendResource + 'static {
    /// Session identity.
    fn id(&self) -> RecordingId;
    /// Selected lowering.
    fn mode(&self) -> GraphMode;
    /// Metadata-only phase snapshot.
    fn state(&self) -> RecordingState;
    /// Cold host-side bump allocation from this session's offset-zero cursor.
    /// graph::GraphMemoryPlanner provides shared bounds/alignment planning. Resolve
    /// its pool-relative range against backing, and invalidate the recording on
    /// any planning or slice-creation error. Confirm actual address alignment;
    /// opaque buffer bases must supply the required native alignment guarantee.
    fn alloc(&mut self, len: u64, align: u64) -> Result<BufferSlice>;
    /// Registers external storage before use, rejecting duplicate names.
    fn declare_external(&mut self, binding: ExternalBinding) -> Result<()>;
    /// Validates final joins and releases recording ownership on every outcome.
    fn end(self: Box<Self>) -> Result<Graph>;
    /// Aborts and cleans up on every outcome.
    fn abort(self: Box<Self>) -> Result<()>;
}

/// Immutable graph definition implementation.
///
/// # Safety
/// Must retain commands, stable bindings, pool and prepared resources independently
/// of recording guard lifetime; instantiated executables retain their own ownership.
pub unsafe trait GraphBackend: BackendResource + Send + Sync + 'static {
    /// Definition's shared pool.
    fn pool(&self) -> &GraphPool;
    /// Immutable external fingerprints.
    fn bindings(&self) -> &[BindingFingerprint];
    /// Creates executable state without executing the graph.
    fn instantiate(&self) -> Result<GraphExec>;
    /// Runtime-visible diagnostic graph.
    fn dump_dot(&self) -> Result<String>;
}

/// Atomic graph submission, retention and failure tracking implementation.
///
/// # Safety
/// Must uphold GraphExec::launch, including zero-work preflight errors, completion
/// of all branches, and internal ownership after public handles/events are dropped.
/// Binding comparison can use graph::validate_external_bindings during preflight,
/// after device-health/context checks and before any command is submitted. Resource
/// and pool checks remain under the same submission gate; the helper does not
/// observe memory mappings, recording state, or device completion.
pub unsafe trait GraphExecBackend: BackendResource + Send + Sync + 'static {
    /// Executable's shared coordination domain.
    fn pool(&self) -> &GraphPool;
    /// External contract retained from its Graph.
    fn bindings(&self) -> &[BindingFingerprint];
    /// Submits atomically with marker and pool bookkeeping.
    ///
    /// # Safety
    /// Caller guarantees mapped/live storage and ordered pool/external/eager access.
    unsafe fn launch(&self, stream: &Stream, bindings: &[ExternalBinding]) -> Result<Event>;
}

/// Backend module ownership and symbol resolution.
///
/// # Safety
/// Returned functions retain the native module and context; neither is unloaded
/// before captured or executing launches complete, including after handle Drop.
pub unsafe trait ModuleBackend: BackendResource + Send + Sync + 'static {
    /// Owning context.
    fn context(&self) -> ContextId;
    /// Resolve a symbol, returning an independently retaining handle.
    fn function(&self, name: &str) -> Result<Function>;
}

/// Metadata and native ownership behind a Function.
///
/// # Safety
/// Context/name remain stable; native entry point and its module stay valid until
/// every retained execution or graph completes. Backend launch lowering resolves
/// this handle to the matching vendor entry point, never by address guessing.
pub unsafe trait FunctionBackend: BackendResource + Send + Sync + 'static {
    /// Owning context.
    fn context(&self) -> ContextId;
    /// Diagnostic symbol name.
    fn name(&self) -> &str;
}
