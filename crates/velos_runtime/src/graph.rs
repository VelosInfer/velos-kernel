//! Address-stable graph capture and replay over a caller-provided static pool.

use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::Arc;

use crate::backend::RecordingBackend;
use crate::error::Result;
use crate::event::Event;
use crate::identity::{ContextId, RecordingId, RegionId, StreamId};
use crate::memory::BufferSlice;
use crate::stream::Stream;

mod addresses;
mod bindings;
mod dependencies;
mod layout;
mod lifecycle;
mod pool;

pub use addresses::{RecordingAddressSpace, RecordingRange};
pub use bindings::{validate_binding_fingerprints, validate_external_bindings};
pub use dependencies::{RecordingDependencies, RecordingPoint};
pub use layout::GraphMemoryPlanner;
pub use lifecycle::{RecordingLifecycle, RecordingPhase};
pub use pool::{GraphPoolCoordinator, GraphPoolPhase};

/// Caller-interned binding name, such as `input_ids`; not an allocation identity.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BindingKey(pub Arc<str>);

/// Exact caller-interned layout identity; runtime does not interpret tensor layouts.
///
/// The caller must not reuse a token for a different dtype/shape/stride contract.
/// Passing a hash instead makes collision avoidance the caller's responsibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LayoutToken(pub u64);

/// A named stable external range; launch does not rebind captured pointer addresses.
#[derive(Debug, Clone)]
pub struct ExternalBinding {
    /// Unique key within the graph; duplicates are InvalidArgument.
    pub key: BindingKey,
    /// Complete declared access range, retaining its region owner.
    pub buffer: BufferSlice,
    /// Operator-defined exact layout identity.
    pub layout: LayoutToken,
}

/// Immutable binding identity snapshot. New RegionId detects reused addresses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindingFingerprint {
    /// Binding slot name.
    pub key: BindingKey,
    /// Allocation identity including its context.
    pub region: RegionId,
    /// Range origin within the allocation.
    pub offset: u64,
    /// Declared byte span.
    pub len: u64,
    /// Operator layout identity.
    pub layout: LayoutToken,
}

impl ExternalBinding {
    /// Computes identity from owned metadata, never from user-supplied raw addresses.
    /// Does not assert that the storage is currently mapped or usable.
    pub fn fingerprint(&self) -> BindingFingerprint {
        BindingFingerprint {
            key: self.key.clone(),
            region: self.buffer.region().id(),
            offset: self.buffer.offset(),
            len: self.buffer.len(),
            layout: self.layout,
        }
    }
}

/// Lowering selected for this recording; software may reject native-only commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphMode {
    /// Host command-list replay with owned command and argument data.
    Software,
    /// Native graph capture covering compatible third-party submissions.
    Native,
}

/// Current recording phase; terminal objects are consumed by end/abort.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordingState {
    /// Commands can still be recorded.
    Recording,
    /// First error retained; subsequent recording submissions are rejected.
    Invalidated,
}

shared_handle!(
    GraphPool,
    GraphPoolBackend,
    "A static backing range and fixed launch-stream serialization domain."
);
shared_handle!(
    Graph,
    GraphBackend,
    "An immutable graph definition retaining commands, bindings, pool, and library resources."
);
shared_handle!(
    GraphExec,
    GraphExecBackend,
    "An instantiated graph whose in-flight resources outlive all public handle drops."
);

impl GraphPool {
    /// Owning context.
    pub fn context(&self) -> ContextId {
        self.0.backing().region().id().context
    }
    /// Pool storage; overlapping pools do not permit concurrent execution.
    pub fn backing(&self) -> &BufferSlice {
        self.0.backing()
    }
    /// Available byte capacity; each recording allocates independently from offset zero.
    pub fn capacity(&self) -> u64 {
        self.backing().len()
    }
    /// Permanently associated launch stream. An event wait does not permit switching it.
    pub fn launch_stream(&self) -> StreamId {
        self.0.launch_stream()
    }
}

/// Thread-confined recording guard; dropping it must abort and release all participants.
///
/// !Send and !Sync even if an implementation happens to use synchronized native
/// resources. Owning thread performs all recording submissions. Other threads may
/// not submit to participating streams. Recorded data must own all replay inputs.
///
/// ```compile_fail
/// use velos_runtime::GraphRecording;
/// fn requires_send<T: Send>() {}
/// requires_send::<GraphRecording>();
/// ```
///
/// ```compile_fail
/// use velos_runtime::GraphRecording;
/// fn requires_sync<T: Sync>() {}
/// requires_sync::<GraphRecording>();
/// ```
pub struct GraphRecording {
    inner: Box<dyn RecordingBackend>,
    thread_confined: PhantomData<Rc<()>>,
}

impl GraphRecording {
    /// Wraps an implementation whose Drop provides abort cleanup, including after errors.
    pub fn from_backend(implementation: Box<dyn RecordingBackend>) -> Self {
        Self {
            inner: implementation,
            thread_confined: PhantomData,
        }
    }
    /// Identity shared by all participating streams and recorded events.
    pub fn id(&self) -> RecordingId {
        self.inner.id()
    }
    /// Selected native or software lowering.
    pub fn mode(&self) -> GraphMode {
        self.inner.mode()
    }
    /// Current recording phase; metadata observation does not query device execution.
    pub fn state(&self) -> RecordingState {
        self.inner.state()
    }
    /// Allocates aligned storage from this recording's independent bump cursor.
    ///
    /// align must be a nonzero power of two; len must be positive. The returned
    /// slice is tagged with this session; abort invalidates it even if the backing
    /// Region remains Live. Overflow or pool exhaustion invalidates the recording.
    pub fn alloc(&mut self, len: u64, align: u64) -> Result<BufferSlice> {
        let id = self.id();
        let mut slice = self.inner.alloc(len, align)?;
        slice.recording = Some(id);
        Ok(slice)
    }
    /// Declares stable external storage before any command uses it.
    ///
    /// Duplicates are rejected; indirect pointer targets must also be declared.
    /// Graph-owned slices cannot masquerade as External bindings.
    pub fn declare_external(&mut self, binding: ExternalBinding) -> Result<()> {
        self.inner.declare_external(binding)
    }
    /// Ends recording, checking that every participant's final node reaches the root.
    ///
    /// Success resets streams to eager and retains graph resources. Any failure
    /// performs abort cleanup, invalidates allocations, and returns the original
    /// recording error if one exists. No eager device work is submitted by end.
    pub fn end(self) -> Result<Graph> {
        self.inner.end()
    }
    /// Discards the session and resets all participating streams and pool ownership.
    /// Failure must still attempt cleanup; unrecoverable cleanup marks DeviceLost.
    pub fn abort(self) -> Result<()> {
        self.inner.abort()
    }
}

impl Graph {
    /// Shared pool and fixed launch stream used by this definition.
    pub fn pool(&self) -> &GraphPool {
        self.0.pool()
    }
    /// Recorded external contract, in a stable diagnostic order.
    pub fn bindings(&self) -> &[BindingFingerprint] {
        self.0.bindings()
    }
    /// Instantiates without executing; failure leaves this graph reusable.
    pub fn instantiate(&self) -> Result<GraphExec> {
        self.0.instantiate()
    }
    /// Diagnostic DOT of runtime-visible structure; opaque library internals may be omitted.
    pub fn dump_dot(&self) -> Result<String> {
        self.0.dump_dot()
    }
}

impl GraphExec {
    /// Pool identity and serialization domain of this executable instance.
    pub fn pool(&self) -> &GraphPool {
        self.0.pool()
    }
    /// Recorded external contract, identical to the source Graph's contract.
    pub fn bindings(&self) -> &[BindingFingerprint] {
        self.0.bindings()
    }
    /// Validates bindings, submits, and records one eager completion boundary atomically.
    ///
    /// Stale, context mismatch, wrong pool stream, duplicate keys, and closed
    /// resources are preflight failures with zero submission. Repeated calls may
    /// queue on the fixed stream without a host wait. Partial/Unknown failure
    /// retains resources and marks the pool NeedsDrain until Device::drain succeeds.
    /// Completion covers all joined branches, including native graph work.
    ///
    /// # Safety
    /// All referenced storage must remain mapped and valid through completion.
    /// Caller orders conflicting External/eager accesses. Pool outputs must be
    /// consumed before the next same-pool launch; cross-stream consumers require
    /// both a producer wait and a consumer-completion wait on the pool stream.
    pub unsafe fn launch(&self, stream: &Stream, bindings: &[ExternalBinding]) -> Result<Event> {
        // SAFETY: caller satisfies storage lifetime and access-order requirements.
        unsafe { self.0.launch(stream, bindings) }
    }
}
