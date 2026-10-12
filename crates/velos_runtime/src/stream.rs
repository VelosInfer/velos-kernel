//! Explicit ordered queues; concurrent submissions linearize under one submission gate.

use std::sync::Arc;

use crate::error::Result;
use crate::event::{Event, TimedEvent};
use crate::graph::{GraphPool, GraphRecording};
use crate::identity::StreamId;
use crate::interop::{CommandResources, NativeStreamHandle, ReplayCommand};
use crate::memory::BufferSlice;
use crate::module::{Function, KernelArgs, LaunchCfg};

/// Scheduling hint; unsupported hints are ignored without changing ordering.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Priority {
    /// Background work.
    Low,
    /// Normal work.
    #[default]
    Normal,
    /// Latency-sensitive work.
    High,
}

/// Stream creation request; no implicit current stream or compute partition.
#[derive(Debug, Clone, Copy, Default)]
pub struct StreamDesc {
    /// Scheduling hint.
    pub priority: Priority,
}

shared_handle!(
    Stream,
    StreamBackend,
    "A context-owned ordered queue with no implicit inter-stream dependencies."
);

impl Stream {
    /// Stable identity including owning context.
    pub fn id(&self) -> StreamId {
        self.0.id()
    }
    /// Priority requested at creation; support is reported by capabilities.
    pub fn priority(&self) -> Priority {
        self.0.priority()
    }
    /// Enqueues or records a complete non-overlapping copy. Equal zero lengths are a no-op.
    ///
    /// # Safety
    /// Both ranges must remain mapped and alive until completion; source must be
    /// initialized. Order all conflicting host/device accesses. In recording,
    /// both ranges must satisfy the declared graph address whitelist.
    pub unsafe fn copy(&self, dst: &BufferSlice, src: &BufferSlice) -> Result<()> {
        // SAFETY: caller satisfies range validity and access-order preconditions.
        unsafe { self.0.copy(dst, src) }
    }
    /// Enqueues or records byte fill; no typed tensor-fill semantics are implied.
    ///
    /// # Safety
    /// dst must be mapped, writable and alive through completion. Order conflicting
    /// accesses and declare this full range when recording.
    pub unsafe fn fill_u8(&self, dst: &BufferSlice, value: u8) -> Result<()> {
        // SAFETY: caller guarantees mapped destination and conflict ordering.
        unsafe { self.0.fill_u8(dst, value) }
    }
    /// Enqueues or records a native function launch; argument metadata is copied/retained.
    ///
    /// # Safety
    /// cfg/args must match the function ABI and all actual accesses must fit their
    /// declarations, including indirect targets. Memory is valid and conflicts
    /// ordered through completion. Scalar arguments are frozen during recording.
    pub unsafe fn launch(
        &self,
        function: &Function,
        cfg: LaunchCfg,
        args: &KernelArgs,
    ) -> Result<()> {
        // SAFETY: caller satisfies kernel ABI, memory and ordering preconditions.
        unsafe { self.0.launch(function, cfg, args) }
    }
    /// Unified submission gate for owned operator/library adapters.
    ///
    /// Eager invokes encode; software recording retains the command without
    /// invoking encode; native recording invokes it in capture. Unsupported
    /// capture invalidates the session. Dependencies are never inferred.
    ///
    /// # Safety
    /// All declared storage stays mapped and valid through completion; conflicting
    /// accesses are ordered. Prepared library state is ready and may not be mutated
    /// while recorded or executing commands use it.
    pub unsafe fn submit(&self, command: Arc<dyn ReplayCommand>) -> Result<()> {
        // SAFETY: caller supplies valid storage and prepared-state lifetime/order.
        unsafe { self.0.submit(command) }
    }
    /// Creates a fresh immutable eager completion marker or recorded dependency.
    /// On eager success the sequence increases strictly; failure never wraps it.
    pub fn record(&self) -> Result<Event> {
        self.0.record()
    }
    /// Creates a timestamp marker; forbidden during recording, requires timestamp support.
    pub fn record_timed(&self) -> Result<TimedEvent> {
        self.0.record_timed()
    }
    /// Orders subsequent work after event, including memory visibility.
    ///
    /// Same-stream eager waits are no-ops. Recording may wait only on the same
    /// session's recorded events; an idle stream joins that session when its owner
    /// thread waits on such an event. Completed eager waits may be elided only if
    /// visibility is preserved. Waiting never advances the source completed_seq.
    pub fn wait(&self, event: &Event) -> Result<()> {
        self.0.wait(event)
    }
    /// Starts thread-confined recording on the pool's permanently bound launch stream.
    ///
    /// Requires no active recording or unfinished launch in the pool (otherwise
    /// Busy); graph mode is chosen from device capabilities. No nested recording.
    /// Caller performs library initialization/warmup before beginning.
    pub fn begin_record(&self, pool: &GraphPool) -> Result<GraphRecording> {
        self.0.begin_record(pool)
    }
    /// Scoped one-shot native library submission, with explicit retention declarations.
    ///
    /// Software recording rejects this before invoking the callback. Native
    /// capture invokes it once and retains resources in the graph; eager retains
    /// resources until a private completion boundary, even without public record.
    /// Prefer submit with a ReplayCommand when software replay is required.
    ///
    /// # Safety
    /// Callback obeys CommandEncoder::with_native_submission restrictions. resources
    /// completely describes accesses and owners. Caller guarantees their mapping,
    /// initialization, and conflict ordering until completion.
    pub unsafe fn with_native_submission(
        &self,
        resources: CommandResources,
        callback: &mut dyn FnMut(NativeStreamHandle) -> Result<()>,
    ) -> Result<()> {
        // SAFETY: caller supplies declarations and a conforming scoped callback.
        unsafe { self.0.with_native_submission(resources, callback) }
    }
}
