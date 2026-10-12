//! Immutable synchronization points. Recorded dependencies are not completion events.

use crate::error::Result;
use crate::identity::{RecordingId, StreamId};
use std::time::Duration;

/// Position represented by an event; only eager positions have completion sequences.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventPosition {
    /// A real completion marker; sequence starts at 1 and never wraps or reuses.
    Eager {
        /// Owning source stream.
        stream: StreamId,
        /// Monotonically increasing source sequence.
        seq: u64,
    },
    /// A dependency location valid only for wait in this recording session.
    Recorded {
        /// Source recording session.
        recording: RecordingId,
        /// Logical source stream.
        stream: StreamId,
    },
}

shared_handle!(
    Event,
    EventBackend,
    "An immutable, cloneable stream position; it cannot be re-recorded."
);
shared_handle!(
    TimedEvent,
    TimedEventBackend,
    "A timed completion point retaining timestamp resources until safe reclamation."
);

impl Event {
    /// Immutable source position, including whether this is a graph dependency.
    pub fn position(&self) -> EventPosition {
        self.0.position()
    }
    /// Source stream identity.
    pub fn stream(&self) -> StreamId {
        match self.position() {
            EventPosition::Eager { stream, .. } | EventPosition::Recorded { stream, .. } => stream,
        }
    }
    /// Completion sequence for eager events; None for recorded dependencies.
    pub fn seq(&self) -> Option<u64> {
        match self.position() {
            EventPosition::Eager { seq, .. } => Some(seq),
            EventPosition::Recorded { .. } => None,
        }
    }
    /// Observes completion without blocking; only a backend observation advances completion.
    ///
    /// Recorded events fail with IllegalDuringRecord while their session is
    /// active and InvalidArgument afterwards. Any query is forbidden during a
    /// recording in this context. Completion provides host visibility only for
    /// host-accessible storage; device-local output still requires D2H.
    pub fn query(&self) -> Result<bool> {
        self.0.query()
    }
    /// Host wait; None waits indefinitely, Some(ZERO) performs one completion check.
    ///
    /// Timeout does not cancel work. Recorded events follow query's restrictions.
    /// Must be thread-safe with concurrent query, wait, and event-resource recycling.
    pub fn synchronize(&self, timeout: Option<Duration>) -> Result<()> {
        self.0.synchronize(timeout)
    }
}

impl TimedEvent {
    /// Immutable eager completion event associated with the same timestamp.
    /// Cloning this Event must retain everything needed for safe subsequent waits.
    pub fn as_event(&self) -> &Event {
        self.0.as_event()
    }
    /// Duration from start to self; both must be complete and in the same context.
    ///
    /// Returns NotReady before completion, InvalidArgument for incompatible
    /// endpoints. Caller must order start before self (same stream or explicit
    /// dependencies); the runtime cannot infer order between unrelated streams.
    /// Returns a nonnegative duration, rejecting an invalid endpoint ordering.
    pub fn elapsed(&self, start: &TimedEvent) -> Result<Duration> {
        self.0.elapsed(start)
    }
}
