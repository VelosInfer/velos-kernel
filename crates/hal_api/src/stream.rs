//! Asynchronous execution: streams, events, graph capture, and the per-launch
//! context every operation receives.
//!
//! # Asynchrony contract
//!
//! Every kernel operation *enqueues* work and returns as soon as the work is
//! submitted. A successful return means "accepted", never "finished".
//! Consequently:
//!
//! - operands must stay alive and untouched until the enqueued work completes,
//!   which the borrow checker cannot verify — the engine is responsible for it,
//!   normally by tying buffer reuse to an [`Event`];
//! - errors detected by the device (illegal address, numerical trap) surface at
//!   the next [`Stream::synchronize`] or subsequent enqueue, not at the call
//!   that caused them. Argument validation errors are still reported eagerly;
//! - operations enqueued on the same stream run in issue order; operations on
//!   different streams are unordered unless linked with events.

use core::any::Any;
use core::time::Duration;

use crate::device::DeviceId;
use crate::error::Result;
use crate::memory::Workspace;

/// Scheduling priority hint for a stream.
///
/// The engine uses this to keep latency-critical decode steps ahead of bulk
/// prefill work on backends that honour priorities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub enum StreamPriority {
    /// Background work: weight loading, KV offload, metric collection.
    Low,
    /// Default.
    #[default]
    Normal,
    /// Latency-critical work.
    High,
}

/// An ordered queue of device work.
///
/// Streams are cheap handles, shared as `Arc<dyn Stream>`, and are `Send` +
/// `Sync` so the engine can enqueue from whichever worker thread owns a stage.
/// Concurrent enqueues to the *same* stream are permitted but the resulting
/// order is unspecified, so the engine should keep one stream per pipeline stage.
pub trait Stream: Send + Sync {
    /// Device this stream submits to.
    fn device(&self) -> DeviceId;

    /// Priority the stream was created with.
    fn priority(&self) -> StreamPriority;

    /// Blocks the calling thread until all enqueued work has completed.
    ///
    /// This is where previously enqueued device-side failures are reported.
    fn synchronize(&self) -> Result<()>;

    /// Like [`Stream::synchronize`] but gives up after `timeout`, returning
    /// [`KernelError::Timeout`](crate::KernelError::Timeout). Lets a serving
    /// loop detect a hung device instead of blocking a worker forever.
    fn synchronize_timeout(&self, timeout: Duration) -> Result<()>;

    /// Returns whether all enqueued work has completed, without blocking.
    fn is_complete(&self) -> Result<bool>;

    /// Enqueues an event marker at the current point in the stream.
    ///
    /// Returning a fresh handle rather than filling a caller-provided one keeps
    /// event allocation a backend concern, since backends pool them differently.
    fn record_event(&self) -> Result<Box<dyn Event>>;

    /// Makes subsequent work on this stream wait for `event`.
    ///
    /// Returns [`KernelError::ForeignHandle`](crate::KernelError::ForeignHandle)
    /// if `event` was produced by a different backend.
    fn wait_event(&self, event: &dyn Event) -> Result<()>;

    /// Enqueues a host callback to run once preceding work completes.
    ///
    /// The callback runs on a backend-owned thread and must not touch this
    /// stream or block; it exists for releasing engine-side resources (freeing
    /// a KV block, completing a request future), nothing more.
    fn enqueue_host_callback(&self, callback: Box<dyn FnOnce() + Send + 'static>) -> Result<()>;

    /// Escape hatch for backend-specific downcasting, e.g. to hand a raw
    /// `cudaStream_t` to a vendor library the kernel layer does not wrap.
    fn as_any(&self) -> &dyn Any;
}

/// A synchronisation point recorded in a stream.
pub trait Event: Send + Sync {
    /// Device the event was recorded on.
    fn device(&self) -> DeviceId;

    /// Blocks the calling thread until the event has been reached.
    fn synchronize(&self) -> Result<()>;

    /// Returns whether the event has been reached, without blocking.
    fn is_complete(&self) -> Result<bool>;

    /// Device-side time from `start` to this event.
    ///
    /// Both events must be complete. Returns
    /// [`KernelError::Unsupported`](crate::KernelError::Unsupported) on backends
    /// without timing support.
    fn elapsed_since(&self, start: &dyn Event) -> Result<Duration>;

    /// Escape hatch for backend-specific downcasting.
    fn as_any(&self) -> &dyn Any;
}

/// Everything an operation needs besides its operands.
///
/// Passing a context struct instead of a bare `&dyn Stream` means later
/// additions — a profiling scope, a deterministic-mode flag, a capture hint —
/// do not touch the signature of every operation in the crate.
#[derive(Clone, Copy)]
pub struct LaunchCtx<'a> {
    /// Stream the work is enqueued on.
    pub stream: &'a dyn Stream,
    /// Scratch memory for this launch. Zero-sized unless the operation's
    /// `*_workspace_size` query asked for more.
    pub workspace: Workspace<'a>,
}

/// What an operation reports back about the launch it just submitted.
///
/// The mirror of [`LaunchCtx`], and it exists for the same reason: facts that
/// only the backend knows travel out through one struct, so adding another —
/// bytes of workspace actually used, whether a fast path was declined — does not
/// touch the signature of every operation in the crate.
///
/// It describes *submission*, never completion: an operation returns as soon as
/// the work is enqueued, so nothing in here can say anything about how the
/// kernel fared. Reporting is also best-effort — a backend that has nothing to
/// say returns [`LaunchInfo::default`], which is why every field is optional.
///
/// Constructed through [`LaunchInfo::with_variant`] and [`LaunchInfo::default`]
/// rather than by struct literal, so that later fields are not a breaking change
/// for backends.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct LaunchInfo {
    /// Name of the implementation the backend picked, when it has variants to
    /// pick from. Filled automatically when dispatching through a
    /// [`VariantSet`](crate::variant::VariantSet); `None` means the backend has
    /// one implementation, or chose not to report which it ran.
    pub variant: Option<&'static str>,
}

impl LaunchInfo {
    /// Reports the implementation that ran, e.g.
    /// [`Variant::name`](crate::variant::Variant::name).
    pub const fn with_variant(name: &'static str) -> Self {
        Self {
            variant: Some(name),
        }
    }
}
/// Recording a fixed sequence of launches for cheap replay.
///
/// Autoregressive decode issues the same few hundred launches every step, where
/// per-launch submission cost is a significant share of the step. Capturing the
/// sequence once and replaying it collapses that to a single submission.
///
/// Captured work must be shape-stable and address-stable: the engine has to
/// keep operand pointers fixed across replays, which is why it pads batches to
/// bucket sizes when this feature is in use.
pub trait GraphCapture: Send + Sync {
    /// Begins capturing work enqueued on `stream`.
    ///
    /// While capturing, operations are recorded rather than executed, and
    /// anything that synchronises the stream is an error.
    fn begin_capture(&self, stream: &dyn Stream) -> Result<()>;

    /// Ends capture and compiles the recorded sequence.
    fn end_capture(&self, stream: &dyn Stream) -> Result<Box<dyn ExecutableGraph>>;

    /// Aborts capture and discards what was recorded, for use on the error path.
    fn abort_capture(&self, stream: &dyn Stream) -> Result<()>;
}

/// A compiled, replayable sequence of launches.
pub trait ExecutableGraph: Send + Sync {
    /// Enqueues the whole recorded sequence on `stream`.
    fn launch(&self, stream: &dyn Stream) -> Result<()>;

    /// Number of launches recorded, for logging and sanity checks.
    fn node_count(&self) -> usize;

    /// Escape hatch for backend-specific downcasting.
    fn as_any(&self) -> &dyn Any;
}
