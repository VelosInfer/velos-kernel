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
use std::sync::Arc;

use crate::device::DeviceId;
use crate::error::Result;
use crate::memory::Workspace;
use crate::tensor::DevicePtr;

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

    /// Enqueues a copy of `len` bytes from host memory `src` into device memory
    /// `dst`.
    ///
    /// The engine never names a vendor copy API, so staging weights and inputs
    /// onto the device goes through here. Like every other method the copy is
    /// *stream-ordered*: it is enqueued behind preceding work and returns as
    /// soon as it is submitted (see the [asynchrony contract](self)), so `src`
    /// must stay alive and unmodified until a later [`Stream::synchronize`] (or
    /// an [`Event`] recorded after this call) reports completion.
    ///
    /// `src` must address host memory reachable by the device — in practice a
    /// [`MemoryKind::HostPinned`](crate::memory::MemoryKind::HostPinned)
    /// allocation; a pageable host pointer may force the backend to block. `dst`
    /// must address at least `len` bytes of device memory on this stream's
    /// device, and the two ranges must not overlap.
    fn copy_h2d(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()>;

    /// Enqueues a copy of `len` bytes from device memory `src` into host memory
    /// `dst`.
    ///
    /// The device→host counterpart of [`Stream::copy_h2d`], with the same
    /// stream-ordered semantics: it returns once submitted, so `dst` is only
    /// guaranteed to hold the copied bytes after a later [`Stream::synchronize`]
    /// (or a recorded [`Event`]) completes. `dst` should address
    /// [`MemoryKind::HostPinned`](crate::memory::MemoryKind::HostPinned) memory;
    /// `src` must address at least `len` bytes on this stream's device, and the
    /// ranges must not overlap.
    fn copy_d2h(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()>;

    /// Enqueues a copy of `len` bytes from device memory `src` into device
    /// memory `dst`, both on this stream's device.
    ///
    /// The on-device counterpart of [`Stream::copy_h2d`] / [`Stream::copy_d2h`],
    /// with the same stream-ordered semantics: it returns once submitted and
    /// runs behind preceding work, so `dst` is only guaranteed to hold the
    /// copied bytes (and `src` is only safe to overwrite) after a later
    /// [`Stream::synchronize`] or a recorded [`Event`] completes. Both
    /// endpoints must address at least `len` bytes of device memory on this
    /// stream's device, and the two ranges must not overlap. No host memory
    /// is involved, so nothing needs to be pinned. This is what lets the
    /// engine snapshot a buffer that is about to be overwritten in place
    /// (a rolling KV ring) without a round trip through the host.
    fn copy_d2d(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()>;

    /// Whether this stream is currently being recorded by a
    /// [`GraphCapture`].
    ///
    /// The single source of truth for "is this stream recording": the executor
    /// and the backend's own guards ask here rather than tracking capture state
    /// on the side. Defaults to [`CaptureStatus::Idle`], which is correct for a
    /// backend without capture support.
    fn capture_status(&self) -> Result<CaptureStatus> {
        Ok(CaptureStatus::Idle)
    }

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
/// Captured work must be shape-stable and address-stable: a replay re-runs the
/// recorded launches with the shapes, parameters and addresses they had at
/// capture time, and only the *contents* of the memory they address may change.
///
/// This is a recording primitive and nothing more. It knows nothing about
/// operators, batch sizes or buckets: which work is captured, at which sizes,
/// and which graph to replay for a given batch is the caller's policy (see
/// `docs/design/graph-capture.md` §2, §6). Its own checks are limited to the
/// capture's convergence — begin/end pairing, the stream's state, forked
/// streams joining back.
pub trait GraphCapture: Send + Sync {
    /// Begins capturing work enqueued on `stream`.
    ///
    /// While capturing, work enqueued on `stream` is recorded rather than
    /// executed, and anything that would synchronise it, query it, or run a host
    /// callback on it is rejected with
    /// [`KernelError::CaptureViolation`](crate::KernelError::CaptureViolation).
    /// Fails the same way if `stream` is already capturing (captures do not
    /// nest).
    fn begin_capture(&self, stream: &dyn Stream, opts: CaptureOptions) -> Result<()>;

    /// Ends capture and instantiates the recorded sequence.
    ///
    /// The stream leaves capture mode whether or not this succeeds. Fails with
    /// [`KernelError::CaptureInvalidated`](crate::KernelError::CaptureInvalidated)
    /// if the capture was invalidated (including a forked stream that was never
    /// joined back), and with
    /// [`KernelError::InvalidArgument`](crate::KernelError::InvalidArgument) if
    /// `stream` is not capturing.
    fn end_capture(&self, stream: &dyn Stream) -> Result<Box<dyn ExecutableGraph>>;

    /// Aborts capture and discards what was recorded, for use on the error path.
    ///
    /// Fails with
    /// [`KernelError::InvalidArgument`](crate::KernelError::InvalidArgument) if
    /// `stream` is not capturing.
    fn abort_capture(&self, stream: &dyn Stream) -> Result<()>;
}

/// How strictly unsafe calls are policed while a capture is active.
///
/// Maps onto CUDA's stream-capture modes. A backend without such a notion
/// accepts every mode and behaves as [`CaptureMode::ThreadLocal`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum CaptureMode {
    /// Only unsafe calls made from the capturing thread fail. The default:
    /// other tensor-parallel worker threads keep allocating and synchronising
    /// their own streams undisturbed.
    #[default]
    ThreadLocal,
    /// Unsafe calls from any thread fail while this capture is active.
    Global,
    /// No policing; the caller takes full responsibility.
    Relaxed,
}

/// Options for [`GraphCapture::begin_capture`].
///
/// `#[non_exhaustive]` so options can be added without breaking callers; build
/// one with [`CaptureOptions::default`] or [`CaptureOptions::with_mode`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct CaptureOptions {
    /// How strictly unsafe calls are policed during the capture.
    pub mode: CaptureMode,
}

impl CaptureOptions {
    /// Options with the given capture mode and every other option defaulted.
    pub const fn with_mode(mode: CaptureMode) -> Self {
        Self { mode }
    }
}

/// Capture state of one stream, as reported by [`Stream::capture_status`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureStatus {
    /// Not capturing: work runs normally.
    Idle,
    /// Capturing: work is being recorded.
    Active,
    /// Capturing, but the backend has invalidated the capture; only
    /// [`GraphCapture::abort_capture`] (or a failing
    /// [`GraphCapture::end_capture`]) is left to do.
    Invalidated,
}

/// A compiled, replayable sequence of launches, produced by
/// [`GraphCapture::end_capture`].
///
/// Dropping it releases the graph; a backend must make that safe even while a
/// replay of it is still in flight.
pub trait ExecutableGraph: Send + Sync {
    /// Device the graph was instantiated on.
    fn device(&self) -> DeviceId;

    /// Enqueues the whole recorded sequence on `stream`.
    ///
    /// Enqueue-only, like every other operation: completion is observed through
    /// stream synchronisation. Launching on a stream that is itself capturing
    /// records the whole graph into that capture.
    ///
    /// # Safety
    ///
    /// The replay reads and writes the raw addresses the recorded launches had
    /// at capture time, and nothing checks them. Every one of them — operands,
    /// workspaces, host copy sources and destinations — must still be alive,
    /// and the bytes they hold must be valid input for this replay. If this
    /// returns an error the stream may hold a partial submission; synchronise
    /// it before reusing it.
    unsafe fn launch(&self, stream: &dyn Stream) -> Result<()>;

    /// Uploads the graph's device-side resources ahead of the first
    /// [`launch`](Self::launch), so the first replay does not pay for it.
    ///
    /// Affects latency only, never correctness, and is optional; a backend
    /// with nothing to upload returns `Ok(())`.
    fn upload(&self, stream: &dyn Stream) -> Result<()>;

    /// Number of nodes recorded, for logging and sanity checks.
    fn node_count(&self) -> usize;

    /// Escape hatch for backend-specific downcasting.
    fn as_any(&self) -> &dyn Any;
}

/// A set of compute units that work can be confined to, and the unit of
/// partitioning.
///
/// Offered only when
/// [`FeatureSet::compute_partitioning`](crate::device::FeatureSet::compute_partitioning)
/// is set, via
/// [`DeviceContext::root_partition`](crate::backend::DeviceContext::root_partition),
/// which hands back the whole device as the root. Everything below it comes from
/// [`Self::split_off`] — the root is not a special type, so rounding, sizing and
/// cutting read the same at every depth.
///
/// This exists because [`StreamPriority`] does not solve co-location. Priority
/// influences the order work is *dispatched*; it does not evict a prefill GEMM
/// that has already occupied every compute unit for the next few milliseconds,
/// so a decode step sharing the device still sees its latency move with
/// whatever prefill is doing. A partition bounds that: the two get disjoint
/// hardware and their tail latencies stop being coupled, at the cost of neither
/// being able to burst into the whole device.
///
/// The vendor mechanisms this maps onto are all "restrict a stream to a set of
/// units" — CUDA green contexts, HIP compute-unit masks, Level Zero
/// sub-devices — which is why the interface names the *effect* rather than any
/// one of them.
pub trait ComputePartition: Send + Sync {
    /// Device this partition belongs to.
    fn device(&self) -> DeviceId;

    /// Compute units this partition owns, which is what the engine sizes launch
    /// grids and occupancy estimates against — not
    /// [`DeviceProperties::compute_units`](crate::device::DeviceProperties::compute_units),
    /// which stays the whole device's figure however finely it has been cut.
    ///
    /// A **lower bound**: a cut may have been rounded up to
    /// [`Self::min_partition_units`], which correspondingly shrinks the
    /// remainder, and the interface reports the guaranteed figure rather than
    /// the hoped-for one. Under-reporting only wastes capacity; over-reporting
    /// would have the engine size grids for units it does not own.
    fn compute_units(&self) -> u32;

    /// Granularity every cut is rounded up to: the smallest number of units a
    /// partition may have.
    ///
    /// A device property, identical at every depth, which is why it lives here
    /// rather than only on the root — rounding a request down to a multiple of
    /// it is how a caller avoids overshooting its budget, and that has to work
    /// from a nested partition too.
    fn min_partition_units(&self) -> u32;

    /// Creates a stream whose work runs only on this partition's units.
    ///
    /// Otherwise an ordinary [`Stream`]: same asynchrony contract, same event
    /// interop with streams from other partitions and from
    /// [`DeviceContext::create_stream`](crate::backend::DeviceContext::create_stream).
    ///
    /// A stream belongs to exactly one partition, fixed at creation. Several
    /// streams may share a partition; none may span two.
    fn create_stream(&self, priority: StreamPriority) -> Result<Arc<dyn Stream>>;

    /// Cuts `units` off this partition, returning `(taken, remainder)`.
    ///
    /// The **only** cutting primitive. An "N equal partitions" call was tried
    /// and dropped: two co-located workloads are rarely worth equal shares — the
    /// usual shape is a small slice for the latency-critical one and everything
    /// else for the throughput-oriented one — and equal splits cannot express
    /// that, while two `split_off`s express both. Applied recursively it reaches
    /// any layout: 20/30/50 is two cuts.
    ///
    /// Because [`Self::compute_units`] is a lower bound at every level, the
    /// bound on a twice-cut partition is looser than on a once-cut one — error
    /// only ever accumulates downward, which is the safe direction.
    ///
    /// Returns
    /// [`KernelError::InvalidArgument`](crate::KernelError::InvalidArgument)
    /// if `units` is zero or leaves nothing for the remainder.
    fn split_off(
        &self,
        units: u32,
    ) -> Result<(Arc<dyn ComputePartition>, Arc<dyn ComputePartition>)>;

    /// Escape hatch for backend-specific downcasting.
    fn as_any(&self) -> &dyn Any;
}
