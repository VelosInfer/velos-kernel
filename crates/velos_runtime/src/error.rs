//! Error categories and submission progress are separate: failure may enqueue work.

use crate::graph::BindingKey;
use crate::identity::ContextId;

/// Runtime operation result.
pub type Result<T> = std::result::Result<T, Error>;

/// Work accepted before an operation failed; never inferred from error kind alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmissionProgress {
    /// No work was submitted by this operation.
    None,
    /// Some work was submitted; do not immediately retry or reuse its resources.
    Partial,
    /// Submission status cannot be established; treat resources as in flight.
    Unknown,
}

/// Why an external binding no longer matches a recording.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StaleReason {
    /// Expected key is missing.
    Missing,
    /// Unexpected key is present.
    Unexpected,
    /// Context, RegionId, offset, or length changed.
    StorageChanged,
    /// Operator-owned layout identity changed.
    LayoutChanged,
}

/// Portable failure classification; backend codes remain available for diagnostics.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ErrorKind {
    /// Memory allocation failed.
    #[error("out of memory")]
    OutOfMemory,
    /// Invalid arguments; detail describes the failed invariant.
    #[error("invalid argument: {detail}")]
    InvalidArgument {
        /// Validation diagnostic.
        detail: String,
    },
    /// Requested capability is unavailable.
    #[error("unsupported capability: {capability}")]
    Unsupported {
        /// Stable capability name, such as `vmm`.
        capability: &'static str,
    },
    /// Two handles came from different runtime instances.
    #[error("foreign context: expected {expected:?}, found {found:?}")]
    ForeignContext {
        /// Required context.
        expected: ContextId,
        /// Supplied context.
        found: ContextId,
    },
    /// Device has suffered an unrecoverable failure.
    #[error("device lost")]
    DeviceLost,
    /// Graph bindings changed; this category always means zero submission.
    #[error("stale binding {key:?}: {reason:?}")]
    Stale {
        /// Affected binding key.
        key: BindingKey,
        /// Difference from the recorded binding.
        reason: StaleReason,
    },
    /// Resource is in an incompatible active phase.
    #[error("resource busy")]
    Busy,
    /// Operation is forbidden during recording.
    #[error("illegal during recording")]
    IllegalDuringRecord,
    /// An earlier error invalidated the active recording.
    #[error("recording invalidated")]
    RecordingInvalidated,
    /// A participating stream's final work does not join the root endpoint.
    #[error("unjoined recording stream")]
    UnjoinedStream,
    /// Declared memory access lies outside graph-owned or external ranges.
    #[error("unbound address")]
    UnboundAddress,
    /// An operation has no adapter for the selected recording mode.
    #[error("unsupported capture")]
    UnsupportedCapture,
    /// Region is Closing or Closed, or a recording-owned slice was invalidated.
    #[error("resource closed")]
    ResourceClosed,
    /// Uncertain submission requires context drain before reuse.
    #[error("resource needs drain")]
    NeedsDrain,
    /// Required event has not completed.
    #[error("not ready")]
    NotReady,
    /// Host wait expired; work is not cancelled.
    #[error("timeout")]
    Timeout,
    /// Backend error with its original code and diagnostic.
    #[error("backend error {code}: {message}")]
    Backend {
        /// Driver or library status code.
        code: i64,
        /// Original diagnostic.
        message: String,
    },
}

/// Failure of one named operation, including whether work may still be running.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{operation}: {kind} (submission: {progress:?})")]
pub struct Error {
    /// Stable operation name.
    pub operation: &'static str,
    /// Portable cause.
    pub kind: ErrorKind,
    /// Submission status for this operation, not for the entire device.
    pub progress: SubmissionProgress,
}

impl Error {
    /// Constructs a failure known to occur before submission.
    pub fn before_submit(operation: &'static str, kind: ErrorKind) -> Self {
        Self {
            operation,
            kind,
            progress: SubmissionProgress::None,
        }
    }
}
