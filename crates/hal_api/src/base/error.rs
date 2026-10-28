//! Error type crossing the kernel/engine boundary.
//!
//! Backends must never panic or unwind across this boundary: every failure a
//! caller could plausibly recover from is reported as a [`KernelError`].

use crate::device::DeviceId;
use crate::dtype::DType;

/// Result alias used by every fallible kernel entry point.
pub type Result<T, E = KernelError> = core::result::Result<T, E>;

/// A failure reported by a kernel backend.
///
/// The `op` field of each variant carries the logical operation name (for
/// example `"rms_norm"`), which lets the engine log and route failures without
/// knowing which backend produced them.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum KernelError {
    /// The backend does not implement this operation at all.
    ///
    /// The engine is expected to discover this ahead of time through
    /// [`Capabilities`](crate::device::Capabilities) and pick a different code
    /// path; receiving it at launch time means capability reporting and the
    /// actual implementation disagree.
    #[error("operation `{op}` is not supported by backend `{backend}`")]
    Unsupported {
        /// Logical operation name.
        op: &'static str,
        /// Name of the backend that rejected the call.
        backend: &'static str,
    },

    /// The operation exists, but not for this dtype / layout / shape combination.
    #[error("operation `{op}` does not support this configuration: {detail}")]
    UnsupportedConfig {
        /// Logical operation name.
        op: &'static str,
        /// Human-readable description of the offending configuration.
        detail: String,
    },

    /// Caller passed arguments that violate the operation's documented contract.
    #[error("invalid argument for `{op}`: {detail}")]
    InvalidArgument {
        /// Logical operation name.
        op: &'static str,
        /// What was wrong with the arguments.
        detail: String,
    },

    /// Operand shapes are not compatible with each other or with the output.
    #[error("shape mismatch in `{op}`: expected {expected}, got {actual}")]
    ShapeMismatch {
        /// Logical operation name.
        op: &'static str,
        /// Shape the operation required.
        expected: String,
        /// Shape that was actually supplied.
        actual: String,
    },

    /// Operand dtypes are not compatible with each other or with the output.
    #[error("dtype mismatch in `{op}`: expected {expected:?}, got {actual:?}")]
    DTypeMismatch {
        /// Logical operation name.
        op: &'static str,
        /// Dtype the operation required.
        expected: DType,
        /// Dtype that was actually supplied.
        actual: DType,
    },

    /// A tensor operand lives on a different device than the executing context.
    #[error("`{op}` got a tensor on {actual:?} but runs on {expected:?}")]
    DeviceMismatch {
        /// Logical operation name.
        op: &'static str,
        /// Device the operation runs on.
        expected: DeviceId,
        /// Device the offending tensor lives on.
        actual: DeviceId,
    },

    /// The device allocator could not satisfy a request.
    #[error("out of memory on {device:?}: requested {requested} bytes, {available} available")]
    OutOfMemory {
        /// Device that ran out of memory.
        device: DeviceId,
        /// Number of bytes requested.
        requested: usize,
        /// Number of bytes the allocator believes are still available.
        available: usize,
    },

    /// The caller-supplied scratch buffer is smaller than the operation needs.
    #[error("workspace too small for `{op}`: need {required} bytes, got {provided}")]
    WorkspaceTooSmall {
        /// Logical operation name.
        op: &'static str,
        /// Number of bytes the operation requires.
        required: usize,
        /// Number of bytes the caller provided.
        provided: usize,
    },

    /// The requested device does not exist or is not usable.
    #[error("device {0:?} is unavailable")]
    DeviceUnavailable(DeviceId),

    /// No backend is registered under this name, or none is usable on this host.
    #[error("backend `{0}` is unavailable")]
    BackendUnavailable(String),

    /// A stream, event or graph handle came from a different backend.
    #[error("handle passed to `{op}` does not belong to backend `{backend}`")]
    ForeignHandle {
        /// Logical operation name.
        op: &'static str,
        /// Backend that rejected the handle.
        backend: &'static str,
    },

    /// The underlying driver or vendor library reported an error.
    #[error("driver error in `{op}`: {code} ({message})")]
    Driver {
        /// Logical operation name.
        op: &'static str,
        /// Backend-specific numeric status code.
        code: i64,
        /// Backend-provided message.
        message: String,
    },

    /// A synchronisation wait exceeded its deadline.
    #[error("`{op}` timed out after {millis} ms")]
    Timeout {
        /// Logical operation name.
        op: &'static str,
        /// Wait duration that elapsed.
        millis: u64,
    },

    /// The device is in an unrecoverable state; the whole context must be torn down.
    #[error("device {device:?} is in an unrecoverable state: {detail}")]
    DeviceLost {
        /// Device that was lost.
        device: DeviceId,
        /// Diagnostic detail, if the driver provided any.
        detail: String,
    },

    /// An operation that is illegal while its stream is being captured was
    /// rejected before it reached the device; the capture is still intact and
    /// can be ended or aborted normally.
    #[error("`{op}` is not allowed while capturing: {reason}")]
    CaptureViolation {
        /// Logical operation name.
        op: &'static str,
        /// Why the operation cannot be recorded.
        reason: &'static str,
    },

    /// The backend invalidated an active capture (an illegal call reached the
    /// driver, or a forked stream was never joined back). The capture can only
    /// be aborted; nothing recorded so far is usable.
    #[error("capture invalidated in `{op}`")]
    CaptureInvalidated {
        /// Logical operation name.
        op: &'static str,
    },

    /// A bug in the backend. Not actionable by the caller.
    #[error("internal backend error: {0}")]
    Internal(String),
}
