//! Backend-independent recording transitions and first-error preservation.

use crate::error::{Error, ErrorKind, Result};

/// Recording implementation phase, including terminal outcomes after cleanup.
///
/// Public GraphRecording consumes its guard on end/abort; an implementation can
/// use this richer phase to track cleanup. Ended/Aborted mean callbacks reported
/// successful finalization/cleanup; this helper cannot inspect native resources.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RecordingPhase {
    /// Recording operations may execute.
    #[default]
    Recording,
    /// First recording failure retained; only end/abort are permitted.
    Invalidated,
    /// Finalizer succeeded, transferring resources and releasing recording ownership.
    Ended,
    /// Abort cleanup reported success; recorded allocations are invalidated.
    Aborted,
    /// Abort cleanup failed; terminal and unusable, requiring backend error handling.
    CleanupFailed,
}

/// Shared transition logic for one recording implementation.
///
/// This stores metadata and invokes explicit implementation callbacks. It does
/// not capture commands, coordinate streams/pools, free resources, or mark a
/// context DeviceLost by itself. Callbacks fulfill those responsibilities. Keep
/// one instance shared by every operation/stream participating in the session,
/// serialized by the recording gate and confined to its owner thread for mutation.
/// The metadata type itself does not enforce that ownership policy.
///
/// A resource-owning RecordingBackend must still implement Drop abort cleanup,
/// including during unwinding; dropping this metadata does not run a callback.
/// Terminal instances cannot be restarted; create a new instance for a new session.
///
/// ```
/// use velos_runtime::graph::{RecordingLifecycle, RecordingPhase};
/// let mut session = RecordingLifecycle::new();
/// session.apply("recording.declare", || Ok(())).unwrap();
/// let graph_metadata = session.end(|| Ok("graph"), || Ok(())).unwrap();
/// assert_eq!(graph_metadata, "graph");
/// assert_eq!(session.phase(), RecordingPhase::Ended);
/// ```
#[derive(Debug, Default)]
pub struct RecordingLifecycle {
    phase: RecordingPhase,
    first_error: Option<Error>,
    cleanup_error: Option<Error>,
}

impl RecordingLifecycle {
    /// Starts a fresh session in Recording phase with no errors.
    pub fn new() -> Self {
        Self::default()
    }

    /// Metadata-only phase snapshot.
    pub fn phase(&self) -> RecordingPhase {
        self.phase
    }

    /// First operation/finalization failure, preserved unchanged through cleanup.
    pub fn first_error(&self) -> Option<&Error> {
        self.first_error.as_ref()
    }

    /// Independent abort-cleanup failure, if a cleanup callback returned an error.
    /// Implementations must handle it even when end returns the original error.
    pub fn cleanup_error(&self) -> Option<&Error> {
        self.cleanup_error.as_ref()
    }

    /// Rejects new recording operations after failure or after a terminal outcome.
    /// Invalidated returns RecordingInvalidated; terminal phases return InvalidArgument.
    /// The rejection is a preflight error and does not replace the first error.
    pub fn check_active(&self, operation: &'static str) -> Result<()> {
        match self.phase {
            RecordingPhase::Recording => Ok(()),
            RecordingPhase::Invalidated => Err(Error::before_submit(
                operation,
                ErrorKind::RecordingInvalidated,
            )),
            _ => Err(terminal_error(operation)),
        }
    }

    /// Runs a recording operation only while active, retaining its first failure.
    /// The callback's original Error and SubmissionProgress are returned unchanged.
    /// Later apply calls do not execute their callbacks until the session is discarded.
    /// Panics are not caught: backend guard Drop must supply unwind cleanup.
    pub fn apply<T>(
        &mut self,
        operation: &'static str,
        action: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        self.check_active(operation)?;
        match action() {
            Ok(value) => Ok(value),
            Err(error) => {
                self.retain_failure(error.clone());
                Err(error)
            }
        }
    }

    /// Records a failure detected outside apply, such as a participating stream error.
    /// A later failure does not overwrite the first; terminal phases reject the call.
    /// Ok means the invalidation was accepted, not that the failed operation succeeded.
    pub fn invalidate(&mut self, error: Error) -> Result<()> {
        self.check_nonterminal("recording.invalidate")?;
        self.retain_failure(error);
        Ok(())
    }

    /// Finalizes an active session, or skips finalization for an invalidated session.
    ///
    /// finalize must check joins, build the graph, release participant/pool recording
    /// ownership on success, and transfer retained resources. On any recording or
    /// finalization failure, cleanup runs exactly once and must attempt abort of
    /// all participants, invalidate session allocations and release recording ownership.
    /// end returns the first error, even if cleanup also fails; cleanup_error exposes
    /// that second failure. The callback must mark DeviceLost if cleanup cannot recover
    /// the native context. This metadata object cannot perform that backend action.
    ///
    /// Terminal calls execute neither callback. Successful finalization does not
    /// invoke abort cleanup. Callback panics require the resource guard's Drop cleanup.
    pub fn end<T>(
        &mut self,
        finalize: impl FnOnce() -> Result<T>,
        cleanup: impl FnOnce() -> Result<()>,
    ) -> Result<T> {
        self.check_nonterminal("recording.end")?;
        if self.phase == RecordingPhase::Recording {
            match finalize() {
                Ok(value) => {
                    self.phase = RecordingPhase::Ended;
                    return Ok(value);
                }
                Err(error) => self.retain_failure(error),
            }
        }
        // Invalidated is constructed only together with a retained first error.
        let original = self
            .first_error
            .as_ref()
            .expect("invalidated session has a first error")
            .clone();
        let _ = self.perform_cleanup(cleanup);
        Err(original)
    }

    /// Runs explicit abort cleanup on an active or invalidated session.
    ///
    /// Returns the cleanup result (not an earlier recording error). Earlier errors
    /// remain available through first_error. A failed cleanup transitions to terminal
    /// CleanupFailed; this helper never silently retries it. The backend callback
    /// performs the same ownership/resource recovery as end's cleanup callback.
    pub fn abort(&mut self, cleanup: impl FnOnce() -> Result<()>) -> Result<()> {
        self.check_nonterminal("recording.abort")?;
        self.perform_cleanup(cleanup)
    }

    fn retain_failure(&mut self, error: Error) {
        if self.first_error.is_none() {
            self.first_error = Some(error);
        }
        self.phase = RecordingPhase::Invalidated;
    }

    fn check_nonterminal(&self, operation: &'static str) -> Result<()> {
        match self.phase {
            RecordingPhase::Recording | RecordingPhase::Invalidated => Ok(()),
            _ => Err(terminal_error(operation)),
        }
    }

    fn perform_cleanup(&mut self, cleanup: impl FnOnce() -> Result<()>) -> Result<()> {
        match cleanup() {
            Ok(()) => {
                self.phase = RecordingPhase::Aborted;
                Ok(())
            }
            Err(error) => {
                self.phase = RecordingPhase::CleanupFailed;
                self.cleanup_error = Some(error.clone());
                Err(error)
            }
        }
    }
}

fn terminal_error(operation: &'static str) -> Error {
    Error::before_submit(
        operation,
        ErrorKind::InvalidArgument {
            detail: "recording session already terminated".into(),
        },
    )
}
