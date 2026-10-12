//! Shared pool serialization and recording ownership, independent of native queues.

use crate::error::{Error, ErrorKind, Result, SubmissionProgress};
use crate::identity::{RecordingId, StreamId};

/// Metadata phase; completion is observed explicitly, never inferred from submission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphPoolPhase {
    /// No recording or unobserved launch boundary remains.
    Idle,
    /// Latest successful launch completion has not been observed (it may already be done).
    Pending,
    /// One session exclusively owns recording; no pool launch is allowed.
    Recording {
        /// Active session identity.
        recording: RecordingId,
    },
    /// Submission may have occurred without a valid completion boundary; drain is required.
    NeedsDrain,
}

/// Coordination metadata shared by all graphs using one pool.
///
/// Completion is an owned boundary token, typically Event. Its query is supplied
/// by the execution engine. Only the latest successful boundary is needed because
/// all launches use one fixed stream and each boundary covers all joined branches.
/// Each launch's resources must still be independently retained by the engine;
/// this helper owns only completion metadata, not buffers or native executions.
///
/// Serialize all calls under the same pool/stream submission gate. Context health,
/// callback correctness, resource state, cross-pool aliasing, recording threads,
/// eager overlap and cross-stream output consumers remain engine/caller obligations.
/// Generic tokens and callbacks do not establish actual device completion by themselves.
/// Callbacks must use lower-level backend operations, not re-enter the held pool/
/// stream gate. Health/DeviceLost checks precede calling this metadata helper.
///
/// ```
/// use velos_runtime::graph::{GraphPoolCoordinator, GraphPoolPhase};
/// use velos_runtime::identity::{ContextId, RecordingId, StreamId};
/// let stream = StreamId { context: ContextId(1), local: 2 };
/// let recording = RecordingId { context: stream.context, local: 3 };
/// let mut pool = GraphPoolCoordinator::new(stream);
/// pool.submit_launch(stream, || Ok(7_u64)).unwrap(); // Metadata test token.
/// pool.begin_recording(recording, |latest| Ok(*latest == 7)).unwrap();
/// assert_eq!(pool.phase(), GraphPoolPhase::Recording { recording });
/// pool.release_recording(recording).unwrap();
/// assert_eq!(pool.phase(), GraphPoolPhase::Idle);
/// ```
#[derive(Debug)]
pub struct GraphPoolCoordinator<Completion> {
    launch_stream: StreamId,
    recording: Option<RecordingId>,
    pending: Option<Completion>,
    needs_drain: bool,
}

impl<Completion> GraphPoolCoordinator<Completion> {
    /// Creates an idle domain permanently bound to launch_stream.
    pub fn new(launch_stream: StreamId) -> Self {
        Self {
            launch_stream,
            recording: None,
            pending: None,
            needs_drain: false,
        }
    }

    /// Immutable queue identity; waiting on an event does not permit changing it.
    pub fn launch_stream(&self) -> StreamId {
        self.launch_stream
    }

    /// Metadata snapshot; Pending does not poll a device or mean it is still executing.
    pub fn phase(&self) -> GraphPoolPhase {
        if self.needs_drain {
            GraphPoolPhase::NeedsDrain
        } else if let Some(recording) = self.recording {
            GraphPoolPhase::Recording { recording }
        } else if self.pending.is_some() {
            GraphPoolPhase::Pending
        } else {
            GraphPoolPhase::Idle
        }
    }

    /// Latest successfully submitted completion boundary, if not yet retired.
    /// It is insufficient to recover NeedsDrain after a later uncertain submission.
    pub fn pending_completion(&self) -> Option<&Completion> {
        self.pending.as_ref()
    }

    /// Claims exclusive recording after checking context and observing pending work.
    ///
    /// poll is called at most once, only for the latest boundary. True must mean
    /// successful device completion/visibility; false returns Busy. Poll failure
    /// is returned unchanged and preserves the token. Active recording and NeedsDrain
    /// reject before polling. No session is claimed on failure.
    pub fn begin_recording(
        &mut self,
        recording: RecordingId,
        poll: impl FnOnce(&Completion) -> Result<bool>,
    ) -> Result<()> {
        let operation = "graph.pool.begin_recording";
        self.check_context(operation, recording.context)?;
        self.check_available(operation)?;
        if let Some(completion) = &self.pending {
            if !poll(completion)? {
                return Err(Error::before_submit(operation, ErrorKind::Busy));
            }
            self.pending = None;
        }
        self.recording = Some(recording);
        Ok(())
    }

    /// Releases only the active session after successful end/abort cleanup.
    ///
    /// The implementation must first restore all participating streams and retire
    /// recording ownership/allocations as appropriate. Never call this merely because
    /// cleanup was attempted. Failed cleanup retains the claim and requires backend
    /// handling (DeviceLost when unrecoverable). Wrong/missing ownership is rejected.
    pub fn release_recording(&mut self, recording: RecordingId) -> Result<()> {
        let operation = "graph.pool.release_recording";
        self.check_context(operation, recording.context)?;
        if self.recording != Some(recording) {
            return Err(Error::before_submit(
                operation,
                ErrorKind::InvalidArgument {
                    detail: "recording does not own this graph pool".into(),
                },
            ));
        }
        self.recording = None;
        Ok(())
    }

    /// Checks fixed stream and pool phase, then performs one launch transaction.
    ///
    /// submit must enqueue graph, append a valid eager marker on launch_stream,
    /// register per-launch retention, and return its boundary. It executes under
    /// the engine's submission gate; scalar/binding/resource preflight belongs
    /// before its first enqueue. Pending boundaries do not block same-stream queuing.
    ///
    /// None-progress failure leaves the previous boundary usable. Partial/Unknown
    /// failure enters NeedsDrain without discarding it, but that older boundary
    /// cannot confirm the failed launch completed. Panics also leave NeedsDrain;
    /// the engine must retain potentially submitted resources during unwind.
    /// Errors are returned unchanged; gate rejections are zero-submission errors.
    pub fn submit_launch(
        &mut self,
        stream: StreamId,
        submit: impl FnOnce() -> Result<Completion>,
    ) -> Result<Completion>
    where
        Completion: Clone,
    {
        let operation = "graph.pool.submit_launch";
        self.check_context(operation, stream.context)?;
        if stream != self.launch_stream {
            return Err(Error::before_submit(
                operation,
                ErrorKind::InvalidArgument {
                    detail: "graph pool launch stream cannot change".into(),
                },
            ));
        }
        self.check_available(operation)?;
        // Pessimistic until enqueue+marker+retention have all completed. This
        // remains true if the callback or boundary clone unwinds after submission.
        self.needs_drain = true;
        match submit() {
            Ok(completion) => {
                self.pending = Some(completion.clone());
                self.needs_drain = false;
                Ok(completion)
            }
            Err(error) => {
                self.needs_drain = error.progress != SubmissionProgress::None;
                Err(error)
            }
        }
    }

    /// Invokes context drain and clears boundaries/NeedsDrain only on success.
    ///
    /// Caller excludes *all* concurrent context submissions for the full callback,
    /// not only this pool's launches. drain must cover accepted work with no public
    /// marker and finish associated retention/close queues. Failure/timeout leaves
    /// this metadata unchanged, does not cancel work, and does not permit NeedsDrain
    /// reuse. Active recording rejects before the callback as IllegalDuringRecord.
    pub fn drain(&mut self, drain: impl FnOnce() -> Result<()>) -> Result<()> {
        if self.recording.is_some() {
            return Err(Error::before_submit(
                "graph.pool.drain",
                ErrorKind::IllegalDuringRecord,
            ));
        }
        drain()?;
        self.pending = None;
        self.needs_drain = false;
        Ok(())
    }

    fn check_context(
        &self,
        operation: &'static str,
        found: crate::identity::ContextId,
    ) -> Result<()> {
        if found != self.launch_stream.context {
            return Err(Error::before_submit(
                operation,
                ErrorKind::ForeignContext {
                    expected: self.launch_stream.context,
                    found,
                },
            ));
        }
        Ok(())
    }

    fn check_available(&self, operation: &'static str) -> Result<()> {
        if self.needs_drain {
            Err(Error::before_submit(operation, ErrorKind::NeedsDrain))
        } else if self.recording.is_some() {
            Err(Error::before_submit(operation, ErrorKind::Busy))
        } else {
            Ok(())
        }
    }
}
