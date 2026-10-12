//! Runtime-visible recording dependencies; no device work or event queries.

use std::sync::Arc;

use crate::error::{Error, ErrorKind, Result};
use crate::identity::{RecordingId, StreamId};

/// Immutable logical position created by one RecordingDependencies instance.
///
/// A backend stores this alongside its recorded Event. EventPosition alone has
/// no node identity and cannot distinguish two events from the same stream.
/// This token retains only a small identity tag, not commands or native resources.
#[derive(Debug, Clone)]
pub struct RecordingPoint {
    recording: RecordingId,
    stream: StreamId,
    node: usize,
    owner: Arc<()>,
}

impl RecordingPoint {
    /// Session which created this logical position.
    pub fn recording(&self) -> RecordingId {
        self.recording
    }

    /// Source stream at this position, unchanged by later submissions.
    pub fn stream(&self) -> StreamId {
        self.stream
    }
}

#[derive(Debug)]
struct Participant {
    stream: StreamId,
    tail: usize,
}

#[derive(Debug)]
struct Node {
    // All edges point to previously appended nodes, so cycles cannot be created.
    predecessors: Vec<usize>,
}

/// Shared logical DAG for one recording session and its root stream.
///
/// Every successfully recorded command/marker appends a node; wait adds both the
/// destination stream's prior position and an immutable source position as
/// dependencies. An idle stream joins only through wait. Final validation checks
/// each participant's *current* tail reaches the root's current tail, including
/// transitive joins. A wait on an old point never joins later source work.
///
/// The engine must serialize mutations under its recording gate, check owner
/// thread/lifecycle/context health and stream ownership before calling this helper,
/// and invalidate RecordingLifecycle on errors. Native capture and these metadata
/// updates must describe the same accepted operations; this type performs neither.
/// It does not prove memory race freedom or expose opaque library internals.
/// After end/abort discard this instance; it cannot validate event/session liveness.
///
/// ```
/// use velos_runtime::graph::RecordingDependencies;
/// use velos_runtime::identity::{ContextId, RecordingId, StreamId};
/// let context = ContextId(1);
/// let root = StreamId { context, local: 1 };
/// let worker = StreamId { context, local: 2 };
/// let session = RecordingId { context, local: 3 };
/// let mut deps = RecordingDependencies::new(session, root).unwrap();
/// let fork = deps.append(root).unwrap();
/// deps.wait(worker, &fork).unwrap();
/// let done = deps.append(worker).unwrap();
/// deps.wait(root, &done).unwrap();
/// deps.validate_final_join().unwrap();
/// deps.append(worker).unwrap(); // New work is beyond the recorded join.
/// assert!(deps.validate_final_join().is_err());
/// ```
#[derive(Debug)]
pub struct RecordingDependencies {
    recording: RecordingId,
    root: StreamId,
    owner: Arc<()>,
    nodes: Vec<Node>,
    participants: Vec<Participant>,
}

impl RecordingDependencies {
    /// Creates a DAG with only the root's initial position; submits no work.
    /// The caller has already acquired session, pool and root-stream ownership.
    pub fn new(recording: RecordingId, root: StreamId) -> Result<Self> {
        if recording.context != root.context {
            return Err(Error::before_submit(
                "recording.dependencies.new",
                ErrorKind::ForeignContext {
                    expected: recording.context,
                    found: root.context,
                },
            ));
        }
        Ok(Self {
            recording,
            root,
            owner: Arc::new(()),
            nodes: vec![Node {
                predecessors: Vec::new(),
            }],
            participants: vec![Participant {
                stream: root,
                tail: 0,
            }],
        })
    }

    /// Session identity shared by all dependency positions.
    pub fn recording(&self) -> RecordingId {
        self.recording
    }

    /// Root whose final node must follow every participant's final work.
    pub fn root(&self) -> StreamId {
        self.root
    }

    /// Participants in deterministic join order, with root first.
    /// The resource owner still restores every stream during end/abort/Drop.
    pub fn participants(&self) -> impl Iterator<Item = StreamId> + '_ {
        self.participants
            .iter()
            .map(|participant| participant.stream)
    }

    /// Appends one accepted command or marker to an already participating stream.
    /// An unknown stream is rejected without mutation; use wait to join it first.
    /// Store the returned immutable point for a recorded event, never just its stream.
    pub fn append(&mut self, stream: StreamId) -> Result<RecordingPoint> {
        let operation = "recording.dependencies.append";
        self.check_context(operation, stream)?;
        let index = self
            .participant_index(stream)
            .ok_or_else(|| invalid(operation, "stream has not joined this recording"))?;
        let previous = self.participants[index].tail;
        Ok(self.push(index, vec![previous]))
    }

    /// Records a wait and joins an idle destination to this session.
    ///
    /// The engine first rejects a destination owned by another session or a wrong
    /// thread. This helper checks context and that source belongs to this exact DAG;
    /// points from another instance are rejected even if RecordingId was reused.
    /// All validation errors leave participant membership and tails unchanged.
    /// Repeated and same-stream waits are valid; no edge points to future work.
    pub fn wait(&mut self, stream: StreamId, source: &RecordingPoint) -> Result<RecordingPoint> {
        let operation = "recording.dependencies.wait";
        self.check_context(operation, stream)?;
        self.check_context(operation, source.stream)?;
        if source.recording != self.recording || !Arc::ptr_eq(&source.owner, &self.owner) {
            return Err(invalid(
                operation,
                "event belongs to a different recording DAG",
            ));
        }
        let mut predecessors = vec![source.node];
        let index = match self.participant_index(stream) {
            Some(index) => {
                let previous = self.participants[index].tail;
                if previous != source.node {
                    predecessors.push(previous);
                }
                index
            }
            None => {
                // The initial eager queue position is not part of this recording DAG.
                // Native stream capture/join is the engine's responsibility.
                self.participants.push(Participant {
                    stream,
                    tail: source.node,
                });
                self.participants.len() - 1
            }
        };
        Ok(self.push(index, predecessors))
    }

    /// Checks that all final stream positions reach the root endpoint.
    ///
    /// Walks ancestors of the root tail in O(nodes + edges) time. A missing final
    /// join returns UnjoinedStream with zero submission and does not mutate this
    /// DAG. The engine runs this inside RecordingLifecycle::end's finalizer; failure
    /// still invalidates and aborts the entire recording, not a retryable end.
    pub fn validate_final_join(&self) -> Result<()> {
        let mut reached = vec![false; self.nodes.len()];
        let mut pending = vec![self.participants[0].tail];
        while let Some(node) = pending.pop() {
            if reached[node] {
                continue;
            }
            reached[node] = true;
            pending.extend(self.nodes[node].predecessors.iter().copied());
        }
        if self
            .participants
            .iter()
            .any(|participant| !reached[participant.tail])
        {
            Err(Error::before_submit(
                "recording.dependencies.validate_final_join",
                ErrorKind::UnjoinedStream,
            ))
        } else {
            Ok(())
        }
    }

    fn participant_index(&self, stream: StreamId) -> Option<usize> {
        self.participants
            .iter()
            .position(|participant| participant.stream == stream)
    }

    fn check_context(&self, operation: &'static str, stream: StreamId) -> Result<()> {
        if stream.context != self.recording.context {
            Err(Error::before_submit(
                operation,
                ErrorKind::ForeignContext {
                    expected: self.recording.context,
                    found: stream.context,
                },
            ))
        } else {
            Ok(())
        }
    }

    fn push(&mut self, participant: usize, predecessors: Vec<usize>) -> RecordingPoint {
        let node = self.nodes.len();
        self.nodes.push(Node { predecessors });
        self.participants[participant].tail = node;
        RecordingPoint {
            recording: self.recording,
            stream: self.participants[participant].stream,
            node,
            owner: self.owner.clone(),
        }
    }
}

fn invalid(operation: &'static str, detail: &str) -> Error {
    Error::before_submit(
        operation,
        ErrorKind::InvalidArgument {
            detail: detail.into(),
        },
    )
}
