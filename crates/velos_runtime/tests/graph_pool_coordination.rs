//! Coordination with controllable boundary tokens; no native execution is claimed.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use velos_runtime::graph::{GraphPoolCoordinator, GraphPoolPhase, RecordingLifecycle};
use velos_runtime::identity::{ContextId, RecordingId, StreamId};
use velos_runtime::{Error, ErrorKind, SubmissionProgress};

fn stream(local: u64) -> StreamId {
    StreamId {
        context: ContextId(1),
        local,
    }
}
fn recording(local: u64) -> RecordingId {
    RecordingId {
        context: ContextId(1),
        local,
    }
}
fn failure(kind: ErrorKind, progress: SubmissionProgress) -> Error {
    Error {
        operation: "controlled.submit",
        kind,
        progress,
    }
}

#[test]
fn wrong_stream_and_foreign_context_fail_before_submission() {
    let mut pool = GraphPoolCoordinator::<u64>::new(stream(1));
    let error = pool
        .submit_launch(stream(2), || panic!("must not submit"))
        .unwrap_err();
    assert!(matches!(error.kind, ErrorKind::InvalidArgument { .. }));
    assert_eq!(error.progress, SubmissionProgress::None);
    let foreign = StreamId {
        context: ContextId(2),
        local: 1,
    };
    let error = pool
        .submit_launch(foreign, || panic!("must not submit"))
        .unwrap_err();
    assert_eq!(
        error.kind,
        ErrorKind::ForeignContext {
            expected: ContextId(1),
            found: ContextId(2)
        }
    );
    assert_eq!(error.progress, SubmissionProgress::None);
    assert_eq!(pool.phase(), GraphPoolPhase::Idle);
}

#[test]
fn same_stream_launches_queue_and_only_latest_boundary_controls_recording() {
    let mut pool = GraphPoolCoordinator::new(stream(1));
    assert_eq!(pool.submit_launch(stream(1), || Ok(1)).unwrap(), 1);
    assert_eq!(pool.submit_launch(stream(1), || Ok(2)).unwrap(), 2);
    assert_eq!(pool.phase(), GraphPoolPhase::Pending);
    let error = pool
        .begin_recording(recording(1), |latest| {
            assert_eq!(*latest, 2);
            Ok(false)
        })
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Busy);
    assert_eq!(error.progress, SubmissionProgress::None);
    assert_eq!(pool.pending_completion(), Some(&2));
    pool.begin_recording(recording(1), |latest| Ok(*latest == 2))
        .unwrap();
    assert_eq!(pool.pending_completion(), None);
    assert_eq!(
        pool.phase(),
        GraphPoolPhase::Recording {
            recording: recording(1)
        }
    );
}

#[test]
fn recording_ownership_blocks_launch_and_cannot_be_released_by_another_session() {
    let mut pool = GraphPoolCoordinator::<u64>::new(stream(1));
    pool.begin_recording(recording(1), |_| panic!("nothing to poll"))
        .unwrap();
    assert_eq!(
        pool.submit_launch(stream(1), || panic!("recording owns pool"))
            .unwrap_err()
            .kind,
        ErrorKind::Busy
    );
    assert_eq!(
        pool.begin_recording(recording(2), |_| panic!("must not poll"))
            .unwrap_err()
            .kind,
        ErrorKind::Busy
    );
    assert!(matches!(
        pool.release_recording(recording(2)).unwrap_err().kind,
        ErrorKind::InvalidArgument { .. }
    ));
    assert_eq!(
        pool.drain(|| panic!("must not drain during record"))
            .unwrap_err()
            .kind,
        ErrorKind::IllegalDuringRecord
    );
    pool.release_recording(recording(1)).unwrap();
    assert_eq!(pool.phase(), GraphPoolPhase::Idle);
    assert!(pool.release_recording(recording(1)).is_err());
}

#[test]
fn foreign_recording_never_polls_or_changes_pool_ownership() {
    let mut pool = GraphPoolCoordinator::new(stream(1));
    pool.submit_launch(stream(1), || Ok(1)).unwrap();
    let foreign = RecordingId {
        context: ContextId(2),
        local: 1,
    };
    let error = pool
        .begin_recording(foreign, |_| panic!("must not poll"))
        .unwrap_err();
    assert!(matches!(error.kind, ErrorKind::ForeignContext { .. }));
    assert_eq!(error.progress, SubmissionProgress::None);
    assert_eq!(pool.phase(), GraphPoolPhase::Pending);
    assert_eq!(pool.pending_completion(), Some(&1));
}

#[test]
fn failed_completion_query_preserves_boundary_and_does_not_grant_recording() {
    let mut pool = GraphPoolCoordinator::new(stream(1));
    pool.submit_launch(stream(1), || Ok(1)).unwrap();
    let original = failure(ErrorKind::DeviceLost, SubmissionProgress::None);
    assert_eq!(
        pool.begin_recording(recording(1), |_| Err(original.clone()))
            .unwrap_err(),
        original
    );
    assert_eq!(pool.phase(), GraphPoolPhase::Pending);
    assert_eq!(pool.pending_completion(), Some(&1));
    // Actual DeviceLost handling belongs to the context gate; metadata must not
    // claim that the retained event or its resources were successfully drained.
}

#[test]
fn preflight_failure_leaves_previous_successful_launch_boundary_usable() {
    let mut pool = GraphPoolCoordinator::new(stream(1));
    pool.submit_launch(stream(1), || Ok(1)).unwrap();
    let original = failure(
        ErrorKind::InvalidArgument {
            detail: "bad binding".into(),
        },
        SubmissionProgress::None,
    );
    assert_eq!(
        pool.submit_launch(stream(1), || Err(original.clone()))
            .unwrap_err(),
        original
    );
    assert_eq!(pool.phase(), GraphPoolPhase::Pending);
    assert_eq!(pool.pending_completion(), Some(&1));
    pool.submit_launch(stream(1), || Ok(2)).unwrap();
}

#[test]
fn uncertain_submission_blocks_reuse_even_if_previous_boundary_completed() {
    for progress in [SubmissionProgress::Partial, SubmissionProgress::Unknown] {
        let mut pool = GraphPoolCoordinator::new(stream(1));
        pool.submit_launch(stream(1), || Ok(1)).unwrap();
        let original = failure(
            ErrorKind::Backend {
                code: 7,
                message: "marker failed after launch".into(),
            },
            progress,
        );
        assert_eq!(
            pool.submit_launch(stream(1), || Err(original.clone()))
                .unwrap_err(),
            original
        );
        assert_eq!(pool.phase(), GraphPoolPhase::NeedsDrain);
        assert_eq!(pool.pending_completion(), Some(&1));
        assert_eq!(
            pool.submit_launch(stream(1), || panic!("must not retry"))
                .unwrap_err()
                .kind,
            ErrorKind::NeedsDrain
        );
        assert_eq!(
            pool.begin_recording(recording(1), |_| panic!("old completion cannot recover"))
                .unwrap_err()
                .kind,
            ErrorKind::NeedsDrain
        );
        let timeout = failure(ErrorKind::Timeout, SubmissionProgress::None);
        assert_eq!(pool.drain(|| Err(timeout.clone())).unwrap_err(), timeout);
        assert_eq!(pool.phase(), GraphPoolPhase::NeedsDrain);
        assert_eq!(pool.pending_completion(), Some(&1));
        pool.drain(|| Ok(())).unwrap();
        assert_eq!(pool.phase(), GraphPoolPhase::Idle);
        assert_eq!(pool.pending_completion(), None);
        pool.submit_launch(stream(1), || Ok(2)).unwrap();
    }
}

#[test]
fn normal_drain_timeout_preserves_pending_work_without_inventing_submission_failure() {
    let mut pool = GraphPoolCoordinator::new(stream(1));
    pool.submit_launch(stream(1), || Ok(1)).unwrap();
    let timeout = failure(ErrorKind::Timeout, SubmissionProgress::None);
    assert_eq!(pool.drain(|| Err(timeout.clone())).unwrap_err(), timeout);
    assert_eq!(pool.phase(), GraphPoolPhase::Pending);
    pool.submit_launch(stream(1), || Ok(2)).unwrap();
    pool.drain(|| Ok(())).unwrap();
    assert_eq!(pool.phase(), GraphPoolPhase::Idle);
}

#[test]
fn callback_unwind_does_not_leave_pool_available_for_reuse() {
    let mut pool = GraphPoolCoordinator::new(stream(1));
    pool.submit_launch(stream(1), || Ok(1)).unwrap();
    let result = catch_unwind(AssertUnwindSafe(|| {
        let _ = pool.submit_launch(stream(1), || panic!("submission unwound"));
    }));
    assert!(result.is_err());
    assert_eq!(pool.phase(), GraphPoolPhase::NeedsDrain);
    assert_eq!(pool.pending_completion(), Some(&1));
}

#[test]
fn previous_boundary_owner_survives_uncertain_submission_until_successful_drain() {
    let boundary = Arc::new(1_u64);
    let observer = Arc::downgrade(&boundary);
    let mut pool = GraphPoolCoordinator::new(stream(1));
    pool.submit_launch(stream(1), || Ok(boundary)).unwrap();
    pool.submit_launch(stream(1), || {
        Err(failure(ErrorKind::DeviceLost, SubmissionProgress::Unknown))
    })
    .unwrap_err();
    assert!(observer.upgrade().is_some());
    pool.drain(|| Err(failure(ErrorKind::Timeout, SubmissionProgress::None)))
        .unwrap_err();
    assert!(observer.upgrade().is_some());
    pool.drain(|| Ok(())).unwrap();
    assert!(observer.upgrade().is_none());
}

#[test]
fn recording_lifecycle_releases_pool_only_after_successful_abort_cleanup() {
    let mut pool = GraphPoolCoordinator::<u64>::new(stream(1));
    let id = recording(1);
    pool.begin_recording(id, |_| panic!("idle pool")).unwrap();
    let mut session = RecordingLifecycle::new();
    let original = failure(ErrorKind::OutOfMemory, SubmissionProgress::None);
    session.invalidate(original.clone()).unwrap();
    assert_eq!(
        session
            .end::<()>(|| panic!("invalidated"), || pool.release_recording(id))
            .unwrap_err(),
        original
    );
    assert_eq!(pool.phase(), GraphPoolPhase::Idle);

    pool.begin_recording(recording(2), |_| panic!("idle pool"))
        .unwrap();
    let mut session = RecordingLifecycle::new();
    session
        .abort(|| Err(failure(ErrorKind::DeviceLost, SubmissionProgress::None)))
        .unwrap_err();
    assert_eq!(
        pool.phase(),
        GraphPoolPhase::Recording {
            recording: recording(2)
        }
    );
}
