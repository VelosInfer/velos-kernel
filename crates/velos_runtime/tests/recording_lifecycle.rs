//! Recording transitions and callback execution, independent of native capture.

use std::cell::{Cell, RefCell};

use velos_runtime::graph::{RecordingLifecycle, RecordingPhase};
use velos_runtime::{Error, ErrorKind, SubmissionProgress};

fn failure(operation: &'static str, kind: ErrorKind) -> Error {
    Error::before_submit(operation, kind)
}

fn assert_terminal_rejects_callbacks(session: &mut RecordingLifecycle) {
    let phase = session.phase();
    let error = session
        .apply::<()>("later.apply", || panic!("must not execute"))
        .unwrap_err();
    assert!(matches!(error.kind, ErrorKind::InvalidArgument { .. }));
    assert_eq!(error.progress, SubmissionProgress::None);
    let error = session
        .end::<()>(
            || panic!("must not finalize"),
            || panic!("must not clean twice"),
        )
        .unwrap_err();
    assert!(matches!(error.kind, ErrorKind::InvalidArgument { .. }));
    let error = session
        .abort(|| panic!("must not clean twice"))
        .unwrap_err();
    assert!(matches!(error.kind, ErrorKind::InvalidArgument { .. }));
    assert!(
        session
            .invalidate(failure("later", ErrorKind::DeviceLost))
            .is_err()
    );
    assert_eq!(session.phase(), phase);
}

#[test]
fn successful_recording_finalizes_without_abort_cleanup() {
    let mut session = RecordingLifecycle::new();
    assert_eq!(session.phase(), RecordingPhase::Recording);
    assert_eq!(session.apply("recording.alloc", || Ok(42)).unwrap(), 42);
    let value = session
        .end(|| Ok("graph"), || panic!("success must not abort"))
        .unwrap();
    assert_eq!(value, "graph");
    assert_eq!(session.phase(), RecordingPhase::Ended);
    assert!(session.first_error().is_none());
    assert!(session.cleanup_error().is_none());
    assert_terminal_rejects_callbacks(&mut session);
}

#[test]
fn first_error_blocks_later_actions_and_end_returns_the_original() {
    let mut session = RecordingLifecycle::new();
    let first = failure("recording.alloc", ErrorKind::OutOfMemory);
    assert_eq!(
        session
            .apply::<()>("recording.alloc", || Err(first.clone()))
            .unwrap_err(),
        first
    );
    assert_eq!(session.phase(), RecordingPhase::Invalidated);
    let error = session
        .apply::<()>("recording.submit", || {
            panic!("invalidated action must not run")
        })
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::RecordingInvalidated);
    assert_eq!(error.progress, SubmissionProgress::None);
    session
        .invalidate(failure("later.wait", ErrorKind::UnsupportedCapture))
        .unwrap();
    assert_eq!(session.first_error(), Some(&first));
    let cleanups = Cell::new(0);
    let error = session
        .end::<()>(
            || panic!("must not finalize invalidated session"),
            || {
                cleanups.set(cleanups.get() + 1);
                Ok(())
            },
        )
        .unwrap_err();
    assert_eq!(error, first);
    assert_eq!(cleanups.get(), 1);
    assert_eq!(session.phase(), RecordingPhase::Aborted);
    assert_terminal_rejects_callbacks(&mut session);
    assert_eq!(session.first_error(), Some(&first));
}

#[test]
fn participating_stream_failure_invalidates_the_shared_session() {
    let mut session = RecordingLifecycle::new();
    let first = failure("stream.wait", ErrorKind::IllegalDuringRecord);
    session.invalidate(first.clone()).unwrap();
    assert_eq!(session.phase(), RecordingPhase::Invalidated);
    assert_eq!(session.first_error(), Some(&first));
    assert_eq!(
        session.check_active("stream.launch").unwrap_err().kind,
        ErrorKind::RecordingInvalidated
    );
}

#[test]
fn finalization_failure_runs_cleanup_after_the_failed_finalizer() {
    let mut session = RecordingLifecycle::new();
    let first = failure("recording.end", ErrorKind::UnjoinedStream);
    let calls = RefCell::new(Vec::new());
    let error = session
        .end::<()>(
            || {
                calls.borrow_mut().push("finalize");
                Err(first.clone())
            },
            || {
                calls.borrow_mut().push("cleanup");
                Ok(())
            },
        )
        .unwrap_err();
    assert_eq!(calls.into_inner(), ["finalize", "cleanup"]);
    assert_eq!(error, first);
    assert_eq!(session.first_error(), Some(&first));
    assert_eq!(session.phase(), RecordingPhase::Aborted);
}

#[test]
fn cleanup_failure_does_not_hide_the_first_end_error() {
    let mut session = RecordingLifecycle::new();
    let first = failure("recording.submit", ErrorKind::UnsupportedCapture);
    let cleanup = failure("recording.abort", ErrorKind::DeviceLost);
    session.invalidate(first.clone()).unwrap();
    let error = session
        .end::<()>(|| panic!("invalidated"), || Err(cleanup.clone()))
        .unwrap_err();
    assert_eq!(error, first);
    assert_eq!(session.first_error(), Some(&first));
    assert_eq!(session.cleanup_error(), Some(&cleanup));
    assert_eq!(session.phase(), RecordingPhase::CleanupFailed);
    assert_terminal_rejects_callbacks(&mut session);
    assert_eq!(session.cleanup_error(), Some(&cleanup));
}

#[test]
fn explicit_abort_reports_cleanup_failure_and_keeps_earlier_error() {
    let mut session = RecordingLifecycle::new();
    let first = failure("recording.alloc", ErrorKind::OutOfMemory);
    let cleanup = failure("recording.abort", ErrorKind::DeviceLost);
    session.invalidate(first.clone()).unwrap();
    assert_eq!(session.abort(|| Err(cleanup.clone())).unwrap_err(), cleanup);
    assert_eq!(session.first_error(), Some(&first));
    assert_eq!(session.cleanup_error(), Some(&cleanup));
    assert_eq!(session.phase(), RecordingPhase::CleanupFailed);
}

#[test]
fn active_explicit_abort_runs_once_without_inventing_an_operation_error() {
    let mut session = RecordingLifecycle::new();
    let cleanups = Cell::new(0);
    session
        .abort(|| {
            cleanups.set(cleanups.get() + 1);
            Ok(())
        })
        .unwrap();
    assert_eq!(session.phase(), RecordingPhase::Aborted);
    assert!(session.first_error().is_none());
    assert_terminal_rejects_callbacks(&mut session);
    assert_eq!(cleanups.get(), 1);
}

#[test]
fn callback_submission_progress_is_preserved_while_rejections_are_zero_work() {
    let mut session = RecordingLifecycle::new();
    let first = Error {
        operation: "native.capture",
        kind: ErrorKind::Backend {
            code: 123,
            message: "capture failed".into(),
        },
        progress: SubmissionProgress::Unknown,
    };
    assert_eq!(
        session
            .apply::<()>("native.capture", || Err(first.clone()))
            .unwrap_err(),
        first
    );
    assert_eq!(
        session.check_active("later.submit").unwrap_err().progress,
        SubmissionProgress::None
    );
    assert_eq!(
        session
            .end::<()>(|| panic!("invalidated"), || Ok(()))
            .unwrap_err(),
        first
    );
}
