//! Dependency reachability independent of vendor capture or actual execution.

use std::cell::Cell;

use velos_runtime::graph::{RecordingDependencies, RecordingLifecycle, RecordingPhase};
use velos_runtime::identity::{ContextId, RecordingId, StreamId};
use velos_runtime::{Error, ErrorKind, SubmissionProgress};

const CONTEXT: ContextId = ContextId(1);
const SESSION: RecordingId = RecordingId {
    context: CONTEXT,
    local: 10,
};
const ROOT: StreamId = StreamId {
    context: CONTEXT,
    local: 1,
};
const A: StreamId = StreamId {
    context: CONTEXT,
    local: 2,
};
const B: StreamId = StreamId {
    context: CONTEXT,
    local: 3,
};

fn deps() -> RecordingDependencies {
    RecordingDependencies::new(SESSION, ROOT).unwrap()
}

fn assert_preflight(error: Error, kind: ErrorKind) {
    assert_eq!(error.kind, kind);
    assert_eq!(error.progress, SubmissionProgress::None);
}

#[test]
fn root_only_and_empty_recordings_are_joined() {
    let mut dag = deps();
    assert_eq!(dag.recording(), SESSION);
    assert_eq!(dag.root(), ROOT);
    assert_eq!(dag.participants().collect::<Vec<_>>(), vec![ROOT]);
    dag.validate_final_join().unwrap();
    let point = dag.append(ROOT).unwrap();
    assert_eq!(point.recording(), SESSION);
    assert_eq!(point.stream(), ROOT);
    dag.append(ROOT).unwrap();
    dag.validate_final_join().unwrap();
}

#[test]
fn fork_requires_join_of_the_workers_final_position() {
    let mut dag = deps();
    let fork = dag.append(ROOT).unwrap();
    dag.wait(A, &fork).unwrap();
    let done = dag.append(A).unwrap();
    assert_eq!(dag.participants().collect::<Vec<_>>(), vec![ROOT, A]);
    assert_preflight(
        dag.validate_final_join().unwrap_err(),
        ErrorKind::UnjoinedStream,
    );
    dag.wait(ROOT, &done).unwrap();
    dag.append(ROOT).unwrap();
    dag.validate_final_join().unwrap();
}

#[test]
fn work_after_a_join_requires_another_join() {
    let mut dag = deps();
    let fork = dag.append(ROOT).unwrap();
    let first = dag.wait(A, &fork).unwrap();
    dag.wait(ROOT, &first).unwrap();
    dag.validate_final_join().unwrap();
    let later = dag.append(A).unwrap();
    assert_preflight(
        dag.validate_final_join().unwrap_err(),
        ErrorKind::UnjoinedStream,
    );
    // Even waiting on a clone again cannot cover later work on the same stream.
    dag.wait(ROOT, &first.clone()).unwrap();
    assert_preflight(
        dag.validate_final_join().unwrap_err(),
        ErrorKind::UnjoinedStream,
    );
    dag.wait(ROOT, &later).unwrap();
    dag.validate_final_join().unwrap();
}

#[test]
fn transitive_join_covers_workers_without_direct_root_waits() {
    let mut dag = deps();
    let fork = dag.append(ROOT).unwrap();
    dag.wait(A, &fork).unwrap();
    let a_done = dag.append(A).unwrap();
    dag.wait(B, &a_done).unwrap();
    let b_done = dag.append(B).unwrap();
    dag.wait(ROOT, &b_done).unwrap();
    dag.validate_final_join().unwrap();
    dag.append(A).unwrap();
    assert_preflight(
        dag.validate_final_join().unwrap_err(),
        ErrorKind::UnjoinedStream,
    );
}

#[test]
fn independent_branches_must_both_join() {
    let mut dag = deps();
    let fork = dag.append(ROOT).unwrap();
    let a_done = dag.wait(A, &fork).unwrap();
    let b_done = dag.wait(B, &fork).unwrap();
    dag.wait(ROOT, &a_done).unwrap();
    assert_preflight(
        dag.validate_final_join().unwrap_err(),
        ErrorKind::UnjoinedStream,
    );
    dag.wait(ROOT, &b_done).unwrap();
    dag.validate_final_join().unwrap();
    assert_eq!(dag.participants().collect::<Vec<_>>(), vec![ROOT, A, B]);
}

#[test]
fn same_stream_and_repeated_waits_preserve_order_without_cycles() {
    let mut dag = deps();
    let old = dag.append(ROOT).unwrap();
    let newer = dag.append(ROOT).unwrap();
    dag.wait(ROOT, &old).unwrap();
    dag.wait(ROOT, &newer).unwrap();
    // A joins from a newer point, so ROOT waiting again on old must not cover A.
    let worker = dag.wait(A, &newer).unwrap();
    dag.wait(ROOT, &old).unwrap();
    assert_preflight(
        dag.validate_final_join().unwrap_err(),
        ErrorKind::UnjoinedStream,
    );
    let worker_wait = dag.wait(A, &worker).unwrap();
    dag.wait(ROOT, &worker_wait).unwrap();
    dag.wait(ROOT, &worker_wait).unwrap();
    dag.validate_final_join().unwrap();
    assert_eq!(dag.participants().count(), 2);
}

#[test]
fn unknown_or_foreign_streams_cannot_append_or_join() {
    let foreign = StreamId {
        context: ContextId(2),
        local: 2,
    };
    let mismatch = RecordingDependencies::new(SESSION, foreign).unwrap_err();
    assert_preflight(
        mismatch,
        ErrorKind::ForeignContext {
            expected: CONTEXT,
            found: foreign.context,
        },
    );
    let mut dag = deps();
    let fork = dag.append(ROOT).unwrap();
    let unknown = dag.append(A).unwrap_err();
    assert!(matches!(unknown.kind, ErrorKind::InvalidArgument { .. }));
    assert_eq!(unknown.progress, SubmissionProgress::None);
    for error in [
        dag.append(foreign).unwrap_err(),
        dag.wait(foreign, &fork).unwrap_err(),
    ] {
        assert_preflight(
            error,
            ErrorKind::ForeignContext {
                expected: CONTEXT,
                found: foreign.context,
            },
        );
    }
    assert_eq!(dag.participants().collect::<Vec<_>>(), vec![ROOT]);
    dag.validate_final_join().unwrap();
}

#[test]
fn another_session_or_dag_cannot_supply_a_point_even_with_reused_ids() {
    let mut dag = deps();
    let mut same_id_dag = deps();
    let reused_id = same_id_dag.append(ROOT).unwrap();
    let mut other_session = RecordingDependencies::new(
        RecordingId {
            local: 11,
            ..SESSION
        },
        ROOT,
    )
    .unwrap();
    let other = other_session.append(ROOT).unwrap();
    let foreign_context = ContextId(2);
    let foreign_root = StreamId {
        context: foreign_context,
        local: 1,
    };
    let mut foreign = RecordingDependencies::new(
        RecordingId {
            context: foreign_context,
            local: 10,
        },
        foreign_root,
    )
    .unwrap();
    let foreign_point = foreign.append(foreign_root).unwrap();
    for source in [&reused_id, &other] {
        let error = dag.wait(A, source).unwrap_err();
        assert!(matches!(error.kind, ErrorKind::InvalidArgument { .. }));
        assert_eq!(error.progress, SubmissionProgress::None);
    }
    assert_preflight(
        dag.wait(A, &foreign_point).unwrap_err(),
        ErrorKind::ForeignContext {
            expected: CONTEXT,
            found: foreign_context,
        },
    );
    assert_eq!(dag.participants().collect::<Vec<_>>(), vec![ROOT]);
    dag.validate_final_join().unwrap();
}

#[test]
fn final_join_failure_uses_lifecycle_cleanup_and_returns_original_error() {
    let mut dag = deps();
    let fork = dag.append(ROOT).unwrap();
    dag.wait(A, &fork).unwrap();
    let mut lifecycle = RecordingLifecycle::new();
    let cleanups = Cell::new(0);
    let error = lifecycle
        .end(
            || dag.validate_final_join(),
            || {
                cleanups.set(cleanups.get() + 1);
                Ok(())
            },
        )
        .unwrap_err();
    assert_preflight(error.clone(), ErrorKind::UnjoinedStream);
    assert_eq!(lifecycle.first_error(), Some(&error));
    assert_eq!(lifecycle.phase(), RecordingPhase::Aborted);
    assert_eq!(cleanups.get(), 1);
}

#[test]
fn invalid_wait_invalidates_session_and_skips_finalizer() {
    let mut dag = deps();
    let mut other = deps();
    let foreign_point = other.append(ROOT).unwrap();
    let mut lifecycle = RecordingLifecycle::new();
    let original = lifecycle
        .apply("stream.wait", || dag.wait(A, &foreign_point))
        .unwrap_err();
    assert_eq!(lifecycle.phase(), RecordingPhase::Invalidated);
    let error = lifecycle
        .end::<()>(
            || panic!("invalidated session must not finalize"),
            || Ok(()),
        )
        .unwrap_err();
    assert_eq!(error, original);
    assert_eq!(dag.participants().collect::<Vec<_>>(), vec![ROOT]);
}

#[test]
fn long_dependency_chain_is_validated_without_recursive_stack_growth() {
    let mut dag = deps();
    let mut point = dag.append(ROOT).unwrap();
    for index in 0..20_000 {
        point = dag
            .wait(if index % 2 == 0 { A } else { B }, &point)
            .unwrap();
    }
    dag.wait(ROOT, &point).unwrap();
    dag.validate_final_join().unwrap();
}
