//! Full-range/provenance validation, without manufacturing native resources.

use velos_runtime::graph::{
    BindingKey, RecordingAddressSpace, RecordingLifecycle, RecordingPhase, RecordingRange,
};
use velos_runtime::identity::{ContextId, RecordingId, RegionId};
use velos_runtime::memory::ByteRange;
use velos_runtime::{Error, ErrorKind, SubmissionProgress};

const CONTEXT: ContextId = ContextId(1);
const SESSION: RecordingId = RecordingId {
    context: CONTEXT,
    local: 1,
};
const POOL: RegionId = RegionId {
    context: CONTEXT,
    local: 2,
};
const INPUT: RegionId = RegionId {
    context: CONTEXT,
    local: 3,
};

fn range(
    region: RegionId,
    offset: u64,
    len: u64,
    recording: Option<RecordingId>,
) -> RecordingRange {
    RecordingRange {
        region,
        range: ByteRange { offset, len },
        recording,
    }
}

fn addresses() -> RecordingAddressSpace {
    RecordingAddressSpace::new(SESSION, range(POOL, 256, 1024, None)).unwrap()
}

fn key(name: &str) -> BindingKey {
    BindingKey(name.into())
}

fn assert_kind(error: Error, kind: ErrorKind) {
    assert_eq!(error.kind, kind);
    assert_eq!(error.progress, SubmissionProgress::None);
}

fn assert_invalid(error: Error) {
    assert!(matches!(error.kind, ErrorKind::InvalidArgument { .. }));
    assert_eq!(error.progress, SubmissionProgress::None);
}

#[test]
fn backing_requires_valid_context_bounds_and_ordinary_positive_storage() {
    for backing in [
        range(POOL, 0, 0, None),
        range(POOL, u64::MAX, 1, None),
        range(POOL, 0, 1, Some(SESSION)),
    ] {
        assert_invalid(RecordingAddressSpace::new(SESSION, backing).unwrap_err());
    }
    let foreign = RegionId {
        context: ContextId(2),
        ..POOL
    };
    assert_kind(
        RecordingAddressSpace::new(SESSION, range(foreign, 0, 1, None)).unwrap_err(),
        ErrorKind::ForeignContext {
            expected: CONTEXT,
            found: foreign.context,
        },
    );
}

#[test]
fn allocations_use_region_relative_bounds_and_authorize_subranges() {
    let mut allowed = addresses();
    let output = range(POOL, 512, 128, Some(SESSION));
    allowed.register_allocation(output).unwrap();
    allowed.validate(output).unwrap();
    allowed
        .validate(range(POOL, 520, 64, Some(SESSION)))
        .unwrap();
    for access in [
        range(POOL, 511, 1, Some(SESSION)),
        range(POOL, 639, 2, Some(SESSION)),
        range(POOL, 256, 128, Some(SESSION)),
    ] {
        assert_kind(
            allowed.validate(access).unwrap_err(),
            ErrorKind::UnboundAddress,
        );
    }
}

#[test]
fn malformed_or_overlapping_allocations_never_expand_authorization() {
    let mut allowed = addresses();
    allowed
        .register_allocation(range(POOL, 256, 64, Some(SESSION)))
        .unwrap();
    let other_session = RecordingId {
        local: 10,
        ..SESSION
    };
    for allocation in [
        range(POOL, 0, 64, Some(SESSION)),
        range(POOL, 1279, 2, Some(SESSION)),
        range(INPUT, 256, 64, Some(SESSION)),
        range(POOL, 512, 64, None),
        range(POOL, 512, 64, Some(other_session)),
        range(POOL, 512, 0, Some(SESSION)),
        range(POOL, 300, 64, Some(SESSION)),
        range(POOL, 256, 64, Some(SESSION)),
    ] {
        assert_invalid(allowed.register_allocation(allocation).unwrap_err());
    }
    assert_kind(
        allowed
            .validate(range(POOL, 320, 44, Some(SESSION)))
            .unwrap_err(),
        ErrorKind::UnboundAddress,
    );
    // Adjacent independent bump allocations are valid, but remain separate ranges.
    allowed
        .register_allocation(range(POOL, 320, 64, Some(SESSION)))
        .unwrap();
    allowed
        .validate(range(POOL, 320, 64, Some(SESSION)))
        .unwrap();
    assert_kind(
        allowed
            .validate(range(POOL, 300, 64, Some(SESSION)))
            .unwrap_err(),
        ErrorKind::UnboundAddress,
    );
}

#[test]
fn external_keys_are_unique_and_rejection_cannot_replace_prior_range() {
    let mut allowed = addresses();
    let input = range(INPUT, 100, 100, None);
    allowed.declare_external(key("input"), input).unwrap();
    assert_invalid(
        allowed
            .declare_external(key("input"), range(INPUT, 400, 100, None))
            .unwrap_err(),
    );
    allowed.validate(input).unwrap();
    assert_kind(
        allowed.validate(range(INPUT, 400, 1, None)).unwrap_err(),
        ErrorKind::UnboundAddress,
    );
    // Different keys may intentionally alias; access ordering remains unsafe.
    allowed
        .declare_external(key("alias"), range(INPUT, 120, 40, None))
        .unwrap();
    allowed.validate(range(INPUT, 130, 10, None)).unwrap();
}

#[test]
fn full_access_must_fit_one_declaration_not_just_its_start_or_union() {
    let mut allowed = addresses();
    allowed
        .declare_external(key("left"), range(INPUT, 0, 64, None))
        .unwrap();
    allowed
        .declare_external(key("right"), range(INPUT, 64, 64, None))
        .unwrap();
    allowed.validate(range(INPUT, 8, 56, None)).unwrap();
    for access in [
        range(INPUT, 63, 2, None),
        range(INPUT, 0, 128, None),
        range(INPUT, 127, 2, None),
    ] {
        assert_kind(
            allowed.validate(access).unwrap_err(),
            ErrorKind::UnboundAddress,
        );
    }
    allowed
        .declare_external(key("whole"), range(INPUT, 0, 128, None))
        .unwrap();
    allowed.validate(range(INPUT, 0, 128, None)).unwrap();
}

#[test]
fn graph_tags_cannot_masquerade_as_external_or_borrow_external_permission() {
    let mut allowed = addresses();
    let tagged = range(POOL, 256, 64, Some(SESSION));
    allowed.register_allocation(tagged).unwrap();
    assert_invalid(allowed.declare_external(key("output"), tagged).unwrap_err());
    assert_kind(
        allowed.validate(range(POOL, 256, 64, None)).unwrap_err(),
        ErrorKind::UnboundAddress,
    );
    let input = range(INPUT, 0, 128, None);
    allowed.declare_external(key("input"), input).unwrap();
    assert_kind(
        allowed
            .validate(RecordingRange {
                recording: Some(SESSION),
                ..input
            })
            .unwrap_err(),
        ErrorKind::UnboundAddress,
    );
    // A rejected tagged declaration did not consume its key.
    allowed.declare_external(key("output"), input).unwrap();
}

#[test]
fn another_recordings_allocations_are_rejected_even_at_identical_pool_bounds() {
    let mut allowed = addresses();
    let allocation = range(POOL, 256, 64, Some(SESSION));
    allowed.register_allocation(allocation).unwrap();
    let other = RecordingId {
        local: 9,
        ..SESSION
    };
    let old = RecordingRange {
        recording: Some(other),
        ..allocation
    };
    assert_kind(
        allowed.validate(old).unwrap_err(),
        ErrorKind::UnboundAddress,
    );
    assert_invalid(allowed.declare_external(key("old"), old).unwrap_err());
    allowed.validate(allocation).unwrap();
}

#[test]
fn region_identity_prevents_reused_addresses_from_matching() {
    let mut allowed = addresses();
    allowed
        .declare_external(key("input"), range(INPUT, 0, 128, None))
        .unwrap();
    // The native address is deliberately irrelevant to this comparison.
    let new_region = RegionId { local: 99, ..INPUT };
    assert_kind(
        allowed
            .validate(range(new_region, 0, 128, None))
            .unwrap_err(),
        ErrorKind::UnboundAddress,
    );
}

#[test]
fn foreign_context_and_overflow_fail_without_registering_ranges_or_keys() {
    let mut allowed = addresses();
    let foreign = RegionId {
        context: ContextId(2),
        ..POOL
    };
    for error in [
        allowed.validate(range(foreign, 0, 1, None)).unwrap_err(),
        allowed
            .register_allocation(range(foreign, 256, 1, Some(SESSION)))
            .unwrap_err(),
        allowed
            .declare_external(key("input"), range(foreign, 0, 1, None))
            .unwrap_err(),
    ] {
        assert_kind(
            error,
            ErrorKind::ForeignContext {
                expected: CONTEXT,
                found: foreign.context,
            },
        );
    }
    let overflow = range(INPUT, u64::MAX - 1, 2, None);
    assert_invalid(allowed.validate(overflow).unwrap_err());
    assert_invalid(
        allowed
            .declare_external(key("input"), overflow)
            .unwrap_err(),
    );
    assert_invalid(
        allowed
            .register_allocation(RecordingRange {
                recording: Some(SESSION),
                ..overflow
            })
            .unwrap_err(),
    );
    allowed
        .declare_external(key("input"), range(INPUT, 0, 1, None))
        .unwrap();
    allowed.validate(range(INPUT, 0, 1, None)).unwrap();
}

#[test]
fn empty_ranges_still_require_authorization_but_allow_the_endpoint() {
    let mut allowed = addresses();
    allowed
        .declare_external(key("input"), range(INPUT, 10, 20, None))
        .unwrap();
    for offset in [10, 15, 30] {
        allowed.validate(range(INPUT, offset, 0, None)).unwrap();
    }
    for offset in [9, 31] {
        assert_kind(
            allowed.validate(range(INPUT, offset, 0, None)).unwrap_err(),
            ErrorKind::UnboundAddress,
        );
    }
    assert_kind(
        allowed.validate(range(POOL, 256, 0, None)).unwrap_err(),
        ErrorKind::UnboundAddress,
    );
    allowed
        .declare_external(key("empty"), range(INPUT, 50, 0, None))
        .unwrap();
    allowed.validate(range(INPUT, 50, 0, None)).unwrap();
    assert_kind(
        allowed.validate(range(INPUT, 50, 1, None)).unwrap_err(),
        ErrorKind::UnboundAddress,
    );
}

#[test]
fn maximum_representable_end_is_valid_without_wrapping_arithmetic() {
    let backing = range(POOL, u64::MAX - 64, 64, None);
    let mut allowed = RecordingAddressSpace::new(SESSION, backing).unwrap();
    let output = RecordingRange {
        recording: Some(SESSION),
        ..backing
    };
    allowed.register_allocation(output).unwrap();
    allowed.validate(output).unwrap();
    allowed
        .validate(range(POOL, u64::MAX, 0, Some(SESSION)))
        .unwrap();
    assert_invalid(
        allowed
            .validate(range(POOL, u64::MAX, 1, Some(SESSION)))
            .unwrap_err(),
    );
}

#[test]
fn unauthorized_command_invalidates_lifecycle_before_its_encoding() {
    let allowed = addresses();
    let mut lifecycle = RecordingLifecycle::new();
    let original = lifecycle
        .apply::<()>("stream.launch", || {
            allowed.validate(range(INPUT, 0, 128, None))?;
            panic!("unbound command must not be encoded")
        })
        .unwrap_err();
    assert_kind(original.clone(), ErrorKind::UnboundAddress);
    assert_eq!(lifecycle.phase(), RecordingPhase::Invalidated);
    let error = lifecycle
        .end::<()>(|| panic!("must not finalize"), || Ok(()))
        .unwrap_err();
    assert_eq!(error, original);
    assert_eq!(lifecycle.phase(), RecordingPhase::Aborted);
}
