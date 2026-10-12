//! Static layout conformance; no backend or physical memory allocation is needed.

use velos_runtime::graph::GraphMemoryPlanner;
use velos_runtime::memory::ByteRange;
use velos_runtime::{ErrorKind, SubmissionProgress};

#[test]
fn alignment_accounts_for_an_unaligned_backing_slice_origin() {
    let mut layout = GraphMemoryPlanner::new(64, 0x1003).unwrap();
    let first = layout.alloc(3, 8).unwrap();
    let second = layout.alloc(16, 16).unwrap();
    assert_eq!(first, ByteRange { offset: 5, len: 3 });
    assert_eq!(
        second,
        ByteRange {
            offset: 13,
            len: 16
        }
    );
    assert_eq!((layout.alignment_origin() + first.offset) % 8, 0);
    assert_eq!((layout.alignment_origin() + second.offset) % 16, 0);
    assert!(first.offset + first.len <= second.offset);
    assert_eq!(layout.used(), 29);
    assert_eq!(layout.remaining(), 35);
}

#[test]
fn recordings_share_an_origin_but_have_independent_layouts() {
    let mut decode = GraphMemoryPlanner::new(256, 0x1000).unwrap();
    let mut prefill = GraphMemoryPlanner::new(256, 0x1000).unwrap();
    assert_eq!(decode.alloc(17, 8).unwrap().offset, 0);
    assert_eq!(decode.alloc(2, 16).unwrap().offset, 32);
    assert_eq!(prefill.alloc(64, 32).unwrap().offset, 0);
    assert_eq!(decode.used(), 34);
    assert_eq!(prefill.used(), 64);
    // Different recordings overlay storage; pool sizing uses the maximum peak.
    assert_eq!(decode.used().max(prefill.used()), 64);
}

#[test]
fn exact_capacity_is_usable_and_exhaustion_does_not_advance_cursor() {
    let mut layout = GraphMemoryPlanner::new(16, 0x1000).unwrap();
    assert_eq!(
        layout.alloc(16, 16).unwrap(),
        ByteRange { offset: 0, len: 16 }
    );
    let error = layout.alloc(1, 1).unwrap_err();
    assert_eq!(error.kind, ErrorKind::OutOfMemory);
    assert_eq!(error.progress, SubmissionProgress::None);
    assert_eq!(layout.used(), layout.capacity());
    assert_eq!(layout.remaining(), 0);
}

#[test]
fn invalid_requests_preserve_previously_planned_allocations() {
    let mut layout = GraphMemoryPlanner::new(64, 0).unwrap();
    layout.alloc(3, 1).unwrap();
    for (len, align) in [(0, 1), (1, 0), (1, 3), (1, u64::MAX)] {
        let error = layout.alloc(len, align).unwrap_err();
        assert!(matches!(error.kind, ErrorKind::InvalidArgument { .. }));
        assert_eq!(error.progress, SubmissionProgress::None);
        assert_eq!(layout.used(), 3);
    }
    assert_eq!(layout.alloc(1, 4).unwrap().offset, 4);
}

#[test]
fn alignment_padding_can_exhaust_a_pool_with_enough_unaligned_bytes() {
    let mut layout = GraphMemoryPlanner::new(10, 1).unwrap();
    let error = layout.alloc(10, 8).unwrap_err();
    assert_eq!(error.kind, ErrorKind::OutOfMemory);
    assert_eq!(error.progress, SubmissionProgress::None);
    assert_eq!(layout.used(), 0);
    // The pure planner is unchanged; a RecordingBackend would invalidate its
    // session on the error rather than retry a failed recording allocation.
    assert_eq!(layout.alloc(10, 1).unwrap().offset, 0);
}

#[test]
fn invalid_capacity_and_coordinate_overflow_are_rejected() {
    for (capacity, origin) in [(0, 0), (1, u64::MAX), (u64::MAX, 1)] {
        let error = GraphMemoryPlanner::new(capacity, origin).unwrap_err();
        assert!(matches!(error.kind, ErrorKind::InvalidArgument { .. }));
        assert_eq!(error.progress, SubmissionProgress::None);
    }
}

#[test]
fn allocation_end_and_alignment_overflow_cannot_wrap_into_pool() {
    let mut layout = GraphMemoryPlanner::new(u64::MAX, 0).unwrap();
    layout.alloc(u64::MAX - 2, 1).unwrap();
    for (len, align) in [(4, 1), (1, 8)] {
        let error = layout.alloc(len, align).unwrap_err();
        assert_eq!(error.kind, ErrorKind::OutOfMemory);
        assert_eq!(error.progress, SubmissionProgress::None);
        assert_eq!(layout.used(), u64::MAX - 2);
    }
    assert_eq!(layout.alloc(2, 1).unwrap().offset, u64::MAX - 2);
    assert_eq!(layout.remaining(), 0);
}

#[test]
fn largest_power_of_two_alignment_is_valid_without_addition_overflow() {
    let mut layout = GraphMemoryPlanner::new(16, 0).unwrap();
    assert_eq!(layout.alloc(1, 1 << 63).unwrap().offset, 0);
    let error = layout.alloc(1, 1 << 63).unwrap_err();
    assert_eq!(error.kind, ErrorKind::OutOfMemory);
    assert_eq!(layout.used(), 1);
}
