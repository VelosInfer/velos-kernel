//! Binding identity is independent of backend execution and buffer contents.

use velos_runtime::error::StaleReason;
use velos_runtime::graph::{
    BindingFingerprint, BindingKey, LayoutToken, validate_binding_fingerprints,
};
use velos_runtime::identity::{ContextId, RegionId};
use velos_runtime::{ErrorKind, SubmissionProgress};

fn binding(key: &str, region: u64) -> BindingFingerprint {
    BindingFingerprint {
        key: BindingKey(key.into()),
        region: RegionId {
            context: ContextId(1),
            local: region,
        },
        offset: 64,
        len: 4096,
        layout: LayoutToken(7),
    }
}

fn assert_stale(
    recorded: &[BindingFingerprint],
    supplied: &[BindingFingerprint],
    key: &str,
    reason: StaleReason,
) {
    let error = validate_binding_fingerprints(recorded, supplied).unwrap_err();
    assert_eq!(error.progress, SubmissionProgress::None);
    assert_eq!(
        error.kind,
        ErrorKind::Stale {
            key: BindingKey(key.into()),
            reason
        }
    );
}

#[test]
fn accepts_empty_and_reordered_sets_without_mutating_snapshots() {
    validate_binding_fingerprints(&[], &[]).unwrap();
    let recorded = vec![binding("input_ids", 1), binding("positions", 2)];
    let supplied = vec![recorded[1].clone(), recorded[0].clone()];
    let original = supplied.clone();
    validate_binding_fingerprints(&recorded, &supplied).unwrap();
    assert_eq!(supplied, original);
    validate_binding_fingerprints(&recorded, &supplied).unwrap();
}

#[test]
fn missing_unexpected_and_renamed_keys_are_stale() {
    let input = binding("input_ids", 1);
    let extra = binding("positions", 2);
    assert_stale(
        std::slice::from_ref(&input),
        &[],
        "input_ids",
        StaleReason::Missing,
    );
    assert_stale(
        &[],
        std::slice::from_ref(&extra),
        "positions",
        StaleReason::Unexpected,
    );
    assert_stale(
        std::slice::from_ref(&input),
        &[input.clone(), extra],
        "positions",
        StaleReason::Unexpected,
    );
    let mut renamed = input.clone();
    renamed.key = BindingKey("tokens".into());
    assert_stale(&[input], &[renamed], "input_ids", StaleReason::Missing);
}

#[test]
fn every_storage_identity_component_is_checked() {
    let recorded = binding("input_ids", 1);
    let mut different_context = recorded.clone();
    different_context.region.context = ContextId(2);
    let mut replacement_allocation = recorded.clone();
    replacement_allocation.region.local = 2;
    let mut different_offset = recorded.clone();
    different_offset.offset += 64;
    let mut different_length = recorded.clone();
    different_length.len += 1;
    for supplied in [
        different_context,
        replacement_allocation,
        different_offset,
        different_length,
    ] {
        assert_stale(
            std::slice::from_ref(&recorded),
            &[supplied],
            "input_ids",
            StaleReason::StorageChanged,
        );
    }
}

#[test]
fn changed_layout_is_stale_even_with_identical_storage() {
    let recorded = binding("input_ids", 1);
    let mut supplied = recorded.clone();
    supplied.layout = LayoutToken(8);
    assert_stale(
        &[recorded],
        &[supplied],
        "input_ids",
        StaleReason::LayoutChanged,
    );
}

#[test]
fn duplicate_keys_are_invalid_arguments_on_either_side() {
    let input = binding("input_ids", 1);
    // Equal names with different storage are duplicates, not a permissible rebind.
    let same_key_other_storage = binding("input_ids", 2);
    let duplicates = [input.clone(), same_key_other_storage];
    for (recorded, supplied) in [
        (duplicates.as_slice(), std::slice::from_ref(&input)),
        (std::slice::from_ref(&input), duplicates.as_slice()),
        // Duplicates remain InvalidArgument when an expected key is also missing.
        (&[][..], duplicates.as_slice()),
    ] {
        let error = validate_binding_fingerprints(recorded, supplied).unwrap_err();
        assert_eq!(error.progress, SubmissionProgress::None);
        assert!(matches!(error.kind, ErrorKind::InvalidArgument { .. }));
    }
}

#[test]
fn distinct_names_can_alias_storage() {
    // Whitelist declarations do not prove absence of data races or require
    // disjoint views. Access ordering is checked/guaranteed elsewhere.
    let input = binding("input_ids", 1);
    let mut alias = input.clone();
    alias.key = BindingKey("input_alias".into());
    let recorded = [input, alias];
    validate_binding_fingerprints(&recorded, &recorded).unwrap();
}

#[test]
fn diagnostics_follow_recorded_order_after_duplicate_validation() {
    let recorded = [binding("positions", 2), binding("input_ids", 1)];
    assert_stale(&recorded, &[], "positions", StaleReason::Missing);
    let mut changed = recorded[0].clone();
    changed.len = 1;
    assert_stale(
        &recorded,
        &[changed, recorded[1].clone()],
        "positions",
        StaleReason::StorageChanged,
    );
}
