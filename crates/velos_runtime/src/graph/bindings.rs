//! Shared, side-effect-free graph binding validation.

use super::{BindingFingerprint, BindingKey, ExternalBinding, LayoutToken};
use crate::error::{Error, ErrorKind, Result, StaleReason};
use crate::identity::RegionId;

const OPERATION: &str = "graph.validate_bindings";

/// Validates a launch's external bindings against immutable recording fingerprints.
///
/// Binding order is irrelevant. Duplicate keys on either side are InvalidArgument;
/// missing/unexpected keys or changed storage/layout are Stale. Every error has
/// SubmissionProgress::None. No driver call, region-state query or execution occurs.
///
/// Implementations call this during launch preflight, before submitting any work.
/// They still check context, pool ownership, recording provenance, mapping and
/// resource state under their submission gate. This helper does not replace those
/// checks or establish access lifetimes; immutable identity is all it compares.
///
/// Success performs no allocation. This initial unordered-slice algorithm takes
/// O(n²) time; large binding sets may need a cold-path index in a future execution
/// engine. Error diagnostics may allocate. Recorded order determines the first
/// missing/changed key reported; supplied order determines duplicate/extra errors.
pub fn validate_external_bindings(
    recorded: &[BindingFingerprint],
    supplied: &[ExternalBinding],
) -> Result<()> {
    validate(recorded, supplied)
}

/// Compares two metadata snapshots using the same rules as validate_external_bindings.
///
/// Useful for metadata validation without constructing backend resources. A
/// user-created fingerprint is not proof of a valid allocation or launch permission.
/// Like the external-binding variant, this never submits work or observes memory
/// contents, and performs no allocation on success.
///
/// ```
/// use velos_runtime::graph::{BindingFingerprint, BindingKey, LayoutToken,
///     validate_binding_fingerprints};
/// use velos_runtime::identity::{ContextId, RegionId};
/// let input = BindingFingerprint {
///     key: BindingKey("input_ids".into()),
///     region: RegionId { context: ContextId(1), local: 2 },
///     offset: 0, len: 4096, layout: LayoutToken(3),
/// };
/// validate_binding_fingerprints(&[input.clone()], &[input]).unwrap();
/// ```
pub fn validate_binding_fingerprints(
    recorded: &[BindingFingerprint],
    supplied: &[BindingFingerprint],
) -> Result<()> {
    validate(recorded, supplied)
}

// Borrowed views avoid cloning keys or allocating a temporary fingerprint array
// when the public launch inputs contain owner-retaining ExternalBindings.
trait BindingView {
    fn key(&self) -> &BindingKey;
    fn storage(&self) -> (RegionId, u64, u64);
    fn layout(&self) -> LayoutToken;
}

impl BindingView for BindingFingerprint {
    fn key(&self) -> &BindingKey {
        &self.key
    }
    fn storage(&self) -> (RegionId, u64, u64) {
        (self.region, self.offset, self.len)
    }
    fn layout(&self) -> LayoutToken {
        self.layout
    }
}

impl BindingView for ExternalBinding {
    fn key(&self) -> &BindingKey {
        &self.key
    }
    fn storage(&self) -> (RegionId, u64, u64) {
        (
            self.buffer.region().id(),
            self.buffer.offset(),
            self.buffer.len(),
        )
    }
    fn layout(&self) -> LayoutToken {
        self.layout
    }
}

fn unique_keys(bindings: &[impl BindingView], side: &str) -> Result<()> {
    for (index, binding) in bindings.iter().enumerate() {
        if bindings[..index]
            .iter()
            .any(|previous| previous.key() == binding.key())
        {
            return Err(Error::before_submit(
                OPERATION,
                ErrorKind::InvalidArgument {
                    detail: format!("duplicate {side} binding key: {}", binding.key().0),
                },
            ));
        }
    }
    Ok(())
}

fn stale(key: &BindingKey, reason: StaleReason) -> Error {
    Error::before_submit(
        OPERATION,
        ErrorKind::Stale {
            key: key.clone(),
            reason,
        },
    )
}

fn validate(recorded: &[BindingFingerprint], supplied: &[impl BindingView]) -> Result<()> {
    // Duplicates are malformed arguments even when other differences are present.
    unique_keys(recorded, "recorded")?;
    unique_keys(supplied, "supplied")?;
    for expected in recorded {
        let actual = supplied
            .iter()
            .find(|binding| binding.key() == &expected.key)
            .ok_or_else(|| stale(&expected.key, StaleReason::Missing))?;
        if expected.storage() != actual.storage() {
            return Err(stale(&expected.key, StaleReason::StorageChanged));
        }
        if expected.layout != actual.layout() {
            return Err(stale(&expected.key, StaleReason::LayoutChanged));
        }
    }
    for actual in supplied {
        if !recorded
            .iter()
            .any(|expected| &expected.key == actual.key())
        {
            return Err(stale(actual.key(), StaleReason::Unexpected));
        }
    }
    Ok(())
}
