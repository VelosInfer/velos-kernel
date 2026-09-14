//! Variant registration and launch-time dispatch, for backends.
//!
//! The backend-side counterpart of the caller-facing [`executor`](crate::executor)
//! and [`registry`](crate::registry): where those are shared caller-facing glue,
//! this is shared *backend*-facing glue — a zero-policy data structure every
//! backend may use to host multiple same-semantics implementations of one
//! operation without inventing its own dispatch plumbing.
//!
//! An operation with several implementations declares one [`VariantSet`]: a
//! static, best-first candidate table. Its entry point makes exactly one
//! call — `SET.select(&key)?` — and invokes the returned kernel. Adding a
//! variant touches only the table, never the entry point.
//!
//! The set is generic over the two things only the operation knows:
//!
//! - `K`, the selection key: whatever cheap facts the `usable` predicate
//!   needs (the innermost extent for `rms_norm`; a small `(m, n, k, dtype)`
//!   struct for a GEMM).
//! - `F`, the kernel function type: variants of one op share a signature,
//!   different ops don't.
//!
//! Registration is *compile-time and per-op* on purpose:
//!
//! - a static table keeps candidate order explicit and deterministic —
//!   link-time registries (`inventory`/`linkme`) scatter the list across
//!   files and leave priority to an extra field with unspecified tie-break;
//! - there is no global "op name → variants" map to keep truthful, and no
//!   runtime mutation, which matches the rule that the candidate set is
//!   fixed at compile time (`kernel-api.md` variant-selection section).
//!
//! # Scope
//!
//! This is an *offered* utility, not an interface obligation: nothing in the
//! backend traits requires dispatching through a `VariantSet`, and a vendor
//! is free to hand-write `if`/`else` instead.
//!
//! What the interface *does* rule out is start-up variant pinning: there is
//! no plan handle a backend can issue to freeze a choice before the first
//! launch. Selection is a launch-time lookup on a cheap key — arch, dtype,
//! quant scheme, and whatever else the predicate needs — because the
//! candidates worth switching between at this layer (a vendor library, a
//! third-party kernel, a hand-written fallback) are separated by
//! *capability*, not ranked by predicted performance. A key made only of
//! facts that are constant for the process is also what keeps the choice
//! stable across launches without any machinery to enforce it.
//!
//! For a worked example — key struct, `cfg`-gated candidates, scalar
//! fallback, oracle tests — see `backends/cpu/src/ops/norm.rs`.

use crate::error::{KernelError, Result};

/// One implementation of one operation.
pub struct Variant<K: ?Sized, F: 'static> {
    /// Stable variant name, for tracing, tests and error attribution.
    pub name: &'static str,
    /// Launch-time precondition on the selection key. Must be trivially
    /// cheap — this runs on every call.
    pub usable: fn(&K) -> bool,
    /// The implementation itself; typically a function pointer type shared
    /// by every variant of the operation.
    pub kernel: F,
}

/// A best-first candidate table for one operation.
///
/// Convention: the last entry is a universal fallback (`usable` always
/// true), so [`select`](Self::select) failing means the *configuration* is
/// unsupported, not that dispatch is broken.
pub struct VariantSet<K: ?Sized + 'static, F: 'static> {
    /// Logical op name, used in the error when nothing matches.
    pub op: &'static str,
    /// Candidates in preference order.
    pub candidates: &'static [Variant<K, F>],
}

impl<K: ?Sized, F> VariantSet<K, F> {
    /// First candidate whose precondition accepts `key`.
    ///
    /// The winner's [`name`](Variant::name) is what an entry point puts in its
    /// [`LaunchInfo`](crate::stream::LaunchInfo), which is how variant names
    /// reach launch traces.
    ///
    /// Returns [`KernelError::UnsupportedConfig`] when no candidate matches.
    pub fn select(&self, key: &K) -> Result<&Variant<K, F>> {
        self.candidates
            .iter()
            .find(|v| (v.usable)(key))
            .ok_or_else(|| KernelError::UnsupportedConfig {
                op: self.op,
                detail: "no registered variant accepts this configuration".into(),
            })
    }
}
