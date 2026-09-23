//! `Elementwise` group: element-wise arithmetic and the small fusions worth
//! having.
//!
//! Only the residual `add` has landed so far — the one the transformer block
//! needs between sublayers (`hidden = hidden + sublayer(hidden)`). Like
//! [`norm`](crate::ops::norm), variants are selected inside the backend by a
//! cheap type/shape-keyed lookup at launch time (never heuristics), so a new
//! dtype or a wider vector path is one table entry.

use crate::error::Result;
use crate::stream::{LaunchCtx, LaunchInfo};
use crate::tensor::{TensorMut, TensorRef};

/// Element-wise operations.
///
/// Backends that do not implement the group still implement these methods and
/// return [`KernelError::Unsupported`](crate::KernelError::Unsupported);
/// engines rule that out at start-up by checking
/// [`Capabilities::op_groups`](crate::device::Capabilities::op_groups) for
/// [`OpGroup::Elementwise`](crate::device::OpGroup::Elementwise).
pub trait ElementwiseOps {
    /// Element-wise sum `out = a + b` over identically shaped operands (the
    /// residual add).
    ///
    /// # Operands
    ///
    /// - `a`, `b`: same shape and floating dtype;
    /// - `out`: same shape and dtype. May alias either input exactly (same
    ///   pointer, same descriptor) for in-place accumulation — `out = out + b`
    ///   is the common residual form; partial overlap is undefined behaviour.
    ///
    /// The sum is formed in f32 and rounded to the storage dtype at the store,
    /// matching every other narrow-storage op in this crate
    /// (`kernel-api.md` §4.2); a backend that cannot honour that returns
    /// [`UnsupportedConfig`](crate::KernelError::UnsupportedConfig) rather than
    /// accumulate narrower.
    ///
    /// # Semantics
    ///
    /// Enqueues on `lc.stream` and returns; completion is observed through
    /// stream synchronisation. Shape/dtype/device validation errors are
    /// reported eagerly. Needs no workspace. The returned [`LaunchInfo`]
    /// describes what was submitted — which variant ran, if the backend has
    /// several.
    fn add(
        &self,
        out: TensorMut<'_>,
        a: TensorRef<'_>,
        b: TensorRef<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;
}
