//! `Norm` group: RMSNorm and LayerNorm family.
//!
//! Normalisation variants are selected inside the backend by a cheap
//! type/shape-keyed lookup at launch time (dtype, quant scheme, innermost
//! extent — table lookups, never heuristics or measurement). See
//! [`variant`](crate::variant) for the shared dispatch utility.

use crate::error::Result;
use crate::stream::{LaunchCtx, LaunchInfo};
use crate::tensor::{TensorMut, TensorRef};

/// Normalisation operations.
///
/// Backends that do not implement the group still implement these methods and
/// return [`KernelError::Unsupported`](crate::KernelError::Unsupported);
/// engines rule that out at start-up by checking
/// [`Capabilities::op_groups`](crate::device::Capabilities::op_groups) for
/// [`OpGroup::Norm`](crate::device::OpGroup::Norm).
pub trait NormOps {
    /// Row-wise RMS normalisation over the innermost dimension:
    /// `out[r, :] = input[r, :] / rms(input[r, :]) * weight`, where
    /// `rms(x) = sqrt(mean(x²) + eps)`.
    ///
    /// # Operands
    ///
    /// - `input`: `[..., hidden]`, floating dtype;
    /// - `weight`: `[hidden]`, same dtype as `input`;
    /// - `out`: same shape and dtype as `input`. May alias `input` exactly
    ///   (same pointer, same descriptor) for in-place operation; partial
    ///   overlap is undefined behaviour.
    ///
    /// The mean-square accumulates in f32 regardless of storage dtype; a
    /// backend that cannot honour that must return
    /// [`UnsupportedConfig`](crate::KernelError::UnsupportedConfig) rather
    /// than silently accumulate narrower (`kernel-api.md` §4.2).
    ///
    /// # Semantics
    ///
    /// Enqueues on `lc.stream` and returns; completion is observed through
    /// stream synchronisation. Shape/dtype/device validation errors are
    /// reported eagerly from this call. Needs no workspace. The returned
    /// [`LaunchInfo`] describes what was submitted — which variant ran, if the
    /// backend has several.
    fn rms_norm(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        weight: TensorRef<'_>,
        eps: f32,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;
}
