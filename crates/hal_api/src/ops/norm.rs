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

    /// Gemma-style row-wise RMS normalisation — [`rms_norm`](NormOps::rms_norm)
    /// with a **zero-centred** weight:
    /// `out[r, :] = input[r, :] / rms(input[r, :]) * (1 + weight)`.
    ///
    /// This is the RMSNorm variant Gemma and Qwen3.5/Qwen3-Next use
    /// (`Qwen3NextRMSNorm`: `output * (1.0 + weight.float())`). The only
    /// difference from [`rms_norm`](NormOps::rms_norm) is the `1 +` on the
    /// weight, applied in f32 before the multiply; operands, aliasing rules and
    /// the f32-accumulation contract are identical, so see that method for the
    /// full contract.
    fn gemma_rms_norm(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        weight: TensorRef<'_>,
        eps: f32,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;
}
