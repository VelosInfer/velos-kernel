//! `Norm` group: RMSNorm and LayerNorm family.
//!
//! Normalisation variants are selected inside the backend by a cheap
//! type/shape-keyed lookup at launch time (dtype, quant scheme, innermost
//! extent — table lookups, never heuristics or measurement). See
//! [`variant`](crate::variant) for the shared dispatch utility.

use crate::error::Result;
use crate::stream::{LaunchCtx, LaunchInfo};
use crate::tensor::{TensorMut, TensorRef};

/// Activation applied to the gate operand of
/// [`NormOps::rms_norm_gated_with_act`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GateActivation {
    /// SiLU activation: `g * sigmoid(g) = g / (1 + exp(-g))`.
    #[default]
    Silu,
    /// Logistic sigmoid activation: `1 / (1 + exp(-g))`.
    Sigmoid,
}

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

    /// Row-wise L2 normalisation over the innermost dimension, with a uniform
    /// post-scale:
    /// `out[r, :] = input[r, :] / sqrt(sum(input[r, :]²) + eps) * scale`.
    ///
    /// The gated-delta layer's query/key normalisation (`l2norm(x, eps=1e-6)`
    /// in FLA / Qwen3-Next); `scale` folds in the query's `1/√K` so the layer
    /// needs no separate scaling launch (pass `1.0` for the key). Note the
    /// **sum** of squares, not the mean as in [`rms_norm`](NormOps::rms_norm).
    ///
    /// # Operands
    ///
    /// - `input`: `[..., hidden]`, floating dtype;
    /// - `out`: same shape and dtype as `input`. May alias `input` exactly;
    ///   partial overlap is undefined behaviour.
    ///
    /// The sum of squares accumulates in f32, under the same contract as
    /// [`rms_norm`](NormOps::rms_norm). Needs no workspace.
    fn l2_norm(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        eps: f32,
        scale: f32,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;

    /// Gated row-wise RMS normalisation — [`rms_norm`](NormOps::rms_norm)
    /// followed by a SiLU gate:
    /// `out[r, :] = input[r, :] / rms(input[r, :]) * weight * silu(gate[r, :])`.
    ///
    /// The gated-delta layer's output norm (`Qwen3NextRMSNormGated`, applied
    /// per head with `gate` the `z` projection). Unlike
    /// [`gemma_rms_norm`](NormOps::gemma_rms_norm) the weight is used as is
    /// (one-initialised, not zero-centred).
    ///
    /// # Operands
    ///
    /// - `input`: `[..., hidden]`, floating dtype;
    /// - `gate`: same shape and dtype as `input`. May be a *row-strided* window
    ///   ([`TensorDesc::row_stride`](crate::tensor::TensorDesc::row_stride): the
    ///   rows along the first axis a fixed stride apart, everything inside a row
    ///   packed), such as the `z` columns of a fused projection's output;
    /// - `weight`: `[hidden]`, same dtype as `input`;
    /// - `out`: same shape and dtype as `input`. May alias `input` exactly;
    ///   partial overlap (with `input` or `gate`) is undefined behaviour.
    ///
    /// Everything is computed in f32 and rounded once at the store; the
    /// mean-square accumulation follows the [`rms_norm`](NormOps::rms_norm)
    /// contract. Needs no workspace.
    fn rms_norm_gated(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        gate: TensorRef<'_>,
        weight: TensorRef<'_>,
        eps: f32,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;

    /// Grouped Gemma-style RMS normalisation over the innermost dimension.
    ///
    /// Splits `last` into `G = last / group_size` contiguous groups of
    /// `D = group_size`. For each `(row, g)`:
    /// `inv_rms = rsqrt(mean_d(input[row, g*D + d]^2) + eps)` in f32, and
    /// `out[row, g*D + d] = cast(input[row, g*D + d] * inv_rms * (1 + weight[g*D + d]))`.
    ///
    /// # Operands
    ///
    /// - `input`: contiguous `[..., last]`, `F32`, `F16`, or `Bf16`, with
    ///   `last > 0`, `group_size > 0`, and `last % group_size == 0`;
    /// - `weight`: contiguous `[last]`, same dtype as `input`;
    /// - `out`: same shape and dtype as `input`. Exact in-place aliasing
    ///   (`out == input`) is allowed.
    fn gemma_rms_norm_grouped(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        weight: TensorRef<'_>,
        group_size: usize,
        eps: f32,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;

    /// Gated row-wise RMS normalisation with selectable gate activation
    /// ([`GateActivation::Silu`] or [`GateActivation::Sigmoid`]).
    ///
    /// Identical operand, row-strided `gate`, f32-accumulation, and exact
    /// aliasing contract as [`rms_norm_gated`](NormOps::rms_norm_gated).
    fn rms_norm_gated_with_act(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        gate: TensorRef<'_>,
        weight: TensorRef<'_>,
        eps: f32,
        act: GateActivation,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;
}
