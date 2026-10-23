//! Non-speculative FlashInfer-compatible sampling operations.
//!
//! All matrices are contiguous F32 `[rows, vocab]`; token outputs and optional
//! row indices are I32, validity outputs are Bool. Inputs and outputs must not
//! overlap, including scratch. Device tensor values are caller preconditions:
//! probabilities must be finite, nonnegative and normalized; logits may contain
//! -infinity (masked tokens), but no NaN/+infinity and at least one finite value
//! per row. Threshold tensors obey the same bounds as scalar thresholds.
//!
//! Top-k retains all ties at the kth value. Top-p retains the smallest set of
//! probability *levels* whose cumulative mass reaches p (including all boundary
//! ties). Min-p retains probabilities >= min_p * max(probabilities).
//! Sampling returns a token in `[0, vocab)` and a validity flag. Invalid rows
//! are outside the input contract; validity is the backend's sampling status,
//! not a substitute for validating probability data.
//!
//! Launches are asynchronous on `LaunchCtx::stream`. Metadata/scalar errors are
//! synchronous. Tensor contents are not copied to the host for validation.
//! Query scratch before launching; the caller supplies 256-byte-aligned device
//! workspace in `LaunchCtx`, with lifetime extending through stream completion.
//! No host plan, hidden GPU allocation or device synchronization is needed.

use crate::stream::{LaunchCtx, LaunchInfo};
use crate::tensor::{TensorDesc, TensorMut, TensorRef};
use crate::{DType, DeviceId, KernelError, Result};

/// A uniform value or a contiguous device vector. Float vectors are F32,
/// top-k vectors I32, seed/offset vectors U64.
#[derive(Clone, Copy, Debug)]
pub enum SamplingParam<'a, T> {
    /// One value shared by every row.
    Scalar(T),
    /// Per-row thresholds, or one element for seed/offset.
    Tensor(TensorRef<'a>),
}

/// Order of top-k and top-p filtering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FilterApplyOrder {
    /// Top-k, renormalize, then top-p (FlashInfer's default).
    #[default]
    TopKFirst,
    /// Intersect top-k and top-p computed from the original probabilities.
    Joint,
}

/// Explicit randomness. Neither backend mutates these values: the caller must
/// advance offset or seed between decoding steps, including graph replays.
/// Tensor values have shape `[1]`, so graph replay can read updated device state.
/// CUDA uses FlashInfer Philox; CPU uses a scalar reference PRNG. Repeatability
/// is per backend/algorithm, not bitwise CPU/GPU equivalence. Row index is part
/// of the random stream, so batch reordering changes which stream a request uses.
#[derive(Clone, Copy, Debug)]
pub struct SamplingRng<'a> {
    /// Seed shared by the batch.
    pub seed: SamplingParam<'a, u64>,
    /// Random stream offset shared by the batch.
    pub offset: SamplingParam<'a, u64>,
}
impl Default for SamplingRng<'_> {
    fn default() -> Self {
        Self {
            seed: SamplingParam::Scalar(0),
            offset: SamplingParam::Scalar(0),
        }
    }
}

/// Optional parameters. Each operation reads only its named threshold;
/// temperature is used only by softmax. Combined logits sampling uses T=1,
/// matching FlashInfer. Unused threshold fields are ignored.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct SamplingOptions<'a> {
    /// Positive finite temperature for softmax (zero is not greedy).
    pub temperature: SamplingParam<'a, f32>,
    /// Number of candidates, in `1..=vocab`.
    pub top_k: SamplingParam<'a, i32>,
    /// Nucleus mass, in `(0, 1]`.
    pub top_p: SamplingParam<'a, f32>,
    /// Relative probability threshold, in `[0, 1]`.
    pub min_p: SamplingParam<'a, f32>,
    /// Filtering order for combined operations.
    pub filter_apply_order: FilterApplyOrder,
    /// Requests the deterministic FlashInfer sampling variant. Does not imply
    /// cross-backend or cross-hardware bitwise equality.
    pub deterministic: bool,
}
impl Default for SamplingOptions<'_> {
    fn default() -> Self {
        Self {
            temperature: SamplingParam::Scalar(1.0),
            top_k: SamplingParam::Scalar(1),
            top_p: SamplingParam::Scalar(1.0),
            min_p: SamplingParam::Scalar(0.0),
            filter_apply_order: FilterApplyOrder::TopKFirst,
            deterministic: true,
        }
    }
}

/// Operands for probability transforms and logits masking.
pub struct SamplingTransformArgs<'a> {
    /// F32 matrix, same shape as input.
    pub out: TensorMut<'a>,
    /// F32 logits (softmax/masking) or probabilities (renormalization).
    pub input: TensorRef<'a>,
    /// Relevant temperature or filtering threshold.
    pub opts: SamplingOptions<'a>,
}

/// Operands for token selection.
pub struct SamplingArgs<'a> {
    /// I32 `[samples]` token IDs.
    pub out: TensorMut<'a>,
    /// Bool `[samples]`; required except for sampling_from_logits, which does
    /// not produce status. Must be None for that operation.
    pub valid: Option<TensorMut<'a>>,
    /// F32 `[rows, vocab]` probabilities or logits as named by the operation.
    pub input: TensorRef<'a>,
    /// Optional I32 `[samples]` mapping output rows to input rows. Values must
    /// be in `[0, rows)`. Without it samples must equal rows. Threshold vectors
    /// have `[samples]` entries for direct sampling, but top-k has `[rows]` entries for combined top-k-first; top-p
    /// always has `[samples]` entries (filter then indexed sampling).
    pub indices: Option<TensorRef<'a>>,
    /// Relevant filtering thresholds and deterministic flag.
    pub opts: SamplingOptions<'a>,
    /// Explicit seed and offset.
    pub rng: SamplingRng<'a>,
}

/// Identifies a sampling operation for scratch-size queries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum SamplingOp {
    /// `softmax`.
    Softmax = 0,
    /// `sampling_from_probs`.
    SamplingFromProbs = 1,
    /// `sampling_from_logits`.
    SamplingFromLogits = 2,
    /// `top_k_sampling_from_probs`.
    TopKSamplingFromProbs = 3,
    /// `top_p_sampling_from_probs`.
    TopPSamplingFromProbs = 4,
    /// `min_p_sampling_from_probs`.
    MinPSamplingFromProbs = 5,
    /// `top_k_top_p_sampling_from_probs`.
    TopKTopPSamplingFromProbs = 6,
    /// `top_k_top_p_sampling_from_logits`.
    TopKTopPSamplingFromLogits = 7,
    /// `top_k_renorm_probs`.
    TopKRenormProbs = 8,
    /// `top_p_renorm_probs`.
    TopPRenormProbs = 9,
    /// `top_k_mask_logits`.
    TopKMaskLogits = 10,
}
impl SamplingOp {
    /// Stable trace/error name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Softmax => "softmax",
            Self::SamplingFromProbs => "sampling_from_probs",
            Self::SamplingFromLogits => "sampling_from_logits",
            Self::TopKSamplingFromProbs => "top_k_sampling_from_probs",
            Self::TopPSamplingFromProbs => "top_p_sampling_from_probs",
            Self::MinPSamplingFromProbs => "min_p_sampling_from_probs",
            Self::TopKTopPSamplingFromProbs => "top_k_top_p_sampling_from_probs",
            Self::TopKTopPSamplingFromLogits => "top_k_top_p_sampling_from_logits",
            Self::TopKRenormProbs => "top_k_renorm_probs",
            Self::TopPRenormProbs => "top_p_renorm_probs",
            Self::TopKMaskLogits => "top_k_mask_logits",
        }
    }
    /// Whether this operation writes a matrix rather than token IDs.
    pub fn is_transform(self) -> bool {
        matches!(
            self,
            Self::Softmax | Self::TopKRenormProbs | Self::TopPRenormProbs | Self::TopKMaskLogits
        )
    }
    /// Whether top-k is consumed.
    pub fn uses_k(self) -> bool {
        matches!(
            self,
            Self::TopKSamplingFromProbs
                | Self::TopKTopPSamplingFromProbs
                | Self::TopKTopPSamplingFromLogits
                | Self::TopKRenormProbs
                | Self::TopKMaskLogits
        )
    }
    /// Whether top-p is consumed.
    pub fn uses_p(self) -> bool {
        matches!(
            self,
            Self::TopPSamplingFromProbs
                | Self::TopKTopPSamplingFromProbs
                | Self::TopKTopPSamplingFromLogits
                | Self::TopPRenormProbs
        )
    }
    /// Whether this is a combined filter.
    pub fn combined(self) -> bool {
        matches!(
            self,
            Self::TopKTopPSamplingFromProbs | Self::TopKTopPSamplingFromLogits
        )
    }
}

/// Non-speculative sampling surface. Backends without FlashInfer support return
/// Unsupported and must omit Sampling from their capability report.
pub trait SamplingOps {
    /// Required bytes for input shape `[rows, vocab]`. An upper bound supporting
    /// either filter order and any indices length; CPU needs no device scratch.
    fn sampling_workspace_size(&self, op: SamplingOp, rows: usize, vocab: usize) -> Result<usize>;
    /// softmax: temperature-scaled stable softmax.
    fn softmax(&self, args: SamplingTransformArgs<'_>, lc: &LaunchCtx<'_>) -> Result<LaunchInfo>;
    /// sampling_from_probs: FlashInfer-compatible sampling from probs.
    fn sampling_from_probs(&self, args: SamplingArgs<'_>, lc: &LaunchCtx<'_>)
        -> Result<LaunchInfo>;
    /// sampling_from_logits: categorical draw directly from logits (no validity output).
    fn sampling_from_logits(
        &self,
        args: SamplingArgs<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;
    /// top_k_sampling_from_probs: FlashInfer-compatible top k sampling from probs.
    fn top_k_sampling_from_probs(
        &self,
        args: SamplingArgs<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;
    /// top_p_sampling_from_probs: FlashInfer-compatible top p sampling from probs.
    fn top_p_sampling_from_probs(
        &self,
        args: SamplingArgs<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;
    /// min_p_sampling_from_probs: FlashInfer-compatible min p sampling from probs.
    fn min_p_sampling_from_probs(
        &self,
        args: SamplingArgs<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;
    /// top_k_top_p_sampling_from_probs: FlashInfer-compatible top k top p sampling from probs.
    fn top_k_top_p_sampling_from_probs(
        &self,
        args: SamplingArgs<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;
    /// top_k_top_p_sampling_from_logits: FlashInfer-compatible top k top p sampling from logits.
    fn top_k_top_p_sampling_from_logits(
        &self,
        args: SamplingArgs<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;
    /// top_k_renorm_probs: FlashInfer-compatible top k renorm probs.
    fn top_k_renorm_probs(
        &self,
        args: SamplingTransformArgs<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;
    /// top_p_renorm_probs: FlashInfer-compatible top p renorm probs.
    fn top_p_renorm_probs(
        &self,
        args: SamplingTransformArgs<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;
    /// top_k_mask_logits: replace values below the kth largest with -infinity.
    fn top_k_mask_logits(
        &self,
        args: SamplingTransformArgs<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;
}

// Shared metadata checks: no backend pointers are dereferenced here.
/// Backend-independent sampling validation helpers.
#[doc(hidden)]
#[allow(missing_docs)]
pub mod validation {
    use super::*;
    pub fn invalid(op: SamplingOp, detail: &str) -> KernelError {
        KernelError::InvalidArgument {
            op: op.name(),
            detail: detail.into(),
        }
    }
    pub fn shape(op: SamplingOp, rows: usize, vocab: usize) -> Result<()> {
        if rows == 0
            || vocab == 0
            || rows > i32::MAX as usize
            || vocab > i32::MAX as usize
            || rows
                .checked_mul(vocab)
                .is_none_or(|n| n > i32::MAX as usize)
        {
            return Err(invalid(
                op,
                "rows/vocab must be positive i32 extents with at most i32::MAX total elements",
            ));
        }
        Ok(())
    }
    pub fn tensor(
        op: SamplingOp,
        device: DeviceId,
        desc: &TensorDesc,
        actual: DeviceId,
        dtype: DType,
        dims: &[usize],
    ) -> Result<()> {
        if device != actual {
            return Err(KernelError::DeviceMismatch {
                op: op.name(),
                expected: device,
                actual,
            });
        }
        if desc.dtype != dtype {
            return Err(KernelError::DTypeMismatch {
                op: op.name(),
                expected: dtype,
                actual: desc.dtype,
            });
        }
        if !desc.is_contiguous() {
            return Err(KernelError::UnsupportedConfig {
                op: op.name(),
                detail: "sampling requires contiguous operands".into(),
            });
        }
        if desc.shape.rank as usize != dims.len() || &desc.shape.dims[..dims.len()] != dims {
            return Err(KernelError::ShapeMismatch {
                op: op.name(),
                expected: format!("{dims:?}"),
                actual: format!("{:?}", desc.shape),
            });
        }
        Ok(())
    }
    pub fn matrix(op: SamplingOp, device: DeviceId, t: &TensorRef<'_>) -> Result<(usize, usize)> {
        if t.desc.shape.rank != 2 {
            return Err(invalid(op, "input must have shape [rows, vocab]"));
        }
        let (r, v) = (t.desc.shape.dims[0], t.desc.shape.dims[1]);
        shape(op, r, v)?;
        tensor(op, device, &t.desc, t.device, DType::F32, &[r, v])?;
        Ok((r, v))
    }
    fn param<T: Copy>(
        op: SamplingOp,
        device: DeviceId,
        p: SamplingParam<'_, T>,
        dtype: DType,
        n: usize,
        valid: impl FnOnce(T) -> bool,
    ) -> Result<()> {
        match p {
            SamplingParam::Scalar(x) if !valid(x) => {
                Err(invalid(op, "scalar sampling parameter is out of range"))
            }
            SamplingParam::Tensor(t) => tensor(op, device, &t.desc, t.device, dtype, &[n]),
            _ => Ok(()),
        }
    }
    pub fn options(
        op: SamplingOp,
        device: DeviceId,
        o: &SamplingOptions<'_>,
        k_rows: usize,
        p_rows: usize,
        v: usize,
    ) -> Result<()> {
        if op == SamplingOp::Softmax {
            param(op, device, o.temperature, DType::F32, k_rows, |x| {
                x.is_finite() && x > 0.0
            })?;
        }
        if op.uses_k() {
            param(op, device, o.top_k, DType::I32, k_rows, |x| {
                x > 0 && x as usize <= v
            })?;
        }
        if op.uses_p() {
            param(op, device, o.top_p, DType::F32, p_rows, |x| {
                x.is_finite() && x > 0.0 && x <= 1.0
            })?;
        }
        if op == SamplingOp::MinPSamplingFromProbs {
            param(op, device, o.min_p, DType::F32, p_rows, |x| {
                x.is_finite() && (0.0..=1.0).contains(&x)
            })?;
        }
        Ok(())
    }
    pub fn transform(
        op: SamplingOp,
        device: DeviceId,
        a: &SamplingTransformArgs<'_>,
    ) -> Result<(usize, usize)> {
        let (r, v) = matrix(op, device, &a.input)?;
        tensor(op, device, &a.out.desc, a.out.device, DType::F32, &[r, v])?;
        options(op, device, &a.opts, r, r, v)?;
        Ok((r, v))
    }
    pub fn sample(
        op: SamplingOp,
        device: DeviceId,
        a: &SamplingArgs<'_>,
    ) -> Result<(usize, usize, usize)> {
        let (r, v) = matrix(op, device, &a.input)?;
        if a.out.desc.shape.rank != 1 {
            return Err(invalid(op, "output must have shape [samples]"));
        }
        let n = a.out.desc.shape.dims[0];
        shape(op, n, v)?;
        tensor(op, device, &a.out.desc, a.out.device, DType::I32, &[n])?;
        if op == SamplingOp::SamplingFromLogits {
            if a.valid.is_some() {
                return Err(invalid(op, "sampling_from_logits does not write validity"));
            }
        } else {
            let t = a
                .valid
                .as_ref()
                .ok_or_else(|| invalid(op, "validity output is required"))?;
            tensor(op, device, &t.desc, t.device, DType::Bool, &[n])?;
        }
        if let Some(t) = a.indices {
            tensor(op, device, &t.desc, t.device, DType::I32, &[n])?;
        } else if n != r {
            return Err(invalid(
                op,
                "without indices, samples must equal input rows",
            ));
        }
        let kr = if op.combined() && a.opts.filter_apply_order == FilterApplyOrder::TopKFirst {
            r
        } else {
            n
        };
        options(op, device, &a.opts, kr, n, v)?;
        param(op, device, a.rng.seed, DType::U64, 1, |_| true)?;
        param(op, device, a.rng.offset, DType::U64, 1, |_| true)?;
        Ok((r, v, n))
    }
}
