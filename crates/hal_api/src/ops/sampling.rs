//! Non-speculative FlashInfer-compatible sampling operations.
//!
//! Two entry points: [`SamplingOps::sample`] draws tokens, with
//! [`SamplingInput`] × [`SamplingFilter`] selecting the kernel, and
//! [`SamplingOps::sampling_transform`] produces a matrix, selected by
//! [`SamplingTransform`]. Each variant carries exactly the parameters its
//! kernel reads.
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
//!
//! The caller owns all scratch, of two kinds. The `[rows, vocab]` matrices a
//! combined kernel passes between its stages are as large as the input, so they
//! are operands like any tensor ([`SamplingTemps`], counted by the caller as
//! tensors). The kernels' small internal state (radix histograms, split-softmax
//! partials) is the 256-byte-aligned device workspace in `LaunchCtx`, sized by
//! [`SamplingOps::sampling_workspace_size`]. Both must outlive the stream's
//! work. No host plan, hidden GPU allocation or device synchronization is needed.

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

/// What [`SamplingArgs::input`] holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplingInput {
    /// Normalized probabilities.
    Probs,
    /// Logits, softmaxed at T=1 inside the kernel (FlashInfer semantics).
    /// Apply temperature beforehand with [`SamplingTransform::Softmax`] and
    /// sample from [`Probs`](Self::Probs) instead.
    Logits,
}

/// Filter applied before the draw; together with [`SamplingInput`] it selects
/// the kernel. Only FlashInfer's native combinations are accepted: `Logits`
/// supports `None` and `TopKTopP`; `Probs` supports every filter. Others are
/// rejected with [`KernelError::UnsupportedConfig`].
#[derive(Clone, Copy, Debug)]
pub enum SamplingFilter<'a> {
    /// Plain categorical draw.
    None,
    /// Number of candidates, in `1..=vocab`.
    TopK(SamplingParam<'a, i32>),
    /// Nucleus mass, in `(0, 1]`.
    TopP(SamplingParam<'a, f32>),
    /// Relative probability threshold, in `[0, 1]`.
    MinP(SamplingParam<'a, f32>),
    /// Top-k and top-p together, combined as `order` says.
    TopKTopP {
        /// Number of candidates, in `1..=vocab`.
        top_k: SamplingParam<'a, i32>,
        /// Nucleus mass, in `(0, 1]`.
        top_p: SamplingParam<'a, f32>,
        /// Filtering order.
        order: FilterApplyOrder,
    },
}

/// Matrix-to-matrix transform selected by [`SamplingTransformArgs`].
#[derive(Clone, Copy, Debug)]
pub enum SamplingTransform<'a> {
    /// Temperature-scaled stable softmax over logits. Temperature is positive
    /// and finite (zero is not greedy).
    Softmax {
        /// Temperature, scalar or per-row.
        temperature: SamplingParam<'a, f32>,
    },
    /// Keep the top-k probabilities and renormalize.
    TopKRenormProbs {
        /// Number of candidates, in `1..=vocab`.
        top_k: SamplingParam<'a, i32>,
    },
    /// Keep the top-p nucleus and renormalize.
    TopPRenormProbs {
        /// Nucleus mass, in `(0, 1]`.
        top_p: SamplingParam<'a, f32>,
    },
    /// Replace logits below the kth largest with -infinity.
    TopKMaskLogits {
        /// Number of candidates, in `1..=vocab`.
        top_k: SamplingParam<'a, i32>,
    },
}

/// Operands for probability transforms and logits masking.
pub struct SamplingTransformArgs<'a> {
    /// F32 matrix, same shape as input.
    pub out: TensorMut<'a>,
    /// F32 logits (softmax/masking) or probabilities (renormalization).
    pub input: TensorRef<'a>,
    /// Which transform to run, with its parameter.
    pub transform: SamplingTransform<'a>,
    /// Requests the deterministic FlashInfer variant where one exists
    /// (top-p renorm on large vocabularies).
    pub deterministic: bool,
}
impl SamplingTransformArgs<'_> {
    /// Kernel identity, for scratch-size queries and tracing.
    pub fn op(&self) -> SamplingOp {
        match self.transform {
            SamplingTransform::Softmax { .. } => SamplingOp::Softmax,
            SamplingTransform::TopKRenormProbs { .. } => SamplingOp::TopKRenormProbs,
            SamplingTransform::TopPRenormProbs { .. } => SamplingOp::TopPRenormProbs,
            SamplingTransform::TopKMaskLogits { .. } => SamplingOp::TopKMaskLogits,
        }
    }
}

/// The `[rows, vocab]` F32 matrices a combined kernel (`TopKTopP`) passes between
/// its stages, lent by the caller.
///
/// They are as large as the input, so they are operands, not workspace: the caller
/// allocates them like any other tensor. What they hold after the launch is
/// unspecified, so the same tensors can serve the next launch on the same stream.
/// They must not overlap the input, the outputs or each other. A launch takes
/// exactly [`SamplingArgs::temp_matrices`] of them, `first` before `second`:
///
/// | kernel | `first` | `second` |
/// | --- | --- | --- |
/// | logits, `TopKTopP`, `TopKFirst` | logits below the top k masked to -inf | probabilities of `first` |
/// | logits, `TopKTopP`, `Joint` | probabilities of the input | unused |
/// | probs, `TopKTopP`, `TopKFirst` | probabilities renormalized to the top k | unused |
/// | any other | unused | unused |
#[derive(Default)]
pub struct SamplingTemps<'a> {
    /// The first intermediate matrix.
    pub first: Option<TensorMut<'a>>,
    /// The second intermediate matrix.
    pub second: Option<TensorMut<'a>>,
}
impl SamplingTemps<'_> {
    /// How many matrices a launch of `source` × `filter` takes: what
    /// [`SamplingArgs::temp_matrices`] answers before the operands exist.
    pub fn needed(source: SamplingInput, filter: &SamplingFilter<'_>) -> Result<usize> {
        let order = match *filter {
            SamplingFilter::TopKTopP { order, .. } => order,
            _ => FilterApplyOrder::default(),
        };
        Ok(SamplingOp::for_sample(source, filter)?.temp_matrices(order))
    }
    fn count(&self) -> usize {
        self.first.is_some() as usize + self.second.is_some() as usize
    }
}

/// Operands for token selection.
pub struct SamplingArgs<'a> {
    /// I32 `[samples]` token IDs.
    pub out: TensorMut<'a>,
    /// Bool `[samples]` sampling status, written by every combination.
    pub valid: TensorMut<'a>,
    /// F32 `[rows, vocab]` probabilities or logits, as `source` says.
    pub input: TensorRef<'a>,
    /// What `input` holds.
    pub source: SamplingInput,
    /// Filter applied before the draw.
    pub filter: SamplingFilter<'a>,
    /// Optional I32 `[samples]` mapping output rows to input rows. Values must
    /// be in `[0, rows)`. Without it samples must equal rows. Threshold vectors
    /// have `[samples]` entries, except top-k under `TopKTopP` with
    /// [`FilterApplyOrder::TopKFirst`], which has `[rows]` entries (filter, then
    /// indexed sampling).
    pub indices: Option<TensorRef<'a>>,
    /// The intermediate matrices of a combined kernel; empty for the others.
    pub temps: SamplingTemps<'a>,
    /// Explicit seed and offset.
    pub rng: SamplingRng<'a>,
    /// Requests the deterministic FlashInfer sampling variant. Does not imply
    /// cross-backend or cross-hardware bitwise equality.
    pub deterministic: bool,
}
impl SamplingArgs<'_> {
    /// Kernel identity, for scratch-size queries and tracing. Fails for
    /// combinations FlashInfer has no kernel for.
    pub fn op(&self) -> Result<SamplingOp> {
        SamplingOp::for_sample(self.source, &self.filter)
    }
    /// How many `[rows, vocab]` F32 matrices [`temps`](Self::temps) must hold.
    pub fn temp_matrices(&self) -> Result<usize> {
        SamplingTemps::needed(self.source, &self.filter)
    }
}

/// Operands for [`SamplingOps::argmax`], the greedy choice.
pub struct ArgmaxArgs<'a> {
    /// I32 `[samples]` token IDs: for each sample, the lowest index of the
    /// largest value in its row (0 when the row has no value above `-inf`).
    pub out: TensorMut<'a>,
    /// Bool `[samples]` status: the row's maximum is finite. Clear for a row of
    /// only `-inf`, one that peaks at `+inf`, and an index outside `[0, rows)`.
    pub valid: TensorMut<'a>,
    /// F32, F16 or Bf16 contiguous `[rows, vocab]` logits. NaN never wins.
    pub input: TensorRef<'a>,
    /// Optional I32 `[samples]` mapping output rows to input rows, as in
    /// [`SamplingArgs::indices`]. Without it samples must equal rows.
    pub indices: Option<TensorRef<'a>>,
}

/// Kernel identity: one per FlashInfer entry point, derived from the arguments
/// by [`SamplingArgs::op`] / [`SamplingTransformArgs::op`]. Used for
/// scratch-size queries, trace names and the CUDA shim's op id.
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
    /// The `[rows, vocab]` F32 matrices a launch of this kernel takes as
    /// [`SamplingTemps`]: what its combined stages hand to one another. `order`
    /// is the order of a `TopKTopP` filter; the other kernels ignore it.
    pub fn temp_matrices(self, order: FilterApplyOrder) -> usize {
        match (self, order) {
            (Self::TopKTopPSamplingFromLogits, FilterApplyOrder::TopKFirst) => 2,
            (Self::TopKTopPSamplingFromLogits, FilterApplyOrder::Joint) => 1,
            (Self::TopKTopPSamplingFromProbs, FilterApplyOrder::TopKFirst) => 1,
            _ => 0,
        }
    }
    /// Kernel for a sampling combination; `UnsupportedConfig` when FlashInfer
    /// has no native kernel for it.
    pub fn for_sample(source: SamplingInput, filter: &SamplingFilter<'_>) -> Result<Self> {
        use SamplingFilter as F;
        use SamplingInput as I;
        Ok(match (source, filter) {
            (I::Probs, F::None) => Self::SamplingFromProbs,
            (I::Probs, F::TopK(_)) => Self::TopKSamplingFromProbs,
            (I::Probs, F::TopP(_)) => Self::TopPSamplingFromProbs,
            (I::Probs, F::MinP(_)) => Self::MinPSamplingFromProbs,
            (I::Probs, F::TopKTopP { .. }) => Self::TopKTopPSamplingFromProbs,
            (I::Logits, F::None) => Self::SamplingFromLogits,
            (I::Logits, F::TopKTopP { .. }) => Self::TopKTopPSamplingFromLogits,
            (I::Logits, F::TopK(_) | F::TopP(_) | F::MinP(_)) => {
                return Err(KernelError::UnsupportedConfig {
                    op: "sample",
                    detail: "logits support only None and TopKTopP filters; \
                             softmax first and sample from probs"
                        .into(),
                })
            }
        })
    }
}

/// Non-speculative sampling surface. Backends without FlashInfer support return
/// Unsupported and must omit Sampling from their capability report.
pub trait SamplingOps {
    /// Bytes of workspace a launch needs for input shape `[rows, vocab]`: the
    /// kernels' own state (radix histograms, split-softmax partials). The
    /// matrices between the stages of a combined kernel are not part of it; they
    /// are [`SamplingTemps`] operands. An upper bound supporting either filter
    /// order and any indices length; CPU needs none. `op` comes from
    /// [`SamplingArgs::op`] / [`SamplingTransformArgs::op`], or is named
    /// directly when sizing before operands exist.
    fn sampling_workspace_size(&self, op: SamplingOp, rows: usize, vocab: usize) -> Result<usize>;
    /// Draws one token per output row; `source` and `filter` select the kernel.
    fn sample(&self, args: SamplingArgs<'_>, lc: &LaunchCtx<'_>) -> Result<LaunchInfo>;
    /// Matrix transform selected by `args.transform`.
    fn sampling_transform(
        &self,
        args: SamplingTransformArgs<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;
    /// Greedy choice: one token per output row, the index of its largest logit,
    /// the lowest index among equal maxima. No randomness, scratch or workspace;
    /// unlike [`sample`](Self::sample) it reads logits of any float dtype as they
    /// are, so a greedy step needs no F32 copy of them. Launches are asynchronous
    /// on `LaunchCtx::stream`; operand errors are reported synchronously.
    fn argmax(&self, args: ArgmaxArgs<'_>, lc: &LaunchCtx<'_>) -> Result<LaunchInfo>;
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
    pub fn temperature(
        op: SamplingOp,
        device: DeviceId,
        t: SamplingParam<'_, f32>,
        n: usize,
    ) -> Result<()> {
        param(op, device, t, DType::F32, n, |x| x.is_finite() && x > 0.0)
    }
    pub fn top_k(
        op: SamplingOp,
        device: DeviceId,
        k: SamplingParam<'_, i32>,
        n: usize,
        v: usize,
    ) -> Result<()> {
        param(op, device, k, DType::I32, n, |x| x > 0 && x as usize <= v)
    }
    pub fn top_p(
        op: SamplingOp,
        device: DeviceId,
        p: SamplingParam<'_, f32>,
        n: usize,
    ) -> Result<()> {
        param(op, device, p, DType::F32, n, |x| {
            x.is_finite() && x > 0.0 && x <= 1.0
        })
    }
    pub fn min_p(
        op: SamplingOp,
        device: DeviceId,
        p: SamplingParam<'_, f32>,
        n: usize,
    ) -> Result<()> {
        param(op, device, p, DType::F32, n, |x| {
            x.is_finite() && (0.0..=1.0).contains(&x)
        })
    }
    /// Validates threshold metadata. `k_rows` sizes top-k under `TopKTopP`
    /// (input rows for top-k-first); every other vector has `p_rows` entries.
    pub fn filter(
        op: SamplingOp,
        device: DeviceId,
        f: &SamplingFilter<'_>,
        k_rows: usize,
        p_rows: usize,
        v: usize,
    ) -> Result<()> {
        match *f {
            SamplingFilter::None => Ok(()),
            SamplingFilter::TopK(k) => top_k(op, device, k, p_rows, v),
            SamplingFilter::TopP(p) => top_p(op, device, p, p_rows),
            SamplingFilter::MinP(m) => min_p(op, device, m, p_rows),
            SamplingFilter::TopKTopP {
                top_k: k, top_p: p, ..
            } => {
                top_k(op, device, k, k_rows, v)?;
                top_p(op, device, p, p_rows)
            }
        }
    }
    pub fn transform(
        device: DeviceId,
        a: &SamplingTransformArgs<'_>,
    ) -> Result<(SamplingOp, usize, usize)> {
        let op = a.op();
        let (r, v) = matrix(op, device, &a.input)?;
        tensor(op, device, &a.out.desc, a.out.device, DType::F32, &[r, v])?;
        match a.transform {
            SamplingTransform::Softmax { temperature: t } => temperature(op, device, t, r)?,
            SamplingTransform::TopKRenormProbs { top_k: k }
            | SamplingTransform::TopKMaskLogits { top_k: k } => top_k(op, device, k, r, v)?,
            SamplingTransform::TopPRenormProbs { top_p: p } => top_p(op, device, p, r)?,
        }
        Ok((op, r, v))
    }
    pub fn sample(
        device: DeviceId,
        a: &SamplingArgs<'_>,
    ) -> Result<(SamplingOp, usize, usize, usize)> {
        let op = a.op()?;
        let (r, v) = matrix(op, device, &a.input)?;
        if a.out.desc.shape.rank != 1 {
            return Err(invalid(op, "output must have shape [samples]"));
        }
        let n = a.out.desc.shape.dims[0];
        shape(op, n, v)?;
        tensor(op, device, &a.out.desc, a.out.device, DType::I32, &[n])?;
        tensor(op, device, &a.valid.desc, a.valid.device, DType::Bool, &[n])?;
        if let Some(t) = a.indices {
            tensor(op, device, &t.desc, t.device, DType::I32, &[n])?;
        } else if n != r {
            return Err(invalid(
                op,
                "without indices, samples must equal input rows",
            ));
        }
        let kr = if top_k_first(&a.filter) { r } else { n };
        filter(op, device, &a.filter, kr, n, v)?;
        param(op, device, a.rng.seed, DType::U64, 1, |_| true)?;
        param(op, device, a.rng.offset, DType::U64, 1, |_| true)?;
        temps(op, device, a, r, v)?;
        Ok((op, r, v, n))
    }
    /// `a.temps` holds exactly the matrices the kernel takes, `first` before
    /// `second`, each an F32 `[rows, vocab]` on the launch device.
    fn temps(
        op: SamplingOp,
        device: DeviceId,
        a: &SamplingArgs<'_>,
        r: usize,
        v: usize,
    ) -> Result<()> {
        let want = a.temp_matrices()?;
        let given = [a.temps.first.as_ref(), a.temps.second.as_ref()];
        if a.temps.count() != want || given[..want].iter().any(Option::is_none) {
            return Err(invalid(
                op,
                &format!(
                    "this kernel takes {want} F32 [rows, vocab] temporaries in `temps` \
                     (first, then second), got {}",
                    a.temps.count()
                ),
            ));
        }
        for t in given.into_iter().flatten() {
            tensor(op, device, &t.desc, t.device, DType::F32, &[r, v])?;
        }
        Ok(())
    }
    /// Whether top-k filters per input row before top-p (combined top-k-first).
    pub fn top_k_first(f: &SamplingFilter<'_>) -> bool {
        matches!(
            f,
            SamplingFilter::TopKTopP {
                order: FilterApplyOrder::TopKFirst,
                ..
            }
        )
    }
    /// Operand checks of [`SamplingOps::argmax`]; returns `(rows, vocab, samples)`.
    pub fn argmax(device: DeviceId, a: &ArgmaxArgs<'_>) -> Result<(usize, usize, usize)> {
        const OP: &str = "argmax";
        let bad = |detail: &str| KernelError::InvalidArgument { op: OP, detail: detail.into() };
        let on_device = |actual: DeviceId| {
            if actual == device {
                Ok(())
            } else {
                Err(KernelError::DeviceMismatch { op: OP, expected: device, actual })
            }
        };
        let exact = |desc: &TensorDesc, actual: DeviceId, dtype: DType, n: usize| {
            on_device(actual)?;
            if desc.dtype != dtype {
                return Err(KernelError::DTypeMismatch { op: OP, expected: dtype, actual: desc.dtype });
            }
            if !desc.is_contiguous() || desc.shape.rank != 1 || desc.shape.dims[0] != n {
                return Err(bad("out, valid and indices must be contiguous [samples]"));
            }
            Ok(())
        };
        let input = &a.input;
        on_device(input.device)?;
        if !matches!(input.desc.dtype, DType::F32 | DType::F16 | DType::Bf16) {
            return Err(KernelError::UnsupportedConfig {
                op: OP,
                detail: format!("logits must be F32, F16 or Bf16, got {:?}", input.desc.dtype),
            });
        }
        if input.desc.shape.rank != 2 || !input.desc.is_contiguous() {
            return Err(bad("input must be contiguous [rows, vocab]"));
        }
        let (rows, vocab) = (input.desc.shape.dims[0], input.desc.shape.dims[1]);
        if rows == 0 || vocab == 0 || rows > i32::MAX as usize || vocab > i32::MAX as usize {
            return Err(bad("rows and vocab must be positive i32 extents"));
        }
        if a.out.desc.shape.rank != 1 {
            return Err(bad("out must have shape [samples]"));
        }
        let samples = a.out.desc.shape.dims[0];
        if samples == 0 || samples > i32::MAX as usize {
            return Err(bad("samples must be a positive i32 extent"));
        }
        exact(&a.out.desc, a.out.device, DType::I32, samples)?;
        exact(&a.valid.desc, a.valid.device, DType::Bool, samples)?;
        match a.indices {
            Some(t) => exact(&t.desc, t.device, DType::I32, samples)?,
            None if samples != rows => return Err(bad("without indices, samples must equal input rows")),
            None => {}
        }
        Ok((rows, vocab, samples))
    }
}
