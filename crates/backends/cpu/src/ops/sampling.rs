//! Non-speculative sampling reference algorithms.
use super::CpuKernels;
use hal_api::ops::sampling::validation as check;
use hal_api::ops::sampling::*;
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::Result;
impl SamplingOps for CpuKernels {
    fn sampling_workspace_size(&self, op: SamplingOp, rows: usize, vocab: usize) -> Result<usize> {
        check::shape(op, rows, vocab)?;
        Ok(0)
    }
    fn softmax(&self, args: SamplingTransformArgs<'_>, lc: &LaunchCtx<'_>) -> Result<LaunchInfo> {
        transform(self, SamplingOp::Softmax, args, lc)
    }
    fn sampling_from_probs(
        &self,
        args: SamplingArgs<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        sample(self, SamplingOp::SamplingFromProbs, args, lc)
    }
    fn sampling_from_logits(
        &self,
        args: SamplingArgs<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        sample(self, SamplingOp::SamplingFromLogits, args, lc)
    }
    fn top_k_sampling_from_probs(
        &self,
        args: SamplingArgs<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        sample(self, SamplingOp::TopKSamplingFromProbs, args, lc)
    }
    fn top_p_sampling_from_probs(
        &self,
        args: SamplingArgs<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        sample(self, SamplingOp::TopPSamplingFromProbs, args, lc)
    }
    fn min_p_sampling_from_probs(
        &self,
        args: SamplingArgs<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        sample(self, SamplingOp::MinPSamplingFromProbs, args, lc)
    }
    fn top_k_top_p_sampling_from_probs(
        &self,
        args: SamplingArgs<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        sample(self, SamplingOp::TopKTopPSamplingFromProbs, args, lc)
    }
    fn top_k_top_p_sampling_from_logits(
        &self,
        args: SamplingArgs<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        sample(self, SamplingOp::TopKTopPSamplingFromLogits, args, lc)
    }
    fn top_k_renorm_probs(
        &self,
        args: SamplingTransformArgs<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        transform(self, SamplingOp::TopKRenormProbs, args, lc)
    }
    fn top_p_renorm_probs(
        &self,
        args: SamplingTransformArgs<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        transform(self, SamplingOp::TopPRenormProbs, args, lc)
    }
    fn top_k_mask_logits(
        &self,
        args: SamplingTransformArgs<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        transform(self, SamplingOp::TopKMaskLogits, args, lc)
    }
}

use super::host_ptr;

// SAFETY: callers validate tensor dtype/extent/device before accessing values;
// tensor constructors guarantee allocation validity and lifetime.
fn value<T: Copy>(p: SamplingParam<'_, T>, row: usize) -> T {
    match p {
        SamplingParam::Scalar(x) => x,
        SamplingParam::Tensor(t) => unsafe { *host_ptr(t.ptr).cast::<T>().add(row) },
    }
}
fn softmax(x: &mut [f32], temperature: f32) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for p in x.iter_mut() {
        *p = ((*p - max) / temperature).exp();
    }
    normalize(x);
}
fn normalize(x: &mut [f32]) {
    let sum = x.iter().sum::<f32>();
    if sum > 0.0 {
        for p in x {
            *p /= sum;
        }
    }
}
fn kth(x: &[f32], k: usize) -> f32 {
    let mut sorted = x.to_vec();
    sorted.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
    sorted[k - 1]
}
fn nucleus(x: &[f32], p: f32) -> f32 {
    if p >= 1.0 {
        return 0.0;
    }
    let mut sorted = x.to_vec();
    sorted.sort_unstable_by(|a, b| b.total_cmp(a));
    let mut sum = 0.0;
    for &v in &sorted {
        sum += v;
        if sum >= p {
            return v;
        }
    }
    0.0
}
fn threshold(
    op: SamplingOp,
    opts: &SamplingOptions<'_>,
    kr: usize,
    pr: usize,
    vocab: usize,
) -> Result<(usize, f32, f32)> {
    let k = if op.uses_k() {
        value(opts.top_k, kr)
    } else {
        vocab as i32
    };
    let p = if op.uses_p() {
        value(opts.top_p, pr)
    } else {
        1.0
    };
    let m = if op == SamplingOp::MinPSamplingFromProbs {
        value(opts.min_p, pr)
    } else {
        0.0
    };
    if k <= 0
        || k as usize > vocab
        || !p.is_finite()
        || p <= 0.0
        || p > 1.0
        || !m.is_finite()
        || !(0.0..=1.0).contains(&m)
    {
        return Err(check::invalid(
            op,
            "threshold tensor contains an out-of-range value",
        ));
    }
    Ok((k as usize, p, m))
}
fn filter(x: &mut [f32], op: SamplingOp, opts: &SamplingOptions<'_>, k: usize, p: f32, min_p: f32) {
    if op.combined() && opts.filter_apply_order == FilterApplyOrder::TopKFirst {
        let cut = kth(x, k);
        for v in x.iter_mut() {
            if *v < cut {
                *v = 0.0;
            }
        }
        normalize(x);
        let cut = nucleus(x, p);
        for v in x.iter_mut() {
            if *v < cut {
                *v = 0.0;
            }
        }
    } else {
        let mut cut = 0.0f32;
        if op.uses_k() {
            cut = cut.max(kth(x, k));
        }
        if op.uses_p() {
            cut = cut.max(nucleus(x, p));
        }
        if op == SamplingOp::MinPSamplingFromProbs {
            cut = cut.max(x.iter().copied().fold(0.0, f32::max) * min_p);
        }
        for v in x.iter_mut() {
            if *v < cut {
                *v = 0.0;
            }
        }
    }
    normalize(x);
}
fn input_row(
    op: SamplingOp,
    input: hal_api::tensor::TensorRef<'_>,
    row: usize,
    vocab: usize,
    logits: bool,
) -> Result<Vec<f32>> {
    // SAFETY: validated F32 matrix, in-range row, live CPU allocation.
    let x = unsafe {
        std::slice::from_raw_parts(host_ptr(input.ptr).cast::<f32>().add(row * vocab), vocab)
    }
    .to_vec();
    let valid = if logits {
        x.iter().all(|v| !v.is_nan() && *v != f32::INFINITY) && x.iter().any(|v| v.is_finite())
    } else {
        x.iter().all(|v| v.is_finite() && *v >= 0.0) && x.iter().sum::<f32>() > 0.0
    };
    if !valid {
        return Err(check::invalid(op, "invalid logits/probability row"));
    }
    Ok(x)
}
fn transform(
    kernels: &CpuKernels,
    op: SamplingOp,
    a: SamplingTransformArgs<'_>,
    _lc: &LaunchCtx<'_>,
) -> Result<LaunchInfo> {
    let (rows, vocab) = check::transform(op, kernels.device, &a)?;
    for row in 0..rows {
        let (k, p, _) = threshold(op, &a.opts, row, row, vocab)?;
        let mut x = input_row(
            op,
            a.input,
            row,
            vocab,
            matches!(op, SamplingOp::Softmax | SamplingOp::TopKMaskLogits),
        )?;
        match op {
            SamplingOp::Softmax => {
                let t = value(a.opts.temperature, row);
                if !t.is_finite() || t <= 0.0 {
                    return Err(check::invalid(
                        op,
                        "temperature must be positive and finite",
                    ));
                }
                softmax(&mut x, t);
            }
            SamplingOp::TopKMaskLogits => {
                let cut = kth(&x, k);
                for v in &mut x {
                    if *v < cut {
                        *v = f32::NEG_INFINITY;
                    }
                }
            }
            _ => filter(&mut x, op, &a.opts, k, p, 0.0),
        }
        // SAFETY: validated F32 output matrix, disjoint from input by contract.
        unsafe {
            std::ptr::copy_nonoverlapping(
                x.as_ptr(),
                host_ptr(a.out.ptr).cast::<f32>().add(row * vocab),
                vocab,
            );
        }
    }
    Ok(LaunchInfo::with_variant("scalar_sampling_f32"))
}
fn uniform(seed: u64, offset: u64, row: usize) -> f64 {
    // SplitMix64: explicit wrapping arithmetic and no global mutable generator.
    let mut z = seed
        .wrapping_add(offset.wrapping_mul(0xd1342543de82ef95))
        .wrapping_add((row as u64).wrapping_mul(0x9e3779b97f4a7c15))
        .wrapping_add(0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^= z >> 31;
    (z >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}
fn sample(
    kernels: &CpuKernels,
    op: SamplingOp,
    a: SamplingArgs<'_>,
    _lc: &LaunchCtx<'_>,
) -> Result<LaunchInfo> {
    let (rows, vocab, n) = check::sample(op, kernels.device, &a)?;
    let seed = value(a.rng.seed, 0);
    let offset = value(a.rng.offset, 0);
    for row in 0..n {
        let src = if let Some(t) = a.indices {
            // SAFETY: validated I32 [n].
            let i = unsafe { *host_ptr(t.ptr).cast::<i32>().add(row) };
            if i < 0 || i as usize >= rows {
                return Err(check::invalid(op, "row index out of bounds"));
            }
            i as usize
        } else {
            row
        };
        let kr = if op.combined() && a.opts.filter_apply_order == FilterApplyOrder::TopKFirst {
            src
        } else {
            row
        };
        let (k, p, m) = threshold(op, &a.opts, kr, row, vocab)?;
        let logits = matches!(
            op,
            SamplingOp::SamplingFromLogits | SamplingOp::TopKTopPSamplingFromLogits
        );
        let mut x = input_row(op, a.input, src, vocab, logits)?;
        if op == SamplingOp::TopKTopPSamplingFromLogits
            && a.opts.filter_apply_order == FilterApplyOrder::TopKFirst
        {
            let cut = kth(&x, k);
            for v in &mut x {
                if *v < cut {
                    *v = f32::NEG_INFINITY;
                }
            }
            softmax(&mut x, 1.0);
            filter(&mut x, SamplingOp::TopPSamplingFromProbs, &a.opts, k, p, m);
        } else {
            if logits {
                softmax(&mut x, 1.0);
            }
            filter(&mut x, op, &a.opts, k, p, m);
        }
        let u = uniform(seed, offset, row) * x.iter().map(|v| *v as f64).sum::<f64>();
        let mut sum = 0.0;
        let mut token = x.iter().rposition(|v| *v > 0.0).unwrap_or(0);
        for (i, &v) in x.iter().enumerate() {
            sum += v as f64;
            if u < sum {
                token = i;
                break;
            }
        }
        // SAFETY: validated I32 and Bool output vectors, row < n.
        unsafe {
            *host_ptr(a.out.ptr).cast::<i32>().add(row) = token as i32;
            if let Some(t) = &a.valid {
                *host_ptr(t.ptr).add(row) = 1;
            }
        }
    }
    Ok(LaunchInfo::with_variant("scalar_sampling_f32"))
}
