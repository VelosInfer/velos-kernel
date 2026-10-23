//! Non-speculative sampling FlashInfer launch sites.
use super::CudaKernels;
use hal_api::ops::sampling::validation as check;
use hal_api::ops::sampling::*;
use hal_api::stream::{LaunchCtx, LaunchInfo};
#[cfg(not(feature = "flashinfer"))]
use hal_api::KernelError;
use hal_api::Result;
impl SamplingOps for CudaKernels {
    fn sampling_workspace_size(&self, op: SamplingOp, rows: usize, vocab: usize) -> Result<usize> {
        check::shape(op, rows, vocab)?;
        #[cfg(feature = "flashinfer")]
        {
            crate::ffi::sampling::workspace_size(op, rows, vocab)
        }
        #[cfg(not(feature = "flashinfer"))]
        {
            Err(KernelError::Unsupported {
                op: op.name(),
                backend: crate::BACKEND_NAME,
            })
        }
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

#[cfg(feature = "flashinfer")]
fn transform(
    kernels: &CudaKernels,
    op: SamplingOp,
    a: SamplingTransformArgs<'_>,
    lc: &LaunchCtx<'_>,
) -> Result<LaunchInfo> {
    let (rows, vocab) = check::transform(op, kernels.device, &a)?;
    let stream = super::raw_stream(op.name(), lc)?;
    crate::ffi::sampling::transform(op, a, rows, vocab, lc, stream.cast())?;
    Ok(LaunchInfo::with_variant("flashinfer_sampling_f32"))
}
#[cfg(feature = "flashinfer")]
fn sample(
    kernels: &CudaKernels,
    op: SamplingOp,
    a: SamplingArgs<'_>,
    lc: &LaunchCtx<'_>,
) -> Result<LaunchInfo> {
    let (rows, vocab, n) = check::sample(op, kernels.device, &a)?;
    let stream = super::raw_stream(op.name(), lc)?;
    crate::ffi::sampling::sample(op, a, rows, vocab, n, lc, stream.cast())?;
    Ok(LaunchInfo::with_variant("flashinfer_sampling_f32"))
}
#[cfg(not(feature = "flashinfer"))]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn transform(
    _kernels: &CudaKernels,
    op: SamplingOp,
    _a: SamplingTransformArgs<'_>,
    _lc: &LaunchCtx<'_>,
) -> Result<LaunchInfo> {
    Err(KernelError::Unsupported {
        op: op.name(),
        backend: crate::BACKEND_NAME,
    })
}
#[cfg(not(feature = "flashinfer"))]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn sample(
    _kernels: &CudaKernels,
    op: SamplingOp,
    _a: SamplingArgs<'_>,
    _lc: &LaunchCtx<'_>,
) -> Result<LaunchInfo> {
    Err(KernelError::Unsupported {
        op: op.name(),
        backend: crate::BACKEND_NAME,
    })
}
