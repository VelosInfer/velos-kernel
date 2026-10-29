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
    fn sample(&self, args: SamplingArgs<'_>, lc: &LaunchCtx<'_>) -> Result<LaunchInfo> {
        sample(self, args, lc)
    }
    fn sampling_transform(
        &self,
        args: SamplingTransformArgs<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        transform(self, args, lc)
    }
}

#[cfg(feature = "flashinfer")]
fn transform(
    kernels: &CudaKernels,
    a: SamplingTransformArgs<'_>,
    lc: &LaunchCtx<'_>,
) -> Result<LaunchInfo> {
    let (op, rows, vocab) = check::transform(kernels.device, &a)?;
    let stream = super::raw_stream(op.name(), lc)?;
    crate::ffi::sampling::transform(op, a, rows, vocab, lc, stream.cast())?;
    Ok(LaunchInfo::with_variant("flashinfer_sampling_f32"))
}
#[cfg(feature = "flashinfer")]
fn sample(kernels: &CudaKernels, a: SamplingArgs<'_>, lc: &LaunchCtx<'_>) -> Result<LaunchInfo> {
    let (op, rows, vocab, n) = check::sample(kernels.device, &a)?;
    let stream = super::raw_stream(op.name(), lc)?;
    crate::ffi::sampling::sample(op, a, rows, vocab, n, lc, stream)?;
    Ok(LaunchInfo::with_variant("flashinfer_sampling_f32"))
}
#[cfg(not(feature = "flashinfer"))]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn transform(
    _kernels: &CudaKernels,
    a: SamplingTransformArgs<'_>,
    _lc: &LaunchCtx<'_>,
) -> Result<LaunchInfo> {
    Err(KernelError::Unsupported {
        op: a.op().name(),
        backend: crate::BACKEND_NAME,
    })
}
#[cfg(not(feature = "flashinfer"))]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn sample(_kernels: &CudaKernels, a: SamplingArgs<'_>, _lc: &LaunchCtx<'_>) -> Result<LaunchInfo> {
    Err(KernelError::Unsupported {
        op: a.op().map_or("sample", SamplingOp::name),
        backend: crate::BACKEND_NAME,
    })
}
