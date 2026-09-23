//! `Norm` group: CUDA launch sites.
//!
//! Wired to the FlashInfer FFI (`crate::ffi::flashinfer`) under the `flashinfer`
//! feature — FlashInfer's `RMSNorm` / `GemmaRMSNorm` (bf16/f16/f32 core, f32
//! reduction, contiguous rows). The only difference between the two is the
//! zero-centred `(1 + weight)` gamma Gemma uses, selected by the shim. Without
//! the feature (so without the nvcc-compiled artifact linked in) every entry
//! point is an `Unsupported` stub, and `context.rs` correspondingly omits
//! [`OpGroup::Norm`](hal_api::device::OpGroup::Norm) from its capability report.

use hal_api::error::Result;
use hal_api::ops::norm::NormOps;
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::{TensorMut, TensorRef};

use super::CudaKernels;

#[cfg(feature = "flashinfer")]
use super::raw_stream;
// Only the Unsupported stub arm references these; under `flashinfer` the launch
// site returns through the FFI instead, so they would be dead imports there.
#[cfg(not(feature = "flashinfer"))]
use crate::BACKEND_NAME;
#[cfg(not(feature = "flashinfer"))]
use hal_api::error::KernelError;

impl NormOps for CudaKernels {
    fn rms_norm(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        weight: TensorRef<'_>,
        eps: f32,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "rms_norm";
        launch_norm(self, OP, false, out, input, weight, eps, lc)
    }

    fn gemma_rms_norm(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        weight: TensorRef<'_>,
        eps: f32,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "gemma_rms_norm";
        launch_norm(self, OP, true, out, input, weight, eps, lc)
    }
}

/// Shared launch site for both norm variants — they differ only in the `gemma`
/// flag threaded to the shim.
#[cfg(feature = "flashinfer")]
fn launch_norm(
    kernels: &CudaKernels,
    op: &'static str,
    gemma: bool,
    out: TensorMut<'_>,
    input: TensorRef<'_>,
    weight: TensorRef<'_>,
    eps: f32,
    lc: &LaunchCtx<'_>,
) -> Result<LaunchInfo> {
    let (rows, hidden) = super::validate_norm(op, kernels.device, &out, &input, &weight)?;
    let stream = raw_stream(op, lc)?;
    crate::ffi::flashinfer::rms_norm(
        op,
        gemma,
        out.ptr,
        input.ptr,
        weight.ptr,
        rows,
        hidden,
        eps,
        input.desc.dtype,
        stream,
    )?;
    Ok(LaunchInfo::with_variant(if gemma {
        "flashinfer_gemma_rmsnorm"
    } else {
        "flashinfer_rmsnorm"
    }))
}

#[cfg(not(feature = "flashinfer"))]
#[cfg_attr(
    not(feature = "cuda"),
    expect(
        dead_code,
        reason = "reached only through CudaKernels, which CudaCtx builds under the `cuda` feature"
    )
)]
fn launch_norm(
    _kernels: &CudaKernels,
    op: &'static str,
    _gemma: bool,
    _out: TensorMut<'_>,
    _input: TensorRef<'_>,
    _weight: TensorRef<'_>,
    _eps: f32,
    _lc: &LaunchCtx<'_>,
) -> Result<LaunchInfo> {
    Err(KernelError::Unsupported {
        op,
        backend: BACKEND_NAME,
    })
}
