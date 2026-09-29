//! `Norm` group: CUDA launch sites for FlashInfer and native RMSNorm.
//!
//! The `flashinfer` feature routes RMSNorm/GemmaRMSNorm through the existing
//! FlashInfer FFI. The `native-kernels` feature routes RMSNorm through the
//! hand-written `csrc/norm.cu` archive; GemmaRMSNorm remains available from
//! FlashInfer when that feature is enabled and otherwise reports an explicit
//! unsupported configuration.

use hal_api::error::{KernelError, Result};
use hal_api::ops::norm::NormOps;
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::{TensorMut, TensorRef};

use super::CudaKernels;
use crate::BACKEND_NAME;

#[cfg(feature = "flashinfer")]
use super::raw_stream;
#[cfg(feature = "native-kernels")]
use super::{check_operands, Operand};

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
        #[cfg(feature = "flashinfer")]
        {
            return launch_flashinfer_norm(self, OP, false, out, input, weight, eps, lc);
        }
        #[cfg(all(not(feature = "flashinfer"), feature = "native-kernels"))]
        {
            return launch_native_norm(self, OP, out, input, weight, eps, lc);
        }
        #[cfg(all(not(feature = "native-kernels"), not(feature = "flashinfer")))]
        {
            let _ = (out, input, weight, eps, lc);
            Err(KernelError::Unsupported { op: OP, backend: BACKEND_NAME })
        }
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
        #[cfg(feature = "flashinfer")]
        {
            return launch_flashinfer_norm(self, OP, true, out, input, weight, eps, lc);
        }
        #[cfg(not(feature = "flashinfer"))]
        {
            let _ = (out, input, weight, eps, lc);
            Err(KernelError::Unsupported { op: OP, backend: BACKEND_NAME })
        }
    }
}

#[cfg(feature = "native-kernels")]
fn launch_native_norm(
    kernels: &CudaKernels,
    op: &'static str,
    out: TensorMut<'_>,
    input: TensorRef<'_>,
    weight: TensorRef<'_>,
    eps: f32,
    lc: &LaunchCtx<'_>,
) -> Result<LaunchInfo> {
    check_operands(
        op,
        kernels.device,
        &[
            Operand { desc: &input.desc, device: input.device },
            Operand { desc: &out.desc, device: out.device },
            Operand { desc: &weight.desc, device: weight.device },
        ],
    )?;
    let rank = input.desc.shape.rank as usize;
    if rank == 0 {
        return Err(KernelError::InvalidArgument {
            op,
            detail: "input must have rank >= 1".into(),
        });
    }
    let hidden = input.desc.shape.dims[rank - 1];
    if weight.desc.shape.rank != 1 || weight.desc.shape.dims[0] != hidden {
        return Err(KernelError::ShapeMismatch {
            op,
            expected: format!("weight [{hidden}]"),
            actual: format!("{:?}", &weight.desc.shape.dims[..weight.desc.shape.rank as usize]),
        });
    }
    if out.desc.shape != input.desc.shape {
        return Err(KernelError::ShapeMismatch {
            op,
            expected: format!("{:?}", &input.desc.shape.dims[..rank]),
            actual: format!("{:?}", &out.desc.shape.dims[..out.desc.shape.rank as usize]),
        });
    }
    let rows = input.desc.shape.dims[..rank - 1]
        .iter()
        .product::<usize>()
        .max(1);
    let stream = crate::stream::raw_stream(op, lc)?;
    let variant = crate::kernels::rms_norm(
        op,
        out.ptr,
        input.ptr,
        weight.ptr,
        rows as u32,
        hidden as u32,
        eps,
        input.desc.dtype,
        stream,
    )?;
    Ok(LaunchInfo::with_variant(variant))
}

#[cfg(feature = "flashinfer")]
fn launch_flashinfer_norm(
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
