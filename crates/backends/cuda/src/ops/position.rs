//! `Position` group: CUDA launch site.
//!
//! Wired to the FlashInfer FFI (`crate::ffi::flashinfer`) under the `flashinfer`
//! feature — FlashInfer's `BatchQKApplyRotaryPosIds` (on-the-fly cos/sin from
//! `rope_theta`, partial rotary, NeoX or interleaved). Without the feature (so
//! without the nvcc-compiled artifact linked in) the entry point is an
//! `Unsupported` stub, and `context.rs` correspondingly omits
//! [`OpGroup::Position`](hal_api::device::OpGroup::Position) from its capability
//! report.

use hal_api::error::{KernelError, Result};
use hal_api::ops::position::{PositionOps, RopeParams};
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::{TensorMut, TensorRef};

use super::CudaKernels;

#[cfg(any(feature = "flashinfer", feature = "velos_kernels"))]
use super::raw_stream;
// Only the Unsupported stub arms name the backend.
#[cfg(any(not(feature = "flashinfer"), not(feature = "velos_kernels")))]
use crate::BACKEND_NAME;

impl PositionOps for CudaKernels {
    fn rope(
        &self,
        q_out: TensorMut<'_>,
        k_out: TensorMut<'_>,
        q: TensorRef<'_>,
        k: TensorRef<'_>,
        pos_ids: TensorRef<'_>,
        params: RopeParams,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "rope";
        launch_rope(self, OP, q_out, k_out, q, k, pos_ids, params, lc)
    }

    fn rope_single(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        pos_ids: TensorRef<'_>,
        params: RopeParams,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        launch_rope_single(self, out, input, pos_ids, params, lc)
    }
}

#[cfg(feature = "velos_kernels")]
fn launch_rope_single(
    kernels: &CudaKernels,
    out: TensorMut<'_>,
    input: TensorRef<'_>,
    pos_ids: TensorRef<'_>,
    params: RopeParams,
    lc: &LaunchCtx<'_>,
) -> Result<LaunchInfo> {
    use super::{check_operands, Operand};
    use hal_api::dtype::DType;
    use hal_api::shape::Layout;
    const OP: &str = "rope_single";
    check_operands(
        OP,
        kernels.device,
        &[
            Operand { desc: &input.desc, device: input.device },
            Operand { desc: &out.desc, device: out.device },
        ],
    )?;
    if input.desc.shape.rank != 3 {
        return Err(KernelError::ShapeMismatch {
            op: OP,
            expected: "input rank 3 [tokens, heads, head_dim]".into(),
            actual: format!("rank {}", input.desc.shape.rank),
        });
    }
    if out.desc.shape != input.desc.shape {
        return Err(KernelError::ShapeMismatch {
            op: OP,
            expected: format!("{:?}", &input.desc.shape.dims[..3]),
            actual: format!("{:?}", &out.desc.shape.dims[..out.desc.shape.rank as usize]),
        });
    }
    let num_tokens = input.desc.shape.dims[0];
    let num_heads = input.desc.shape.dims[1];
    let head_dim = input.desc.shape.dims[2];
    if pos_ids.device != kernels.device {
        return Err(KernelError::DeviceMismatch {
            op: OP,
            expected: kernels.device,
            actual: pos_ids.device,
        });
    }
    if pos_ids.desc.dtype != DType::I32 {
        return Err(KernelError::DTypeMismatch {
            op: OP,
            expected: DType::I32,
            actual: pos_ids.desc.dtype,
        });
    }
    if pos_ids.desc.layout != Layout::Contiguous {
        return Err(KernelError::UnsupportedConfig {
            op: OP,
            detail: "pos_ids must be contiguous".into(),
        });
    }
    if pos_ids.desc.shape.rank != 1 || pos_ids.desc.shape.dims[0] != num_tokens {
        return Err(KernelError::ShapeMismatch {
            op: OP,
            expected: format!("pos_ids [{num_tokens}]"),
            actual: format!("{:?}", &pos_ids.desc.shape.dims[..pos_ids.desc.shape.rank as usize]),
        });
    }
    if params.rotary_dim % 2 != 0 || params.rotary_dim > head_dim {
        return Err(KernelError::InvalidArgument {
            op: OP,
            detail: format!(
                "rotary_dim must be even and <= head_dim ({head_dim}), got {}",
                params.rotary_dim
            ),
        });
    }
    if params.rope_scale == 0.0 || !params.rope_scale.is_finite() {
        return Err(KernelError::InvalidArgument {
            op: OP,
            detail: format!("rope_scale must be finite and non-zero, got {}", params.rope_scale),
        });
    }
    let stream = raw_stream(OP, lc)?;
    crate::ffi::velos_kernels::rope_single(
        OP,
        out.ptr,
        input.ptr,
        pos_ids.ptr,
        num_tokens,
        num_heads,
        head_dim,
        params.rotary_dim,
        params.rope_theta,
        params.rope_scale,
        params.interleave,
        input.desc.dtype,
        stream,
    )?;
    Ok(LaunchInfo::with_variant("velos_rope_single"))
}

#[cfg(not(feature = "velos_kernels"))]
#[cfg_attr(
    not(feature = "cuda"),
    expect(
        dead_code,
        reason = "reached only through CudaKernels, which CudaCtx builds under the `cuda` feature"
    )
)]
fn launch_rope_single(
    _kernels: &CudaKernels,
    _out: TensorMut<'_>,
    _input: TensorRef<'_>,
    _pos_ids: TensorRef<'_>,
    _params: RopeParams,
    _lc: &LaunchCtx<'_>,
) -> Result<LaunchInfo> {
    Err(KernelError::Unsupported {
        op: "rope_single",
        backend: BACKEND_NAME,
    })
}

#[cfg(feature = "flashinfer")]
fn launch_rope(
    kernels: &CudaKernels,
    op: &'static str,
    q_out: TensorMut<'_>,
    k_out: TensorMut<'_>,
    q: TensorRef<'_>,
    k: TensorRef<'_>,
    pos_ids: TensorRef<'_>,
    params: RopeParams,
    lc: &LaunchCtx<'_>,
) -> Result<LaunchInfo> {
    let (num_tokens, num_qo_heads, num_kv_heads, head_dim) =
        super::validate_rope(op, kernels.device, &q_out, &k_out, &q, &k, &pos_ids, &params)?;
    let stream = raw_stream(op, lc)?;
    crate::ffi::flashinfer::apply_rope(
        op,
        q_out.ptr,
        k_out.ptr,
        q.ptr,
        k.ptr,
        pos_ids.ptr,
        num_tokens,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        params.rotary_dim,
        params.interleave,
        params.rope_scale,
        params.rope_theta,
        q.desc.dtype,
        stream,
    )?;
    Ok(LaunchInfo::with_variant("flashinfer_rope"))
}

#[cfg(not(feature = "flashinfer"))]
#[cfg_attr(
    not(feature = "cuda"),
    expect(
        dead_code,
        reason = "reached only through CudaKernels, which CudaCtx builds under the `cuda` feature"
    )
)]
fn launch_rope(
    _kernels: &CudaKernels,
    op: &'static str,
    _q_out: TensorMut<'_>,
    _k_out: TensorMut<'_>,
    _q: TensorRef<'_>,
    _k: TensorRef<'_>,
    _pos_ids: TensorRef<'_>,
    _params: RopeParams,
    _lc: &LaunchCtx<'_>,
) -> Result<LaunchInfo> {
    Err(KernelError::Unsupported {
        op,
        backend: BACKEND_NAME,
    })
}
