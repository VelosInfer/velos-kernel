//! `Position` group: CUDA launch site.
//!
//! Wired to the FlashInfer FFI (`crate::ffi::flashinfer`) under the `flashinfer`
//! feature — FlashInfer's `BatchQKApplyRotaryPosIds` (on-the-fly cos/sin from
//! `rope_theta`, partial rotary, NeoX or interleaved). Without the feature (so
//! without the nvcc-compiled artifact linked in) the entry point is an
//! `Unsupported` stub, and `context.rs` correspondingly omits
//! [`OpGroup::Position`](hal_api::device::OpGroup::Position) from its capability
//! report.

use hal_api::error::Result;
use hal_api::ops::position::{PositionOps, RopeParams};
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
