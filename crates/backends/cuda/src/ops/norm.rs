//! `Norm` group: CUDA launch sites.
//!
//! Wired to the FlashInfer FFI (`crate::ffi::flashinfer`) under the `flashinfer`
//! feature — FlashInfer's `RMSNorm` / `GemmaRMSNorm` (bf16/f16/f32 core, f32
//! reduction, contiguous rows). The only difference between the two is the
//! zero-centred `(1 + weight)` gamma Gemma uses, selected by the shim. Without
//! the feature (so without the nvcc-compiled artifact linked in) every entry
//! point is an `Unsupported` stub, and `context.rs` correspondingly omits
//! [`OpGroup::Norm`](hal_api::device::OpGroup::Norm) from its capability report.
//!
//! `l2_norm` and `rms_norm_gated` are not FlashInfer's: they are our kernels in
//! `csrc/gdn_aux.cu`, wired through `crate::kernels` under `velos_kernels`.

use hal_api::error::Result;
use hal_api::ops::norm::{GateActivation, NormOps};
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::{TensorMut, TensorRef};

use super::CudaKernels;

#[cfg(any(feature = "flashinfer", feature = "velos_kernels"))]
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

    // FlashInfer has no fused L2 or gated RMSNorm; these two are our own
    // kernels in `csrc/gdn_aux.cu`, available under `velos_kernels`.
    fn l2_norm(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        eps: f32,
        scale: f32,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        launch_l2_norm(self, out, input, eps, scale, lc)
    }

    fn rms_norm_gated(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        gate: TensorRef<'_>,
        weight: TensorRef<'_>,
        eps: f32,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        launch_rms_norm_gated(self, "rms_norm_gated", out, input, gate, weight, eps, GateActivation::Silu, lc)
    }

    fn gemma_rms_norm_grouped(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        weight: TensorRef<'_>,
        group_size: usize,
        eps: f32,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        launch_gemma_rms_norm_grouped(self, out, input, weight, group_size, eps, lc)
    }

    fn rms_norm_gated_with_act(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        gate: TensorRef<'_>,
        weight: TensorRef<'_>,
        eps: f32,
        act: GateActivation,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        launch_rms_norm_gated(self, "rms_norm_gated_with_act", out, input, gate, weight, eps, act, lc)
    }
}

#[cfg(feature = "velos_kernels")]
fn launch_l2_norm(
    kernels: &CudaKernels,
    out: TensorMut<'_>,
    input: TensorRef<'_>,
    eps: f32,
    scale: f32,
    lc: &LaunchCtx<'_>,
) -> Result<LaunchInfo> {
    const OP: &str = "l2_norm";
    let (rows, hidden) = super::validate_l2(OP, kernels.device, &out, &input)?;
    let stream = raw_stream(OP, lc)?;
    let variant = crate::kernels::l2_norm(
        OP,
        &crate::kernels::L2NormArgs {
            x: input.ptr,
            out: out.ptr,
            rows,
            hidden,
            eps,
            scale,
            dtype: input.desc.dtype,
        },
        stream,
    )?;
    Ok(LaunchInfo::with_variant(variant))
}

#[cfg(feature = "velos_kernels")]
fn launch_gemma_rms_norm_grouped(
    kernels: &CudaKernels,
    out: TensorMut<'_>,
    input: TensorRef<'_>,
    weight: TensorRef<'_>,
    group_size: usize,
    eps: f32,
    lc: &LaunchCtx<'_>,
) -> Result<LaunchInfo> {
    use hal_api::error::KernelError;
    const OP: &str = "gemma_rms_norm_grouped";
    let (rows, hidden) = super::validate_norm(OP, kernels.device, &out, &input, &weight)?;
    if hidden == 0 || group_size == 0 || hidden % group_size != 0 {
        return Err(KernelError::InvalidArgument {
            op: OP,
            detail: format!("last dim {hidden} must be > 0 and divisible by group_size {group_size}"),
        });
    }
    let num_groups = hidden / group_size;
    let stream = raw_stream(OP, lc)?;
    crate::ffi::velos_kernels::gemma_rms_norm_grouped(
        OP,
        out.ptr,
        input.ptr,
        weight.ptr,
        rows,
        num_groups,
        group_size,
        eps,
        input.desc.dtype,
        stream,
    )?;
    Ok(LaunchInfo::with_variant("velos_gemma_rms_norm_grouped"))
}

#[cfg(feature = "velos_kernels")]
#[expect(clippy::too_many_arguments, reason = "mirrors NormOps::rms_norm_gated_with_act")]
fn launch_rms_norm_gated(
    kernels: &CudaKernels,
    op: &'static str,
    out: TensorMut<'_>,
    input: TensorRef<'_>,
    gate: TensorRef<'_>,
    weight: TensorRef<'_>,
    eps: f32,
    act: GateActivation,
    lc: &LaunchCtx<'_>,
) -> Result<LaunchInfo> {
    use super::{check_operands_rows, Operand};
    use hal_api::error::KernelError;
    let (rows, hidden) = super::validate_norm(op, kernels.device, &out, &input, &weight)?;
    // The gate may be a row-strided window (the `z` columns of a fused projection).
    check_operands_rows(
        op,
        kernels.device,
        &[
            Operand { desc: &input.desc, device: input.device },
            Operand { desc: &gate.desc, device: gate.device },
        ],
    )?;
    if gate.desc.shape != input.desc.shape {
        let rank = input.desc.shape.rank as usize;
        return Err(KernelError::ShapeMismatch {
            op,
            expected: format!("gate {:?}", &input.desc.shape.dims[..rank]),
            actual: format!("{:?}", &gate.desc.shape.dims[..gate.desc.shape.rank as usize]),
        });
    }
    // Rows are (token, head...) groups: the gate's outermost axis steps by its row
    // stride and everything inside it is packed.
    let heads = (rows / input.desc.shape.dims[0].max(1)).max(1);
    let gate_stride = gate.desc.row_stride().unwrap_or(heads * hidden);
    let stream = raw_stream(op, lc)?;
    let args = crate::kernels::GatedNormArgs {
        x: input.ptr,
        gate: gate.ptr,
        weight: weight.ptr,
        out: out.ptr,
        rows,
        hidden,
        heads,
        gate_stride,
        eps,
        dtype: input.desc.dtype,
    };
    let variant = match act {
        GateActivation::Silu => crate::kernels::rms_norm_gated(op, &args, stream)?,
        GateActivation::Sigmoid => crate::kernels::rms_norm_gated_with_act(op, &args, true, stream)?,
    };
    Ok(LaunchInfo::with_variant(variant))
}

#[cfg(not(feature = "velos_kernels"))]
#[cfg_attr(
    not(feature = "cuda"),
    expect(
        dead_code,
        reason = "reached only through CudaKernels, which CudaCtx builds under the `cuda` feature"
    )
)]
fn launch_l2_norm(
    _kernels: &CudaKernels,
    _out: TensorMut<'_>,
    _input: TensorRef<'_>,
    _eps: f32,
    _scale: f32,
    _lc: &LaunchCtx<'_>,
) -> Result<LaunchInfo> {
    Err(hal_api::error::KernelError::Unsupported {
        op: "l2_norm",
        backend: crate::BACKEND_NAME,
    })
}

#[cfg(not(feature = "velos_kernels"))]
#[cfg_attr(
    not(feature = "cuda"),
    expect(
        dead_code,
        reason = "reached only through CudaKernels, which CudaCtx builds under the `cuda` feature"
    )
)]
fn launch_gemma_rms_norm_grouped(
    _kernels: &CudaKernels,
    _out: TensorMut<'_>,
    _input: TensorRef<'_>,
    _weight: TensorRef<'_>,
    _group_size: usize,
    _eps: f32,
    _lc: &LaunchCtx<'_>,
) -> Result<LaunchInfo> {
    Err(hal_api::error::KernelError::Unsupported {
        op: "gemma_rms_norm_grouped",
        backend: crate::BACKEND_NAME,
    })
}

#[cfg(not(feature = "velos_kernels"))]
#[cfg_attr(
    not(feature = "cuda"),
    expect(
        dead_code,
        reason = "reached only through CudaKernels, which CudaCtx builds under the `cuda` feature"
    )
)]
#[expect(clippy::too_many_arguments, reason = "mirrors NormOps::rms_norm_gated_with_act")]
fn launch_rms_norm_gated(
    _kernels: &CudaKernels,
    op: &'static str,
    _out: TensorMut<'_>,
    _input: TensorRef<'_>,
    _gate: TensorRef<'_>,
    _weight: TensorRef<'_>,
    _eps: f32,
    _act: GateActivation,
    _lc: &LaunchCtx<'_>,
) -> Result<LaunchInfo> {
    Err(hal_api::error::KernelError::Unsupported {
        op,
        backend: crate::BACKEND_NAME,
    })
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
