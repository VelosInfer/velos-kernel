//! Operator implementations, one file per operation group.
//!
//! Mirrors `backends/cpu/src/ops/`: [`CudaKernels`] aggregates one group
//! trait `impl` per file. Under the `cuda` feature `context.rs` constructs it;
//! without the feature nothing does, and the layout — plus the fact that
//! `Kernels` forces every group to be answered — is still fixed here.

mod attention;
mod collective;
mod elementwise;
mod gated_delta;
mod matmul;
mod moe;
mod norm;
mod sampling;
mod position;
mod quant;
mod transform;

use hal_api::backend::Kernels;
use hal_api::device::DeviceId;

use crate::BACKEND_NAME;

/// Recovers this backend's raw `CUstream` from a launch context, so it can be
/// handed to an FFI kernel. Shared by every group's launch site. Gated on
/// `cuda` alone: every offline-kernel feature implies it, and `gemm` (cuBLAS)
/// needs it under the plain `cuda` build too.
#[cfg(feature = "cuda")]
pub(crate) fn raw_stream(
    op: &'static str,
    lc: &hal_api::stream::LaunchCtx<'_>,
) -> hal_api::error::Result<cudarc::driver::sys::CUstream> {
    use hal_api::error::KernelError;
    lc.stream
        .as_any()
        .downcast_ref::<crate::stream::CudaStreamHandle>()
        .map(crate::stream::CudaStreamHandle::raw)
        .ok_or(KernelError::ForeignHandle {
            op,
            backend: BACKEND_NAME,
        })
}

// ── shared operand validation, mirroring backends/cpu/src/ops/mod.rs ─────────
//
// Gated on the feature set whose launch sites call them (`flashinfer` for norm,
// `velos_kernels` for the elementwise add, `nccl` for the collective); all are
// `Unsupported` stubs without the corresponding archive linked in, so compiling
// these helpers under the featureless skeleton would be dead code.

/// One operand as the validators see it: descriptor + location.
#[cfg(any(feature = "flashinfer", feature = "nccl", feature = "velos_kernels"))]
pub(crate) struct Operand<'t> {
    pub(crate) desc: &'t hal_api::tensor::TensorDesc,
    pub(crate) device: DeviceId,
}

/// Contract checks every entry point runs before enqueuing work
/// (`kernel-api.md` §3.4: argument errors are reported synchronously): right
/// device, contiguous layout, and all operands sharing one dtype (the first
/// operand sets the expectation). Whether that dtype is *supported* is decided
/// downstream — the FFI shim returns `UnsupportedConfig` when the archive
/// carries no instantiation for it.
#[cfg(any(feature = "flashinfer", feature = "nccl", feature = "velos_kernels"))]
pub(crate) fn check_operands(
    op: &'static str,
    expected_device: DeviceId,
    operands: &[Operand<'_>],
) -> hal_api::error::Result<()> {
    use hal_api::error::KernelError;
    use hal_api::shape::Layout;
    for o in operands {
        if o.device != expected_device {
            return Err(KernelError::DeviceMismatch {
                op,
                expected: expected_device,
                actual: o.device,
            });
        }
        if o.desc.dtype != operands[0].desc.dtype {
            return Err(KernelError::DTypeMismatch {
                op,
                expected: operands[0].desc.dtype,
                actual: o.desc.dtype,
            });
        }
        if o.desc.layout != Layout::Contiguous {
            return Err(KernelError::UnsupportedConfig {
                op,
                detail: "norm/elementwise kernels require contiguous operands".into(),
            });
        }
    }
    Ok(())
}

/// [`check_operands`] for operands that may be *row-strided* windows of a wider
/// matrix ([`TensorDesc::row_stride`](hal_api::tensor::TensorDesc::row_stride))
/// rather than strictly contiguous; the device and dtype rules are the same.
#[cfg(any(feature = "flashinfer", feature = "nccl", feature = "velos_kernels"))]
pub(crate) fn check_operands_rows(
    op: &'static str,
    expected_device: DeviceId,
    operands: &[Operand<'_>],
) -> hal_api::error::Result<()> {
    use hal_api::error::KernelError;
    for o in operands {
        if o.device != expected_device {
            return Err(KernelError::DeviceMismatch {
                op,
                expected: expected_device,
                actual: o.device,
            });
        }
        if o.desc.dtype != operands[0].desc.dtype {
            return Err(KernelError::DTypeMismatch {
                op,
                expected: operands[0].desc.dtype,
                actual: o.desc.dtype,
            });
        }
        if o.desc.row_stride().is_none() {
            return Err(KernelError::UnsupportedConfig {
                op,
                detail: "operands must be contiguous, or windows of rows that are packed inside and a fixed stride apart".into(),
            });
        }
    }
    Ok(())
}

/// Shared operand validation for the norm family. Returns `(rows, hidden)` on
/// success. Both `rms_norm` and `gemma_rms_norm` have the identical operand
/// contract (`input`/`out` same shape, `weight` == `[hidden]`, one dtype,
/// contiguous, same device), matching the CPU reference oracle so the two
/// backends reject the same inputs identically. `rms_norm_gated` reuses it.
#[cfg(any(feature = "flashinfer", feature = "velos_kernels"))]
pub(crate) fn validate_norm(
    op: &'static str,
    device: DeviceId,
    out: &hal_api::tensor::TensorMut<'_>,
    input: &hal_api::tensor::TensorRef<'_>,
    weight: &hal_api::tensor::TensorRef<'_>,
) -> hal_api::error::Result<(usize, usize)> {
    use hal_api::error::KernelError;
    check_operands(
        op,
        device,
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
    let rows: usize = input.desc.shape.dims[..rank - 1]
        .iter()
        .product::<usize>()
        .max(1);
    Ok((rows, hidden))
}

/// Operand validation for `l2_norm`: [`validate_norm`] without the weight.
#[cfg(feature = "velos_kernels")]
pub(crate) fn validate_l2(
    op: &'static str,
    device: DeviceId,
    out: &hal_api::tensor::TensorMut<'_>,
    input: &hal_api::tensor::TensorRef<'_>,
) -> hal_api::error::Result<(usize, usize)> {
    use hal_api::error::KernelError;
    check_operands(
        op,
        device,
        &[
            Operand { desc: &input.desc, device: input.device },
            Operand { desc: &out.desc, device: out.device },
        ],
    )?;
    let rank = input.desc.shape.rank as usize;
    if rank == 0 {
        return Err(KernelError::InvalidArgument {
            op,
            detail: "input must have rank >= 1".into(),
        });
    }
    if out.desc.shape != input.desc.shape {
        return Err(KernelError::ShapeMismatch {
            op,
            expected: format!("{:?}", &input.desc.shape.dims[..rank]),
            actual: format!("{:?}", &out.desc.shape.dims[..out.desc.shape.rank as usize]),
        });
    }
    let hidden = input.desc.shape.dims[rank - 1];
    let rows: usize = input.desc.shape.dims[..rank - 1]
        .iter()
        .product::<usize>()
        .max(1);
    Ok((rows, hidden))
}

/// Shared operand validation for the rope launch. Returns `(num_tokens,
/// num_qo_heads, num_kv_heads, head_dim)` on success. Q/K/their outputs share
/// one float dtype, are contiguous rank-3 `[tokens, heads, head_dim]`, and live
/// on `device`; `pos_ids` is the sole non-float operand (`i32`, `[tokens]`),
/// checked apart from the shared-dtype rule the others obey. Mirrors the CPU
/// reference's `validate_rope` so both backends reject the same inputs.
#[cfg(feature = "flashinfer")]
pub(crate) fn validate_rope(
    op: &'static str,
    device: DeviceId,
    q_out: &hal_api::tensor::TensorMut<'_>,
    k_out: &hal_api::tensor::TensorMut<'_>,
    q: &hal_api::tensor::TensorRef<'_>,
    k: &hal_api::tensor::TensorRef<'_>,
    pos_ids: &hal_api::tensor::TensorRef<'_>,
    params: &hal_api::ops::position::RopeParams,
) -> hal_api::error::Result<(usize, usize, usize, usize)> {
    use hal_api::dtype::DType;
    use hal_api::error::KernelError;
    check_operands(
        op,
        device,
        &[
            Operand { desc: &q.desc, device: q.device },
            Operand { desc: &q_out.desc, device: q_out.device },
            Operand { desc: &k.desc, device: k.device },
            Operand { desc: &k_out.desc, device: k_out.device },
        ],
    )?;
    if q.desc.shape.rank != 3 || k.desc.shape.rank != 3 {
        return Err(KernelError::ShapeMismatch {
            op,
            expected: "q/k rank 3 [tokens, heads, head_dim]".into(),
            actual: format!("q rank {}, k rank {}", q.desc.shape.rank, k.desc.shape.rank),
        });
    }
    let num_tokens = q.desc.shape.dims[0];
    let num_qo_heads = q.desc.shape.dims[1];
    let head_dim = q.desc.shape.dims[2];
    let num_kv_heads = k.desc.shape.dims[1];
    if k.desc.shape.dims[0] != num_tokens || k.desc.shape.dims[2] != head_dim {
        return Err(KernelError::ShapeMismatch {
            op,
            expected: format!("k [{num_tokens}, num_kv_heads, {head_dim}]"),
            actual: format!("{:?}", &k.desc.shape.dims[..3]),
        });
    }
    if q_out.desc.shape != q.desc.shape || k_out.desc.shape != k.desc.shape {
        return Err(KernelError::ShapeMismatch {
            op,
            expected: "q_out == q, k_out == k".into(),
            actual: format!(
                "q_out {:?}, k_out {:?}",
                &q_out.desc.shape.dims[..q_out.desc.shape.rank as usize],
                &k_out.desc.shape.dims[..k_out.desc.shape.rank as usize],
            ),
        });
    }
    if pos_ids.device != device {
        return Err(KernelError::DeviceMismatch { op, expected: device, actual: pos_ids.device });
    }
    if pos_ids.desc.dtype != DType::I32 {
        return Err(KernelError::InvalidArgument {
            op,
            detail: format!("pos_ids must be i32, got {:?}", pos_ids.desc.dtype),
        });
    }
    if pos_ids.desc.layout != hal_api::shape::Layout::Contiguous {
        return Err(KernelError::UnsupportedConfig {
            op,
            detail: "pos_ids must be contiguous".into(),
        });
    }
    if pos_ids.desc.shape.rank != 1 || pos_ids.desc.shape.dims[0] != num_tokens {
        return Err(KernelError::ShapeMismatch {
            op,
            expected: format!("pos_ids [{num_tokens}]"),
            actual: format!("{:?}", &pos_ids.desc.shape.dims[..pos_ids.desc.shape.rank as usize]),
        });
    }
    if params.rotary_dim % 2 != 0 || params.rotary_dim > head_dim {
        return Err(KernelError::InvalidArgument {
            op,
            detail: format!(
                "rotary_dim must be even and <= head_dim ({head_dim}), got {}",
                params.rotary_dim
            ),
        });
    }
    // FlashInfer's DISPATCH_HEAD_DIM only instantiates these widths; anything
    // else aborts in the kernel, so reject it here with a clean error.
    if !matches!(head_dim, 64 | 128 | 256 | 512) {
        return Err(KernelError::UnsupportedConfig {
            op,
            detail: format!("flashinfer rope supports head_dim in {{64,128,256,512}}, got {head_dim}"),
        });
    }
    Ok((num_tokens, num_qo_heads, num_kv_heads, head_dim))
}

// Constructed by `CudaCtx` when the `cuda` feature is on; without it nothing
// instantiates `CudaKernels`, which is expected for the skeleton.
#[cfg_attr(
    not(feature = "cuda"),
    expect(dead_code, reason = "constructed by CudaCtx only under the `cuda` feature")
)]
pub(crate) struct CudaKernels {
    /// Carried per-op for error reporting; read once real kernels land.
    #[allow(dead_code, reason = "consumed by kernel error paths, not the stubs")]
    pub(crate) device: DeviceId,
    /// The cuBLAS handle behind `gemm`. Only the `cuda` build has one (cudarc
    /// is not compiled otherwise).
    #[cfg(feature = "cuda")]
    pub(crate) cublas: crate::ffi::cublas::Cublas,
    /// SM count captured at context creation for native GDN grid sizing.
    #[allow(dead_code)]
    pub(crate) compute_units: u32,
    /// The shipped Hopper attention kernel uses the architecture-specific SM90a target.
    #[allow(dead_code)]
    pub(crate) hopper_graph: bool,
}

impl CudaKernels {
    #[cfg(feature = "cuda")]
    pub(crate) fn new(
        device: DeviceId,
        ctx: std::sync::Arc<cudarc::driver::CudaContext>,
        compute_units: u32,
        hopper_graph: bool,
    ) -> Self {
        Self { device, cublas: crate::ffi::cublas::Cublas::new(ctx), compute_units, hopper_graph }
    }

    #[cfg(not(feature = "cuda"))]
    #[expect(dead_code, reason = "called by CudaCtx only under the `cuda` feature")]
    pub(crate) fn new(device: DeviceId) -> Self {
        Self { device, compute_units: 0, hopper_graph: false }
    }
}

impl Kernels for CudaKernels {
    fn backend_name(&self) -> &'static str {
        BACKEND_NAME
    }
}
