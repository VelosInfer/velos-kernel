//! Operator implementations, one file per operation group.
//!
//! Mirrors `backends/cpu/src/ops/`: [`CudaKernels`] aggregates one group
//! trait `impl` per file. Under the `cuda` feature `context.rs` constructs it;
//! without the feature nothing does, and the layout — plus the fact that
//! `Kernels` forces every group to be answered — is still fixed here.

mod attention;
mod collective;
mod elementwise;
mod matmul;
mod norm;

use hal_api::backend::Kernels;
use hal_api::device::DeviceId;

use crate::BACKEND_NAME;

/// Recovers this backend's raw `CUstream` from a launch context, so it can be
/// handed to an FFI kernel. Shared by every group's launch site.
#[cfg(any(feature = "flashinfer", feature = "deepgemm", feature = "nccl", feature = "velos_kernels"))]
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

/// Shared operand validation for the norm family. Returns `(rows, hidden)` on
/// success. Both `rms_norm` and `gemma_rms_norm` have the identical operand
/// contract (`input`/`out` same shape, `weight` == `[hidden]`, one dtype,
/// contiguous, same device), matching the CPU reference oracle so the two
/// backends reject the same inputs identically.
#[cfg(feature = "flashinfer")]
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
}

impl CudaKernels {
    #[cfg_attr(
        not(feature = "cuda"),
        expect(dead_code, reason = "called by CudaCtx only under the `cuda` feature")
    )]
    pub(crate) fn new(device: DeviceId) -> Self {
        Self { device }
    }
}

impl Kernels for CudaKernels {
    fn backend_name(&self) -> &'static str {
        BACKEND_NAME
    }
}
