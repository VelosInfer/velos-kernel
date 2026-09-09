//! `Norm` group: CUDA launch sites (stubs until the FFI lands).

use hal_api::error::{KernelError, Result};
use hal_api::ops::norm::NormOps;
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::{TensorMut, TensorRef};

use super::CudaKernels;
use crate::BACKEND_NAME;

impl NormOps for CudaKernels {
    fn rms_norm(
        &self,
        _out: TensorMut<'_>,
        _input: TensorRef<'_>,
        _weight: TensorRef<'_>,
        _eps: f32,
        _lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        // Real body: validate operands, pick the kernel instantiation by a
        // type/shape-keyed table (dtype × whether the row fits one CTA),
        // downcast `lc.stream` to the CUstream wrapper, launch the fused
        // rms_norm kernel (vectorised loads + warp-shuffle reduction), and
        // return the instantiation's name in a `LaunchInfo` without
        // synchronising — enqueue-only per §3.4.
        Err(KernelError::Unsupported {
            op: "rms_norm",
            backend: BACKEND_NAME,
        })
    }
}
