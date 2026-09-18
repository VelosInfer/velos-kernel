//! Operator implementations, one file per operation group.
//!
//! Mirrors `backends/cpu/src/ops/`: [`CudaKernels`] aggregates one group
//! trait `impl` per file. Under the `cuda` feature `context.rs` constructs it;
//! without the feature nothing does, and the layout — plus the fact that
//! `Kernels` forces every group to be answered — is still fixed here.

mod attention;
mod matmul;
mod norm;

use hal_api::backend::Kernels;
use hal_api::device::DeviceId;

use crate::BACKEND_NAME;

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
