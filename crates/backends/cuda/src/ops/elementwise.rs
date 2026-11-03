//! `Elementwise` group: CUDA launch sites.
//!
//! Wired to our own hand-written vectorised `add` (`crate::ffi::velos_kernels::add`)
//! under the `velos_kernels` feature — a 128-bit coalesced element map with an
//! f32-accumulating scalar tail, bf16/f16/f32. It is deliberately independent of
//! `flashinfer`: our kernel, our archive (`libvelos_kernels.a`). Without the
//! feature (so without the nvcc-compiled artifact linked in) the entry point is
//! an `Unsupported` stub, and `context.rs` correspondingly omits
//! [`OpGroup::Elementwise`](hal_api::device::OpGroup::Elementwise) from its
//! capability report.

use hal_api::error::{KernelError, Result};
use hal_api::ops::elementwise::ElementwiseOps;
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::{TensorMut, TensorRef};

use super::CudaKernels;
// Only the Unsupported stub arm names the backend; under `velos_kernels` the
// launch site returns through the FFI, so this would be a dead import there.
#[cfg(not(feature = "velos_kernels"))]
use crate::BACKEND_NAME;

#[cfg(feature = "velos_kernels")]
use super::{check_operands, raw_stream, Operand};

impl ElementwiseOps for CudaKernels {
    fn add(
        &self,
        out: TensorMut<'_>,
        a: TensorRef<'_>,
        b: TensorRef<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "add";
        #[cfg(feature = "velos_kernels")]
        {
            check_operands(
                OP,
                self.device,
                &[
                    Operand { desc: &out.desc, device: out.device },
                    Operand { desc: &a.desc, device: a.device },
                    Operand { desc: &b.desc, device: b.device },
                ],
            )?;
            if a.desc.shape != b.desc.shape || out.desc.shape != a.desc.shape {
                return Err(KernelError::ShapeMismatch {
                    op: OP,
                    expected: format!("{:?}", &a.desc.shape.dims[..a.desc.shape.rank as usize]),
                    actual: format!("{:?}", &b.desc.shape.dims[..b.desc.shape.rank as usize]),
                });
            }
            let n: usize = out.desc.shape.dims[..out.desc.shape.rank as usize]
                .iter()
                .product();
            let stream = raw_stream(OP, lc)?;
            crate::ffi::velos_kernels::add(OP, out.ptr, a.ptr, b.ptr, n, out.desc.dtype, stream)?;
            Ok(LaunchInfo::with_variant("velos_add_vec16"))
        }
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (out, a, b, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }

    fn sigmoid_and_mul(
        &self,
        out: TensorMut<'_>,
        gate: TensorRef<'_>,
        x: TensorRef<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "sigmoid_and_mul";
        #[cfg(feature = "velos_kernels")]
        {
            check_operands(
                OP,
                self.device,
                &[
                    Operand { desc: &out.desc, device: out.device },
                    Operand { desc: &gate.desc, device: gate.device },
                    Operand { desc: &x.desc, device: x.device },
                ],
            )?;
            if gate.desc.shape != x.desc.shape || out.desc.shape != gate.desc.shape {
                return Err(KernelError::ShapeMismatch {
                    op: OP,
                    expected: format!("{:?}", &gate.desc.shape.dims[..gate.desc.shape.rank as usize]),
                    actual: format!("{:?}", &x.desc.shape.dims[..x.desc.shape.rank as usize]),
                });
            }
            let n: usize = out.desc.shape.dims[..out.desc.shape.rank as usize]
                .iter()
                .product();
            let stream = raw_stream(OP, lc)?;
            crate::ffi::velos_kernels::sigmoid_and_mul(
                OP, out.ptr, gate.ptr, x.ptr, n, out.desc.dtype, stream,
            )?;
            Ok(LaunchInfo::with_variant("velos_sigmoid_and_mul_vec16"))
        }
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (out, gate, x, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }

    fn silu_and_mul(&self, out: TensorMut<'_>, x: TensorRef<'_>, lc: &LaunchCtx<'_>) -> Result<LaunchInfo> {
        const OP: &str = "silu_and_mul";
        #[cfg(feature = "velos_kernels")]
        {
            check_operands(
                OP,
                self.device,
                &[
                    Operand { desc: &out.desc, device: out.device },
                    Operand { desc: &x.desc, device: x.device },
                ],
            )?;
            let xd = &x.desc.shape.dims[..x.desc.shape.rank as usize];
            let od = &out.desc.shape.dims[..out.desc.shape.rank as usize];
            let ok = !xd.is_empty()
                && xd.len() == od.len()
                && xd[..xd.len() - 1] == od[..od.len() - 1]
                && xd[xd.len() - 1] == 2 * od[od.len() - 1];
            if !ok {
                return Err(KernelError::ShapeMismatch {
                    op: OP,
                    expected: format!("out = x[.., 2d] -> [.., d], x {xd:?}"),
                    actual: format!("{od:?}"),
                });
            }
            let d = od[od.len() - 1];
            let rows: usize = od[..od.len() - 1].iter().product();
            let stream = raw_stream(OP, lc)?;
            crate::ffi::velos_kernels::silu_and_mul(OP, out.ptr, x.ptr, rows, d, out.desc.dtype, stream)?;
            Ok(LaunchInfo::with_variant("velos_silu_and_mul_vec16"))
        }
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (out, x, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }
}
