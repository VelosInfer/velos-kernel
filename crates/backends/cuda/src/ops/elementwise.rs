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

    fn scaled_silu(
        &self,
        out: TensorMut<'_>,
        x: TensorRef<'_>,
        scale: f32,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "scaled_silu";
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
            if out.desc.shape != x.desc.shape {
                return Err(KernelError::ShapeMismatch {
                    op: OP,
                    expected: format!("{:?}", &x.desc.shape.dims[..x.desc.shape.rank as usize]),
                    actual: format!("{:?}", &out.desc.shape.dims[..out.desc.shape.rank as usize]),
                });
            }
            let n: usize = out.desc.shape.dims[..out.desc.shape.rank as usize].iter().product();
            let stream = raw_stream(OP, lc)?;
            crate::ffi::velos_kernels::scaled_silu(OP, out.ptr, x.ptr, n, scale, out.desc.dtype, stream)?;
            Ok(LaunchInfo::with_variant("velos_scaled_silu"))
        }
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (out, x, scale, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }

    fn hc_widen(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        hc_count: usize,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "hc_widen";
        #[cfg(feature = "velos_kernels")]
        {
            check_operands(
                OP,
                self.device,
                &[
                    Operand { desc: &out.desc, device: out.device },
                    Operand { desc: &input.desc, device: input.device },
                ],
            )?;
            if hc_count == 0 {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: "hc_count must be >= 1".into(),
                });
            }
            let id = &input.desc.shape.dims[..input.desc.shape.rank as usize];
            let od = &out.desc.shape.dims[..out.desc.shape.rank as usize];
            let expected_ch = id.get(1).copied().and_then(|h| h.checked_mul(hc_count));
            if id.len() != 2 || od.len() != 2 || od[0] != id[0] || expected_ch != Some(od[1]) {
                return Err(KernelError::ShapeMismatch {
                    op: OP,
                    expected: format!("input [T, H], out [T, {hc_count}*H]"),
                    actual: format!("input {id:?}, out {od:?}"),
                });
            }
            let (tokens, hidden) = (id[0], id[1]);
            if tokens > 0 && hidden > 0 && out.ptr.base == input.ptr.base && out.ptr.byte_offset == input.ptr.byte_offset {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: "hc_widen output must not alias input".into(),
                });
            }
            let stream = raw_stream(OP, lc)?;
            crate::ffi::velos_kernels::hc_widen(
                OP, out.ptr, input.ptr, tokens, hc_count, hidden, out.desc.dtype, stream,
            )?;
            Ok(LaunchInfo::with_variant("velos_hc_widen"))
        }
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (out, input, hc_count, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }

    fn hc_mix_reduce(
        &self,
        out: TensorMut<'_>,
        normed: TensorRef<'_>,
        mix_logits: TensorRef<'_>,
        hc_count: usize,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "hc_mix_reduce";
        #[cfg(feature = "velos_kernels")]
        {
            check_operands(
                OP,
                self.device,
                &[
                    Operand { desc: &out.desc, device: out.device },
                    Operand { desc: &normed.desc, device: normed.device },
                    Operand { desc: &mix_logits.desc, device: mix_logits.device },
                ],
            )?;
            if hc_count == 0 {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: "hc_count must be >= 1".into(),
                });
            }
            let nd = &normed.desc.shape.dims[..normed.desc.shape.rank as usize];
            let md = &mix_logits.desc.shape.dims[..mix_logits.desc.shape.rank as usize];
            let od = &out.desc.shape.dims[..out.desc.shape.rank as usize];
            let expected_ch = od.get(1).copied().and_then(|h| h.checked_mul(hc_count));
            if nd.len() != 2 || md != nd || od.len() != 2 || od[0] != nd[0] || expected_ch != Some(nd[1]) {
                return Err(KernelError::ShapeMismatch {
                    op: OP,
                    expected: format!("normed/mix_logits [T, {hc_count}*H], out [T, H]"),
                    actual: format!("normed {nd:?}, mix_logits {md:?}, out {od:?}"),
                });
            }
            let (tokens, hidden) = (od[0], od[1]);
            if tokens > 0
                && hidden > 0
                && [normed.ptr, mix_logits.ptr]
                    .iter()
                    .any(|p| p.base == out.ptr.base && p.byte_offset == out.ptr.byte_offset)
            {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: "hc_mix_reduce output must not alias inputs".into(),
                });
            }
            let stream = raw_stream(OP, lc)?;
            crate::ffi::velos_kernels::hc_mix_reduce(
                OP, out.ptr, normed.ptr, mix_logits.ptr, tokens, hc_count, hidden, out.desc.dtype, stream,
            )?;
            Ok(LaunchInfo::with_variant("velos_hc_mix_reduce"))
        }
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (out, normed, mix_logits, hc_count, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }

    fn hc_combine(
        &self,
        out: TensorMut<'_>,
        residual: TensorRef<'_>,
        branch_out: TensorRef<'_>,
        inject_logits: TensorRef<'_>,
        hc_count: usize,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "hc_combine";
        #[cfg(feature = "velos_kernels")]
        {
            check_operands(
                OP,
                self.device,
                &[
                    Operand { desc: &out.desc, device: out.device },
                    Operand { desc: &residual.desc, device: residual.device },
                    Operand { desc: &branch_out.desc, device: branch_out.device },
                    Operand { desc: &inject_logits.desc, device: inject_logits.device },
                ],
            )?;
            if hc_count == 0 {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: "hc_count must be >= 1".into(),
                });
            }
            let rd = &residual.desc.shape.dims[..residual.desc.shape.rank as usize];
            let bd = &branch_out.desc.shape.dims[..branch_out.desc.shape.rank as usize];
            let jd = &inject_logits.desc.shape.dims[..inject_logits.desc.shape.rank as usize];
            let od = &out.desc.shape.dims[..out.desc.shape.rank as usize];
            let expected_ch = bd.get(1).copied().and_then(|h| h.checked_mul(hc_count));
            if rd.len() != 2
                || od != rd
                || bd.len() != 2
                || bd[0] != rd[0]
                || expected_ch != Some(rd[1])
                || jd.len() != 2
                || jd[0] != rd[0]
                || jd[1] != hc_count
            {
                return Err(KernelError::ShapeMismatch {
                    op: OP,
                    expected: format!(
                        "residual/out [T, {hc_count}*H], branch_out [T, H], inject_logits [T, {hc_count}]"
                    ),
                    actual: format!("residual {rd:?}, out {od:?}, branch_out {bd:?}, inject_logits {jd:?}"),
                });
            }
            let (tokens, hidden) = (bd[0], bd[1]);
            let stream = raw_stream(OP, lc)?;
            crate::ffi::velos_kernels::hc_combine(
                OP,
                out.ptr,
                residual.ptr,
                branch_out.ptr,
                inject_logits.ptr,
                tokens,
                hc_count,
                hidden,
                out.desc.dtype,
                stream,
            )?;
            Ok(LaunchInfo::with_variant("velos_hc_combine"))
        }
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (out, residual, branch_out, inject_logits, hc_count, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }

    fn ple_gate_mul(
        &self,
        out: TensorMut<'_>,
        key_normed: TensorRef<'_>,
        query_normed: TensorRef<'_>,
        value: TensorRef<'_>,
        hc_count: usize,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "ple_gate_mul";
        #[cfg(feature = "velos_kernels")]
        {
            check_operands(
                OP,
                self.device,
                &[
                    Operand { desc: &out.desc, device: out.device },
                    Operand { desc: &key_normed.desc, device: key_normed.device },
                    Operand { desc: &query_normed.desc, device: query_normed.device },
                    Operand { desc: &value.desc, device: value.device },
                ],
            )?;
            if hc_count == 0 {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: "hc_count must be >= 1".into(),
                });
            }
            let kd = &key_normed.desc.shape.dims[..key_normed.desc.shape.rank as usize];
            let qd = &query_normed.desc.shape.dims[..query_normed.desc.shape.rank as usize];
            let vd = &value.desc.shape.dims[..value.desc.shape.rank as usize];
            let od = &out.desc.shape.dims[..out.desc.shape.rank as usize];
            let expected_ch = vd.get(1).copied().and_then(|h| h.checked_mul(hc_count));
            if kd.len() != 2
                || qd != kd
                || od != kd
                || vd.len() != 2
                || vd[0] != kd[0]
                || vd[1] == 0
                || expected_ch != Some(kd[1])
            {
                return Err(KernelError::ShapeMismatch {
                    op: OP,
                    expected: format!(
                        "key_normed/query_normed/out [T, {hc_count}*H], value [T, H] with H >= 1"
                    ),
                    actual: format!("key {kd:?}, query {qd:?}, value {vd:?}, out {od:?}"),
                });
            }
            let (tokens, hidden) = (vd[0], vd[1]);
            let stream = raw_stream(OP, lc)?;
            crate::ffi::velos_kernels::ple_gate_mul(
                OP,
                out.ptr,
                key_normed.ptr,
                query_normed.ptr,
                value.ptr,
                tokens,
                hc_count,
                hidden,
                out.desc.dtype,
                stream,
            )?;
            Ok(LaunchInfo::with_variant("velos_ple_gate_mul"))
        }
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (out, key_normed, query_normed, value, hc_count, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }
}
