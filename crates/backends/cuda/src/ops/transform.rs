//! `Transform` group: CUDA launch sites for `materialize` and `cast`.
//!
//! Wired to our own hand-written `velos_materialize`
//! (`crate::ffi::velos_kernels::materialize`) under the `velos_kernels` feature
//! — the numerical twin of the CPU reference: one thread per output element,
//! decoding a linear output index into a strided `src` gather. Like its CPU
//! sibling this op is the one place that **accepts a strided operand**, so it
//! does *not* route through [`check_operands`](super::check_operands)
//! (contiguous-only) — it runs its own validation, matching the CPU oracle so
//! the two backends reject the same inputs identically. Without the feature (so
//! without the nvcc-compiled archive linked in) the entry point is an
//! `Unsupported` stub, and `context.rs` correspondingly omits
//! [`OpGroup::Transform`](hal_api::device::OpGroup::Transform) from its capabilities.

use hal_api::error::{KernelError, Result};
use hal_api::ops::transform::TransformOps;
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::{TensorMut, TensorRef};

use super::CudaKernels;
// Only the Unsupported stub arm names the backend; under `velos_kernels` the
// launch site returns through the FFI, so this would be a dead import there.
#[cfg(not(feature = "velos_kernels"))]
use crate::BACKEND_NAME;

#[cfg(feature = "velos_kernels")]
use hal_api::dtype::DType;
#[cfg(feature = "velos_kernels")]
use hal_api::shape::{Layout, Strides};
#[cfg(feature = "velos_kernels")]
use super::raw_stream;

impl TransformOps for CudaKernels {
    fn materialize(
        &self,
        out: TensorMut<'_>,
        src: TensorRef<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "materialize";
        #[cfg(feature = "velos_kernels")]
        {
            // Own validation — this op deliberately accepts a strided `src`, so
            // it does NOT route through `check_operands` (contiguous-only).
            if out.device != self.device {
                return Err(KernelError::DeviceMismatch { op: OP, expected: self.device, actual: out.device });
            }
            if src.device != self.device {
                return Err(KernelError::DeviceMismatch { op: OP, expected: self.device, actual: src.device });
            }
            // Moves elements only; a dtype difference is a mismatch, never a cast.
            if out.desc.dtype != src.desc.dtype {
                return Err(KernelError::DTypeMismatch {
                    op: OP,
                    expected: src.desc.dtype,
                    actual: out.desc.dtype,
                });
            }
            // A strided `out` is the reserved scatter form — not yet implemented.
            if out.desc.layout != Layout::Contiguous {
                return Err(KernelError::UnsupportedConfig {
                    op: OP,
                    detail: "materialize requires a contiguous `out` (strided out is reserved for scatter)".into(),
                });
            }
            if out.desc.shape != src.desc.shape {
                return Err(KernelError::ShapeMismatch {
                    op: OP,
                    expected: format!("{:?}", &src.desc.shape.dims[..src.desc.shape.rank as usize]),
                    actual: format!("{:?}", &out.desc.shape.dims[..out.desc.shape.rank as usize]),
                });
            }

            let rank = src.desc.shape.rank as usize;
            // `src` strides made explicit: row-major for a contiguous source,
            // otherwise the given strides (whose rank must match the shape).
            let src_strides = match src.desc.layout {
                Layout::Contiguous => Strides::row_major(&src.desc.shape),
                Layout::Strided(s) => {
                    if s.rank != src.desc.shape.rank {
                        return Err(KernelError::InvalidArgument {
                            op: OP,
                            detail: format!("src strides rank {} != shape rank {rank}", s.rank),
                        });
                    }
                    s
                }
            };

            let dims: Vec<i64> = src.desc.shape.dims[..rank].iter().map(|&d| d as i64).collect();
            let strides: Vec<i64> = src_strides.strides[..rank].iter().map(|&s| s as i64).collect();
            let n: usize = src.desc.shape.dims[..rank].iter().product();
            let stream = raw_stream(OP, lc)?;
            crate::ffi::velos_kernels::materialize(
                OP, out.ptr, src.ptr, &dims, &strides, n, src.desc.dtype, stream,
            )?;
            Ok(LaunchInfo::with_variant("velos_materialize"))
        }
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (out, src, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }

    fn cast(
        &self,
        out: TensorMut<'_>,
        src: TensorRef<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "cast";
        #[cfg(feature = "velos_kernels")]
        {
            // Own validation — `check_operands` demands a single shared dtype.
            if out.device != self.device {
                return Err(KernelError::DeviceMismatch { op: OP, expected: self.device, actual: out.device });
            }
            if src.device != self.device {
                return Err(KernelError::DeviceMismatch { op: OP, expected: self.device, actual: src.device });
            }
            if out.desc.layout != Layout::Contiguous || src.desc.layout != Layout::Contiguous {
                return Err(KernelError::UnsupportedConfig {
                    op: OP,
                    detail: "cast requires contiguous operands".into(),
                });
            }
            if out.desc.shape != src.desc.shape {
                return Err(KernelError::ShapeMismatch {
                    op: OP,
                    expected: format!("{:?}", &src.desc.shape.dims[..src.desc.shape.rank as usize]),
                    actual: format!("{:?}", &out.desc.shape.dims[..out.desc.shape.rank as usize]),
                });
            }
            let n: usize = src.desc.shape.dims[..src.desc.shape.rank as usize].iter().product();
            let stream = raw_stream(OP, lc)?;
            crate::ffi::velos_kernels::cast(
                OP, out.ptr, out.desc.dtype, src.ptr, src.desc.dtype, n, stream,
            )?;
            Ok(LaunchInfo::with_variant("velos_cast"))
        }
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (out, src, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }

    fn embedding(
        &self,
        out: TensorMut<'_>,
        table: TensorRef<'_>,
        ids: TensorRef<'_>,
        vocab_start: u32,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "embedding";
        #[cfg(feature = "velos_kernels")]
        {
            let d = hal_api::ops::transform::check_embedding(OP, self.device, &out, &table, &ids)?;
            let stream = raw_stream(OP, lc)?;
            crate::ffi::velos_kernels::embedding_gather(
                OP, out.ptr, table.ptr, ids.ptr, d.rows, d.row_bytes, d.tokens, vocab_start,
                table.desc.dtype, stream,
            )?;
            Ok(LaunchInfo::with_variant("velos_embedding"))
        }
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (out, table, ids, vocab_start, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }

    fn paged_kv_append(
        &self,
        append: hal_api::ops::transform::PagedKvAppend<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "paged_kv_append";
        #[cfg(feature = "velos_kernels")]
        {
            let (tokens, row) = hal_api::ops::transform::check_paged_kv_append(OP, self.device, &append)?;
            let stream = raw_stream(OP, lc)?;
            crate::ffi::velos_kernels::paged_kv_append(OP, &append, tokens, row, stream)?;
            Ok(LaunchInfo::with_variant("velos_paged_kv_append"))
        }
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (append, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }

    fn embedding_fp8(
        &self,
        out: TensorMut<'_>,
        table: TensorRef<'_>,
        scale: TensorRef<'_>,
        ids: TensorRef<'_>,
        vocab_start: u32,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "embedding_fp8";
        #[cfg(feature = "velos_kernels")]
        {
            let d = hal_api::ops::transform::check_embedding_fp8(
                OP, self.device, &out, &table, &scale, &ids,
            )?;
            let scale_is_bf16 = scale.desc.dtype == DType::Bf16;
            let stream = raw_stream(OP, lc)?;
            crate::ffi::velos_kernels::embedding_fp8(
                OP,
                out.ptr,
                table.ptr,
                scale.ptr,
                scale_is_bf16,
                ids.ptr,
                d.rows,
                d.width,
                d.tokens,
                vocab_start,
                out.desc.dtype,
                stream,
            )?;
            Ok(LaunchInfo::with_variant("velos_embedding_fp8"))
        }
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (out, table, scale, ids, vocab_start, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }
}
