//! `Attention` group: CUDA launch sites.
//!
//! Wired to the FlashInfer FFI (`crate::flashinfer`) under the `flashinfer`
//! feature — the paged-prefill full-attention path: bf16, `head_dim == 256`,
//! GQA, causal or non-causal, chunked prefill + paged KV + mixed prefill/decode
//! in one batch. Without the feature (so without the nvcc-compiled artifact
//! linked in) every entry point is an `Unsupported` stub, and
//! `context.rs` correspondingly omits
//! [`OpGroup::Attention`](hal_api::device::OpGroup::Attention) from its
//! capability report.

use hal_api::error::{KernelError, Result};
use hal_api::ops::attention::{
    AttentionOps, AttentionPrepared, PagedPrefillData, PagedPrefillShape, PagedAttnWorkspace,
    PagedAttnWorkspaceSizes, PagedRagged,
};
use hal_api::stream::{LaunchCtx, LaunchInfo};

use super::CudaKernels;
use crate::BACKEND_NAME;

#[cfg(feature = "flashinfer")]
use crate::stream::CudaStreamHandle;

/// Recovers this backend's raw `CUstream` from the launch context, so it can be
/// handed to the FlashInfer FFI.
#[cfg(feature = "flashinfer")]
fn raw_stream(op: &'static str, lc: &LaunchCtx<'_>) -> Result<cudarc::driver::sys::CUstream> {
    lc.stream
        .as_any()
        .downcast_ref::<CudaStreamHandle>()
        .map(CudaStreamHandle::raw)
        .ok_or(KernelError::ForeignHandle {
            op,
            backend: BACKEND_NAME,
        })
}

impl AttentionOps for CudaKernels {
    fn prepare_paged_prefill_workspace_size(
        &self,
        shape: &PagedPrefillShape,
        ragged: &PagedRagged<'_>,
    ) -> Result<PagedAttnWorkspaceSizes> {
        const OP: &str = "prepare_paged_prefill_workspace_size";
        #[cfg(feature = "flashinfer")]
        {
            crate::flashinfer::workspace_size(
                OP,
                shape,
                ragged.qo_indptr_host,
                ragged.kv_page_indptr_host,
            )
        }
        #[cfg(not(feature = "flashinfer"))]
        {
            let _ = (shape, ragged);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }

    fn prepare_paged_prefill(
        &self,
        shape: &PagedPrefillShape,
        ragged: &PagedRagged<'_>,
        ws: PagedAttnWorkspace<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<(Box<dyn AttentionPrepared>, LaunchInfo)> {
        const OP: &str = "prepare_paged_prefill";
        #[cfg(feature = "flashinfer")]
        {
            let stream = raw_stream(OP, lc)?;
            let plan = crate::flashinfer::plan(
                OP,
                shape,
                ragged.qo_indptr_host,
                ragged.kv_page_indptr_host,
                ws,
                stream,
            )?;
            Ok((Box::new(plan), LaunchInfo::default()))
        }
        #[cfg(not(feature = "flashinfer"))]
        {
            let _ = (shape, ragged, ws, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }

    fn paged_prefill(
        &self,
        shape: &PagedPrefillShape,
        ragged: &PagedRagged<'_>,
        data: &PagedPrefillData<'_>,
        prepared: &dyn AttentionPrepared,
        ws: PagedAttnWorkspace<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "paged_prefill";
        #[cfg(feature = "flashinfer")]
        {
            let plan = prepared
                .as_any()
                .downcast_ref::<crate::flashinfer::CudaPrefillPlan>()
                .ok_or(KernelError::ForeignHandle {
                    op: OP,
                    backend: BACKEND_NAME,
                })?;
            let stream = raw_stream(OP, lc)?;
            crate::flashinfer::run(OP, plan, shape, ragged, data, ws, stream)?;
            Ok(LaunchInfo::default())
        }
        #[cfg(not(feature = "flashinfer"))]
        {
            let _ = (shape, ragged, data, prepared, ws, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }
}
