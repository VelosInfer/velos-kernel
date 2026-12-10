//! `Attention` group: CUDA launch sites.
//!
//! Wired to the FlashInfer FFI (`crate::ffi::flashinfer`) under the `flashinfer`
//! feature — the paged-prefill full-attention path: bf16, `head_dim == 256`,
//! GQA, causal or non-causal, chunked prefill + paged KV + mixed prefill/decode
//! in one batch. Without the feature (so without the nvcc-compiled artifact
//! linked in) every entry point is an `Unsupported` stub, and
//! `context.rs` correspondingly omits
//! [`OpGroup::Attention`](hal_api::device::OpGroup::Attention) from its
//! capability report.

use hal_api::error::{KernelError, Result};
use hal_api::ops::attention::{
    AttentionOps, AttentionPrepared, PagedPrefillData, PagedPrefillLimits, PagedPrefillShape, PagedAttnWorkspace,
    PagedAttnWorkspaceSizes, PagedRagged,
};
use hal_api::stream::{LaunchCtx, LaunchInfo};

use super::CudaKernels;
use crate::BACKEND_NAME;

#[cfg(feature = "flashinfer")]
use super::raw_stream;

#[cfg(feature = "flashinfer")]
fn partition_sms(lc: &LaunchCtx<'_>) -> i32 {
    lc.stream.as_any().downcast_ref::<crate::stream::CudaStreamHandle>()
        .and_then(crate::stream::CudaStreamHandle::green)
        .map_or(0, |green| green.units as i32)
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
            crate::ffi::flashinfer::workspace_size(
                OP,
                shape,
                ragged.qo_indptr_host,
                ragged.kv_page_indptr_host,
                ragged.kv_last_page_len_host.len() == shape.batch_size as usize,
                self.hopper_graph,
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

    fn paged_prefill_workspace_bound(&self, limits: &PagedPrefillLimits) -> Result<PagedAttnWorkspaceSizes> {
        const OP: &str = "paged_prefill_workspace_bound";
        #[cfg(feature = "flashinfer")]
        {
            crate::ffi::flashinfer::workspace_bound(OP, limits, self.compute_units, self.hopper_graph)
        }
        #[cfg(not(feature = "flashinfer"))]
        {
            let _ = limits;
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
            let plan = crate::ffi::flashinfer::plan(
                OP,
                shape,
                ragged.qo_indptr_host,
                ragged.kv_page_indptr_host,
                ragged.kv_last_page_len_host,
                ws,
                stream,
                self.hopper_graph,
                partition_sms(lc),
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
                .downcast_ref::<crate::ffi::flashinfer::CudaPrefillPlan>()
                .ok_or(KernelError::ForeignHandle {
                    op: OP,
                    backend: BACKEND_NAME,
                })?;
            let stream = raw_stream(OP, lc)?;
            crate::ffi::flashinfer::run(OP, plan, shape, ragged, data, ws, stream, partition_sms(lc))?;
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
