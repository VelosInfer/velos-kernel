//! `Attention` group: not implemented by the reference backend.
//!
//! Paged attention is a GPU-shaped operation — a host scheduler feeding a
//! massively parallel kernel — with no useful scalar oracle, so the CPU backend
//! declines the whole group. `context.rs` correspondingly omits
//! [`OpGroup::Attention`](hal_api::device::OpGroup::Attention) from its
//! capability report, and the engine never reaches these methods.

use hal_api::error::{KernelError, Result};
use hal_api::ops::attention::{
    AttentionOps, AttentionPrepared, PagedPrefillData, PagedPrefillShape, PagedPrefillWorkspace,
    PagedPrefillWorkspaceSizes, PagedRagged,
};
use hal_api::stream::{LaunchCtx, LaunchInfo};

use super::CpuKernels;
use crate::BACKEND_NAME;

impl AttentionOps for CpuKernels {
    fn prepare_paged_prefill_workspace_size(
        &self,
        _shape: &PagedPrefillShape,
        _ragged: &PagedRagged<'_>,
    ) -> Result<PagedPrefillWorkspaceSizes> {
        Err(KernelError::Unsupported {
            op: "prepare_paged_prefill_workspace_size",
            backend: BACKEND_NAME,
        })
    }

    fn prepare_paged_prefill(
        &self,
        _shape: &PagedPrefillShape,
        _ragged: &PagedRagged<'_>,
        _ws: PagedPrefillWorkspace<'_>,
        _lc: &LaunchCtx<'_>,
    ) -> Result<Box<dyn AttentionPrepared>> {
        Err(KernelError::Unsupported {
            op: "prepare_paged_prefill",
            backend: BACKEND_NAME,
        })
    }

    fn paged_prefill(
        &self,
        _shape: &PagedPrefillShape,
        _ragged: &PagedRagged<'_>,
        _data: &PagedPrefillData<'_>,
        _prepared: &dyn AttentionPrepared,
        _ws: PagedPrefillWorkspace<'_>,
        _lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        Err(KernelError::Unsupported {
            op: "paged_prefill",
            backend: BACKEND_NAME,
        })
    }
}
