//! `Moe` group: CUDA launch sites for vLLM's (v0.27.1) expert pipeline: the
//! router top-k, the slot permutation with its activation gather and the
//! unpermute. The expert GEMM between them is
//! [`grouped_gemm`](hal_api::ops::matmul::MatmulOps::grouped_gemm) (bf16/f16,
//! CUTLASS) or [`quant_grouped_gemm`](hal_api::ops::matmul::MatmulOps::quant_grouped_gemm)
//! (FP8, DeepGEMM), both in the `Matmul` group.
//!
//! The top-k is vLLM's `topk_softmax` kernel (`csrc/vllm_topk_softmax.cu`), the
//! permutation, gather and unpermute are `csrc/moe.cu`, all in the
//! `velos_kernels` archive. Every entry point runs the contract checks shared
//! with the CPU reference (`hal_api::ops::moe::validation`) first, so both
//! backends reject the same operands. Without its feature an entry point is an
//! `Unsupported` stub, and `context.rs` advertises
//! [`OpGroup::Moe`](hal_api::device::OpGroup::Moe) only when both the
//! `velos_kernels` and `cutlass_moe` archives are linked, so a bf16/f16 layer
//! never finds its expert GEMM missing.

use hal_api::error::{KernelError, Result};
use hal_api::ops::moe::{MoeOps, MoePermuteData, MoeUnpermuteData};
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::{TensorMut, TensorRef};

use super::CudaKernels;
#[cfg(not(feature = "velos_kernels"))]
use crate::BACKEND_NAME;
#[cfg(feature = "velos_kernels")]
use super::raw_stream;
#[cfg(feature = "velos_kernels")]
use crate::ffi::velos_kernels::{self as ffi, aligned16, MoePermutePtrs, MoeUnpermutePtrs};
#[cfg(feature = "velos_kernels")]
use hal_api::ops::moe::validation as check;

/// `WorkspaceTooSmall` unless `lc.workspace` holds `required` bytes.
#[cfg(any(feature = "velos_kernels", feature = "cutlass_moe"))]
pub(super) fn workspace(op: &'static str, lc: &LaunchCtx<'_>, required: usize) -> Result<()> {
    if lc.workspace.size < required {
        return Err(KernelError::WorkspaceTooSmall { op, required, provided: lc.workspace.size });
    }
    Ok(())
}

impl MoeOps for CudaKernels {
    fn moe_topk_softmax(
        &self,
        weights: TensorMut<'_>,
        ids: TensorMut<'_>,
        logits: TensorRef<'_>,
        renormalize: bool,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "moe_topk_softmax";
        #[cfg(feature = "velos_kernels")]
        {
            let dims = check::topk_softmax(
                self.device,
                (&weights.desc, weights.device),
                (&ids.desc, ids.device),
                (&logits.desc, logits.device),
            )?;
            workspace(OP, lc, ffi::moe_topk_softmax_workspace_size(dims.0, dims.1))?;
            let stream = raw_stream(OP, lc)?;
            let ws = (lc.workspace.ptr, lc.workspace.size);
            ffi::moe_topk_softmax(OP, weights.ptr, ids.ptr, logits.ptr, logits.desc.dtype, dims, renormalize, ws, stream)?;
            Ok(LaunchInfo::with_variant("vllm_topk_softmax"))
        }
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (weights, ids, logits, renormalize, lc);
            Err(KernelError::Unsupported { op: OP, backend: BACKEND_NAME })
        }
    }

    fn moe_topk_softmax_workspace_size(&self, tokens: usize, experts: usize) -> usize {
        #[cfg(feature = "velos_kernels")]
        return ffi::moe_topk_softmax_workspace_size(tokens, experts);
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (tokens, experts);
            0
        }
    }
    fn moe_permute_workspace_size(&self, tokens: usize, k: usize, experts: usize) -> usize {
        #[cfg(feature = "velos_kernels")]
        return ffi::moe_permute_workspace_size(tokens, k, experts);
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (tokens, k, experts);
            0
        }
    }

    fn moe_permute(&self, data: MoePermuteData<'_>, lc: &LaunchCtx<'_>) -> Result<LaunchInfo> {
        const OP: &str = "moe_permute";
        #[cfg(feature = "velos_kernels")]
        {
            let d = check::permute(self.device, &data)?;
            workspace(OP, lc, ffi::moe_permute_workspace_size(d.tokens, d.k, d.experts))?;
            let stream = raw_stream(OP, lc)?;
            let p = MoePermutePtrs {
                ids: data.ids.ptr,
                token_mask: data.token_mask.as_ref().map(|m| m.ptr),
                offsets: data.expert_offsets.ptr,
                row_tokens: data.row_tokens.ptr,
                row_experts: data.row_experts.as_ref().map(|r| r.ptr),
                slot_rows: data.slot_rows.ptr,
            };
            // A small batch with 16-byte rows (a decode step) sorts and gathers in one launch.
            if let (Some((out, x)), Some(hidden)) = (&data.gather, d.hidden) {
                let row_bytes = hidden * x.desc.dtype.size_bytes();
                let vec = row_bytes % 16 == 0 && aligned16(out.ptr) && aligned16(x.ptr);
                if vec && ffi::permute_gather_small_fits(d.tokens * d.k, d.experts, d.rows, data.layout.align) {
                    ffi::moe_permute_gather_small(OP, &p, (out.ptr, x.ptr), (d.tokens, d.k, d.experts, d.rows), row_bytes, stream)?;
                    return Ok(LaunchInfo::with_variant("velos_moe_permute_gather_fused"));
                }
            }
            ffi::moe_permute(OP, &p, (d.tokens, d.k, d.experts, d.rows), data.layout.align, (lc.workspace.ptr, lc.workspace.size), stream)?;
            if let (Some((out, x)), Some(hidden)) = (&data.gather, d.hidden) {
                let row_bytes = hidden * x.desc.dtype.size_bytes();
                let vec = row_bytes % 16 == 0 && aligned16(out.ptr) && aligned16(x.ptr);
                ffi::moe_gather(OP, out.ptr, x.ptr, data.row_tokens.ptr, (d.rows, d.tokens), row_bytes, vec, stream)?;
            }
            Ok(LaunchInfo::with_variant(if data.gather.is_some() { "velos_moe_permute_gather" } else { "velos_moe_permute" }))
        }
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (data, lc);
            Err(KernelError::Unsupported { op: OP, backend: BACKEND_NAME })
        }
    }

    fn moe_unpermute(&self, data: MoeUnpermuteData<'_>, lc: &LaunchCtx<'_>) -> Result<LaunchInfo> {
        const OP: &str = "moe_unpermute";
        #[cfg(feature = "velos_kernels")]
        {
            let dims = check::unpermute(self.device, &data)?;
            let dtype = data.out.desc.dtype;
            let p = MoeUnpermutePtrs {
                out: data.out.ptr,
                expert_out: data.expert_out.ptr,
                weights: data.weights.ptr,
                slot_rows: data.slot_rows.ptr,
                shared: data.shared.map(|s| s.ptr),
                gate: data.shared_gate.map(|g| g.ptr),
                residual: data.residual.map(|r| r.ptr),
            };
            // 16-byte rows: `hidden` a whole number of vectors, every row base aligned.
            let vec = (dims.2 * dtype.size_bytes()) % 16 == 0
                && [p.out, p.expert_out].into_iter().chain(p.shared).chain(p.residual).all(aligned16);
            let stream = raw_stream(OP, lc)?;
            ffi::moe_unpermute(OP, &p, dims, vec, dtype, stream)?;
            Ok(LaunchInfo::with_variant(if vec { "velos_moe_unpermute_vec16" } else { "velos_moe_unpermute_scalar" }))
        }
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (data, lc);
            Err(KernelError::Unsupported { op: OP, backend: BACKEND_NAME })
        }
    }
}
