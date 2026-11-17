//! `Moe` group forwarding methods on [`Executor`].

use super::Executor;
use crate::error::Result;
use crate::memory::Workspace;
use crate::ops::moe::{MoePermuteData, MoeUnpermuteData};
use crate::stream::{LaunchCtx, LaunchInfo};
use crate::tensor::{TensorMut, TensorRef};
use crate::trace::Operand;

impl Executor {
    /// Forwards to
    /// [`MoeOps::moe_topk_softmax`](crate::ops::moe::MoeOps::moe_topk_softmax) on
    /// the bound stream: each token's top-k expert ids and routing weights.
    /// `workspace` is the op's scratch, sized by
    /// [`moe_topk_softmax_workspace_size`](Executor::moe_topk_softmax_workspace_size).
    pub fn moe_topk_softmax(
        &self,
        weights: TensorMut<'_>,
        ids: TensorMut<'_>,
        logits: TensorRef<'_>,
        renormalize: bool,
        workspace: Workspace<'_>,
    ) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "weights", desc: weights.desc },
            Operand { name: "ids", desc: ids.desc },
            Operand { name: "logits", desc: logits.desc },
        ];
        self.intercept("moe_topk_softmax", &operands, || {
            let lc = LaunchCtx { stream: &*self.stream, workspace };
            self.kernels().moe_topk_softmax(weights, ids, logits, renormalize, &lc)
        })
    }

    /// Scratch bytes [`moe_topk_softmax`](Executor::moe_topk_softmax) needs for
    /// `tokens × experts` logits on the bound backend.
    pub fn moe_topk_softmax_workspace_size(&self, tokens: usize, experts: usize) -> usize {
        self.kernels().moe_topk_softmax_workspace_size(tokens, experts)
    }

    /// Forwards to
    /// [`MoeOps::moe_permute`](crate::ops::moe::MoeOps::moe_permute) on the bound
    /// stream: groups the routed slots by expert and gathers their rows.
    /// `workspace` is the op's scratch, sized by
    /// [`moe_permute_workspace_size`](Executor::moe_permute_workspace_size).
    pub fn moe_permute(&self, data: MoePermuteData<'_>, workspace: Workspace<'_>) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "ids", desc: data.ids.desc },
            Operand { name: "expert_offsets", desc: data.expert_offsets.desc },
            Operand { name: "row_tokens", desc: data.row_tokens.desc },
            Operand { name: "slot_rows", desc: data.slot_rows.desc },
        ];
        self.intercept("moe_permute", &operands, || {
            let lc = LaunchCtx { stream: &*self.stream, workspace };
            self.kernels().moe_permute(data, &lc)
        })
    }

    /// Scratch bytes [`moe_permute`](Executor::moe_permute) needs for `tokens × k`
    /// slots over `experts` experts on the bound backend.
    pub fn moe_permute_workspace_size(&self, tokens: usize, k: usize, experts: usize) -> usize {
        self.kernels().moe_permute_workspace_size(tokens, k, experts)
    }

    /// Forwards to
    /// [`MoeOps::moe_unpermute`](crate::ops::moe::MoeOps::moe_unpermute) on the
    /// bound stream: each token's weighted sum of its expert rows plus the shared
    /// term.
    pub fn moe_unpermute(&self, data: MoeUnpermuteData<'_>) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "out", desc: data.out.desc },
            Operand { name: "expert_out", desc: data.expert_out.desc },
            Operand { name: "weights", desc: data.weights.desc },
            Operand { name: "slot_rows", desc: data.slot_rows.desc },
        ];
        self.intercept("moe_unpermute", &operands, || self.kernels().moe_unpermute(data, &self.launch_ctx()))
    }
}
