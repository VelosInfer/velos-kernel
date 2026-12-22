//! `LinearAttention` group forwarding methods on [`Executor`].
//!
//! The gated delta rule has no host-side `prepare` step (unlike
//! [`attention`](crate::ops::attention)) — its scratch is the caller-owned
//! recurrent state pool, which lives across the whole prefill → decode
//! lifetime rather than being derived per launch. So both entry points forward
//! directly, exactly like [`norm`](crate::ops::norm): grab the operand
//! descriptors for the trace line, then hand the operands to the kernel on the
//! bound stream.

use super::Executor;
use crate::dtype::DType;
use crate::error::Result;
use crate::memory::Workspace;
use crate::ops::gated_delta::{
    CausalConv1dData, CausalConv1dOpts, CausalConv1dState, GatedDeltaDecodeData,
    GatedDeltaPrefillData, GatedDeltaPrefillOpts, GatedDeltaRagged, GatedDeltaShape,
    GatedDeltaState, GdnGatingData, PleNgramHashData, PleNgramState,
};
use crate::stream::{LaunchCtx, LaunchInfo};
use crate::trace::Operand;

impl Executor {
    /// Forwards to
    /// [`GatedDeltaOps::gated_delta_prefill`](crate::ops::gated_delta::GatedDeltaOps::gated_delta_prefill)
    /// on the bound stream: scans the ragged batch, writing an output row per
    /// token and leaving each sequence's final recurrent state in its pool slot.
    /// `workspace` is the op's scratch, sized by
    /// [`gated_delta_prefill_workspace_size`](Executor::gated_delta_prefill_workspace_size).
    pub fn gated_delta_prefill(
        &self,
        shape: &GatedDeltaShape,
        ragged: &GatedDeltaRagged<'_>,
        data: &GatedDeltaPrefillData<'_>,
        state: GatedDeltaState<'_>,
        opts: &GatedDeltaPrefillOpts,
        workspace: Workspace<'_>,
    ) -> Result<LaunchInfo> {
        // Descriptors are `Copy`, so pulling them out here borrows nothing from
        // the operands — the closure below is then free to move `state` in.
        let operands = [
            Operand { name: "q", desc: data.q.desc },
            Operand { name: "k", desc: data.k.desc },
            Operand { name: "v", desc: data.v.desc },
            Operand { name: "g", desc: data.g.desc },
            Operand { name: "beta", desc: data.beta.desc },
            Operand { name: "out", desc: data.out.desc },
            Operand { name: "state", desc: state.pool.desc },
        ];
        self.intercept("gated_delta_prefill", &operands, || {
            let lc = LaunchCtx { stream: &*self.stream, workspace };
            self.kernels().gated_delta_prefill(shape, ragged, data, state, opts, &lc)
        })
    }

    /// Scratch bytes [`gated_delta_prefill`](Executor::gated_delta_prefill) can use
    /// for up to `total_tokens` token rows on the bound backend.
    pub fn gated_delta_prefill_workspace_size(
        &self,
        shape: &GatedDeltaShape,
        dtype: DType,
        total_tokens: usize,
    ) -> usize {
        self.kernels().gated_delta_prefill_workspace_size(shape, dtype, total_tokens)
    }

    /// Forwards to
    /// [`GatedDeltaOps::gated_delta_decode`](crate::ops::gated_delta::GatedDeltaOps::gated_delta_decode)
    /// on the bound stream: advances one token per batch row, updating the
    /// pooled state in place and writing one output row each.
    pub fn gated_delta_decode(
        &self,
        shape: &GatedDeltaShape,
        data: &GatedDeltaDecodeData<'_>,
        state: GatedDeltaState<'_>,
    ) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "q", desc: data.q.desc },
            Operand { name: "k", desc: data.k.desc },
            Operand { name: "v", desc: data.v.desc },
            Operand { name: "out", desc: data.out.desc },
            Operand { name: "a", desc: data.a.desc },
            Operand { name: "b", desc: data.b.desc },
            Operand { name: "a_log", desc: data.a_log.desc },
            Operand { name: "dt_bias", desc: data.dt_bias.desc },
            Operand { name: "state", desc: state.pool.desc },
        ];
        self.intercept("gated_delta_decode", &operands, || {
            self.kernels()
                .gated_delta_decode(shape, data, state, &self.launch_ctx())
        })
    }

    /// Forwards to
    /// [`GatedDeltaOps::causal_conv1d`](crate::ops::gated_delta::GatedDeltaOps::causal_conv1d)
    /// on the bound stream: the depthwise causal convolution over the ragged
    /// batch, continuing and updating each sequence's rolling state.
    pub fn causal_conv1d(
        &self,
        ragged: &GatedDeltaRagged<'_>,
        data: &CausalConv1dData<'_>,
        state: CausalConv1dState<'_>,
        opts: &CausalConv1dOpts,
    ) -> Result<LaunchInfo> {
        let mut operands = vec![
            Operand { name: "x", desc: data.x.desc },
            Operand { name: "weight", desc: data.weight.desc },
        ];
        operands.extend(data.out.parts().into_iter().map(|(name, out)| Operand { name, desc: out.desc }));
        operands.push(Operand { name: "state", desc: state.pool.desc });
        self.intercept("causal_conv1d", &operands, || {
            self.kernels()
                .causal_conv1d(ragged, data, state, opts, &self.launch_ctx())
        })
    }

    /// Forwards to
    /// [`GatedDeltaOps::gdn_gating`](crate::ops::gated_delta::GatedDeltaOps::gdn_gating)
    /// on the bound stream: forms prefill's `g` / `beta` from the raw
    /// projections.
    pub fn gdn_gating(&self, data: &GdnGatingData<'_>) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "a", desc: data.a.desc },
            Operand { name: "b", desc: data.b.desc },
            Operand { name: "a_log", desc: data.a_log.desc },
            Operand { name: "dt_bias", desc: data.dt_bias.desc },
            Operand { name: "g", desc: data.g.desc },
            Operand { name: "beta", desc: data.beta.desc },
        ];
        self.intercept("gdn_gating", &operands, || {
            self.kernels().gdn_gating(data, &self.launch_ctx())
        })
    }

    /// Forwards to
    /// [`GatedDeltaOps::ple_ngram_hash`](crate::ops::gated_delta::GatedDeltaOps::ple_ngram_hash)
    /// on the bound stream and workspace.
    pub fn ple_ngram_hash(
        &self,
        ragged: &GatedDeltaRagged<'_>,
        data: &PleNgramHashData<'_>,
        state: PleNgramState<'_>,
    ) -> Result<LaunchInfo> {
        let operands = [
            Operand { name: "token_ids", desc: data.token_ids.desc },
            Operand { name: "layer_multipliers", desc: data.layer_multipliers.desc },
            Operand { name: "head_vocab_sizes", desc: data.head_vocab_sizes.desc },
            Operand { name: "head_offsets", desc: data.head_offsets.desc },
            Operand { name: "out_ids", desc: data.out_ids.desc },
            Operand { name: "state", desc: state.pool.desc },
        ];
        self.intercept("ple_ngram_hash", &operands, || {
            self.kernels()
                .ple_ngram_hash(ragged, data, state, &self.launch_ctx())
        })
    }
}
