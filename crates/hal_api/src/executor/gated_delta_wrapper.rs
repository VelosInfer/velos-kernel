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
use crate::error::Result;
use crate::ops::gated_delta::{
    GatedDeltaDecodeData, GatedDeltaPrefillData, GatedDeltaPrefillOpts, GatedDeltaRagged,
    GatedDeltaShape, GatedDeltaState,
};
use crate::stream::LaunchInfo;
use crate::trace::Operand;

impl Executor {
    /// Forwards to
    /// [`GatedDeltaOps::gated_delta_prefill`](crate::ops::gated_delta::GatedDeltaOps::gated_delta_prefill)
    /// on the bound stream: scans the ragged batch, writing an output row per
    /// token and leaving each sequence's final recurrent state in its pool slot.
    pub fn gated_delta_prefill(
        &self,
        shape: &GatedDeltaShape,
        ragged: &GatedDeltaRagged<'_>,
        data: &GatedDeltaPrefillData<'_>,
        state: GatedDeltaState<'_>,
        opts: &GatedDeltaPrefillOpts,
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
            self.kernels()
                .gated_delta_prefill(shape, ragged, data, state, opts, &self.launch_ctx())
        })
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
}
