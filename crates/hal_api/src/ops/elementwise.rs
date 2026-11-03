//! `Elementwise` group: element-wise arithmetic and the small fusions worth
//! having.
//!
//! Three fusions have landed: the residual `add` the transformer block needs
//! between sublayers (`hidden = hidden + sublayer(hidden)`), the sigmoid-gated
//! product `sigmoid_and_mul` a gated-attention block applies to its attention
//! output (`attn_out ⊙ σ(gate)`), and the SwiGLU activation `silu_and_mul` a
//! gated MLP applies to its merged gate/up projection. Like [`norm`](crate::ops::norm),
//! variants are selected inside the backend by a cheap type/shape-keyed lookup
//! at launch time (never heuristics), so a new dtype or a wider vector path is
//! one table entry.

use crate::error::Result;
use crate::stream::{LaunchCtx, LaunchInfo};
use crate::tensor::{TensorMut, TensorRef};

/// Element-wise operations.
///
/// Backends that do not implement the group still implement these methods and
/// return [`KernelError::Unsupported`](crate::KernelError::Unsupported);
/// engines rule that out at start-up by checking
/// [`Capabilities::op_groups`](crate::device::Capabilities::op_groups) for
/// [`OpGroup::Elementwise`](crate::device::OpGroup::Elementwise).
pub trait ElementwiseOps {
    /// Element-wise sum `out = a + b` over identically shaped operands (the
    /// residual add).
    ///
    /// # Operands
    ///
    /// - `a`, `b`: same shape and floating dtype;
    /// - `out`: same shape and dtype. May alias either input exactly (same
    ///   pointer, same descriptor) for in-place accumulation — `out = out + b`
    ///   is the common residual form; partial overlap is undefined behaviour.
    ///
    /// The sum is formed in f32 and rounded to the storage dtype at the store,
    /// matching every other narrow-storage op in this crate
    /// (`kernel-api.md` §4.2); a backend that cannot honour that returns
    /// [`UnsupportedConfig`](crate::KernelError::UnsupportedConfig) rather than
    /// accumulate narrower.
    ///
    /// # Semantics
    ///
    /// Enqueues on `lc.stream` and returns; completion is observed through
    /// stream synchronisation. Shape/dtype/device validation errors are
    /// reported eagerly. Needs no workspace. The returned [`LaunchInfo`]
    /// describes what was submitted — which variant ran, if the backend has
    /// several.
    fn add(
        &self,
        out: TensorMut<'_>,
        a: TensorRef<'_>,
        b: TensorRef<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;

    /// Sigmoid-gated product `out = sigmoid(gate) * x` over identically shaped
    /// operands — the output gate a gated-attention block applies to its
    /// attention output (`attn_out ⊙ σ(gate)`, e.g. Qwen3's gated attention).
    ///
    /// # Operands
    ///
    /// - `gate`: the pre-activation gate; `sigmoid` is applied to it;
    /// - `x`: the value being gated (the attention output), same shape and
    ///   floating dtype as `gate`;
    /// - `out`: same shape and dtype. May alias `x` or `gate` exactly (same
    ///   pointer, same descriptor) for in-place gating — element `i` is read
    ///   before it is written; partial overlap is undefined behaviour.
    ///
    /// `sigmoid` and the product are formed in f32 and rounded to the storage
    /// dtype only at the store, matching every other narrow-storage op in this
    /// crate (`kernel-api.md` §4.2); a backend that cannot honour that returns
    /// [`UnsupportedConfig`](crate::KernelError::UnsupportedConfig).
    ///
    /// # Semantics
    ///
    /// Enqueues on `lc.stream` and returns; completion is observed through
    /// stream synchronisation. Shape/dtype/device validation errors are
    /// reported eagerly. Needs no workspace. The returned [`LaunchInfo`]
    /// describes what was submitted — which variant ran, if the backend has
    /// several.
    fn sigmoid_and_mul(
        &self,
        out: TensorMut<'_>,
        gate: TensorRef<'_>,
        x: TensorRef<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;

    /// SwiGLU activation over a merged gate/up projection:
    /// `out[r, j] = silu(x[r, j]) * x[r, d + j]` with `silu(g) = g * sigmoid(g)`
    /// — the activation a gated MLP applies between its `gate_up_proj` and
    /// `down_proj` (vLLM's `silu_and_mul`).
    ///
    /// # Operands
    ///
    /// - `x`: contiguous `[.., 2d]`, floating dtype. The first `d` columns of
    ///   each row are the gate, the last `d` the up projection;
    /// - `out`: contiguous `[.., d]`, same leading dims and dtype as `x`. Must
    ///   not overlap `x`.
    ///
    /// `silu` and the product are formed in f32 and rounded to the storage
    /// dtype only at the store (`kernel-api.md` §4.2); a backend that cannot
    /// honour that returns
    /// [`UnsupportedConfig`](crate::KernelError::UnsupportedConfig).
    ///
    /// # Semantics
    ///
    /// Enqueues on `lc.stream` and returns; completion is observed through
    /// stream synchronisation. Shape/dtype/device validation errors are
    /// reported eagerly. Needs no workspace.
    fn silu_and_mul(
        &self,
        out: TensorMut<'_>,
        x: TensorRef<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;
}
