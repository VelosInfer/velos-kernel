//! `Position` group: rotary position embeddings (RoPE) and other positional
//! transforms.
//!
//! Only the language-only 1D RoPE lands first: standard per-token rotary applied
//! to the query and key projections. Multimodal M-RoPE (3-way t/h/w position
//! sectioning) degenerates to exactly this when every position component equals
//! the linear text position, which is the text-only regime — so the 1D op is the
//! foundation the sectioned variant would later build on, not a throwaway.
//!
//! Like every group, selection between same-semantics implementations is a cheap
//! type/shape-keyed lookup inside the backend (see [`variant`](crate::variant)),
//! never a heuristic.

use crate::error::Result;
use crate::stream::{LaunchCtx, LaunchInfo};
use crate::tensor::{TensorMut, TensorRef};

/// Immutable configuration for one [`rope`](PositionOps::rope) launch.
///
/// Bundled into a struct rather than spread across the call so the operand list
/// stays the tensors alone; every field is a compile-time-stable scalar the
/// backend forwards to its kernel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopeParams {
    /// Number of leading `head_dim` lanes that are rotated (partial rotary).
    /// The remaining `head_dim - rotary_dim` lanes are copied through
    /// unchanged. `rotary_dim == head_dim` is full rotary. Must be even and
    /// `<= head_dim`.
    pub rotary_dim: usize,
    /// Base of the frequency schedule (`rope_theta`, e.g. `1e7`):
    /// `inv_freq[i] = theta^(-2i / rotary_dim)`.
    pub rope_theta: f32,
    /// Linear position scaling (`rope_scale`); positions are divided by it
    /// before the rotation. `1.0` = no scaling.
    pub rope_scale: f32,
    /// Lane layout of the rotated block. `false` = **NeoX** ("rotate-half":
    /// lane `i` pairs with lane `i + rotary_dim/2`), the layout Llama / Qwen use.
    /// `true` = **GPT-J interleaved** (lane `2i` pairs with lane `2i + 1`).
    pub interleave: bool,
}

/// Positional-transform operations.
///
/// Backends that do not implement the group still implement these methods and
/// return [`KernelError::Unsupported`](crate::KernelError::Unsupported); engines
/// rule that out at start-up by checking
/// [`Capabilities::op_groups`](crate::device::Capabilities::op_groups) for
/// [`OpGroup::Position`](crate::device::OpGroup::Position).
pub trait PositionOps {
    /// In-place-capable rotary position embedding over the query and key
    /// projections of a flat token stream, rotating both in one launch (Q and K
    /// always share the position schedule, so a backend fuses them).
    ///
    /// # Operands
    ///
    /// - `q` / `q_out`: `[num_tokens, num_qo_heads, head_dim]`, floating dtype;
    /// - `k` / `k_out`: `[num_tokens, num_kv_heads, head_dim]`, same dtype and
    ///   `head_dim` as `q`;
    /// - `pos_ids`: `[num_tokens]`, **`i32`** — the absolute position of each
    ///   token (for language-only decode this is the running text position).
    ///
    /// `q_out` may alias `q` exactly (same pointer and descriptor) for in-place
    /// operation, and likewise `k_out`/`k`; partial overlap is undefined
    /// behaviour. All floating operands must be contiguous and on the same
    /// device; `pos_ids` is the sole non-float operand and is exempt from the
    /// shared-dtype check.
    ///
    /// # Semantics
    ///
    /// For each token `t` at position `p = pos_ids[t] / rope_scale`, each head
    /// vector's first [`rotary_dim`](RopeParams::rotary_dim) lanes are rotated by
    /// the standard RoPE angles `p · theta^(-2i / rotary_dim)` in the layout
    /// [`interleave`](RopeParams::interleave) selects; the remaining lanes are
    /// copied unchanged. Angles and the rotation accumulate in f32 regardless of
    /// storage dtype (`kernel-api.md` §4.2).
    ///
    /// Enqueues on `lc.stream` and returns; shape/dtype/device validation errors
    /// are reported eagerly. Needs no workspace. The returned [`LaunchInfo`]
    /// reports which variant ran.
    fn rope(
        &self,
        q_out: TensorMut<'_>,
        k_out: TensorMut<'_>,
        q: TensorRef<'_>,
        k: TensorRef<'_>,
        pos_ids: TensorRef<'_>,
        params: RopeParams,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;

    /// In-place-capable rotary position embedding over a single `[T, H, D]`
    /// tensor, using the exact same rotary math as [`rope`](PositionOps::rope).
    ///
    /// # Operands
    ///
    /// - `input` / `out`: contiguous `[T, H, D]`, floating dtype (`F32`, `F16`,
    ///   or `Bf16`). Exact in-place aliasing (`out == input`) is allowed;
    ///   partial overlap is undefined behaviour;
    /// - `pos_ids`: contiguous `[T]`, `I32`.
    fn rope_single(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        pos_ids: TensorRef<'_>,
        params: RopeParams,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;
}
