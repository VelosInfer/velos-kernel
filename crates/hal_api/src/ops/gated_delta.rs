//! `LinearAttention` group: the gated delta rule (Gated DeltaNet), the
//! linear-attention layer used by the 30 non-full-attention blocks of the
//! target Qwen3.5-MoE model.
//!
//! # What the op computes
//!
//! Unlike softmax attention, a gated-delta layer carries a small **recurrent
//! state** — one `V×K` matrix per (sequence, head) — and folds each token into
//! it with a gated delta-rule update, then reads the output back out of the
//! updated state. For one token, with decay `α` and write strength `β`:
//!
//! ```text
//!   S ← α · S                       (gated decay of the running state)
//!   u ← v − S · k                   (prediction error against the decayed state)
//!   S ← S + β · (u ⊗ k)             (rank-1 delta write)
//!   o ← S · q                       (readout)
//! ```
//!
//! where `S` is `[V, K]` (value-major, key innermost — see [`GatedDeltaState`]),
//! `S · k` is the length-`V` matrix–vector product `∑_k S[v,k]·k[k]`, and
//! `u ⊗ k` is the outer product `S[v,k] += β·u[v]·k[k]`. This is a plain scalar
//! recurrence, which is exactly why the CPU backend implements it for real (an
//! exact oracle) where it declines softmax [`attention`](crate::ops::attention).
//!
//! # Two entry points, one recurrence
//!
//! - [`GatedDeltaOps::gated_delta_prefill`] scans whole (ragged) sequences,
//!   emitting an output for every token and leaving each sequence's **final
//!   state** in the state pool. This is the prompt / chunked-prefill path.
//! - [`GatedDeltaOps::gated_delta_decode`] advances one token per batch row,
//!   updating the pooled state **in place** and emitting one output row. This is
//!   the autoregressive-decode path.
//!
//! Both drive the identical per-token kernel; they differ only in how they
//! iterate (ragged scan vs. one step per row) and in where the gates come from.
//!
//! # Gate convention: precomputed vs. raw
//!
//! The two paths take the gates at different stages, matching where the work is
//! cheapest to fuse in each regime:
//!
//! - **prefill** takes `g` (the decay `α`, already exponentiated) and `beta`
//!   (`β`, already in `[0,1]`) precomputed per token per head;
//! - **decode** takes the *raw* projections and forms the gates in-kernel:
//!   `α = exp(−exp(A_log) · softplus(a + dt_bias))` and `β = sigmoid(b)`.
//!
//! See [`GatedDeltaDecodeData`] for the raw-projection operands.
//!
//! # Head grouping (GQA / GVA)
//!
//! Query, key and value can each have a different head count. The number of
//! **state heads** — one recurrent state and one output row per — is
//! `HV = max(num_q_heads, num_v_heads)` ([`GatedDeltaShape::num_state_heads`]).
//! Each state head `h` reads its `q`/`k`/`v` from source head
//! `h / (HV / num_x_heads)`, so a smaller head count is shared across a
//! contiguous group of state heads. This covers grouped-query attention
//! (`num_q_heads > num_k_heads == num_v_heads`) and grouped-value attention
//! (`num_v_heads > num_q_heads == num_k_heads`) with one rule; every head count
//! must divide `HV`.
//!
//! # State pool
//!
//! The recurrent states live in an **engine-owned pool**
//! `[pool_size, HV, V, K]` addressed by an `int32` slot index per sequence /
//! row ([`GatedDeltaState`]). Prefill writes the final state into its slot;
//! decode read-modify-writes it. Keeping the states in one caller-owned pool
//! (rather than returning fresh buffers) is what lets the engine bind a slot to
//! a request for its lifetime and hand prefill and decode the same storage with
//! no repack — prefill's `final_state` and decode's working state are the same
//! `[HV, V, K]` slab.
//!
//! # Companion ops
//!
//! A gated-delta layer needs two more per-token steps around the recurrence,
//! which live in this group too because only linear-attention layers use them:
//!
//! - [`GatedDeltaOps::causal_conv1d`]: the short depthwise causal convolution
//!   over the packed `q|k|v` projection, with its own rolling state pool
//!   ([`CausalConv1dState`]) so chunked prefill and decode continue it;
//! - [`GatedDeltaOps::gdn_gating`]: forms prefill's `g` / `beta` from the raw
//!   projections — the same formulas decode applies in-kernel.

use crate::dtype::DType;
use crate::error::Result;
use crate::stream::{LaunchCtx, LaunchInfo};
use crate::tensor::{DevicePtr, TensorMut, TensorRef};

/// Static shape of a gated-delta batch, shared by prefill and decode.
///
/// Carries the head counts and per-head dimensions only; the ragged token
/// structure (prefill) or batch size (decode) comes from the operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GatedDeltaShape {
    /// Query attention heads.
    pub num_q_heads: u32,
    /// Key attention heads. Must divide `HV` (see [`Self::num_state_heads`]).
    pub num_k_heads: u32,
    /// Value attention heads. Must divide `HV`.
    pub num_v_heads: u32,
    /// Per-head key/query dimension `K`.
    pub head_k_dim: u32,
    /// Per-head value dimension `V`.
    pub head_v_dim: u32,
}

impl GatedDeltaShape {
    /// Number of recurrent-state (output) heads, `HV = max(num_q, num_v)`.
    ///
    /// One state matrix and one output row exist per state head; `q`, `k` and
    /// `v` heads are broadcast up to it by the grouping rule in the
    /// [module docs](self).
    pub const fn num_state_heads(&self) -> u32 {
        if self.num_q_heads > self.num_v_heads {
            self.num_q_heads
        } else {
            self.num_v_heads
        }
    }
}

/// The ragged token structure of one prefill batch.
///
/// Carries both the **host** copy of `cu_seqlens` (a backend that scans on the
/// host walks the sequence boundaries from it) and its **device** pointer (for
/// backends that dereference it on-device), matching how
/// [`PagedRagged`](crate::ops::attention::PagedRagged) supplies both forms. The
/// engine builds and copies the array anyway, so offering both is free.
pub struct GatedDeltaRagged<'a> {
    /// `[num_sequences + 1]` prefix-sum of per-sequence token counts, host copy.
    /// `cu_seqlens_host[i]..cu_seqlens_host[i+1]` are sequence `i`'s token rows.
    pub cu_seqlens_host: &'a [i32],
    /// `[num_sequences + 1]` prefix-sum, device buffer of `i32`.
    pub cu_seqlens: DevicePtr,
    /// Number of sequences in the batch.
    pub num_sequences: u32,
    /// Total token rows, i.e. `cu_seqlens_host[num_sequences]`.
    pub total_tokens: u32,
}

/// The slot index of a **padding** row: it names no state slab. A row carrying it
/// reads and writes no state: a decode row's output is zeros, a convolution or
/// prefill sequence starts from zeros and keeps nothing (a prefill sequence's
/// output is unspecified). A caller that pads a batch to a fixed size (a CUDA
/// graph's bucket) aims its padding rows here, instead of reserving a state slab
/// per padding row.
pub const PAD_STATE_SLOT: i32 = -1;

/// The recurrent-state pool and the per-sequence / per-row slot indices into
/// it, shared by prefill and decode.
///
/// The pool is `[pool_size, HV, V, K]` and always `f32` in this reference
/// contract (an accelerator may store it narrower). Slot `state_indices[i]`
/// selects the `[HV, V, K]` slab sequence / row `i` reads and writes. Each slab
/// is value-major, key innermost: state element `(h, v, k)` sits at
/// `((slot·HV + h)·V + v)·K + k`.
pub struct GatedDeltaState<'a> {
    /// State pool `[pool_size, HV, V, K]`, `f32`. Read (decode, or prefill with
    /// [`GatedDeltaPrefillOpts::use_initial_state`]) and written in place.
    pub pool: TensorMut<'a>,
    /// `[num_sequences]` (prefill) or `[batch]` (decode) slot indices, device
    /// buffer of `i32`. A decode row may be [`PAD_STATE_SLOT`].
    pub state_indices: DevicePtr,
    /// Host copy of the same slot indices; a host-scanning backend indexes the
    /// pool through it.
    pub state_indices_host: &'a [i32],
    /// Number of `[HV, V, K]` slabs in the pool, for bounds validation.
    pub pool_size: u32,
}

/// Device operands for one [`GatedDeltaOps::gated_delta_prefill`] call.
///
/// Token rows are packed across all sequences (`T = total_tokens`) and sliced
/// by [`GatedDeltaRagged::cu_seqlens`]. `q`/`k`/`v`/`out` share one floating
/// dtype; `g`/`beta` are `f32`.
pub struct GatedDeltaPrefillData<'a> {
    /// Query `[T, num_q_heads, K]`.
    pub q: TensorRef<'a>,
    /// Key `[T, num_k_heads, K]`.
    pub k: TensorRef<'a>,
    /// Value `[T, num_v_heads, V]`.
    pub v: TensorRef<'a>,
    /// Decay gate `α`, `[T, HV]`, `f32`, already exponentiated into `(0, 1]`.
    pub g: TensorRef<'a>,
    /// Write strength `β`, `[T, HV]`, `f32`, already in `[0, 1]`.
    pub beta: TensorRef<'a>,
    /// Output `[T, HV, V]`, same dtype as `q`.
    pub out: TensorMut<'a>,
}

/// Optional knobs for [`GatedDeltaOps::gated_delta_prefill`].
///
/// Constructed via [`Default`] plus field updates so new options are not a
/// breaking change (`docs/design/exec-layer.md` §3.6).
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct GatedDeltaPrefillOpts {
    /// Seed each sequence's scan from the state already in its pool slot
    /// (chunked-prefill continuation) instead of from zero. When `false` the
    /// prior slot contents are ignored and overwritten.
    pub use_initial_state: bool,
    /// An upper bound on the length of any sequence, which the launch is sized
    /// for instead of the batch's actual longest. A backend that sizes its grid
    /// by the longest sequence otherwise bakes that host-side maximum into the
    /// launch, so a launch recorded in a graph goes stale when the lengths change.
    /// With a bound that depends only on the batch's shape (for example
    /// `total_tokens`), the same launch serves every split of those tokens into
    /// sequences. Must be at least the longest sequence, or the call is rejected.
    /// `None` sizes for the actual longest.
    pub max_seq_len_bound: Option<u32>,
}

/// Device operands for one [`GatedDeltaOps::gated_delta_decode`] call, one token
/// per batch row.
///
/// `q`/`k`/`v`/`out` share one floating dtype. The raw gate projections `a`/`b`
/// share a dtype that is either `f32` or that same activation dtype — the
/// latter is what a model's gate projections emit, so they need no cast before
/// the launch (as with [`GdnGatingData`]). `A_log`/`dt_bias` are `f32`. The
/// gates are formed in-kernel, in f32 (see the [module docs](self)):
/// `α = exp(−exp(A_log) · softplus(a + dt_bias))`, `β = sigmoid(b)`.
pub struct GatedDeltaDecodeData<'a> {
    /// Query `[batch, num_q_heads, K]`.
    pub q: TensorRef<'a>,
    /// Key `[batch, num_k_heads, K]`.
    pub k: TensorRef<'a>,
    /// Value `[batch, num_v_heads, V]`.
    pub v: TensorRef<'a>,
    /// Output `[batch, HV, V]`, same dtype as `q`.
    pub out: TensorMut<'a>,
    /// Raw decay projection `a`, `[batch, HV]`, `f32` or `q`'s dtype. May be a
    /// row-strided window ([`TensorDesc::row_stride`](crate::tensor::TensorDesc::row_stride)),
    /// such as the `a` columns of a fused `b|a` projection.
    pub a: TensorRef<'a>,
    /// Raw write-strength projection `b`, `[batch, HV]`, same dtype as `a`; may be
    /// row-strided, with a stride of its own.
    pub b: TensorRef<'a>,
    /// Per-head log-decay parameter `A_log`, `[HV]`, `f32`.
    pub a_log: TensorRef<'a>,
    /// Per-head decay-timestep bias, `[HV]`, `f32`.
    pub dt_bias: TensorRef<'a>,
}

/// Device operands for one [`GatedDeltaOps::causal_conv1d`] call.
///
/// Token rows are packed across sequences exactly as for prefill
/// (`T = total_tokens`, sliced by [`GatedDeltaRagged::cu_seqlens`]); decode is
/// the special case of one token per sequence. `x`, `weight`, `out` and the
/// state pool share one floating dtype.
pub struct CausalConv1dData<'a> {
    /// Input `[T, C]` — the packed `q|k|v` projection. May be a *row-strided*
    /// window of a wider matrix ([`TensorDesc::row_stride`](crate::tensor::TensorDesc::row_stride)):
    /// the `q|k|v` columns of a fused projection's output need no repack.
    pub x: TensorRef<'a>,
    /// Depthwise filter `[C, W]` (the checkpoint's `[C, 1, W]` with the unit
    /// axis dropped); tap `W − 1` multiplies the current token.
    pub weight: TensorRef<'a>,
    /// Where the `[T, C]` result goes. Must not overlap `x`: the window reads
    /// earlier rows of `x` after their output rows would have been written.
    pub out: CausalConv1dOut<'a>,
}

/// The destination of one [`GatedDeltaOps::causal_conv1d`] result.
pub enum CausalConv1dOut<'a> {
    /// One contiguous `[T, C]` tensor.
    Packed(TensorMut<'a>),
    /// The `C` channels cut, in order, into three tensors that are each
    /// contiguous: `q` `[T, C_q]`, `k` `[T, C_k]` and `v` `[T, C_v]`, with
    /// `C_q + C_k + C_v = C`. A gated-delta layer splits the convolved `q|k|v`
    /// into its three operands anyway; writing them apart from the start leaves no
    /// repack of a strided slice between this op and the scan.
    Split {
        /// The first `C_q` channels, `[T, C_q]`.
        q: TensorMut<'a>,
        /// The next `C_k` channels, `[T, C_k]`.
        k: TensorMut<'a>,
        /// The remaining `C_v` channels, `[T, C_v]`.
        v: TensorMut<'a>,
    },
}

impl<'a> From<TensorMut<'a>> for CausalConv1dOut<'a> {
    fn from(out: TensorMut<'a>) -> Self {
        Self::Packed(out)
    }
}

impl CausalConv1dOut<'_> {
    /// The destination tensors' descriptors with the names they go by in
    /// diagnostics and traces: `out`, or `out_q` / `out_k` / `out_v`.
    pub fn parts(&self) -> Vec<(&'static str, &TensorMut<'_>)> {
        match self {
            Self::Packed(out) => vec![("out", out)],
            Self::Split { q, k, v } => vec![("out_q", q), ("out_k", k), ("out_v", v)],
        }
    }
}

/// The rolling convolution-state pool and the per-sequence slot indices into
/// it.
///
/// With dilation `d = opts.dilation`, the pool is
/// `[pool_size, C, (W − 1) * d]` in the operands' dtype (reducing to
/// `[pool_size, C, W − 1]` when `d == 1`): slot `state_indices[i]` holds, per
/// channel, the last `(W − 1) * d` inputs of sequence `i`, oldest first.
pub struct CausalConv1dState<'a> {
    /// State pool `[pool_size, C, (W − 1) * dilation]`, read and written in place.
    pub pool: TensorMut<'a>,
    /// `[num_sequences]` slot indices, device buffer of `i32`. A sequence may be
    /// [`PAD_STATE_SLOT`]: it starts from zeros and keeps nothing.
    pub state_indices: DevicePtr,
    /// Host copy of the same slot indices.
    pub state_indices_host: &'a [i32],
    /// Number of `[C, (W − 1) * dilation]` slabs in the pool, for bounds validation.
    pub pool_size: u32,
}

/// Optional knobs for [`GatedDeltaOps::causal_conv1d`]; see
/// [`GatedDeltaPrefillOpts`] for the construction convention.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct CausalConv1dOpts {
    /// Take each sequence's left context from its pool slot (continuation)
    /// instead of zeros. When `false` the prior slot contents are ignored.
    pub use_initial_state: bool,
    /// Apply SiLU to the convolution output, as the gated-delta layer does.
    pub silu: bool,
    /// An upper bound on any sequence's length, with the meaning and the rules of
    /// [`GatedDeltaPrefillOpts::max_seq_len_bound`].
    pub max_seq_len_bound: Option<u32>,
    /// Dilation factor between adjacent filter taps (`>= 1`). The rolling state
    /// length per channel is `(width - 1) * dilation`.
    pub dilation: usize,
}

impl Default for CausalConv1dOpts {
    fn default() -> Self {
        Self {
            use_initial_state: false,
            silu: false,
            max_seq_len_bound: None,
            dilation: 1,
        }
    }
}

/// Device operands for one [`GatedDeltaOps::ple_ngram_hash`] call.
pub struct PleNgramHashData<'a> {
    /// Packed input token ids, contiguous `[total_tokens]` of `I32`.
    pub token_ids: TensorRef<'a>,
    /// Per-position hash multipliers, contiguous `[ngram_size]` of `I64`.
    pub layer_multipliers: TensorRef<'a>,
    /// Per-head prime moduli, contiguous `[ngram_heads]` of `I64` (`> 0`).
    pub head_vocab_sizes: TensorRef<'a>,
    /// Per-head additive embedding offsets, contiguous `[ngram_heads]` of `I64`.
    pub head_offsets: TensorRef<'a>,
    /// Output hashed embedding row ids, contiguous `[total_tokens, ngram_heads]` of `I32`.
    pub out_ids: TensorMut<'a>,
    /// End-of-sequence token id treated as a history barrier.
    pub eos_token_id: i32,
    /// Maximum n-gram length (`>= 2`, e.g. `3` in Qwen4).
    pub ngram_size: usize,
    /// Number of hash heads per n-gram order (`>= 1`, e.g. `8` in Qwen4).
    pub heads_per_ngram: usize,
}

/// Rolling context-state pool for [`GatedDeltaOps::ple_ngram_hash`].
///
/// Each pool entry stores the previous `ngram_size - 1` tokens encoded as
/// `0 => eos_token_id` and `v > 0 => v - 1`, so zero-cleared pages decode to
/// `[eos_token_id, ...]`.
pub struct PleNgramState<'a> {
    /// State pool `[pool_size, ngram_size - 1]` of `I32`.
    pub pool: TensorMut<'a>,
    /// `[num_sequences]` slot indices, device buffer of `I32`. A sequence may be
    /// [`PAD_STATE_SLOT`], which skips state read/write and zeroes its outputs.
    pub state_indices: DevicePtr,
    /// Host copy of the same slot indices.
    pub state_indices_host: &'a [i32],
    /// Number of rows in `pool`, for bounds validation.
    pub pool_size: u32,
}

/// Device operands for one [`GatedDeltaOps::gdn_gating`] call.
pub struct GdnGatingData<'a> {
    /// Raw decay projection `a`, `[T, HV]`, floating dtype. May be a row-strided
    /// window ([`TensorDesc::row_stride`](crate::tensor::TensorDesc::row_stride)).
    pub a: TensorRef<'a>,
    /// Raw write-strength projection `b`, `[T, HV]`, same dtype as `a`; may be
    /// row-strided, with a stride of its own.
    pub b: TensorRef<'a>,
    /// Per-head log-decay parameter `A_log`, `[HV]`, `f32`.
    pub a_log: TensorRef<'a>,
    /// Per-head decay-timestep bias, `[HV]`, `f32`.
    pub dt_bias: TensorRef<'a>,
    /// Decay gate `α` out, `[T, HV]`, `f32` — prefill's `g`.
    pub g: TensorMut<'a>,
    /// Write strength `β` out, `[T, HV]`, `f32` — prefill's `beta`.
    pub beta: TensorMut<'a>,
}

/// Gated delta-rule (linear-attention) operations.
///
/// Backends that do not implement the group still implement these methods and
/// return [`KernelError::Unsupported`](crate::KernelError::Unsupported);
/// engines rule that out at start-up by checking
/// [`Capabilities::op_groups`](crate::device::Capabilities::op_groups) for
/// [`OpGroup::LinearAttention`](crate::device::OpGroup::LinearAttention).
pub trait GatedDeltaOps {
    /// Scans whole ragged sequences: writes an output row per token and leaves
    /// each sequence's final recurrent state in its pool slot.
    ///
    /// Sequence `i` covers token rows
    /// `ragged.cu_seqlens_host[i]..[i+1]` and uses pool slot
    /// `state.state_indices_host[i]`. With
    /// [`GatedDeltaPrefillOpts::use_initial_state`] the scan continues from that
    /// slot's current contents; otherwise it starts from zero. Enqueues on
    /// `lc.stream` and returns once submitted; argument-validation errors are
    /// reported eagerly.
    ///
    /// Scratch for the intermediates of the chunk-parallel path comes from
    /// `lc.workspace`, at least
    /// [`gated_delta_prefill_workspace_size`](GatedDeltaOps::gated_delta_prefill_workspace_size)
    /// bytes; a smaller one makes the backend use its serial scan instead.
    fn gated_delta_prefill(
        &self,
        shape: &GatedDeltaShape,
        ragged: &GatedDeltaRagged<'_>,
        data: &GatedDeltaPrefillData<'_>,
        state: GatedDeltaState<'_>,
        opts: &GatedDeltaPrefillOpts,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;

    /// Bytes of `lc.workspace` that [`gated_delta_prefill`](GatedDeltaOps::gated_delta_prefill)
    /// can use for a launch of up to `total_tokens` token rows of operands in
    /// `dtype`. It depends only on those, never on how the rows split into
    /// sequences, so a sizing pass at the largest batch covers every smaller one.
    fn gated_delta_prefill_workspace_size(
        &self,
        shape: &GatedDeltaShape,
        dtype: DType,
        total_tokens: usize,
    ) -> usize {
        let _ = (shape, dtype, total_tokens);
        0
    }

    /// Advances one token per batch row, updating the pooled state in place and
    /// writing one output row each.
    ///
    /// Batch row `j` (there are `data.q.desc.shape.dims[0]` of them) uses pool
    /// slot `state.state_indices_host[j]`, forms its gates from the raw
    /// projections, folds its token into the state, and reads the output back.
    /// Enqueues on `lc.stream` and returns once submitted; argument-validation
    /// errors are reported eagerly.
    fn gated_delta_decode(
        &self,
        shape: &GatedDeltaShape,
        data: &GatedDeltaDecodeData<'_>,
        state: GatedDeltaState<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;

    /// Depthwise causal 1-D convolution over ragged sequences, continuing each
    /// sequence from its rolling state:
    /// `out[t, c] = act(∑_{j<W} weight[c, j] · x'[t − (W−1) + j, c])`, where
    /// `x'` is the sequence's inputs preceded by its `W − 1` state columns
    /// (zeros without [`CausalConv1dOpts::use_initial_state`]) and `act` is
    /// SiLU with [`CausalConv1dOpts::silu`], identity otherwise.
    ///
    /// Sequence `i` covers token rows `ragged.cu_seqlens_host[i]..[i+1]` and
    /// uses slot `state.state_indices_host[i]`, which on return holds its last
    /// `W − 1` inputs. A zero-length sequence leaves its slot as it was (or
    /// zeroed, without `use_initial_state`). Accumulates in f32 and rounds
    /// once at the store. Enqueues on `lc.stream`; argument-validation errors
    /// are reported eagerly. Needs no workspace.
    fn causal_conv1d(
        &self,
        ragged: &GatedDeltaRagged<'_>,
        data: &CausalConv1dData<'_>,
        state: CausalConv1dState<'_>,
        opts: &CausalConv1dOpts,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;

    /// Forms prefill's gates from the raw projections, element-wise per token
    /// and head: `g = exp(−exp(A_log) · softplus(a + dt_bias))`,
    /// `beta = sigmoid(b)` — exactly what
    /// [`gated_delta_decode`](GatedDeltaOps::gated_delta_decode) computes
    /// in-kernel, so prefill and decode see the same gates. Computed in f32.
    /// Enqueues on `lc.stream`; argument-validation errors are reported
    /// eagerly. Needs no workspace.
    fn gdn_gating(&self, data: &GdnGatingData<'_>, lc: &LaunchCtx<'_>) -> Result<LaunchInfo>;

    /// Computes EOS-ignoring n-gram embedding row indices for Qwen4 PLE layers
    /// over ragged sequences, updating each sequence's rolling token context.
    ///
    /// Sequences with [`PAD_STATE_SLOT`] skip state read/write and fill their
    /// `out_ids` rows with `0`. Pool entries encode `0 => eos_token_id` and
    /// `v > 0 => v - 1`, so zero-cleared pages decode to `[eos_token_id, ...]`.
    fn ple_ngram_hash(
        &self,
        ragged: &GatedDeltaRagged<'_>,
        data: &PleNgramHashData<'_>,
        state: PleNgramState<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;
}
