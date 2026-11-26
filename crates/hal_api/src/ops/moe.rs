//! `Moe` group: the device half of a sparse mixture-of-experts layer, laid out
//! after vLLM's (v0.27.1) expert pipelines on Hopper.
//!
//! A sparse MoE layer routes each of its `T` tokens to `K` of `E` experts. Every
//! `(token, k)` pair is a **slot** (`s = t·K + k`, `P = T·K` of them). The
//! **permuted order** holds expert 0's slots, then expert 1's, … (ascending slot
//! order within an expert), each expert's rows starting at a multiple of the
//! [`MoeLayout`]'s alignment. Two expert pipelines are built from these ops:
//!
//! - **bf16 / f16 experts**, vLLM's CUTLASS MoE flow (`run_cutlass_moe_fp8`, here
//!   with 16-bit operands): [`moe_topk_softmax`](MoeOps::moe_topk_softmax) →
//!   [`moe_permute`](MoeOps::moe_permute) with [`MoeLayout::TIGHT`], gathering the
//!   activations → [`grouped_gemm`](crate::ops::matmul::MatmulOps::grouped_gemm)
//!   with [`GroupedForm::Offsets`](crate::ops::matmul::GroupedForm::Offsets)
//!   (gate_up) → `silu_and_mul` → `grouped_gemm` (down) →
//!   [`moe_unpermute`](MoeOps::moe_unpermute);
//! - **FP8 experts**, vLLM's DeepGEMM flow (`DeepGemmExperts`):
//!   `moe_topk_softmax` → `moe_permute` with [`MoeLayout::DEEPGEMM`] (128-row
//!   segments plus the row → expert map) → `quantize` → the contiguous
//!   [`quant_grouped_gemm`](crate::ops::matmul::MatmulOps::quant_grouped_gemm) →
//!   `silu_and_mul` → `quantize` → `quant_grouped_gemm` → `moe_unpermute`.
//!
//! No op reads routing data back to the host, and every buffer is sized by `T`,
//! `K`, `E` and the layout alone ([`MoeLayout::capacity`]), so a sizing dry run
//! allocates what the real pass does and the launch sequence is fixed for a
//! batch shape.

use crate::error::Result;
use crate::stream::{LaunchCtx, LaunchInfo};
use crate::tensor::{TensorMut, TensorRef};

/// Where [`moe_permute`](MoeOps::moe_permute) puts each expert's rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeLayout {
    /// Every expert's segment starts at a multiple of `align` rows; the rows
    /// between an expert's last slot and the next segment are padding.
    pub align: usize,
}

impl MoeLayout {
    /// Experts back to back with no padding: the grouped GEMM's input.
    pub const TIGHT: Self = Self { align: 1 };
    /// DeepGEMM's M-contiguous layout: 128-row aligned segments (vLLM's
    /// `get_mk_alignment_for_contiguous_layout`).
    pub const DEEPGEMM: Self = Self { align: 128 };

    /// Rows a permuted buffer needs for `slots` slots over `experts` experts,
    /// whatever the routing: vLLM's `moe_align_block_size` bound, the smaller of
    /// `slots + experts·(align − 1)` and `slots·align`, rounded up to whole
    /// `align` blocks.
    pub fn capacity(self, slots: usize, experts: usize) -> usize {
        let a = self.align.max(1);
        (slots + experts * (a - 1)).min(slots * a).div_ceil(a) * a
    }
}
/// Device operands for one [`MoeOps::moe_permute`] call. `R`, the row count of
/// the permuted buffers, is at least the [`MoeLayout::capacity`] of `T·K` slots.
pub struct MoePermuteData<'a> {
    /// Each token's experts `[T, K]`, `i32`, as
    /// [`moe_topk_softmax`](MoeOps::moe_topk_softmax) writes them. An id outside
    /// `0..E` drops its slot: it gets no row and its `slot_rows` entry is `-1`.
    pub ids: TensorRef<'a>,
    /// Segment alignment of the permuted order.
    pub layout: MoeLayout,
    /// `[E + 1]`, `i32` (its length sets `E`): expert `e`'s segment starts at
    /// `expert_offsets[e]`, a multiple of `layout.align`, and holds its slots in
    /// ascending slot order; `expert_offsets[E]` is the end of the last segment.
    /// Under [`MoeLayout::TIGHT`] the segments tile `0..expert_offsets[E]`, so
    /// `expert_offsets[e + 1] − expert_offsets[e]` is expert `e`'s slot count.
    pub expert_offsets: TensorMut<'a>,
    /// `[R]`, `i32`: the token each permuted row reads, `-1` for padding and for
    /// the unused rows past `expert_offsets[E]`.
    pub row_tokens: TensorMut<'a>,
    /// Optional `[R]`, `i32`: the expert each permuted row belongs to, `-1`
    /// wherever `row_tokens` is `-1`: the `m_indices` of the contiguous
    /// [`GroupedForm`](crate::ops::matmul::GroupedForm).
    pub row_experts: Option<TensorMut<'a>>,
    /// `[T, K]`, `i32`: the permuted row of each slot, `-1` for a dropped slot.
    pub slot_rows: TensorMut<'a>,
    /// Optional activation gather `(permuted [R, H], x [T, H])`, one floating
    /// dtype: `permuted[p] = x[row_tokens[p]]`, zero where `row_tokens[p] < 0`.
    pub gather: Option<(TensorMut<'a>, TensorRef<'a>)>,
    /// Optional `[T]`, `i32`: which tokens are real. A token whose entry is negative is
    /// padding (the convention of
    /// [`PAD_STATE_SLOT`](crate::ops::gated_delta::PAD_STATE_SLOT), so a batch's state-slot
    /// table can be passed as it is): all of its slots are dropped as if `ids` held an id
    /// outside `0..E`, so it reads no expert and takes no row. A batch padded to a fixed
    /// size (a CUDA graph's bucket) uses this to keep its padding rows from making the
    /// experts read more weights.
    pub token_mask: Option<TensorRef<'a>>,
}

/// Device operands for one [`MoeOps::moe_unpermute`] call.
///
/// `out`, `expert_out` and the optional shared terms share one floating dtype;
/// `weights` is `f32` and `slot_rows` `i32`.
pub struct MoeUnpermuteData<'a> {
    /// Output `[T, H]`.
    pub out: TensorMut<'a>,
    /// Expert outputs in permuted order, `[R, H]`.
    pub expert_out: TensorRef<'a>,
    /// Routing weights `[T, K]`, `f32` (as
    /// [`moe_topk_softmax`](MoeOps::moe_topk_softmax) writes them).
    pub weights: TensorRef<'a>,
    /// Permuted row of each slot `[T, K]`, `i32` (as
    /// [`moe_permute`](MoeOps::moe_permute) writes it). A negative row is a
    /// dropped slot and contributes nothing.
    pub slot_rows: TensorRef<'a>,
    /// A shared expert's output `[T, H]`, added after the routed sum.
    pub shared: Option<TensorRef<'a>>,
    /// Pre-activation gate on [`shared`](Self::shared), `[T, 1]`. Requires
    /// `shared`.
    pub shared_gate: Option<TensorRef<'a>>,
    /// A residual `[T, H]` added last: `out[t] = round(residual[t] + v)`, where `v` is
    /// what `out[t]` would hold without it. A decoder layer passes its input here to
    /// skip a separate add kernel; the rounding is that of the add it replaces.
    pub residual: Option<TensorRef<'a>>,
}
/// Mixture-of-experts operations.
///
/// Backends that do not implement the group still implement these methods and
/// return [`KernelError::Unsupported`](crate::KernelError::Unsupported);
/// engines rule that out at start-up by checking
/// [`Capabilities::op_groups`](crate::device::Capabilities::op_groups) for
/// [`OpGroup::Moe`](crate::device::OpGroup::Moe).
///
/// All of them enqueue on `lc.stream` and return; completion is observed through
/// stream synchronisation. Shape/dtype/device/layout validation errors are
/// reported eagerly. Every operand is contiguous.
pub trait MoeOps {
    /// Router top-k, vLLM's `topk_softmax`: per token row of `logits`,
    /// `p = softmax(logits[t, :])` in f32, non-finite probabilities taken as
    /// `0`, then `K` passes that each pick the largest remaining `p` (ties to the
    /// lower expert index), so `ids[t, :]` come in descending `p`.
    /// `weights[t, k] = p[ids[t, k]]`, divided by their sum over `k` when
    /// `renormalize` is set and that sum is positive.
    ///
    /// Scratch comes from `lc.workspace`, at least
    /// [`moe_topk_softmax_workspace_size`](MoeOps::moe_topk_softmax_workspace_size)
    /// bytes.
    ///
    /// # Operands
    ///
    /// - `logits`: `[T, E]`, floating dtype;
    /// - `weights`: `[T, K]`, `f32`, `1 <= K <= E`;
    /// - `ids`: `[T, K]`, `i32`.
    fn moe_topk_softmax(
        &self,
        weights: TensorMut<'_>,
        ids: TensorMut<'_>,
        logits: TensorRef<'_>,
        renormalize: bool,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;

    /// Bytes of `lc.workspace` that [`moe_topk_softmax`](MoeOps::moe_topk_softmax)
    /// needs for `tokens × experts` logits.
    fn moe_topk_softmax_workspace_size(&self, tokens: usize, experts: usize) -> usize {
        let _ = (tokens, experts);
        0
    }

    /// Groups the `P = T·K` slots by expert into the permuted order of
    /// `data.layout` and, when asked, gathers the activation rows into it:
    /// vLLM's `moe_permute` (CUTLASS flow) and `deepgemm_moe_permute` (DeepGEMM
    /// flow). See [`MoePermuteData`] for what each output holds.
    ///
    /// Scratch comes from `lc.workspace`, at least
    /// [`moe_permute_workspace_size`](MoeOps::moe_permute_workspace_size) bytes.
    fn moe_permute(&self, data: MoePermuteData<'_>, lc: &LaunchCtx<'_>) -> Result<LaunchInfo>;

    /// Bytes of `lc.workspace` that [`moe_permute`](MoeOps::moe_permute) needs for
    /// `tokens × k` slots over `experts` experts.
    fn moe_permute_workspace_size(&self, tokens: usize, k: usize, experts: usize) -> usize {
        let _ = (tokens, k, experts);
        0
    }

    /// Unpermute and reduce, vLLM's `moe_unpermute` followed by its shared-expert
    /// add. Per token `t`, the routed term
    /// `r = Σₖ weights[t, k] · expert_out[slot_rows[t, k]]` is summed in f32 over
    /// `k` in order and rounded to the storage dtype; dropped slots (negative
    /// row) are skipped. A shared expert follows the roundings of vLLM's
    /// `sigmoid(gate) * shared` and `shared + routed`: `g = round(sigmoid(gate[t]))`,
    /// `s = round(g · shared[t])` (`s = shared[t]` without a gate), then
    /// `out[t] = round(r + s)`; without one, `out[t] = r`. See
    /// [`MoeUnpermuteData`] for the operands; `out` must not overlap any input.
    fn moe_unpermute(&self, data: MoeUnpermuteData<'_>, lc: &LaunchCtx<'_>) -> Result<LaunchInfo>;
}
/// The operand checks every backend runs before enqueuing, shared so a caller
/// sees one contract whichever backend answers. Each returns the extents the
/// launch needs. Whether a floating dtype is *supported* is left to the backend.
pub mod validation {
    use crate::device::DeviceId;
    use crate::dtype::DType;
    use crate::error::{KernelError, Result};
    use crate::tensor::TensorDesc;

    use super::{MoePermuteData, MoeUnpermuteData};

    /// Extents of a [`moe_permute`](super::MoeOps::moe_permute).
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct PermuteDims {
        /// Tokens `T`.
        pub tokens: usize,
        /// Experts per token `K`.
        pub k: usize,
        /// Experts `E`.
        pub experts: usize,
        /// Rows `R` of the permuted buffers.
        pub rows: usize,
        /// Row width `H` of the gathered activations, when gathering.
        pub hidden: Option<usize>,
    }

    /// Extents of a grouped expert GEMM.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct GemmDims {
        /// Permuted rows `R` (rows of `a` and `out`).
        pub rows: usize,
        /// Output columns `n`.
        pub n: usize,
        /// Reduction width `k`.
        pub k: usize,
        /// Experts `E`.
        pub experts: usize,
    }

    fn dims(d: &TensorDesc) -> &[usize] {
        &d.shape.dims[..d.shape.rank as usize]
    }

    /// Device, contiguity and (when given) dtype of one operand.
    fn operand(op: &'static str, device: DeviceId, actual: DeviceId, d: &TensorDesc, dtype: Option<DType>) -> Result<()> {
        if actual != device {
            return Err(KernelError::DeviceMismatch { op, expected: device, actual });
        }
        match dtype {
            Some(dtype) if d.dtype != dtype => {
                return Err(KernelError::DTypeMismatch { op, expected: dtype, actual: d.dtype });
            }
            _ => {}
        }
        if !d.is_contiguous() {
            return Err(KernelError::UnsupportedConfig { op, detail: "moe ops require contiguous operands".into() });
        }
        Ok(())
    }

    fn shape(op: &'static str, what: &str, d: &TensorDesc, want: &[usize]) -> Result<()> {
        if dims(d) != want {
            return Err(KernelError::ShapeMismatch { op, expected: format!("{what} {want:?}"), actual: format!("{:?}", dims(d)) });
        }
        Ok(())
    }

    fn rank(op: &'static str, what: &str, d: &TensorDesc, rank: usize) -> Result<()> {
        if d.shape.rank as usize != rank {
            return Err(KernelError::ShapeMismatch { op, expected: format!("{what} of rank {rank}"), actual: format!("{:?}", dims(d)) });
        }
        Ok(())
    }

    /// Row counts and indices travel as `i32`.
    fn fits_i32(op: &'static str, what: &str, n: usize) -> Result<()> {
        if n > i32::MAX as usize {
            return Err(KernelError::InvalidArgument { op, detail: format!("{what} {n} exceeds i32::MAX") });
        }
        Ok(())
    }

    /// Checks a [`moe_topk_softmax`](super::MoeOps::moe_topk_softmax); returns
    /// `(tokens, experts, k)`.
    pub fn topk_softmax(
        device: DeviceId,
        weights: (&TensorDesc, DeviceId),
        ids: (&TensorDesc, DeviceId),
        logits: (&TensorDesc, DeviceId),
    ) -> Result<(usize, usize, usize)> {
        const OP: &str = "moe_topk_softmax";
        operand(OP, device, logits.1, logits.0, None)?;
        operand(OP, device, weights.1, weights.0, Some(DType::F32))?;
        operand(OP, device, ids.1, ids.0, Some(DType::I32))?;
        rank(OP, "logits", logits.0, 2)?;
        rank(OP, "weights", weights.0, 2)?;
        let (tokens, experts) = (logits.0.shape.dims[0], logits.0.shape.dims[1]);
        let k = weights.0.shape.dims[1];
        shape(OP, "weights", weights.0, &[tokens, k])?;
        shape(OP, "ids", ids.0, &[tokens, k])?;
        if k == 0 || k > experts {
            return Err(KernelError::InvalidArgument { op: OP, detail: format!("top-k {k} of {experts} experts") });
        }
        fits_i32(OP, "slots", tokens * k)?;
        Ok((tokens, experts, k))
    }

    /// Checks a [`moe_permute`](super::MoeOps::moe_permute).
    pub fn permute(device: DeviceId, data: &MoePermuteData<'_>) -> Result<PermuteDims> {
        const OP: &str = "moe_permute";
        let i32_operands = [
            Some((&data.ids.desc, data.ids.device)),
            Some((&data.expert_offsets.desc, data.expert_offsets.device)),
            Some((&data.row_tokens.desc, data.row_tokens.device)),
            Some((&data.slot_rows.desc, data.slot_rows.device)),
            data.row_experts.as_ref().map(|r| (&r.desc, r.device)),
            data.token_mask.as_ref().map(|m| (&m.desc, m.device)),
        ];
        for (d, at) in i32_operands.into_iter().flatten() {
            operand(OP, device, at, d, Some(DType::I32))?;
        }
        rank(OP, "ids", &data.ids.desc, 2)?;
        rank(OP, "expert_offsets", &data.expert_offsets.desc, 1)?;
        rank(OP, "row_tokens", &data.row_tokens.desc, 1)?;
        let (tokens, k) = (data.ids.desc.shape.dims[0], data.ids.desc.shape.dims[1]);
        let experts = data.expert_offsets.desc.shape.dims[0].saturating_sub(1);
        if experts == 0 {
            return Err(KernelError::InvalidArgument { op: OP, detail: "expert_offsets needs E + 1 >= 2 entries".into() });
        }
        if data.layout.align == 0 {
            return Err(KernelError::InvalidArgument { op: OP, detail: "layout alignment must be at least 1".into() });
        }
        let rows = data.row_tokens.desc.shape.dims[0];
        let need = data.layout.capacity(tokens * k, experts);
        if rows < need {
            return Err(KernelError::ShapeMismatch {
                op: OP,
                expected: format!("row_tokens with at least {need} rows for {tokens}x{k} slots over {experts} experts"),
                actual: format!("{:?}", dims(&data.row_tokens.desc)),
            });
        }
        fits_i32(OP, "rows", rows.max(tokens * k))?;
        shape(OP, "slot_rows", &data.slot_rows.desc, &[tokens, k])?;
        if let Some(m) = &data.token_mask {
            shape(OP, "token_mask", &m.desc, &[tokens])?;
        }
        if let Some(r) = &data.row_experts {
            shape(OP, "row_experts", &r.desc, &[rows])?;
        }
        let mut hidden = None;
        if let Some((out, x)) = &data.gather {
            operand(OP, device, x.device, &x.desc, None)?;
            operand(OP, device, out.device, &out.desc, Some(x.desc.dtype))?;
            rank(OP, "gather source", &x.desc, 2)?;
            let h = x.desc.shape.dims[1];
            shape(OP, "gather source", &x.desc, &[tokens, h])?;
            shape(OP, "gathered rows", &out.desc, &[rows, h])?;
            hidden = Some(h);
        }
        Ok(PermuteDims { tokens, k, experts, rows, hidden })
    }

    /// Checks a [`grouped_gemm`](crate::ops::matmul::MatmulOps::grouped_gemm) over
    /// [`GroupedForm::Offsets`](crate::ops::matmul::GroupedForm::Offsets). Lives
    /// here because the offsets are an expert layout that
    /// [`moe_permute`](super::MoeOps::moe_permute) writes.
    pub fn grouped_gemm(
        device: DeviceId,
        out: (&TensorDesc, DeviceId),
        a: (&TensorDesc, DeviceId),
        b: (&TensorDesc, DeviceId),
        expert_offsets: (&TensorDesc, DeviceId),
    ) -> Result<GemmDims> {
        const OP: &str = "grouped_gemm";
        operand(OP, device, out.1, out.0, None)?;
        operand(OP, device, a.1, a.0, Some(out.0.dtype))?;
        operand(OP, device, b.1, b.0, Some(out.0.dtype))?;
        operand(OP, device, expert_offsets.1, expert_offsets.0, Some(DType::I32))?;
        rank(OP, "b", b.0, 3)?;
        rank(OP, "a", a.0, 2)?;
        let (experts, n, k) = (b.0.shape.dims[0], b.0.shape.dims[1], b.0.shape.dims[2]);
        let rows = a.0.shape.dims[0];
        shape(OP, "a", a.0, &[rows, k])?;
        shape(OP, "out", out.0, &[rows, n])?;
        shape(OP, "expert_offsets", expert_offsets.0, &[experts + 1])?;
        if experts == 0 {
            return Err(KernelError::InvalidArgument { op: OP, detail: "b holds no experts".into() });
        }
        fits_i32(OP, "rows", rows)?;
        Ok(GemmDims { rows, n, k, experts })
    }

    /// Checks a [`moe_unpermute`](super::MoeOps::moe_unpermute); returns
    /// `(tokens, k, hidden, expert rows)`.
    pub fn unpermute(device: DeviceId, data: &MoeUnpermuteData<'_>) -> Result<(usize, usize, usize, usize)> {
        const OP: &str = "moe_unpermute";
        let dtype = data.out.desc.dtype;
        operand(OP, device, data.out.device, &data.out.desc, None)?;
        operand(OP, device, data.expert_out.device, &data.expert_out.desc, Some(dtype))?;
        operand(OP, device, data.weights.device, &data.weights.desc, Some(DType::F32))?;
        operand(OP, device, data.slot_rows.device, &data.slot_rows.desc, Some(DType::I32))?;
        rank(OP, "out", &data.out.desc, 2)?;
        rank(OP, "expert_out", &data.expert_out.desc, 2)?;
        rank(OP, "weights", &data.weights.desc, 2)?;
        let (tokens, hidden) = (data.out.desc.shape.dims[0], data.out.desc.shape.dims[1]);
        let (rows, k) = (data.expert_out.desc.shape.dims[0], data.weights.desc.shape.dims[1]);
        shape(OP, "expert_out", &data.expert_out.desc, &[rows, hidden])?;
        shape(OP, "weights", &data.weights.desc, &[tokens, k])?;
        shape(OP, "slot_rows", &data.slot_rows.desc, &[tokens, k])?;
        if let Some(s) = &data.shared {
            operand(OP, device, s.device, &s.desc, Some(dtype))?;
            shape(OP, "shared", &s.desc, &[tokens, hidden])?;
        }
        if let Some(g) = &data.shared_gate {
            if data.shared.is_none() {
                return Err(KernelError::InvalidArgument { op: OP, detail: "shared_gate without shared".into() });
            }
            operand(OP, device, g.device, &g.desc, Some(dtype))?;
            shape(OP, "shared_gate", &g.desc, &[tokens, 1])?;
        }
        if let Some(r) = &data.residual {
            operand(OP, device, r.device, &r.desc, Some(dtype))?;
            shape(OP, "residual", &r.desc, &[tokens, hidden])?;
        }
        fits_i32(OP, "expert rows", rows)?;
        Ok((tokens, k, hidden, rows))
    }
}
