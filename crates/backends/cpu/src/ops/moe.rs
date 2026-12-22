//! `Moe` group: scalar references for the router top-k, the permutation and the
//! unpermute. The expert GEMM between them is `grouped_gemm` in the `Matmul`
//! group.
//!
//! The semantics oracle for the fast backends, written for clarity and in the
//! numerics of the vLLM kernels the CUDA backend ports: the top-k picks by f32
//! softmax probability (`topk_softmax`), and the unpermute rounds the routed sum,
//! the gated shared term and their sum separately, as vLLM's `moe_unpermute` and
//! its shared-expert add do. Indices read from device memory (`ids`, offsets,
//! rows) are range-checked as they are used, never trusted.

use hal_api::dtype::DType;
use hal_api::element::{bf16, f16, Element};
use hal_api::error::{KernelError, Result};
use hal_api::ops::moe::validation::{self as check, PermuteDims};
use hal_api::ops::moe::{MoeOps, MoePermuteData, MoeUnpermuteData};
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::{TensorMut, TensorRef};

use super::{host_ptr, CpuKernels};

/// `UnsupportedConfig` for a storage dtype the references are not
/// instantiated for.
fn unsupported(op: &'static str, dtype: DType) -> KernelError {
    KernelError::UnsupportedConfig { op, detail: format!("{op} reference supports F32/F16/Bf16, got {dtype:?}") }
}

impl MoeOps for CpuKernels {
    fn moe_topk_softmax(
        &self,
        weights: TensorMut<'_>,
        ids: TensorMut<'_>,
        logits: TensorRef<'_>,
        renormalize: bool,
        _lc: &LaunchCtx<'_>, // inline execution: stream ordering is trivial, no workspace needed
    ) -> Result<LaunchInfo> {
        const OP: &str = "moe_topk_softmax";
        let (tokens, experts, k) = check::topk_softmax(
            self.device,
            (&weights.desc, weights.device),
            (&ids.desc, ids.device),
            (&logits.desc, logits.device),
        )?;
        let (w, i) = (host_ptr(weights.ptr) as *mut f32, host_ptr(ids.ptr) as *mut i32);
        let l = host_ptr(logits.ptr);
        // SAFETY: validated `[tokens, experts]` logits of the matched dtype and
        // `[tokens, k]` outputs, all host addresses of this backend.
        unsafe {
            match logits.desc.dtype {
                DType::F32 => topk_softmax::<f32>(w, i, l, tokens, experts, k, renormalize),
                DType::F16 => topk_softmax::<f16>(w, i, l, tokens, experts, k, renormalize),
                DType::Bf16 => topk_softmax::<bf16>(w, i, l, tokens, experts, k, renormalize),
                other => return Err(unsupported(OP, other)),
            }
        }
        Ok(LaunchInfo::with_variant("scalar"))
    }
    fn moe_permute(&self, data: MoePermuteData<'_>, _lc: &LaunchCtx<'_>) -> Result<LaunchInfo> {
        let d = check::permute(self.device, &data)?;
        let p = Permute {
            ids: host_ptr(data.ids.ptr) as *const i32,
            offsets: host_ptr(data.expert_offsets.ptr) as *mut i32,
            row_tokens: host_ptr(data.row_tokens.ptr) as *mut i32,
            row_experts: data.row_experts.as_ref().map(|r| host_ptr(r.ptr) as *mut i32),
            slot_rows: host_ptr(data.slot_rows.ptr) as *mut i32,
            token_mask: data.token_mask.as_ref().map(|m| host_ptr(m.ptr) as *const i32),
            align: data.layout.align,
        };
        // SAFETY: validated i32 operands of the extents in `d`; the gather pair
        // holds `[rows, hidden]` and `[tokens, hidden]` elements of one dtype.
        unsafe {
            permute(&p, d);
            if let Some((out, x)) = &data.gather {
                gather(host_ptr(out.ptr), host_ptr(x.ptr), p.row_tokens, d, x.desc.dtype.size_bytes());
            }
        }
        Ok(LaunchInfo::with_variant("scalar"))
    }

    fn moe_unpermute(&self, data: MoeUnpermuteData<'_>, _lc: &LaunchCtx<'_>) -> Result<LaunchInfo> {
        const OP: &str = "moe_unpermute";
        let dims = check::unpermute(self.device, &data)?;
        let u = Unpermute {
            out: host_ptr(data.out.ptr),
            expert_out: host_ptr(data.expert_out.ptr),
            weights: host_ptr(data.weights.ptr) as *const f32,
            slot_rows: host_ptr(data.slot_rows.ptr) as *const i32,
            shared: data.shared.map(|s| host_ptr(s.ptr) as *const u8),
            gate: data.shared_gate.map(|g| host_ptr(g.ptr) as *const u8),
            residual: data.residual.map(|r| host_ptr(r.ptr) as *const u8),
        };
        // SAFETY: validated operands with the extents in `dims`.
        unsafe {
            match data.out.desc.dtype {
                DType::F32 => unpermute::<f32>(&u, dims),
                DType::F16 => unpermute::<f16>(&u, dims),
                DType::Bf16 => unpermute::<bf16>(&u, dims),
                other => return Err(unsupported(OP, other)),
            }
        }
        Ok(LaunchInfo::with_variant("scalar"))
    }
}

// ── references ──────────────────────────────────────────────────────────────

/// vLLM's `topk_softmax`: the row's f32 softmax (the max taken NaN-skipping,
/// as CUDA's `fmaxf` does, then `exp(l − max)` scaled by `1 / Σ`), every
/// non-finite probability set to 0, then `k` passes that each take the largest
/// remaining probability, the lower expert winning a tie. Renormalizing scales
/// the picks by `1 / Σ picked`, or by 1 when that sum is not positive.
unsafe fn topk_softmax<E: Element>(
    weights: *mut f32,
    ids: *mut i32,
    logits: *const u8,
    tokens: usize,
    experts: usize,
    k: usize,
    renormalize: bool,
) {
    unsafe {
        let logits = logits as *const E;
        let mut p = vec![0f32; experts];
        let mut taken = vec![false; experts];
        for t in 0..tokens {
            let row = |e: usize| (*logits.add(t * experts + e)).to_f32();
            let max = (1..experts).fold(row(0), |m, e| m.max(row(e)));
            let mut sum = 0.0f32;
            for (e, v) in p.iter_mut().enumerate() {
                *v = (row(e) - max).exp();
                sum += *v;
            }
            let recip = 1.0 / sum;
            for v in p.iter_mut() {
                *v *= recip;
                if !v.is_finite() {
                    *v = 0.0;
                }
            }
            taken.fill(false);
            let mut picked = 0.0f32;
            for j in 0..k {
                // Strictly greater, scanning upward: the lower index wins a tie.
                let mut best = experts;
                for e in 0..experts {
                    if !taken[e] && (best == experts || p[e] > p[best]) {
                        best = e;
                    }
                }
                taken[best] = true;
                picked += p[best];
                *weights.add(t * k + j) = p[best];
                *ids.add(t * k + j) = best as i32;
            }
            if renormalize {
                let scale = 1.0 / if picked > 0.0 { picked } else { 1.0 };
                for j in 0..k {
                    *weights.add(t * k + j) *= scale;
                }
            }
        }
    }
}
/// Host addresses of a [`MoePermuteData`].
struct Permute {
    ids: *const i32,
    offsets: *mut i32,
    row_tokens: *mut i32,
    row_experts: Option<*mut i32>,
    slot_rows: *mut i32,
    /// `[tokens]`: a negative entry is a padding token, whose slots are all dropped.
    token_mask: Option<*const i32>,
    align: usize,
}

/// Stable counting sort of the slots by expert, each expert's segment starting
/// on an `align` boundary. Every row starts as padding (`-1`) and the slots
/// then claim theirs.
unsafe fn permute(p: &Permute, d: PermuteDims) {
    unsafe {
        let slots = d.tokens * d.k;
        let expert = |s: usize| {
            let padding = p.token_mask.is_some_and(|m| *m.add(s / d.k) < 0);
            usize::try_from(*p.ids.add(s)).ok().filter(|&e| e < d.experts && !padding)
        };
        let mut cursor = vec![0usize; d.experts];
        for s in 0..slots {
            if let Some(e) = expert(s) {
                cursor[e] += 1;
            }
        }
        let mut at = 0;
        for (e, c) in cursor.iter_mut().enumerate() {
            *p.offsets.add(e) = at as i32;
            (*c, at) = (at, at + c.div_ceil(p.align) * p.align);
        }
        *p.offsets.add(d.experts) = at as i32;
        for r in 0..d.rows {
            *p.row_tokens.add(r) = -1;
            if let Some(re) = p.row_experts {
                *re.add(r) = -1;
            }
        }
        for s in 0..slots {
            match expert(s) {
                Some(e) => {
                    let row = cursor[e];
                    cursor[e] += 1;
                    *p.row_tokens.add(row) = (s / d.k) as i32;
                    if let Some(re) = p.row_experts {
                        *re.add(row) = e as i32;
                    }
                    *p.slot_rows.add(s) = row as i32;
                }
                None => *p.slot_rows.add(s) = -1,
            }
        }
    }
}

/// `out[r] = x[row_tokens[r]]` row by row as bytes (`elem` per element), a zero
/// row wherever the token is out of range.
unsafe fn gather(out: *mut u8, x: *const u8, row_tokens: *const i32, d: PermuteDims, elem: usize) {
    unsafe {
        let width = d.hidden.unwrap_or(0) * elem;
        for r in 0..d.rows {
            let dst = out.add(r * width);
            match usize::try_from(*row_tokens.add(r)).ok().filter(|&t| t < d.tokens) {
                Some(t) => core::ptr::copy_nonoverlapping(x.add(t * width), dst, width),
                None => core::ptr::write_bytes(dst, 0, width),
            }
        }
    }
}
/// Host addresses of a [`MoeUnpermuteData`].
struct Unpermute {
    out: *mut u8,
    expert_out: *const u8,
    weights: *const f32,
    slot_rows: *const i32,
    shared: Option<*const u8>,
    gate: Option<*const u8>,
    residual: Option<*const u8>,
}

/// `r = round(Σₖ w·y[row])` with fused multiply-adds in f32, then vLLM's
/// shared-expert roundings: `g = round(sigmoid(gate))`, `s = round(g · shared)`,
/// `out = round(r + s)`, then `round(residual + out)`. A row outside `expert_out` is a dropped slot.
unsafe fn unpermute<E: Element>(u: &Unpermute, (tokens, k, hidden, rows): (usize, usize, usize, usize)) {
    unsafe {
        let (out, y) = (u.out as *mut E, u.expert_out as *const E);
        for t in 0..tokens {
            let g = u.gate.map(|g| {
                let x = (*(g as *const E).add(t)).to_f32();
                E::from_f32(1.0 / (1.0 + (-x).exp())).to_f32()
            });
            for h in 0..hidden {
                let mut acc = 0.0f32;
                for j in 0..k {
                    if let Some(r) = usize::try_from(*u.slot_rows.add(t * k + j)).ok().filter(|&r| r < rows) {
                        acc = (*u.weights.add(t * k + j)).mul_add((*y.add(r * hidden + h)).to_f32(), acc);
                    }
                }
                let mut v = E::from_f32(acc);
                if let Some(s) = u.shared {
                    let s = (*(s as *const E).add(t * hidden + h)).to_f32();
                    let s = g.map_or(s, |g| E::from_f32(g * s).to_f32());
                    v = E::from_f32(v.to_f32() + s);
                }
                if let Some(res) = u.residual {
                    v = E::from_f32((*(res as *const E).add(t * hidden + h)).to_f32() + v.to_f32());
                }
                *out.add(t * hidden + h) = v;
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use hal_api::ops::moe::MoeLayout;

    use super::*;

    fn route(logits: &[f32], tokens: usize, experts: usize, k: usize, renormalize: bool) -> (Vec<f32>, Vec<i32>) {
        let (mut w, mut i) = (vec![0f32; tokens * k], vec![0i32; tokens * k]);
        // SAFETY: `[tokens, experts]` f32 logits and `[tokens, k]` outputs.
        unsafe {
            topk_softmax::<f32>(w.as_mut_ptr(), i.as_mut_ptr(), logits.as_ptr() as *const u8, tokens, experts, k, renormalize)
        };
        (w, i)
    }

    #[test]
    fn topk_picks_the_largest_probabilities_in_order() {
        let logits = [0.1f32, 2.0, -1.0, 1.5];
        let (w, i) = route(&logits, 1, 4, 2, false);
        assert_eq!(i, [1, 3]);
        let z: f32 = logits.iter().map(|v| (v - 2.0).exp()).sum();
        assert!((w[0] - 1.0 / z).abs() < 1e-6 && (w[1] - (-0.5f32).exp() / z).abs() < 1e-6, "{w:?}");
        let (w, _) = route(&logits, 1, 4, 2, true);
        assert!((w[0] + w[1] - 1.0).abs() < 1e-6, "{w:?}");
    }

    #[test]
    fn topk_ties_go_low_and_a_nan_row_routes_to_the_first_experts() {
        let (_, i) = route(&[1.0, 3.0, 3.0, 3.0], 1, 4, 2, true);
        assert_eq!(i, [1, 2]);
        // A NaN logit poisons the softmax sum; vLLM zeroes the non-finite
        // probabilities, so the picks fall to experts 0..k with weight 0.
        let (w, i) = route(&[0.5, f32::NAN, 1.0, 2.0], 1, 4, 2, true);
        assert_eq!(i, [0, 1]);
        assert_eq!(w, [0.0, 0.0]);
    }

    #[test]
    fn permute_aligns_segments_and_drops_bad_ids() {
        // 3 tokens × 2 slots over 3 experts; slot 3 (id 7) and slot 5 (id -1) drop.
        let ids = [2, 0, 0, 7, 2, -1];
        let rows = MoeLayout { align: 4 }.capacity(6, 3);
        let mut offsets = [0i32; 4];
        let (mut row_tokens, mut row_experts, mut slot_rows) = (vec![0i32; rows], vec![0i32; rows], [0i32; 6]);
        let p = Permute {
            ids: ids.as_ptr(),
            offsets: offsets.as_mut_ptr(),
            row_tokens: row_tokens.as_mut_ptr(),
            row_experts: Some(row_experts.as_mut_ptr()),
            slot_rows: slot_rows.as_mut_ptr(),
            token_mask: None,
            align: 4,
        };
        // SAFETY: buffers of the extents passed.
        unsafe { permute(&p, PermuteDims { tokens: 3, k: 2, experts: 3, rows, hidden: None }) };
        assert_eq!(offsets, [0, 4, 4, 8]);
        assert_eq!(slot_rows, [4, 0, 1, -1, 5, -1]);
        assert_eq!(&row_tokens[..8], &[0, 1, -1, -1, 0, 2, -1, -1]);
        assert_eq!(&row_experts[..8], &[0, 0, -1, -1, 2, 2, -1, -1]);
        assert!(row_tokens[8..].iter().all(|&t| t == -1));
    }
}
