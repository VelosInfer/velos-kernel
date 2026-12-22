//! `LinearAttention` group: the exact scalar reference for the gated delta
//! rule — the one op this backend implements for real where it declines
//! softmax [`attention`](hal_api::ops::attention), because the recurrence is
//! plain scalar arithmetic (see the [trait docs](hal_api::ops::gated_delta)).
//!
//! Both entry points drive the identical per-token update ([`gated_delta_step`]);
//! they differ only in how they iterate (ragged scan vs. one step per batch
//! row) and where the gates come from (precomputed `g`/`beta` for prefill, raw
//! projections formed in-kernel for decode). `q`/`k`/`v`/`out` are generic over
//! [`Element`] with f32 accumulation; the gates and the recurrent-state pool
//! are always f32.
//!
//! The two companion ops ride along: [`causal_conv1d`](GatedDeltaOps::causal_conv1d)
//! (storage-dtype rolling state, f32 accumulation) and
//! [`gdn_gating`](GatedDeltaOps::gdn_gating), which reuses [`decode_gates`] so
//! prefill and decode form identical gates.

use hal_api::dtype::DType;
use hal_api::element::Element;
use hal_api::error::{KernelError, Result};
use hal_api::ops::gated_delta::{
    CausalConv1dData, CausalConv1dOpts, CausalConv1dOut, CausalConv1dState, GatedDeltaDecodeData, GatedDeltaOps,
    GatedDeltaPrefillData, GatedDeltaPrefillOpts, GatedDeltaRagged, GatedDeltaShape,
    GatedDeltaState, GdnGatingData, PleNgramHashData, PleNgramState, PAD_STATE_SLOT,
};
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::{TensorDesc, TensorMut};
use hal_api::variant::{Variant, VariantSet};

use super::{check_operands, check_operands_rows, host_ptr, CpuKernels, Operand};

/// Selection key: the element type of the `q`/`k`/`v`/`out` operands. The
/// gates and state pool are f32 regardless, so dtype alone selects the variant.
struct GatedDeltaKey {
    dtype: DType,
}

/// Raw operands for one prefill launch, handed to the dtype-erased variant.
/// The `q`/`k`/`v`/`out` pointers are byte-typed and cast by the variant to its
/// element type; the gates and pool are already f32. The index arrays are the
/// host copies — this backend scans on the host.
struct PrefillArgs {
    q: *const u8,
    k: *const u8,
    v: *const u8,
    g: *const f32,
    beta: *const f32,
    out: *mut u8,
    pool: *mut f32,
    cu_seqlens: *const i32,
    state_indices: *const i32,
    num_sequences: usize,
    num_q_heads: usize,
    num_k_heads: usize,
    num_v_heads: usize,
    hv: usize,
    k_dim: usize,
    v_dim: usize,
    use_initial_state: bool,
}

/// Raw operands for one decode launch (one token per batch row). The gates are
/// formed in-kernel from the raw projections; see [`decode_gates`].
struct DecodeArgs {
    q: *const u8,
    k: *const u8,
    v: *const u8,
    out: *mut u8,
    /// Raw projections: `f32` when [`gates_f32`](Self::gates_f32), else the
    /// activation dtype `E`. Row `j` starts `a_stride` / `b_stride` elements in.
    a: *const u8,
    b: *const u8,
    a_stride: usize,
    b_stride: usize,
    gates_f32: bool,
    a_log: *const f32,
    dt_bias: *const f32,
    pool: *mut f32,
    state_indices: *const i32,
    batch: usize,
    num_q_heads: usize,
    num_k_heads: usize,
    num_v_heads: usize,
    hv: usize,
    k_dim: usize,
    v_dim: usize,
}

/// Type-erased signatures. Operands are pre-validated by the entry point.
type PrefillFn = unsafe fn(&PrefillArgs);
type DecodeFn = unsafe fn(&DecodeArgs);

/// One generic-scalar monomorphisation per supported storage dtype; no fast
/// variants yet, so each table is just the per-dtype reference.
static GATED_DELTA_PREFILL: VariantSet<GatedDeltaKey, PrefillFn> = VariantSet {
    op: "gated_delta_prefill",
    candidates: &[
        prefill_variant::<f32>("scalar_f32"),
        prefill_variant::<hal_api::element::f16>("scalar_f16"),
        prefill_variant::<hal_api::element::bf16>("scalar_bf16"),
    ],
};

static GATED_DELTA_DECODE: VariantSet<GatedDeltaKey, DecodeFn> = VariantSet {
    op: "gated_delta_decode",
    candidates: &[
        decode_variant::<f32>("scalar_f32"),
        decode_variant::<hal_api::element::f16>("scalar_f16"),
        decode_variant::<hal_api::element::bf16>("scalar_bf16"),
    ],
};

const fn prefill_variant<E: Element>(name: &'static str) -> Variant<GatedDeltaKey, PrefillFn> {
    fn usable<E: Element>(k: &GatedDeltaKey) -> bool {
        k.dtype == E::DTYPE
    }
    Variant { name, usable: usable::<E>, kernel: gated_delta_prefill_scalar::<E> }
}

const fn decode_variant<E: Element>(name: &'static str) -> Variant<GatedDeltaKey, DecodeFn> {
    fn usable<E: Element>(k: &GatedDeltaKey) -> bool {
        k.dtype == E::DTYPE
    }
    Variant { name, usable: usable::<E>, kernel: gated_delta_decode_scalar::<E> }
}

/// Raw operands for one causal-conv1d launch. `x`/`weight`/`out`/`pool` share
/// the storage dtype the variant casts to; the index arrays are host copies.
struct ConvArgs {
    /// Token row `t` of `x` starts `x_stride` elements in.
    x: *const u8,
    x_stride: usize,
    weight: *const u8,
    /// The three destinations: channels `0..c_q` go to `out_q`, the next `c_k` to
    /// `out_k`, the rest to `out_v`, each a contiguous `[T, width of its part]`. A
    /// packed output is `out_q` with `c_q == channels`.
    out_q: *mut u8,
    out_k: *mut u8,
    out_v: *mut u8,
    c_q: usize,
    c_k: usize,
    pool: *mut u8,
    cu_seqlens: *const i32,
    state_indices: *const i32,
    num_sequences: usize,
    channels: usize,
    width: usize,
    dilation: usize,
    use_initial_state: bool,
    silu: bool,
}

/// Raw operands for one gating launch: `a`/`b` in the storage dtype, the
/// per-head parameters and both outputs f32.
struct GatingArgs {
    a: *const u8,
    b: *const u8,
    a_stride: usize,
    b_stride: usize,
    a_log: *const f32,
    dt_bias: *const f32,
    g: *mut f32,
    beta: *mut f32,
    rows: usize,
    hv: usize,
}

type ConvFn = unsafe fn(&ConvArgs);
type GatingFn = unsafe fn(&GatingArgs);

static CAUSAL_CONV1D: VariantSet<GatedDeltaKey, ConvFn> = VariantSet {
    op: "causal_conv1d",
    candidates: &[
        conv_variant::<f32>("scalar_f32"),
        conv_variant::<hal_api::element::f16>("scalar_f16"),
        conv_variant::<hal_api::element::bf16>("scalar_bf16"),
    ],
};

static GDN_GATING: VariantSet<GatedDeltaKey, GatingFn> = VariantSet {
    op: "gdn_gating",
    candidates: &[
        gating_variant::<f32>("scalar_f32"),
        gating_variant::<hal_api::element::f16>("scalar_f16"),
        gating_variant::<hal_api::element::bf16>("scalar_bf16"),
    ],
};

const fn conv_variant<E: Element>(name: &'static str) -> Variant<GatedDeltaKey, ConvFn> {
    fn usable<E: Element>(k: &GatedDeltaKey) -> bool {
        k.dtype == E::DTYPE
    }
    Variant { name, usable: usable::<E>, kernel: causal_conv1d_scalar::<E> }
}

const fn gating_variant<E: Element>(name: &'static str) -> Variant<GatedDeltaKey, GatingFn> {
    fn usable<E: Element>(k: &GatedDeltaKey) -> bool {
        k.dtype == E::DTYPE
    }
    Variant { name, usable: usable::<E>, kernel: gdn_gating_scalar::<E> }
}

// ── per-token recurrence, shared by both entry points ────────────────────────

/// One gated delta-rule step for a single state head: mutates its `[V, K]`
/// state slab `s` in place and writes the `[V]` output row. The four sub-steps
/// are the op contract — decay, prediction error against the decayed state,
/// rank-1 write, readout — with f32 accumulation throughout and storage-dtype
/// rounding only at the output store.
#[inline]
unsafe fn gated_delta_step<E: Element>(
    s: *mut f32,
    qbuf: &[f32],
    kbuf: &[f32],
    ubuf: &mut [f32],
    v_row: *const E,
    out_row: *mut E,
    alpha: f32,
    beta: f32,
    kd: usize,
    vd: usize,
) {
    unsafe {
        // 1. S ← α·S   and   2. u ← v − (αS)·k
        for vi in 0..vd {
            let srow = s.add(vi * kd);
            let mut sk = 0.0f32;
            for ki in 0..kd {
                let sval = *srow.add(ki) * alpha;
                *srow.add(ki) = sval;
                sk += sval * kbuf[ki];
            }
            ubuf[vi] = (*v_row.add(vi)).to_f32() - sk;
        }
        // 3. S ← S + β·(u ⊗ k)   and   4. o ← S·q
        for vi in 0..vd {
            let srow = s.add(vi * kd);
            let bu = beta * ubuf[vi];
            let mut oq = 0.0f32;
            for ki in 0..kd {
                let sval = *srow.add(ki) + bu * kbuf[ki];
                *srow.add(ki) = sval;
                oq += sval * qbuf[ki];
            }
            *out_row.add(vi) = E::from_f32(oq);
        }
    }
}

/// Forms the decode gates from the raw projections (prefill gets them
/// precomputed): `α = exp(−exp(A_log)·softplus(a + dt_bias))`, `β = σ(b)`.
/// `softplus` uses the overflow-safe `max(x,0) + ln(1 + e^-|x|)` form.
#[inline]
fn decode_gates(a: f32, b: f32, a_log: f32, dt_bias: f32) -> (f32, f32) {
    let x = a + dt_bias;
    let softplus = x.max(0.0) + (-x.abs()).exp().ln_1p();
    let alpha = (-a_log.exp() * softplus).exp();
    let beta = 1.0 / (1.0 + (-b).exp());
    (alpha, beta)
}

// ── variants ──────────────────────────────────────────────────────────────

/// Reference prefill: ragged scan, one contiguous group of tokens per sequence,
/// folding each token into the sequence's pooled state and emitting its output
/// row. Leaves the final state in the pool slot.
unsafe fn gated_delta_prefill_scalar<E: Element>(a: &PrefillArgs) {
    unsafe {
        let q = a.q as *const E;
        let k = a.k as *const E;
        let v = a.v as *const E;
        let out = a.out as *mut E;
        let (hv, kd, vd) = (a.hv, a.k_dim, a.v_dim);
        let (qg, kg, vg) = (hv / a.num_q_heads, hv / a.num_k_heads, hv / a.num_v_heads);
        let slab = hv * vd * kd;

        let mut qbuf = vec![0.0f32; kd];
        let mut kbuf = vec![0.0f32; kd];
        let mut ubuf = vec![0.0f32; vd];
        let mut scratch = vec![0.0f32; vd * kd];

        for seq in 0..a.num_sequences {
            let t0 = *a.cu_seqlens.add(seq) as usize;
            let t1 = *a.cu_seqlens.add(seq + 1) as usize;
            // A padding sequence has no slab: it scans from zeros in a scratch
            // slab and keeps nothing.
            let slot = *a.state_indices.add(seq);
            let padding = slot == PAD_STATE_SLOT;
            let slab_base = if padding { scratch.as_mut_ptr() } else { a.pool.add(slot as usize * slab) };

            for h in 0..hv {
                let s = if padding { slab_base } else { slab_base.add(h * vd * kd) };
                if padding || !a.use_initial_state {
                    for i in 0..vd * kd {
                        *s.add(i) = 0.0;
                    }
                }
                let (qh, kh, vh) = (h / qg, h / kg, h / vg);
                for t in t0..t1 {
                    let q_row = q.add((t * a.num_q_heads + qh) * kd);
                    let k_row = k.add((t * a.num_k_heads + kh) * kd);
                    for i in 0..kd {
                        qbuf[i] = (*q_row.add(i)).to_f32();
                        kbuf[i] = (*k_row.add(i)).to_f32();
                    }
                    gated_delta_step::<E>(
                        s,
                        &qbuf,
                        &kbuf,
                        &mut ubuf,
                        v.add((t * a.num_v_heads + vh) * vd),
                        out.add((t * hv + h) * vd),
                        *a.g.add(t * hv + h),
                        *a.beta.add(t * hv + h),
                        kd,
                        vd,
                    );
                }
            }
        }
    }
}

/// Reads raw gate projection `i`, stored as `f32` or as the activation dtype.
#[inline]
unsafe fn gate<E: Element>(p: *const u8, i: usize, f32_gates: bool) -> f32 {
    unsafe {
        if f32_gates {
            *(p as *const f32).add(i)
        } else {
            (*(p as *const E).add(i)).to_f32()
        }
    }
}

/// Reference decode: one token per batch row, gates formed in-kernel, state
/// read-modify-written in place.
unsafe fn gated_delta_decode_scalar<E: Element>(a: &DecodeArgs) {
    unsafe {
        let q = a.q as *const E;
        let k = a.k as *const E;
        let v = a.v as *const E;
        let out = a.out as *mut E;
        let (hv, kd, vd) = (a.hv, a.k_dim, a.v_dim);
        let (qg, kg, vg) = (hv / a.num_q_heads, hv / a.num_k_heads, hv / a.num_v_heads);
        let slab = hv * vd * kd;

        let mut qbuf = vec![0.0f32; kd];
        let mut kbuf = vec![0.0f32; kd];
        let mut ubuf = vec![0.0f32; vd];

        for j in 0..a.batch {
            let slot = *a.state_indices.add(j);
            if slot == PAD_STATE_SLOT {
                // A padding row holds no state; it writes zeros.
                core::ptr::write_bytes(out.add(j * hv * vd), 0, hv * vd);
                continue;
            }
            let slab_base = a.pool.add(slot as usize * slab);
            for h in 0..hv {
                let s = slab_base.add(h * vd * kd);
                let (qh, kh, vh) = (h / qg, h / kg, h / vg);
                let q_row = q.add((j * a.num_q_heads + qh) * kd);
                let k_row = k.add((j * a.num_k_heads + kh) * kd);
                for i in 0..kd {
                    qbuf[i] = (*q_row.add(i)).to_f32();
                    kbuf[i] = (*k_row.add(i)).to_f32();
                }
                let (alpha, beta) = decode_gates(
                    gate::<E>(a.a, j * a.a_stride + h, a.gates_f32),
                    gate::<E>(a.b, j * a.b_stride + h, a.gates_f32),
                    *a.a_log.add(h),
                    *a.dt_bias.add(h),
                );
                gated_delta_step::<E>(
                    s,
                    &qbuf,
                    &kbuf,
                    &mut ubuf,
                    v.add((j * a.num_v_heads + vh) * vd),
                    out.add((j * hv + h) * vd),
                    alpha,
                    beta,
                    kd,
                    vd,
                );
            }
        }
    }
}

/// Reference depthwise causal conv: per sequence and channel, a rolling window
/// of the last `W − 1` inputs (seeded from the pool slot, or zeros) feeds taps
/// `0..W−1`; tap `W − 1` takes the current token. f32 accumulation, one
/// rounding at the store. The window is written back as the slot's new state —
/// a zero-length sequence thus leaves it as seeded. The window only ever holds
/// values that came from storage, so the write-back is exact.
unsafe fn causal_conv1d_scalar<E: Element>(a: &ConvArgs) {
    unsafe {
        let x = a.x as *const E;
        let w = a.weight as *const E;
        let pool = a.pool as *mut E;
        let (c_n, wd, dil) = (a.channels, a.width, a.dilation);
        let c_v = c_n - a.c_q - a.c_k;
        let wm1 = wd - 1;
        let state_len = wm1 * dil;
        let mut win = vec![0.0f32; state_len];

        for seq in 0..a.num_sequences {
            let t0 = *a.cu_seqlens.add(seq) as usize;
            let t1 = *a.cu_seqlens.add(seq + 1) as usize;
            // A padding sequence starts from zeros and keeps nothing.
            let slot = *a.state_indices.add(seq);
            let has_state = slot != PAD_STATE_SLOT;
            for c in 0..c_n {
                let st = if has_state {
                    pool.add((slot as usize * c_n + c) * state_len)
                } else {
                    core::ptr::null_mut()
                };
                for j in 0..state_len {
                    win[j] = if a.use_initial_state && has_state {
                        (*st.add(j)).to_f32()
                    } else {
                        0.0
                    };
                }
                let wrow = w.add(c * wd);
                // This channel's destination: its part, and its column in it.
                let (dst, width, col) = if c < a.c_q {
                    (a.out_q as *mut E, a.c_q, c)
                } else if c < a.c_q + a.c_k {
                    (a.out_k as *mut E, a.c_k, c - a.c_q)
                } else {
                    (a.out_v as *mut E, c_v, c - a.c_q - a.c_k)
                };
                for t in t0..t1 {
                    let xv = (*x.add(t * a.x_stride + c)).to_f32();
                    let mut acc = (*wrow.add(wm1)).to_f32() * xv;
                    for j in 0..wm1 {
                        acc += (*wrow.add(j)).to_f32() * win[j * dil];
                    }
                    if a.silu {
                        acc /= 1.0 + (-acc).exp();
                    }
                    *dst.add(t * width + col) = E::from_f32(acc);
                    if state_len > 0 {
                        win.rotate_left(1);
                        win[state_len - 1] = xv;
                    }
                }
                if has_state {
                    for j in 0..state_len {
                        *st.add(j) = E::from_f32(win[j]);
                    }
                }
            }
        }
    }
}

/// Reference gating: [`decode_gates`] element-wise, so prefill's `g`/`beta`
/// match what decode forms in-kernel bit for bit.
unsafe fn gdn_gating_scalar<E: Element>(a: &GatingArgs) {
    unsafe {
        let ap = a.a as *const E;
        let bp = a.b as *const E;
        for r in 0..a.rows {
            for h in 0..a.hv {
                let i = r * a.hv + h;
                let (g, beta) = decode_gates(
                    (*ap.add(r * a.a_stride + h)).to_f32(),
                    (*bp.add(r * a.b_stride + h)).to_f32(),
                    *a.a_log.add(h),
                    *a.dt_bias.add(h),
                );
                *a.g.add(i) = g;
                *a.beta.add(i) = beta;
            }
        }
    }
}

// ── shape / argument validation ───────────────────────────────────────────

/// Exact-shape check against a small expected extent list.
fn expect_shape(op: &'static str, name: &str, desc: &TensorDesc, want: &[usize]) -> Result<()> {
    let got = &desc.shape.dims[..desc.shape.rank as usize];
    if got != want {
        return Err(KernelError::ShapeMismatch {
            op,
            expected: format!("{name} {want:?}"),
            actual: format!("{got:?}"),
        });
    }
    Ok(())
}

/// Validates the head grouping (each count nonzero and dividing `HV`) and
/// returns `HV` for the shared shape checks.
fn check_head_grouping(op: &'static str, shape: &GatedDeltaShape) -> Result<usize> {
    let hv = shape.num_state_heads() as usize;
    for (name, n) in [
        ("num_q_heads", shape.num_q_heads),
        ("num_k_heads", shape.num_k_heads),
        ("num_v_heads", shape.num_v_heads),
    ] {
        if n == 0 || hv % n as usize != 0 {
            return Err(KernelError::InvalidArgument {
                op,
                detail: format!("{name}={n} must be nonzero and divide HV={hv}"),
            });
        }
    }
    Ok(hv)
}

/// Rejects a `max_seq_len_bound` below the longest sequence, which a backend that
/// sizes its launch by the bound would silently truncate. The reference does not
/// size anything by it, but rejects the same inputs the accelerator does.
fn check_bound(op: &'static str, cu_seqlens_host: &[i32], bound: Option<u32>) -> Result<()> {
    let longest = cu_seqlens_host.windows(2).map(|w| (w[1] - w[0]) as u32).max().unwrap_or(0);
    match bound {
        Some(b) if b < longest => Err(KernelError::InvalidArgument {
            op,
            detail: format!("max_seq_len_bound {b} is below the longest sequence ({longest} tokens)"),
        }),
        _ => Ok(()),
    }
}

/// Bounds-checks the per-row slot indices against the pool. With `padding`, a
/// slot of [`PAD_STATE_SLOT`] is also accepted: that row holds no state.
fn check_slots(op: &'static str, slots: &[i32], pool_size: usize, padding: bool) -> Result<()> {
    for &slot in slots {
        if padding && slot == PAD_STATE_SLOT {
            continue;
        }
        if slot < 0 || slot as usize >= pool_size {
            return Err(KernelError::InvalidArgument {
                op,
                detail: format!("state slot {slot} out of range for pool_size={pool_size}"),
            });
        }
    }
    Ok(())
}

/// Validates a ragged batch and its per-sequence slots: `cu_seqlens` has
/// `num_sequences + 1` entries, is 0-based, non-decreasing and ends at
/// `total_tokens` (the scans index rows with it, so an out-of-range value is
/// unsafe); then one in-range slot per sequence. The ragged layout is checked
/// before the slot array so a malformed one is reported as such regardless of
/// the slots' shape.
fn check_ragged(
    op: &'static str,
    ragged: &GatedDeltaRagged<'_>,
    slots: &[i32],
    pool_size: usize,
    padding: bool,
) -> Result<()> {
    let t = ragged.total_tokens as usize;
    let ns = ragged.num_sequences as usize;
    let cu = ragged.cu_seqlens_host;
    if cu.len() != ns + 1 {
        return Err(KernelError::InvalidArgument {
            op,
            detail: format!("cu_seqlens_host len {} != num_sequences + 1 = {}", cu.len(), ns + 1),
        });
    }
    if cu[0] != 0 || *cu.last().unwrap() as usize != t {
        return Err(KernelError::InvalidArgument {
            op,
            detail: "cu_seqlens must start at 0 and end at total_tokens".into(),
        });
    }
    for w in cu.windows(2) {
        if w[1] < w[0] || w[1] as usize > t {
            return Err(KernelError::InvalidArgument {
                op,
                detail: "cu_seqlens must be non-decreasing and within total_tokens".into(),
            });
        }
    }
    if slots.len() != ns {
        return Err(KernelError::InvalidArgument {
            op,
            detail: format!("state_indices_host len {} != num_sequences {ns}", slots.len()),
        });
    }
    check_slots(op, slots, pool_size, padding)
}

impl GatedDeltaOps for CpuKernels {
    fn gated_delta_prefill(
        &self,
        shape: &GatedDeltaShape,
        ragged: &GatedDeltaRagged<'_>,
        data: &GatedDeltaPrefillData<'_>,
        state: GatedDeltaState<'_>,
        opts: &GatedDeltaPrefillOpts,
        _lc: &LaunchCtx<'_>, // inline execution: no stream ordering or workspace
    ) -> Result<LaunchInfo> {
        const OP: &str = "gated_delta_prefill";

        // q/k/v/out share one floating dtype; gates + pool are validated as f32.
        check_operands(
            OP,
            self.device,
            &[
                Operand { desc: &data.q.desc, device: data.q.device },
                Operand { desc: &data.k.desc, device: data.k.device },
                Operand { desc: &data.v.desc, device: data.v.device },
                Operand { desc: &data.out.desc, device: data.out.device },
            ],
        )?;
        check_operands(
            OP,
            self.device,
            &[
                Operand { desc: &data.g.desc, device: data.g.device },
                Operand { desc: &data.beta.desc, device: data.beta.device },
                Operand { desc: &state.pool.desc, device: state.pool.device },
            ],
        )?;
        if data.g.desc.dtype != DType::F32 {
            return Err(KernelError::DTypeMismatch {
                op: OP,
                expected: DType::F32,
                actual: data.g.desc.dtype,
            });
        }

        let hv = check_head_grouping(OP, shape)?;
        let (kd, vd) = (shape.head_k_dim as usize, shape.head_v_dim as usize);
        let (nq, nk, nv) = (
            shape.num_q_heads as usize,
            shape.num_k_heads as usize,
            shape.num_v_heads as usize,
        );
        let t = ragged.total_tokens as usize;
        let ns = ragged.num_sequences as usize;
        let ps = state.pool_size as usize;

        expect_shape(OP, "q", &data.q.desc, &[t, nq, kd])?;
        expect_shape(OP, "k", &data.k.desc, &[t, nk, kd])?;
        expect_shape(OP, "v", &data.v.desc, &[t, nv, vd])?;
        expect_shape(OP, "g", &data.g.desc, &[t, hv])?;
        expect_shape(OP, "beta", &data.beta.desc, &[t, hv])?;
        expect_shape(OP, "out", &data.out.desc, &[t, hv, vd])?;
        expect_shape(OP, "state pool", &state.pool.desc, &[ps, hv, vd, kd])?;

        check_ragged(OP, ragged, state.state_indices_host, ps, true)?;
        check_bound(OP, ragged.cu_seqlens_host, opts.max_seq_len_bound)?;

        let variant = GATED_DELTA_PREFILL.select(&GatedDeltaKey { dtype: data.q.desc.dtype })?;
        let args = PrefillArgs {
            q: host_ptr(data.q.ptr) as *const u8,
            k: host_ptr(data.k.ptr) as *const u8,
            v: host_ptr(data.v.ptr) as *const u8,
            g: host_ptr(data.g.ptr) as *const f32,
            beta: host_ptr(data.beta.ptr) as *const f32,
            out: host_ptr(data.out.ptr),
            pool: host_ptr(state.pool.ptr) as *mut f32,
            cu_seqlens: ragged.cu_seqlens_host.as_ptr(),
            state_indices: state.state_indices_host.as_ptr(),
            num_sequences: ns,
            num_q_heads: nq,
            num_k_heads: nk,
            num_v_heads: nv,
            hv,
            k_dim: kd,
            v_dim: vd,
            use_initial_state: opts.use_initial_state,
        };
        unsafe { (variant.kernel)(&args) };
        Ok(LaunchInfo::with_variant(variant.name))
    }

    fn gated_delta_decode(
        &self,
        shape: &GatedDeltaShape,
        data: &GatedDeltaDecodeData<'_>,
        state: GatedDeltaState<'_>,
        _lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "gated_delta_decode";

        check_operands(
            OP,
            self.device,
            &[
                Operand { desc: &data.q.desc, device: data.q.device },
                Operand { desc: &data.k.desc, device: data.k.device },
                Operand { desc: &data.v.desc, device: data.v.device },
                Operand { desc: &data.out.desc, device: data.out.device },
            ],
        )?;
        check_operands_rows(
            OP,
            self.device,
            &[
                Operand { desc: &data.a.desc, device: data.a.device },
                Operand { desc: &data.b.desc, device: data.b.device },
            ],
        )?;
        check_operands(
            OP,
            self.device,
            &[
                Operand { desc: &data.a_log.desc, device: data.a_log.device },
                Operand { desc: &data.dt_bias.desc, device: data.dt_bias.device },
                Operand { desc: &state.pool.desc, device: state.pool.device },
            ],
        )?;
        if data.a_log.desc.dtype != DType::F32 {
            return Err(KernelError::DTypeMismatch {
                op: OP,
                expected: DType::F32,
                actual: data.a_log.desc.dtype,
            });
        }
        // The raw projections are f32, or else exactly the activation dtype.
        let gates_f32 = data.a.desc.dtype == DType::F32;
        if !gates_f32 && data.a.desc.dtype != data.q.desc.dtype {
            return Err(KernelError::DTypeMismatch {
                op: OP,
                expected: data.q.desc.dtype,
                actual: data.a.desc.dtype,
            });
        }

        let hv = check_head_grouping(OP, shape)?;
        let (kd, vd) = (shape.head_k_dim as usize, shape.head_v_dim as usize);
        let (nq, nk, nv) = (
            shape.num_q_heads as usize,
            shape.num_k_heads as usize,
            shape.num_v_heads as usize,
        );
        let batch = data.q.desc.shape.dims[0];
        let ps = state.pool_size as usize;

        expect_shape(OP, "q", &data.q.desc, &[batch, nq, kd])?;
        expect_shape(OP, "k", &data.k.desc, &[batch, nk, kd])?;
        expect_shape(OP, "v", &data.v.desc, &[batch, nv, vd])?;
        expect_shape(OP, "out", &data.out.desc, &[batch, hv, vd])?;
        expect_shape(OP, "a", &data.a.desc, &[batch, hv])?;
        expect_shape(OP, "b", &data.b.desc, &[batch, hv])?;
        expect_shape(OP, "a_log", &data.a_log.desc, &[hv])?;
        expect_shape(OP, "dt_bias", &data.dt_bias.desc, &[hv])?;
        expect_shape(OP, "state pool", &state.pool.desc, &[ps, hv, vd, kd])?;

        if state.state_indices_host.len() != batch {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!(
                    "state_indices_host len {} != batch {batch}",
                    state.state_indices_host.len()
                ),
            });
        }
        check_slots(OP, state.state_indices_host, ps, true)?;

        let variant = GATED_DELTA_DECODE.select(&GatedDeltaKey { dtype: data.q.desc.dtype })?;
        let args = DecodeArgs {
            q: host_ptr(data.q.ptr) as *const u8,
            k: host_ptr(data.k.ptr) as *const u8,
            v: host_ptr(data.v.ptr) as *const u8,
            out: host_ptr(data.out.ptr),
            a: host_ptr(data.a.ptr) as *const u8,
            b: host_ptr(data.b.ptr) as *const u8,
            a_stride: data.a.desc.row_stride().unwrap_or(hv),
            b_stride: data.b.desc.row_stride().unwrap_or(hv),
            gates_f32,
            a_log: host_ptr(data.a_log.ptr) as *const f32,
            dt_bias: host_ptr(data.dt_bias.ptr) as *const f32,
            pool: host_ptr(state.pool.ptr) as *mut f32,
            state_indices: state.state_indices_host.as_ptr(),
            batch,
            num_q_heads: nq,
            num_k_heads: nk,
            num_v_heads: nv,
            hv,
            k_dim: kd,
            v_dim: vd,
        };
        unsafe { (variant.kernel)(&args) };
        Ok(LaunchInfo::with_variant(variant.name))
    }

    fn causal_conv1d(
        &self,
        ragged: &GatedDeltaRagged<'_>,
        data: &CausalConv1dData<'_>,
        state: CausalConv1dState<'_>,
        opts: &CausalConv1dOpts,
        _lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "causal_conv1d";

        // `x` may be a row-strided window; the rest is contiguous, in `x`'s dtype.
        check_operands_rows(
            OP,
            self.device,
            &[
                Operand { desc: &data.x.desc, device: data.x.device },
                Operand { desc: &data.weight.desc, device: data.weight.device },
            ],
        )?;
        let outs = data.out.parts();
        let mut packed: Vec<Operand<'_>> = vec![
            Operand { desc: &data.weight.desc, device: data.weight.device },
            Operand { desc: &state.pool.desc, device: state.pool.device },
        ];
        packed.extend(outs.iter().map(|(_, o)| Operand { desc: &o.desc, device: o.device }));
        check_operands(OP, self.device, &packed)?;
        if data.weight.desc.shape.rank != 2 {
            return Err(KernelError::ShapeMismatch {
                op: OP,
                expected: "weight [C, W]".into(),
                actual: format!("rank {}", data.weight.desc.shape.rank),
            });
        }
        let (c, wd) = (data.weight.desc.shape.dims[0], data.weight.desc.shape.dims[1]);
        if wd == 0 {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: "conv width W must be at least 1".into(),
            });
        }
        if opts.dilation == 0 {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: "conv dilation must be at least 1".into(),
            });
        }
        let state_len = (wd - 1)
            .checked_mul(opts.dilation)
            .ok_or_else(|| KernelError::InvalidArgument {
                op: OP,
                detail: "conv state length (width - 1) * dilation overflows usize".into(),
            })?;
        let t = ragged.total_tokens as usize;
        let ps = state.pool_size as usize;
        expect_shape(OP, "x", &data.x.desc, &[t, c])?;
        expect_shape(OP, "conv state pool", &state.pool.desc, &[ps, c, state_len])?;
        // The three destinations as (pointer, width): a packed output is one part
        // of all `c` channels.
        let (q, k, v, c_q, c_k) = match &data.out {
            CausalConv1dOut::Packed(out) => {
                expect_shape(OP, "out", &out.desc, &[t, c])?;
                (out.ptr, out.ptr, out.ptr, c, 0)
            }
            CausalConv1dOut::Split { q, k, v } => {
                let width = |name: &str, o: &TensorMut<'_>| -> Result<usize> {
                    if o.desc.shape.rank != 2 || o.desc.shape.dims[0] != t {
                        return Err(KernelError::ShapeMismatch {
                            op: OP,
                            expected: format!("{name} [{t}, width]"),
                            actual: format!("{:?}", &o.desc.shape.dims[..o.desc.shape.rank as usize]),
                        });
                    }
                    Ok(o.desc.shape.dims[1])
                };
                let (wq, wk, wv) = (width("out_q", q)?, width("out_k", k)?, width("out_v", v)?);
                if wq + wk + wv != c {
                    return Err(KernelError::ShapeMismatch {
                        op: OP,
                        expected: format!("out_q + out_k + out_v widths summing to {c}"),
                        actual: format!("{wq} + {wk} + {wv}"),
                    });
                }
                (q.ptr, k.ptr, v.ptr, wq, wk)
            }
        };
        if t > 0 && [q, k, v].contains(&data.x.ptr) {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: "out must not alias x".into(),
            });
        }
        check_ragged(OP, ragged, state.state_indices_host, ps, true)?;
        check_bound(OP, ragged.cu_seqlens_host, opts.max_seq_len_bound)?;

        let variant = CAUSAL_CONV1D.select(&GatedDeltaKey { dtype: data.x.desc.dtype })?;
        let args = ConvArgs {
            x: host_ptr(data.x.ptr) as *const u8,
            x_stride: data.x.desc.row_stride().unwrap_or(c),
            weight: host_ptr(data.weight.ptr) as *const u8,
            out_q: host_ptr(q),
            out_k: host_ptr(k),
            out_v: host_ptr(v),
            c_q,
            c_k,
            pool: host_ptr(state.pool.ptr),
            cu_seqlens: ragged.cu_seqlens_host.as_ptr(),
            state_indices: state.state_indices_host.as_ptr(),
            num_sequences: ragged.num_sequences as usize,
            channels: c,
            width: wd,
            dilation: opts.dilation,
            use_initial_state: opts.use_initial_state,
            silu: opts.silu,
        };
        unsafe { (variant.kernel)(&args) };
        Ok(LaunchInfo::with_variant(variant.name))
    }

    fn gdn_gating(&self, data: &GdnGatingData<'_>, _lc: &LaunchCtx<'_>) -> Result<LaunchInfo> {
        const OP: &str = "gdn_gating";

        // a/b share the storage dtype and may be row-strided; the parameters and
        // outputs are f32.
        check_operands_rows(
            OP,
            self.device,
            &[
                Operand { desc: &data.a.desc, device: data.a.device },
                Operand { desc: &data.b.desc, device: data.b.device },
            ],
        )?;
        check_operands(
            OP,
            self.device,
            &[
                Operand { desc: &data.a_log.desc, device: data.a_log.device },
                Operand { desc: &data.dt_bias.desc, device: data.dt_bias.device },
                Operand { desc: &data.g.desc, device: data.g.device },
                Operand { desc: &data.beta.desc, device: data.beta.device },
            ],
        )?;
        if data.a_log.desc.dtype != DType::F32 {
            return Err(KernelError::DTypeMismatch {
                op: OP,
                expected: DType::F32,
                actual: data.a_log.desc.dtype,
            });
        }
        if data.a.desc.shape.rank != 2 {
            return Err(KernelError::ShapeMismatch {
                op: OP,
                expected: "a [T, HV]".into(),
                actual: format!("rank {}", data.a.desc.shape.rank),
            });
        }
        let (rows, hv) = (data.a.desc.shape.dims[0], data.a.desc.shape.dims[1]);
        expect_shape(OP, "b", &data.b.desc, &[rows, hv])?;
        expect_shape(OP, "a_log", &data.a_log.desc, &[hv])?;
        expect_shape(OP, "dt_bias", &data.dt_bias.desc, &[hv])?;
        expect_shape(OP, "g", &data.g.desc, &[rows, hv])?;
        expect_shape(OP, "beta", &data.beta.desc, &[rows, hv])?;

        let variant = GDN_GATING.select(&GatedDeltaKey { dtype: data.a.desc.dtype })?;
        let args = GatingArgs {
            a: host_ptr(data.a.ptr) as *const u8,
            b: host_ptr(data.b.ptr) as *const u8,
            a_stride: data.a.desc.row_stride().unwrap_or(hv),
            b_stride: data.b.desc.row_stride().unwrap_or(hv),
            a_log: host_ptr(data.a_log.ptr) as *const f32,
            dt_bias: host_ptr(data.dt_bias.ptr) as *const f32,
            g: host_ptr(data.g.ptr) as *mut f32,
            beta: host_ptr(data.beta.ptr) as *mut f32,
            rows,
            hv,
        };
        unsafe { (variant.kernel)(&args) };
        Ok(LaunchInfo::with_variant(variant.name))
    }

    fn ple_ngram_hash(
        &self,
        ragged: &GatedDeltaRagged<'_>,
        data: &PleNgramHashData<'_>,
        state: PleNgramState<'_>,
        _lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "ple_ngram_hash";

        if data.ngram_size < 2 {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!("ngram_size must be >= 2, got {}", data.ngram_size),
            });
        }
        if data.heads_per_ngram == 0 {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: "heads_per_ngram must be >= 1".into(),
            });
        }
        let ctx_len = data.ngram_size - 1;
        let ngram_heads = ctx_len
            .checked_mul(data.heads_per_ngram)
            .ok_or_else(|| KernelError::InvalidArgument {
                op: OP,
                detail: "ngram_heads overflows usize".into(),
            })?;

        // Check device and contiguity for all operands (mixed I32/I64 dtypes).
        let operands = [
            (&data.token_ids.desc, data.token_ids.device, DType::I32),
            (&data.layer_multipliers.desc, data.layer_multipliers.device, DType::I64),
            (&data.head_vocab_sizes.desc, data.head_vocab_sizes.device, DType::I64),
            (&data.head_offsets.desc, data.head_offsets.device, DType::I64),
            (&data.out_ids.desc, data.out_ids.device, DType::I32),
            (&state.pool.desc, state.pool.device, DType::I32),
        ];
        for (desc, dev, expected_dt) in operands {
            if dev != self.device {
                return Err(KernelError::DeviceMismatch { op: OP, expected: self.device, actual: dev });
            }
            if desc.dtype != expected_dt {
                return Err(KernelError::DTypeMismatch { op: OP, expected: expected_dt, actual: desc.dtype });
            }
            if desc.layout != hal_api::shape::Layout::Contiguous {
                return Err(KernelError::UnsupportedConfig {
                    op: OP,
                    detail: "ple_ngram_hash requires contiguous operands".into(),
                });
            }
        }

        let t = ragged.total_tokens as usize;
        let ns = ragged.num_sequences as usize;
        let ps = state.pool_size as usize;
        expect_shape(OP, "token_ids", &data.token_ids.desc, &[t])?;
        expect_shape(OP, "layer_multipliers", &data.layer_multipliers.desc, &[data.ngram_size])?;
        expect_shape(OP, "head_vocab_sizes", &data.head_vocab_sizes.desc, &[ngram_heads])?;
        expect_shape(OP, "head_offsets", &data.head_offsets.desc, &[ngram_heads])?;
        expect_shape(OP, "out_ids", &data.out_ids.desc, &[t, ngram_heads])?;
        expect_shape(OP, "ple ngram state pool", &state.pool.desc, &[ps, ctx_len])?;
        check_ragged(OP, ragged, state.state_indices_host, ps, true)?;

        let vocab_sizes = unsafe {
            core::slice::from_raw_parts(host_ptr(data.head_vocab_sizes.ptr) as *const i64, ngram_heads)
        };
        for (h, &v) in vocab_sizes.iter().enumerate() {
            if v <= 0 {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: format!("head_vocab_sizes[{h}] must be > 0, got {v}"),
                });
            }
        }
        let mult = unsafe {
            core::slice::from_raw_parts(host_ptr(data.layer_multipliers.ptr) as *const i64, data.ngram_size)
        };
        let offsets = unsafe {
            core::slice::from_raw_parts(host_ptr(data.head_offsets.ptr) as *const i64, ngram_heads)
        };
        let tok_ptr = host_ptr(data.token_ids.ptr) as *const i32;
        let out_ptr = host_ptr(data.out_ids.ptr) as *mut i32;
        let pool_ptr = host_ptr(state.pool.ptr) as *mut i32;
        let eos = data.eos_token_id;
        let decode = |v: i32| if v == 0 { eos } else { v.wrapping_sub(1) };
        let encode = |tok: i32| if tok == eos { 0 } else { tok.wrapping_add(1) };

        let mut hist: Vec<i32> = Vec::new();
        let mut shifted = vec![0i32; data.ngram_size];
        for seq in 0..ns {
            let t0 = ragged.cu_seqlens_host[seq] as usize;
            let t1 = ragged.cu_seqlens_host[seq + 1] as usize;
            let seq_len = t1 - t0;
            let slot = state.state_indices_host[seq];
            if slot == PAD_STATE_SLOT {
                for tok in t0..t1 {
                    unsafe {
                        core::ptr::write_bytes(out_ptr.add(tok * ngram_heads), 0, ngram_heads);
                    }
                }
                continue;
            }
            if seq_len == 0 {
                continue;
            }
            let st = unsafe { pool_ptr.add(slot as usize * ctx_len) };
            hist.clear();
            hist.reserve(ctx_len + seq_len);
            for j in 0..ctx_len {
                let encoded = unsafe { *st.add(j) };
                hist.push(decode(encoded));
            }
            for tok in t0..t1 {
                hist.push(unsafe { *tok_ptr.add(tok) });
            }
            for step in 0..seq_len {
                let p = ctx_len + step;
                shifted[0] = hist[p];
                for s in 1..data.ngram_size {
                    let hit_eos = (1..=s).any(|k| hist[p - k] == eos);
                    shifted[s] = if hit_eos { eos } else { hist[p - s] };
                }
                let out_row = unsafe { out_ptr.add((t0 + step) * ngram_heads) };
                for ngram in 2..=data.ngram_size {
                    let mut mixed = (shifted[0] as i64).wrapping_mul(mult[0]);
                    for pos in 1..ngram {
                        mixed ^= (shifted[pos] as i64).wrapping_mul(mult[pos]);
                    }
                    let base_h = (ngram - 2) * data.heads_per_ngram;
                    for k in 0..data.heads_per_ngram {
                        let h = base_h + k;
                        let rem = mixed.rem_euclid(vocab_sizes[h]);
                        unsafe {
                            *out_row.add(h) = rem.wrapping_add(offsets[h]) as i32;
                        }
                    }
                }
            }
            for j in 0..ctx_len {
                unsafe {
                    *st.add(j) = encode(hist[seq_len + j]);
                }
            }
        }
        Ok(LaunchInfo::with_variant("scalar_ple_ngram_hash"))
    }
}

#[cfg(test)]
mod tests {
    use hal_api::element::{bf16, f16};

    use super::*;

    #[test]
    fn dispatch_is_keyed_by_dtype() {
        let name = |d| GATED_DELTA_PREFILL.select(&GatedDeltaKey { dtype: d }).map(|v| v.name);
        assert_eq!(name(DType::F32).unwrap(), "scalar_f32");
        assert_eq!(name(DType::F16).unwrap(), "scalar_f16");
        assert_eq!(name(DType::Bf16).unwrap(), "scalar_bf16");
        // Unsupported dtype: no candidate matches, uniform error.
        assert!(matches!(
            GATED_DELTA_DECODE.select(&GatedDeltaKey { dtype: DType::F64 }),
            Err(KernelError::UnsupportedConfig { .. })
        ));
    }

    /// Independent plain-Rust oracle for the prefill recurrence: Vec-indexed,
    /// no shared scratch, exactly the contract's arithmetic. Returns the output
    /// rows and the final pool contents.
    #[allow(clippy::too_many_arguments)]
    fn ref_prefill<E: Element>(
        q: &[E], k: &[E], v: &[E], g: &[f32], beta: &[f32],
        cu: &[i32], slots: &[i32], pool_init: &[f32],
        nq: usize, nk: usize, nv: usize, hv: usize, kd: usize, vd: usize,
        use_init: bool,
    ) -> (Vec<E>, Vec<f32>) {
        let t = *cu.last().unwrap() as usize;
        let mut out = vec![E::from_f32(0.0); t * hv * vd];
        let mut pool = pool_init.to_vec();
        let slab = hv * vd * kd;
        let (qg, kg, vg) = (hv / nq, hv / nk, hv / nv);
        for (seq, w) in cu.windows(2).enumerate() {
            let (t0, t1) = (w[0] as usize, w[1] as usize);
            let slot = slots[seq] as usize;
            for h in 0..hv {
                let base = slot * slab + h * vd * kd;
                if !use_init {
                    for i in 0..vd * kd { pool[base + i] = 0.0; }
                }
                let (qh, kh, vh) = (h / qg, h / kg, h / vg);
                for tok in t0..t1 {
                    let (alpha, bta) = (g[tok * hv + h], beta[tok * hv + h]);
                    let mut u = vec![0.0f32; vd];
                    for vi in 0..vd {
                        let mut sk = 0.0f32;
                        for ki in 0..kd {
                            let sval = pool[base + vi * kd + ki] * alpha;
                            pool[base + vi * kd + ki] = sval;
                            sk += sval * k[(tok * nk + kh) * kd + ki].to_f32();
                        }
                        u[vi] = v[(tok * nv + vh) * vd + vi].to_f32() - sk;
                    }
                    for vi in 0..vd {
                        let bu = bta * u[vi];
                        let mut oq = 0.0f32;
                        for ki in 0..kd {
                            let sval = pool[base + vi * kd + ki] + bu * k[(tok * nk + kh) * kd + ki].to_f32();
                            pool[base + vi * kd + ki] = sval;
                            oq += sval * q[(tok * nq + qh) * kd + ki].to_f32();
                        }
                        out[(tok * hv + h) * vd + vi] = E::from_f32(oq);
                    }
                }
            }
        }
        (out, pool)
    }

    /// Independent oracle for decode: forms the gates from the raw projections,
    /// one step per batch row.
    #[allow(clippy::too_many_arguments)]
    fn ref_decode<E: Element>(
        q: &[E], k: &[E], v: &[E], a: &[f32], b: &[f32], a_log: &[f32], dt: &[f32],
        slots: &[i32], pool_init: &[f32],
        nq: usize, nk: usize, nv: usize, hv: usize, kd: usize, vd: usize, batch: usize,
    ) -> (Vec<E>, Vec<f32>) {
        let mut out = vec![E::from_f32(0.0); batch * hv * vd];
        let mut pool = pool_init.to_vec();
        let slab = hv * vd * kd;
        let (qg, kg, vg) = (hv / nq, hv / nk, hv / nv);
        for j in 0..batch {
            let slot = slots[j] as usize;
            for h in 0..hv {
                let base = slot * slab + h * vd * kd;
                let (qh, kh, vh) = (h / qg, h / kg, h / vg);
                let x = a[j * hv + h] + dt[h];
                let sp = x.max(0.0) + (-x.abs()).exp().ln_1p();
                let alpha = (-a_log[h].exp() * sp).exp();
                let bta = 1.0 / (1.0 + (-b[j * hv + h]).exp());
                let mut u = vec![0.0f32; vd];
                for vi in 0..vd {
                    let mut sk = 0.0f32;
                    for ki in 0..kd {
                        let sval = pool[base + vi * kd + ki] * alpha;
                        pool[base + vi * kd + ki] = sval;
                        sk += sval * k[(j * nk + kh) * kd + ki].to_f32();
                    }
                    u[vi] = v[(j * nv + vh) * vd + vi].to_f32() - sk;
                }
                for vi in 0..vd {
                    let bu = bta * u[vi];
                    let mut oq = 0.0f32;
                    for ki in 0..kd {
                        let sval = pool[base + vi * kd + ki] + bu * k[(j * nk + kh) * kd + ki].to_f32();
                        pool[base + vi * kd + ki] = sval;
                        oq += sval * q[(j * nq + qh) * kd + ki].to_f32();
                    }
                    out[(j * hv + h) * vd + vi] = E::from_f32(oq);
                }
            }
        }
        (out, pool)
    }

    /// Deterministic sinusoidal fill rounded through storage dtype `E`.
    fn fill<E: Element>(n: usize, s: f32, phase: f32) -> Vec<E> {
        (0..n).map(|i| E::from_f32((i as f32 * s + phase).sin())).collect()
    }

    /// Runs the registered prefill variant against the oracle for one `E`.
    /// GQA layout (4 q heads share 2 k/v heads → HV = 4), two ragged sequences,
    /// checked both from zero and from a seeded initial state.
    fn check_prefill<E: Element + std::fmt::Debug>(tol: f32) {
        let (nq, nk, nv, kd, vd) = (4usize, 2usize, 2usize, 3usize, 2usize);
        let hv = nq.max(nv);
        let cu = [0i32, 2, 5];
        let t = 5usize;
        let slots = [1i32, 0];
        let pool_size = 2usize;
        let slab = hv * vd * kd;

        let q = fill::<E>(t * nq * kd, 0.3, 0.1);
        let k = fill::<E>(t * nk * kd, 0.4, 0.2);
        let v = fill::<E>(t * nv * vd, 0.5, 0.3);
        // α ∈ (0,1], β ∈ [0,1].
        let g: Vec<f32> = (0..t * hv).map(|i| 0.5 + 0.4 * (i as f32 * 0.2).cos()).collect();
        let beta: Vec<f32> = (0..t * hv).map(|i| 0.5 + 0.4 * (i as f32 * 0.15).sin()).collect();
        let pool_init: Vec<f32> = (0..pool_size * slab).map(|i| (i as f32 * 0.05).sin() * 0.2).collect();

        for &use_init in &[false, true] {
            let (exp_out, exp_pool) = ref_prefill::<E>(
                &q, &k, &v, &g, &beta, &cu, &slots, &pool_init, nq, nk, nv, hv, kd, vd, use_init,
            );
            let mut got_out = vec![E::from_f32(0.0); t * hv * vd];
            let mut got_pool = pool_init.clone();
            let args = PrefillArgs {
                q: q.as_ptr() as *const u8,
                k: k.as_ptr() as *const u8,
                v: v.as_ptr() as *const u8,
                g: g.as_ptr(),
                beta: beta.as_ptr(),
                out: got_out.as_mut_ptr() as *mut u8,
                pool: got_pool.as_mut_ptr(),
                cu_seqlens: cu.as_ptr(),
                state_indices: slots.as_ptr(),
                num_sequences: cu.len() - 1,
                num_q_heads: nq,
                num_k_heads: nk,
                num_v_heads: nv,
                hv,
                k_dim: kd,
                v_dim: vd,
                use_initial_state: use_init,
            };
            let variant = GATED_DELTA_PREFILL.select(&GatedDeltaKey { dtype: E::DTYPE }).unwrap();
            unsafe { (variant.kernel)(&args) };
            for (a, b) in got_out.iter().zip(&exp_out) {
                assert!((a.to_f32() - b.to_f32()).abs() <= tol, "prefill out: {a:?} vs {b:?}");
            }
            for (a, b) in got_pool.iter().zip(&exp_pool) {
                assert!((a - b).abs() <= tol, "prefill state: {a} vs {b}");
            }
        }
    }

    #[test]
    fn prefill_matches_oracle() {
        check_prefill::<f32>(1e-5);
        check_prefill::<f16>(2e-2);
        check_prefill::<bf16>(1e-1);
    }

    /// Runs the registered decode variant against the oracle for one `E`.
    /// GVA layout (2 q heads, 4 v heads → HV = 4), a batch of 3 rows over a
    /// seeded pool, with gates formed in-kernel from raw projections.
    fn check_decode<E: Element + std::fmt::Debug>(tol: f32) {
        let (nq, nk, nv, kd, vd) = (2usize, 2usize, 4usize, 3usize, 2usize);
        let hv = nq.max(nv);
        let batch = 3usize;
        let slots = [2i32, 0, 1];
        let pool_size = 3usize;
        let slab = hv * vd * kd;

        let q = fill::<E>(batch * nq * kd, 0.3, 0.1);
        let k = fill::<E>(batch * nk * kd, 0.4, 0.2);
        let v = fill::<E>(batch * nv * vd, 0.5, 0.3);
        let a: Vec<f32> = (0..batch * hv).map(|i| (i as f32 * 0.11).sin()).collect();
        let b: Vec<f32> = (0..batch * hv).map(|i| (i as f32 * 0.13).cos()).collect();
        let a_log: Vec<f32> = (0..hv).map(|i| -1.0 + i as f32 * 0.2).collect();
        let dt_bias: Vec<f32> = (0..hv).map(|i| 0.1 * i as f32).collect();
        let pool_init: Vec<f32> = (0..pool_size * slab).map(|i| (i as f32 * 0.05).cos() * 0.2).collect();

        let (exp_out, exp_pool) = ref_decode::<E>(
            &q, &k, &v, &a, &b, &a_log, &dt_bias, &slots, &pool_init, nq, nk, nv, hv, kd, vd, batch,
        );
        let mut got_out = vec![E::from_f32(0.0); batch * hv * vd];
        let mut got_pool = pool_init.clone();
        let args = DecodeArgs {
            q: q.as_ptr() as *const u8,
            k: k.as_ptr() as *const u8,
            v: v.as_ptr() as *const u8,
            out: got_out.as_mut_ptr() as *mut u8,
            a: a.as_ptr() as *const u8,
            b: b.as_ptr() as *const u8,
            a_stride: hv,
            b_stride: hv,
            gates_f32: true,
            a_log: a_log.as_ptr(),
            dt_bias: dt_bias.as_ptr(),
            pool: got_pool.as_mut_ptr(),
            state_indices: slots.as_ptr(),
            batch,
            num_q_heads: nq,
            num_k_heads: nk,
            num_v_heads: nv,
            hv,
            k_dim: kd,
            v_dim: vd,
        };
        let variant = GATED_DELTA_DECODE.select(&GatedDeltaKey { dtype: E::DTYPE }).unwrap();
        unsafe { (variant.kernel)(&args) };
        for (x, y) in got_out.iter().zip(&exp_out) {
            assert!((x.to_f32() - y.to_f32()).abs() <= tol, "decode out: {x:?} vs {y:?}");
        }
        for (x, y) in got_pool.iter().zip(&exp_pool) {
            assert!((x - y).abs() <= tol, "decode state: {x} vs {y}");
        }
    }

    #[test]
    fn decode_matches_oracle() {
        check_decode::<f32>(1e-5);
        check_decode::<f16>(2e-2);
        check_decode::<bf16>(1e-1);
    }

    /// Runs the registered conv variant for `E` over a ragged batch; returns
    /// `(out, pool)`.
    #[allow(clippy::too_many_arguments)]
    fn run_conv<E: Element>(
        x: &[E], w: &[E], pool: &[E], cu: &[i32], slots: &[i32],
        c: usize, wd: usize, use_init: bool, silu: bool,
    ) -> (Vec<E>, Vec<E>) {
        let t = *cu.last().unwrap() as usize;
        let mut out = vec![E::from_f32(0.0); t * c];
        let mut pool = pool.to_vec();
        let args = ConvArgs {
            x: x.as_ptr() as *const u8,
            x_stride: c,
            weight: w.as_ptr() as *const u8,
            out_q: out.as_mut_ptr() as *mut u8,
            out_k: out.as_mut_ptr() as *mut u8,
            out_v: out.as_mut_ptr() as *mut u8,
            c_q: c,
            c_k: 0,
            pool: pool.as_mut_ptr() as *mut u8,
            cu_seqlens: cu.as_ptr(),
            state_indices: slots.as_ptr(),
            num_sequences: cu.len() - 1,
            channels: c,
            width: wd,
            dilation: 1,
            use_initial_state: use_init,
            silu,
        };
        let variant = CAUSAL_CONV1D.select(&GatedDeltaKey { dtype: E::DTYPE }).unwrap();
        unsafe { (variant.kernel)(&args) };
        (out, pool)
    }

    /// Independent f64 oracle: prepend the `W − 1` state columns (or zeros) to
    /// each sequence, slide the full window, keep the last `W − 1` as state.
    #[allow(clippy::too_many_arguments)]
    fn ref_conv<E: Element>(
        x: &[E], w: &[E], pool: &[E], cu: &[i32], slots: &[i32],
        c: usize, wd: usize, use_init: bool, silu: bool,
    ) -> (Vec<f64>, Vec<f64>) {
        let t = *cu.last().unwrap() as usize;
        let mut out = vec![0.0f64; t * c];
        let mut pool: Vec<f64> = pool.iter().map(|v| v.to_f32() as f64).collect();
        for (seq, b) in cu.windows(2).enumerate() {
            let (t0, t1) = (b[0] as usize, b[1] as usize);
            let slot = slots[seq] as usize;
            for ch in 0..c {
                let st = (slot * c + ch) * (wd - 1);
                let mut xs: Vec<f64> = (0..wd - 1)
                    .map(|j| if use_init { pool[st + j] } else { 0.0 })
                    .collect();
                xs.extend((t0..t1).map(|tok| x[tok * c + ch].to_f32() as f64));
                for (i, tok) in (t0..t1).enumerate() {
                    let mut acc: f64 =
                        (0..wd).map(|j| w[ch * wd + j].to_f32() as f64 * xs[i + j]).sum();
                    if silu {
                        acc /= 1.0 + (-acc).exp();
                    }
                    out[tok * c + ch] = acc;
                }
                let tail = &xs[xs.len() - (wd - 1)..];
                pool[st..st + wd - 1].copy_from_slice(tail);
            }
        }
        (out, pool)
    }

    /// Conv against the oracle for one `E`: three sequences — one longer than
    /// the window, one shorter than `W − 1` (its state reaches back into the
    /// seed), one empty (state passes through) — with and without seed/SiLU.
    /// Then a chunked continuation must reproduce the single pass bit for bit:
    /// the window only holds stored values, so the split is exact.
    fn check_conv<E: Element + std::fmt::Debug + PartialEq>(tol: f64) {
        let (c, wd) = (3usize, 4usize);
        let cu = [0i32, 6, 7, 7];
        let slots = [2i32, 0, 1];
        let t = 7usize;
        let x = fill::<E>(t * c, 0.37, 0.2);
        let w = fill::<E>(c * wd, 0.61, 0.4);
        let seed = fill::<E>(3 * c * (wd - 1), 0.23, 0.9);

        for &(use_init, silu) in &[(false, false), (true, false), (true, true)] {
            let (got_out, got_pool) = run_conv(&x, &w, &seed, &cu, &slots, c, wd, use_init, silu);
            let (exp_out, exp_pool) = ref_conv(&x, &w, &seed, &cu, &slots, c, wd, use_init, silu);
            for (g, e) in got_out.iter().zip(&exp_out) {
                assert!((g.to_f32() as f64 - e).abs() <= tol, "conv out: {g:?} vs {e}");
            }
            for (g, e) in got_pool.iter().zip(&exp_pool) {
                assert_eq!(g.to_f32() as f64, *e, "conv state must be exact copies");
            }
        }

        // Single pass over one 6-token sequence vs. chunks of 1, 2, 3 tokens.
        let full = &x[..6 * c];
        let (one_out, one_pool) = run_conv(full, &w, &seed, &[0, 6], &[1], c, wd, true, true);
        let mut pool = seed.clone();
        let mut out = Vec::new();
        for (lo, hi) in [(0usize, 1usize), (1, 3), (3, 6)] {
            let n = (hi - lo) as i32;
            let (o, p) = run_conv(&full[lo * c..hi * c], &w, &pool, &[0, n], &[1], c, wd, true, true);
            out.extend(o);
            pool = p;
        }
        assert_eq!(out, one_out, "chunked conv output");
        assert_eq!(pool, one_pool, "chunked conv state");
    }

    #[test]
    fn conv_matches_oracle_and_chunks_exactly() {
        check_conv::<f32>(1e-5);
        check_conv::<f16>(1e-2);
        check_conv::<bf16>(5e-2);
    }

    /// Gating is `decode_gates` element-wise: the exact values decode forms.
    #[test]
    fn gating_matches_decode_gates() {
        let (rows, hv) = (3usize, 4usize);
        let a = fill::<bf16>(rows * hv, 0.7, 0.1);
        let b = fill::<bf16>(rows * hv, 0.9, 0.5);
        let a_log: Vec<f32> = (0..hv).map(|i| -1.0 + i as f32 * 0.4).collect();
        let dt_bias: Vec<f32> = (0..hv).map(|i| 0.2 * i as f32 - 0.3).collect();
        let mut g = vec![0.0f32; rows * hv];
        let mut beta = vec![0.0f32; rows * hv];
        let args = GatingArgs {
            a: a.as_ptr() as *const u8,
            b: b.as_ptr() as *const u8,
            a_stride: hv,
            b_stride: hv,
            a_log: a_log.as_ptr(),
            dt_bias: dt_bias.as_ptr(),
            g: g.as_mut_ptr(),
            beta: beta.as_mut_ptr(),
            rows,
            hv,
        };
        let variant = GDN_GATING.select(&GatedDeltaKey { dtype: DType::Bf16 }).unwrap();
        assert_eq!(variant.name, "scalar_bf16");
        unsafe { (variant.kernel)(&args) };
        for i in 0..rows * hv {
            let h = i % hv;
            let want = decode_gates(a[i].to_f32(), b[i].to_f32(), a_log[h], dt_bias[h]);
            assert_eq!((g[i], beta[i]), want);
            assert!(g[i] > 0.0 && g[i] <= 1.0 && (0.0..=1.0).contains(&beta[i]));
        }
    }
}
