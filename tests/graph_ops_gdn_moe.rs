//! Phase 0 graph-capture feasibility for the GDN, MoE and FP8 grouped-GEMM ops.
//!
//! Each test asks one operator the question [`common::check_capturable`]
//! documents: can it be recorded into a CUDA graph and replayed, bit for bit,
//! against the live contents of its inputs? Shapes are decode-like. Host values
//! the ops read (slot indices, expert counts, workspace sizes, `expected_m`) are
//! baked into the graph, so they are fixed per test.
//!
//! Ops that update state in place (GDN decode, the conv state) are checked
//! from a pristine state each run. The body starts with a `copy_d2d` that
//! restores the state pool from an untouched copy, on the same stream, so that
//! restore is part of what gets captured. Without it the second replay would
//! start from the first replay's state and differ from the eager run for a
//! reason that has nothing to do with capture.
//!
//! Run with e.g.
//! `cargo test --offline --features velos_kernels,cutlass_moe,deepgemm --test graph_ops_gdn_moe -- --nocapture --test-threads=1`.
#![cfg(any(feature = "velos_kernels", feature = "cutlass_moe", feature = "deepgemm"))]
#![allow(unused_imports, dead_code)]

mod common;

use std::marker::PhantomData;

use common::{Dev, check_capturable, expect_capturable};
use hal_api::dtype::DType;
use hal_api::memory::Workspace;
use hal_api::ops::gated_delta::{
    CausalConv1dData, CausalConv1dOpts, CausalConv1dState, GatedDeltaDecodeData, GatedDeltaRagged,
    GatedDeltaShape, GatedDeltaState, GdnGatingData,
};
use hal_api::ops::matmul::GroupedForm;
use hal_api::ops::moe::{MoeLayout, MoePermuteData, MoeUnpermuteData};

fn sample(seed: usize) -> f32 {
    let mut x = (seed as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    ((x & 0xFFFF) as f32 / 65535.0) - 0.5
}

fn vals(n: usize, salt: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|i| sample(i * 7919 + salt) * scale).collect()
}

fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| half::bf16::from_f32(x).to_le_bytes()).collect()
}

fn ws(dev: &Dev, bytes: usize) -> Workspace<'static> {
    Workspace { ptr: dev.device_buf(bytes), size: bytes, lifetime: PhantomData }
}

// ── Gated DeltaNet ───────────────────────────────────────────────────────────

/// Qwen3.5-like decode: 4 q/k heads, 8 value heads, head dims 128.
#[cfg(feature = "velos_kernels")]
#[test]
fn gated_delta_decode() {
    let Some(dev) = Dev::open(0) else { return };
    let shape = GatedDeltaShape {
        num_q_heads: 4,
        num_k_heads: 4,
        num_v_heads: 8,
        head_k_dim: 128,
        head_v_dim: 128,
    };
    let (batch, hv, kd, vd) = (4usize, 8usize, 128usize, 128usize);
    let (nq, nk, nv) = (4usize, 4usize, 8usize);
    let (pool_size, slots) = (8u32, vec![5i32, 0, 3, 6]);

    let q = dev.upload_bf16(&vals(batch * nq * kd, 1, 1.0));
    let k = dev.upload_bf16(&vals(batch * nk * kd, 2, 1.0));
    let v = dev.upload_bf16(&vals(batch * nv * vd, 3, 1.0));
    let out = dev.device_buf(batch * hv * vd * 2);
    let a = dev.upload_f32(&vals(batch * hv, 4, 1.0));
    let b = dev.upload_f32(&vals(batch * hv, 5, 1.0));
    let a_log = dev.upload_f32(&vals(hv, 6, 1.0));
    let dt_bias = dev.upload_f32(&vals(hv, 7, 1.0));
    let init = vals(pool_size as usize * hv * vd * kd, 8, 0.5);
    let pool_bytes = init.len() * 4;
    let pool = dev.upload_f32(&init);
    let pristine = dev.upload_f32(&init);
    let state_indices = dev.upload_i32(&slots);

    let body = |exec: &hal_api::Executor| -> hal_api::error::Result<()> {
        exec.copy_d2d(pool, pristine, pool_bytes)?; // restore the state: see module docs
        let data = GatedDeltaDecodeData {
            q: dev.tref(q, DType::Bf16, &[batch, nq, kd]),
            k: dev.tref(k, DType::Bf16, &[batch, nk, kd]),
            v: dev.tref(v, DType::Bf16, &[batch, nv, vd]),
            out: dev.tmut(out, DType::Bf16, &[batch, hv, vd]),
            a: dev.tref(a, DType::F32, &[batch, hv]),
            b: dev.tref(b, DType::F32, &[batch, hv]),
            a_log: dev.tref(a_log, DType::F32, &[hv]),
            dt_bias: dev.tref(dt_bias, DType::F32, &[hv]),
        };
        let state = GatedDeltaState {
            pool: dev.tmut(pool, DType::F32, &[pool_size as usize, hv, vd, kd]),
            state_indices,
            state_indices_host: &slots,
            pool_size,
        };
        exec.gated_delta_decode(&shape, &data, state).map(|_| ())
    };
    let change = |d: &Dev| d.write(q, &bf16_bytes(&vals(batch * nq * kd, 99, 1.0)));
    let outs = [(out, batch * hv * vd * 2), (pool, pool_bytes)];
    expect_capturable("gated_delta_decode", check_capturable(&dev, "gated_delta_decode", &outs, &body, Some(&change)));
}

/// Decode form of the causal conv: one token per sequence, rolling state.
#[cfg(feature = "velos_kernels")]
#[test]
fn causal_conv1d_decode() {
    let Some(dev) = Dev::open(0) else { return };
    let (t, c, w) = (4usize, 2048usize, 4usize);
    let (pool_size, slots) = (8u32, vec![5i32, 0, 3, 6]);
    let cu_host = vec![0i32, 1, 2, 3, 4];

    let x = dev.upload_bf16(&vals(t * c, 11, 1.0));
    let weight = dev.upload_bf16(&vals(c * w, 12, 1.0));
    let out = dev.device_buf(t * c * 2);
    let init = bf16_bytes(&vals(pool_size as usize * c * (w - 1), 13, 1.0));
    let pool = dev.upload(&init);
    let pristine = dev.upload(&init);
    let state_indices = dev.upload_i32(&slots);
    let cu = dev.upload_i32(&cu_host);

    let body = |exec: &hal_api::Executor| -> hal_api::error::Result<()> {
        exec.copy_d2d(pool, pristine, init.len())?;
        let ragged = GatedDeltaRagged {
            cu_seqlens_host: &cu_host,
            cu_seqlens: cu,
            num_sequences: 4,
            total_tokens: 4,
        };
        let data = CausalConv1dData {
            x: dev.tref(x, DType::Bf16, &[t, c]),
            weight: dev.tref(weight, DType::Bf16, &[c, w]),
            out: dev.tmut(out, DType::Bf16, &[t, c]).into(),
        };
        let state = CausalConv1dState {
            pool: dev.tmut(pool, DType::Bf16, &[pool_size as usize, c, w - 1]),
            state_indices,
            state_indices_host: &slots,
            pool_size,
        };
        let mut opts = CausalConv1dOpts::default();
        opts.use_initial_state = true;
        opts.silu = true;
        exec.causal_conv1d(&ragged, &data, state, &opts).map(|_| ())
    };
    let change = |d: &Dev| d.write(x, &bf16_bytes(&vals(t * c, 98, 1.0)));
    let outs = [(out, t * c * 2), (pool, init.len())];
    expect_capturable("causal_conv1d_decode", check_capturable(&dev, "causal_conv1d_decode", &outs, &body, Some(&change)));
}

#[cfg(feature = "velos_kernels")]
#[test]
fn gdn_gating() {
    let Some(dev) = Dev::open(0) else { return };
    let (t, hv) = (4usize, 8usize);
    let a = dev.upload_bf16(&vals(t * hv, 21, 1.0));
    let b = dev.upload_bf16(&vals(t * hv, 22, 1.0));
    let a_log = dev.upload_f32(&vals(hv, 23, 1.0));
    let dt_bias = dev.upload_f32(&vals(hv, 24, 1.0));
    let g = dev.device_buf(t * hv * 4);
    let beta = dev.device_buf(t * hv * 4);

    let body = |exec: &hal_api::Executor| -> hal_api::error::Result<()> {
        let data = GdnGatingData {
            a: dev.tref(a, DType::Bf16, &[t, hv]),
            b: dev.tref(b, DType::Bf16, &[t, hv]),
            a_log: dev.tref(a_log, DType::F32, &[hv]),
            dt_bias: dev.tref(dt_bias, DType::F32, &[hv]),
            g: dev.tmut(g, DType::F32, &[t, hv]),
            beta: dev.tmut(beta, DType::F32, &[t, hv]),
        };
        exec.gdn_gating(&data).map(|_| ())
    };
    let change = |d: &Dev| d.write(a, &bf16_bytes(&vals(t * hv, 97, 1.0)));
    let outs = [(g, t * hv * 4), (beta, t * hv * 4)];
    expect_capturable("gdn_gating", check_capturable(&dev, "gdn_gating", &outs, &body, Some(&change)));
}

/// Router top-k for one `[tokens, experts]` logits matrix. 256 experts takes
/// vLLM's fused warp kernel; 1000 takes its workspace-backed fallback.
#[cfg(feature = "velos_kernels")]
fn topk_case(name: &str, tokens: usize, experts: usize, k: usize) {
    let Some(dev) = Dev::open(0) else { return };
    let logits = dev.upload_bf16(&vals(tokens * experts, 31, 6.0));
    let weights = dev.device_buf(tokens * k * 4);
    let ids = dev.device_buf(tokens * k * 4);
    let scratch = ws(&dev, dev.exec.moe_topk_softmax_workspace_size(tokens, experts));

    let body = |exec: &hal_api::Executor| -> hal_api::error::Result<()> {
        exec.moe_topk_softmax(
            dev.tmut(weights, DType::F32, &[tokens, k]),
            dev.tmut(ids, DType::I32, &[tokens, k]),
            dev.tref(logits, DType::Bf16, &[tokens, experts]),
            true,
            scratch,
        )
        .map(|_| ())
    };
    let change = |d: &Dev| d.write(logits, &bf16_bytes(&vals(tokens * experts, 96, 6.0)));
    let outs = [(weights, tokens * k * 4), (ids, tokens * k * 4)];
    expect_capturable(name, check_capturable(&dev, name, &outs, &body, Some(&change)));
}

#[cfg(feature = "velos_kernels")]
#[test]
fn moe_topk_softmax_fused() {
    topk_case("moe_topk_softmax_fused", 8, 256, 8);
}

#[cfg(feature = "velos_kernels")]
#[test]
fn moe_topk_softmax_workspace_fallback() {
    topk_case("moe_topk_softmax_workspace_fallback", 8, 1000, 8);
}

/// Expert ids in `0..experts`, every 97th slot out of range so the dropped-slot
/// path runs too (same generator as tests/moe.rs).
fn route_ids(slots: usize, experts: usize, seed: usize) -> Vec<i32> {
    (0..slots)
        .map(|s| match s % 97 {
            50 => -1,
            96 => (experts + 5) as i32,
            _ => (((sample(seed + s) + 0.5) * experts as f32) as usize).min(experts - 1) as i32,
        })
        .collect()
}

/// Tight-layout offsets `[E + 1]` a permutation of `ids` produces, on the host.
fn tight_offsets(ids: &[i32], experts: usize) -> Vec<i32> {
    let mut counts = vec![0i32; experts];
    for &id in ids.iter().filter(|&&id| (0..experts as i32).contains(&id)) {
        counts[id as usize] += 1;
    }
    let mut offsets = vec![0i32];
    for c in counts {
        offsets.push(offsets.last().unwrap() + c);
    }
    offsets
}

/// `moe_permute` (with its activation gather), optionally followed by
/// `moe_unpermute` over the gathered rows as stand-in expert outputs.
#[cfg(feature = "velos_kernels")]
fn permute_case(name: &str, with_unpermute: bool, tokens: usize, layout: MoeLayout) {
    let Some(dev) = Dev::open(0) else { return };
    let (k, experts, hidden) = (8usize, 256usize, 512usize);
    let rows = layout.capacity(tokens * k, experts);
    let ids_host = route_ids(tokens * k, experts, 5);

    let ids = dev.upload_i32(&ids_host);
    let offs = dev.device_buf((experts + 1) * 4);
    let row_tokens = dev.upload_i32(&vec![-9; rows]);
    let row_experts = dev.upload_i32(&vec![-9; rows]);
    let slot_rows = dev.device_buf(tokens * k * 4);
    let x = dev.upload_bf16(&vals(tokens * hidden, 41, 3.0));
    let gathered = dev.upload_bf16(&vec![1234.0; rows * hidden]);
    let weights = dev.upload_f32(&vals(tokens * k, 42, 1.0).iter().map(|v| v + 0.6).collect::<Vec<_>>());
    let out = dev.device_buf(tokens * hidden * 2);
    let scratch = ws(&dev, dev.exec.moe_permute_workspace_size(tokens, k, experts));

    let body = |exec: &hal_api::Executor| -> hal_api::error::Result<()> {
        let data = MoePermuteData {
            ids: dev.tref(ids, DType::I32, &[tokens, k]),
            token_mask: None,
            layout,
            expert_offsets: dev.tmut(offs, DType::I32, &[experts + 1]),
            row_tokens: dev.tmut(row_tokens, DType::I32, &[rows]),
            row_experts: Some(dev.tmut(row_experts, DType::I32, &[rows])),
            slot_rows: dev.tmut(slot_rows, DType::I32, &[tokens, k]),
            gather: Some((
                dev.tmut(gathered, DType::Bf16, &[rows, hidden]),
                dev.tref(x, DType::Bf16, &[tokens, hidden]),
            )),
        };
        exec.moe_permute(data, scratch)?;
        if with_unpermute {
            exec.moe_unpermute(MoeUnpermuteData {
                out: dev.tmut(out, DType::Bf16, &[tokens, hidden]),
                expert_out: dev.tref(gathered, DType::Bf16, &[rows, hidden]),
                weights: dev.tref(weights, DType::F32, &[tokens, k]),
                slot_rows: dev.tref(slot_rows, DType::I32, &[tokens, k]),
                shared: None,
                shared_gate: None,
                residual: None,
            })?;
        }
        Ok(())
    };
    // The next decode step routes differently and carries other activations.
    // The grid is fixed by the shape, so the graph must follow the new ids.
    let change = |d: &Dev| {
        d.write(ids, &route_ids(tokens * k, experts, 123).iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        d.write(x, &bf16_bytes(&vals(tokens * hidden, 95, 3.0)));
    };
    let mut outs = vec![
        (offs, (experts + 1) * 4),
        (row_tokens, rows * 4),
        (row_experts, rows * 4),
        (slot_rows, tokens * k * 4),
        (gathered, rows * hidden * 2),
    ];
    if with_unpermute {
        outs.push((out, tokens * hidden * 2));
    }
    expect_capturable(name, check_capturable(&dev, name, &outs, &body, Some(&change)));
}

#[cfg(feature = "velos_kernels")]
#[test]
fn moe_permute() {
    permute_case("moe_permute", false, 8, MoeLayout::TIGHT);
}

#[cfg(feature = "velos_kernels")]
#[test]
fn moe_permute_then_unpermute() {
    permute_case("moe_permute_then_unpermute", true, 8, MoeLayout::TIGHT);
}

#[cfg(feature = "velos_kernels")]
#[test]
fn moe_aligned_permute_then_unpermute() {
    permute_case("moe_aligned_permute_then_unpermute", true, 32, MoeLayout { align: 16 });
}

#[cfg(feature = "velos_kernels")]
#[test]
fn moe_multiblock_permute_then_unpermute() {
    permute_case("moe_multiblock_permute_then_unpermute", true, 513, MoeLayout::TIGHT);
}

/// CUTLASS bf16 grouped GEMM over tight expert offsets, a 64-row decode shape.
#[cfg(feature = "cutlass_moe")]
#[test]
fn grouped_gemm_cutlass() {
    let Some(dev) = Dev::open(0) else { return };
    let (tokens, top_k, experts, n, k) = (8usize, 8usize, 64usize, 512usize, 256usize);
    let rows = tokens * top_k;
    let offsets_host = tight_offsets(&route_ids(rows, experts, 7), experts);

    let a = dev.upload_bf16(&vals(rows * k, 51, 1.0));
    let b = dev.upload_bf16(&vals(experts * n * k, 52, 0.5));
    let offsets = dev.upload_i32(&offsets_host);
    let out = dev.device_buf(rows * n * 2);
    let scratch = ws(&dev, dev.exec.grouped_gemm_workspace_size(experts));

    let body = |exec: &hal_api::Executor| -> hal_api::error::Result<()> {
        exec.grouped_gemm(
            dev.tmut(out, DType::Bf16, &[rows, n]),
            dev.tref(a, DType::Bf16, &[rows, k]),
            dev.tref(b, DType::Bf16, &[experts, n, k]),
            GroupedForm::Offsets { expert_offsets: dev.tref(offsets, DType::I32, &[experts + 1]) },
            scratch,
        )
        .map(|_| ())
    };
    // Other routing next step: the per-expert row counts change, the shape does not.
    let change = |d: &Dev| {
        let next = tight_offsets(&route_ids(rows, experts, 321), experts);
        d.write(offsets, &next.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        d.write(a, &bf16_bytes(&vals(rows * k, 94, 1.0)));
    };
    let outs = [(out, rows * n * 2)];
    expect_capturable("grouped_gemm_cutlass", check_capturable(&dev, "grouped_gemm_cutlass", &outs, &body, Some(&change)));
}

// ── FP8 (DeepGEMM) ───────────────────────────────────────────────────────────

/// FP8 e4m3 bytes without the NaN encodings (`0x7F` / `0xFF`): magnitudes below
/// `0x70`, any sign.
#[cfg(feature = "deepgemm")]
fn fp8_bytes(n: usize, salt: usize) -> Vec<u8> {
    (0..n)
        .map(|i| {
            let r = ((sample(i * 31 + salt) + 0.5) * 65535.0) as u32;
            (r % 0x70) as u8 | ((r >> 8) & 0x80) as u8
        })
        .collect()
}

/// Small positive block scales, so the f32 accumulation stays finite.
#[cfg(feature = "deepgemm")]
fn scales(n: usize, salt: usize) -> Vec<f32> {
    (0..n).map(|i| 0.001 * (1.0 + sample(i + salt))).collect()
}

/// An FP8 e4m3 view in the SM90 kernel's layouts: the `1x128` activation scale
/// is MN-major TMA-aligned, the `128x128` weight scale row-major.
#[cfg(feature = "deepgemm")]
fn fp8_view(
    dev: &Dev,
    packed: hal_api::tensor::DevicePtr,
    scale: hal_api::tensor::DevicePtr,
    packed_dims: &[usize],
    scale_len: usize,
    activation: bool,
) -> hal_api::quant::QuantizedTensorRef<'static> {
    use hal_api::quant::{PackFormat, QuantGranularity, QuantScheme, QuantizedTensorRef, ScaleLayout};
    let (granularity, scale_layout) = if activation {
        (QuantGranularity::Block { rows: 1, cols: 128 }, ScaleLayout::MnMajorTmaAligned)
    } else {
        (QuantGranularity::Block { rows: 128, cols: 128 }, ScaleLayout::RowMajor)
    };
    QuantizedTensorRef {
        packed: dev.tref(packed, DType::F8E4M3, packed_dims),
        scales: dev.tref(scale, DType::F32, &[scale_len]),
        zero_points: None,
        group_bias: None,
        scheme: QuantScheme::Fp8E4M3 { granularity },
        pack: PackFormat::Linear,
        scale_layout,
        logical_shape: Dev::desc(DType::F8E4M3, packed_dims).shape,
    }
}

/// The masked form is the one a CUDA-graph decode captures: a fixed `[G, m, k]`
/// activation block per expert and a device `masked_m` giving the valid rows.
/// The routing table only holds the checkpoint's 256-group `down` family.
#[cfg(feature = "deepgemm")]
#[test]
fn quant_grouped_gemm_masked() {
    let Some(dev) = Dev::open(0) else { return };
    let (g, m, n, k) = (256usize, 128usize, 2048usize, 512usize);
    let a = dev.upload(&fp8_bytes(g * m * k, 61));
    let a_scale_len = g * (k / 128) * m;
    let a_scale = dev.upload_f32(&scales(a_scale_len, 62));
    let b = dev.upload(&fp8_bytes(g * n * k, 63));
    let b_scale_len = g * (n / 128) * (k / 128);
    let b_scale = dev.upload_f32(&scales(b_scale_len, 64));
    let masked = |salt: usize| -> Vec<i32> { (0..g).map(|e| ((e * 5 + salt) % (m + 1)) as i32).collect() };
    let masked_m = dev.upload_i32(&masked(3));
    let out = dev.device_buf(g * m * n * 2);

    let body = |exec: &hal_api::Executor| -> hal_api::error::Result<()> {
        exec.quant_grouped_gemm(
            dev.tmut(out, DType::Bf16, &[g, m, n]),
            fp8_view(&dev, a, a_scale, &[g, m, k], a_scale_len, true),
            fp8_view(&dev, b, b_scale, &[g, n, k], b_scale_len, false),
            GroupedForm::Masked { masked_m: dev.tref(masked_m, DType::I32, &[g]), expected_m: 8 },
        )
        .map(|_| ())
    };
    // The next step has other valid-row counts per expert and other activations.
    let change = |d: &Dev| {
        d.write(masked_m, &masked(7).iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        d.write(a, &fp8_bytes(g * m * k, 161));
    };
    let outs = [(out, g * m * n * 2)];
    expect_capturable("quant_grouped_gemm_masked", check_capturable(&dev, "quant_grouped_gemm_masked", &outs, &body, Some(&change)));
}

/// Dense FP8 GEMM, a decode-sized `m` over a family the routing table holds.
#[cfg(feature = "deepgemm")]
#[test]
fn quant_gemm_dense() {
    let Some(dev) = Dev::open(0) else { return };
    let (m, n, k) = (16usize, 5120usize, 2048usize);
    let a = dev.upload(&fp8_bytes(m * k, 71));
    let a_scale_len = (k / 128) * m;
    let a_scale = dev.upload_f32(&scales(a_scale_len, 72));
    let b = dev.upload(&fp8_bytes(n * k, 73));
    let b_scale_len = (n / 128) * (k / 128);
    let b_scale = dev.upload_f32(&scales(b_scale_len, 74));
    let out = dev.device_buf(m * n * 2);

    let body = |exec: &hal_api::Executor| -> hal_api::error::Result<()> {
        exec.quant_gemm(
            dev.tmut(out, DType::Bf16, &[m, n]),
            fp8_view(&dev, a, a_scale, &[m, k], a_scale_len, true),
            fp8_view(&dev, b, b_scale, &[n, k], b_scale_len, false),
        )
        .map(|_| ())
    };
    let change = |d: &Dev| d.write(a, &fp8_bytes(m * k, 171));
    let outs = [(out, m * n * 2)];
    expect_capturable("quant_gemm_dense", check_capturable(&dev, "quant_gemm_dense", &outs, &body, Some(&change)));
}

/// Control for `quant_grouped_gemm_masked`: the same launch, eagerly, three
/// times from zeroed output. If this differs, a capture failure on the same op
/// says nothing about graphs.
#[cfg(feature = "deepgemm")]
#[test]
fn quant_grouped_gemm_masked_eager_is_deterministic() {
    let Some(dev) = Dev::open(0) else { return };
    let (g, m, n, k) = (256usize, 128usize, 2048usize, 512usize);
    let a = dev.upload(&fp8_bytes(g * m * k, 61));
    let a_scale_len = g * (k / 128) * m;
    let a_scale = dev.upload_f32(&scales(a_scale_len, 62));
    let b = dev.upload(&fp8_bytes(g * n * k, 63));
    let b_scale_len = g * (n / 128) * (k / 128);
    let b_scale = dev.upload_f32(&scales(b_scale_len, 64));
    let masked_m = dev.upload_i32(&(0..g).map(|e| ((e * 5 + 3) % (m + 1)) as i32).collect::<Vec<_>>());
    let out = dev.device_buf(g * m * n * 2);
    let mut runs = Vec::new();
    for _ in 0..3 {
        dev.write(out, &vec![0u8; g * m * n * 2]);
        dev.exec
            .quant_grouped_gemm(
                dev.tmut(out, DType::Bf16, &[g, m, n]),
                fp8_view(&dev, a, a_scale, &[g, m, k], a_scale_len, true),
                fp8_view(&dev, b, b_scale, &[g, n, k], b_scale_len, false),
                GroupedForm::Masked { masked_m: dev.tref(masked_m, DType::I32, &[g]), expected_m: 8 },
            )
            .unwrap();
        dev.exec.synchronize().unwrap();
        runs.push(dev.read(out, g * m * n * 2));
    }
    let diff = |x: &[u8], y: &[u8]| x.iter().zip(y).filter(|(p, q)| p != q).count();
    eprintln!("[graph-ops] masked eager run 0 vs 1: {} bytes differ, 1 vs 2: {}", diff(&runs[0], &runs[1]), diff(&runs[1], &runs[2]));
    assert_eq!(runs[0], runs[1], "eager masked GEMM is not deterministic between runs 0 and 1");
    assert_eq!(runs[1], runs[2], "eager masked GEMM is not deterministic between runs 1 and 2");
}

/// Two ways to split the same tokens into three sequences.
#[allow(dead_code)]
const SPLIT_A: [i32; 4] = [0, 50, 100, 150];
#[allow(dead_code)]
const SPLIT_B: [i32; 4] = [0, 10, 30, 150];

/// A recorded prefill launch stays valid when the batch's lengths change, as long
/// as it was sized by a bound that depends only on the batch's shape: the launch
/// reads the lengths from the device `cu_seqlens`, and no host maximum is baked in.
#[cfg(feature = "velos_kernels")]
#[test]
fn gated_delta_prefill_across_length_splits() {
    use std::cell::Cell;

    use hal_api::ops::gated_delta::{GatedDeltaPrefillData, GatedDeltaPrefillOpts};
    let Some(dev) = Dev::open(0) else { return };
    let shape = GatedDeltaShape { num_q_heads: 2, num_k_heads: 2, num_v_heads: 4, head_k_dim: 128, head_v_dim: 128 };
    let (t, nq, nk, nv, hv, kd, vd) = (150usize, 2usize, 2usize, 4usize, 4usize, 128usize, 128usize);
    let (pool_size, slots) = (4u32, vec![2i32, hal_api::PAD_STATE_SLOT, 0]);

    let q = dev.upload_bf16(&vals(t * nq * kd, 21, 1.0));
    let k = dev.upload_bf16(&vals(t * nk * kd, 22, 0.3));
    let v = dev.upload_bf16(&vals(t * nv * vd, 23, 1.0));
    let g = dev.upload_f32(&vals(t * hv, 24, 0.1).iter().map(|x| -x.abs()).collect::<Vec<_>>());
    let beta = dev.upload_f32(&vals(t * hv, 25, 1.0).iter().map(|x| 0.5 + 0.4 * x).collect::<Vec<_>>());
    let out = dev.device_buf(t * hv * vd * 2);
    let init = vals(pool_size as usize * hv * vd * kd, 26, 0.1);
    let pool_bytes = init.len() * 4;
    let pool = dev.upload_f32(&init);
    let pristine = dev.upload_f32(&init);
    let state_indices = dev.upload_i32(&slots);
    let cu = dev.upload_i32(&SPLIT_A);
    let split = Cell::new(SPLIT_A);
    let ws_bytes = dev.exec.gated_delta_prefill_workspace_size(&shape, DType::Bf16, t);
    let workspace = dev.device_buf(ws_bytes);

    let body = |exec: &hal_api::Executor| -> hal_api::error::Result<()> {
        exec.copy_d2d(pool, pristine, pool_bytes)?;
        let cu_host = split.get();
        let ragged = GatedDeltaRagged { cu_seqlens_host: &cu_host, cu_seqlens: cu, num_sequences: 3, total_tokens: t as u32 };
        let data = GatedDeltaPrefillData {
            q: dev.tref(q, DType::Bf16, &[t, nq, kd]),
            k: dev.tref(k, DType::Bf16, &[t, nk, kd]),
            v: dev.tref(v, DType::Bf16, &[t, nv, vd]),
            g: dev.tref(g, DType::F32, &[t, hv]),
            beta: dev.tref(beta, DType::F32, &[t, hv]),
            out: dev.tmut(out, DType::Bf16, &[t, hv, vd]),
        };
        let state = GatedDeltaState {
            pool: dev.tmut(pool, DType::F32, &[pool_size as usize, hv, vd, kd]),
            state_indices,
            state_indices_host: &slots,
            pool_size,
        };
        let mut opts = GatedDeltaPrefillOpts::default();
        opts.use_initial_state = true;
        // Sized by the token count, which both splits share, not by their longest.
        opts.max_seq_len_bound = Some(t as u32);
        exec.gated_delta_prefill(&shape, &ragged, &data, state, &opts, Workspace { ptr: workspace, size: ws_bytes, lifetime: PhantomData }).map(|_| ())
    };
    // Same tokens, different lengths: only the device `cu_seqlens` and the host
    // copy the eager run reads change.
    let change = |d: &Dev| {
        split.set(SPLIT_B);
        d.write(cu, &SPLIT_B.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
    };
    let outs = [(out, t * hv * vd * 2), (pool, pool_bytes)];
    expect_capturable("gated_delta_prefill (length bound)", check_capturable(&dev, "gated_delta_prefill", &outs, &body, Some(&change)));
}

/// The same for the causal conv, which sizes its grid by the longest sequence.
#[cfg(feature = "velos_kernels")]
#[test]
fn causal_conv1d_across_length_splits() {
    use std::cell::Cell;
    let Some(dev) = Dev::open(0) else { return };
    let (t, c, w) = (150usize, 2048usize, 4usize);
    let (pool_size, slots) = (4u32, vec![3i32, hal_api::PAD_STATE_SLOT, 1]);

    let x = dev.upload_bf16(&vals(t * c, 31, 1.0));
    let weight = dev.upload_bf16(&vals(c * w, 32, 1.0));
    let out = dev.device_buf(t * c * 2);
    let init = bf16_bytes(&vals(pool_size as usize * c * (w - 1), 33, 1.0));
    let pool = dev.upload(&init);
    let pristine = dev.upload(&init);
    let state_indices = dev.upload_i32(&slots);
    let cu = dev.upload_i32(&SPLIT_A);
    let split = Cell::new(SPLIT_A);

    let body = |exec: &hal_api::Executor| -> hal_api::error::Result<()> {
        exec.copy_d2d(pool, pristine, init.len())?;
        let cu_host = split.get();
        let ragged = GatedDeltaRagged { cu_seqlens_host: &cu_host, cu_seqlens: cu, num_sequences: 3, total_tokens: t as u32 };
        let data = CausalConv1dData {
            x: dev.tref(x, DType::Bf16, &[t, c]),
            weight: dev.tref(weight, DType::Bf16, &[c, w]),
            out: dev.tmut(out, DType::Bf16, &[t, c]).into(),
        };
        let state = CausalConv1dState {
            pool: dev.tmut(pool, DType::Bf16, &[pool_size as usize, c, w - 1]),
            state_indices,
            state_indices_host: &slots,
            pool_size,
        };
        let mut opts = CausalConv1dOpts::default();
        opts.use_initial_state = true;
        opts.silu = true;
        opts.max_seq_len_bound = Some(t as u32);
        exec.causal_conv1d(&ragged, &data, state, &opts).map(|_| ())
    };
    let change = |d: &Dev| {
        split.set(SPLIT_B);
        d.write(cu, &SPLIT_B.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
    };
    let outs = [(out, t * c * 2), (pool, init.len())];
    expect_capturable("causal_conv1d (length bound)", check_capturable(&dev, "causal_conv1d", &outs, &body, Some(&change)));
}
