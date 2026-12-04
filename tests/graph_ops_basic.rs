//! Graph-capture feasibility for the basic operators: cuBLAS gemm, RMSNorm,
//! elementwise, cast/materialize, RoPE and the FP8 activation quantizer. Every
//! test runs the operator at a decode-like shape through
//! `common::check_capturable`; see that module for what is checked.
#![cfg(any(feature = "cuda", feature = "flashinfer", feature = "velos_kernels"))]
#![allow(unused_imports, dead_code)]

mod common;

use common::{Dev, Out, check_capturable, expect_capturable};
use hal_api::dtype::DType;
use hal_api::memory::Workspace;
use hal_api::ops::position::RopeParams;
use hal_api::quant::{PackFormat, QuantGranularity, QuantScheme, QuantizedTensorMut, ScaleLayout};
use hal_api::shape::{Layout, Strides};
use hal_api::tensor::DevicePtr;

use std::marker::PhantomData;

const BF16: usize = 2;

/// Deterministic values in roughly [-0.5, 0.5].
fn data(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let mut x = ((i + salt * 1_000_003) as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^= x >> 31;
            ((x & 0xFFFF) as f32 / 65535.0) - 0.5
        })
        .collect()
}

fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| half::bf16::from_f32(x).to_le_bytes()).collect()
}

fn dev0() -> Option<Dev> {
    Dev::open(0)
}

#[cfg(feature = "cuda")]
#[test]
fn gemm_with_preallocated_workspace() {
    let Some(d) = dev0() else { return };
    let (m, n, k) = (8, 512, 1024);
    let a = d.upload_bf16(&data(m * k, 1));
    let b = d.upload_bf16(&data(n * k, 2));
    let out = d.device_buf(m * n * BF16);
    let bytes = d.exec.gemm_workspace_size();
    let ws_ptr = d.device_buf(bytes);
    let ws = Workspace { ptr: ws_ptr, size: bytes, lifetime: PhantomData };
    let body = |e: &hal_api::Executor| {
        e.gemm(
            d.tmut(out, DType::Bf16, &[m, n]),
            d.tref(a, DType::Bf16, &[m, k]),
            d.tref(b, DType::Bf16, &[n, k]),
            ws,
        )
        .map(|_| ())
    };
    let change = |d: &Dev| d.write(a, &bf16_bytes(&data(m * k, 9)));
    expect_capturable(
        "gemm (workspace)",
        check_capturable(&d, "gemm (workspace)", &[(out, m * n * BF16)], &body, Some(&change)),
    );
}

/// With an empty workspace cuBLAS may allocate internally. Documented as a
/// probe: the engine always passes a workspace, so this is not a blocker.
#[cfg(feature = "cuda")]
#[test]
fn probe_gemm_without_workspace() {
    let Some(d) = dev0() else { return };
    let (m, n, k) = (8, 512, 1024);
    let a = d.upload_bf16(&data(m * k, 1));
    let b = d.upload_bf16(&data(n * k, 2));
    let out = d.device_buf(m * n * BF16);
    let none = Workspace { ptr: DevicePtr { base: 0, byte_offset: 0 }, size: 0, lifetime: PhantomData };
    let body = |e: &hal_api::Executor| {
        e.gemm(
            d.tmut(out, DType::Bf16, &[m, n]),
            d.tref(a, DType::Bf16, &[m, k]),
            d.tref(b, DType::Bf16, &[n, k]),
            none,
        )
        .map(|_| ())
    };
    match check_capturable(&d, "gemm (no workspace)", &[(out, m * n * BF16)], &body, None) {
        Ok(_) => {}
        Err(e) => eprintln!("[graph-ops] gemm (no workspace): FAIL - {e} (probe, not asserted)"),
    }
}

#[cfg(feature = "flashinfer")]
fn norm_case(gemma: bool) {
    let Some(d) = dev0() else { return };
    let (rows, hidden) = (8, 2048);
    let x = d.upload_bf16(&data(rows * hidden, 3));
    let w = d.upload_bf16(&data(hidden, 4));
    let out = d.device_buf(rows * hidden * BF16);
    let body = |e: &hal_api::Executor| {
        let (o, i, wt) = (
            d.tmut(out, DType::Bf16, &[rows, hidden]),
            d.tref(x, DType::Bf16, &[rows, hidden]),
            d.tref(w, DType::Bf16, &[hidden]),
        );
        if gemma { e.gemma_rms_norm(o, i, wt, 1e-6) } else { e.rms_norm(o, i, wt, 1e-6) }.map(|_| ())
    };
    let change = |d: &Dev| d.write(x, &bf16_bytes(&data(rows * hidden, 10)));
    let name = if gemma { "gemma_rms_norm" } else { "rms_norm" };
    expect_capturable(name, check_capturable(&d, name, &[(out, rows * hidden * BF16)], &body, Some(&change)));
}

#[cfg(feature = "flashinfer")]
#[test]
fn rms_norm_is_capturable() {
    norm_case(false);
}

#[cfg(feature = "flashinfer")]
#[test]
fn gemma_rms_norm_is_capturable() {
    norm_case(true);
}

#[cfg(feature = "flashinfer")]
#[test]
fn rope_is_capturable() {
    let Some(d) = dev0() else { return };
    let (tokens, qh, kh, hd) = (8, 16, 2, 256);
    let q = d.upload_bf16(&data(tokens * qh * hd, 5));
    let k = d.upload_bf16(&data(tokens * kh * hd, 6));
    let pos = d.upload_i32(&(0..tokens as i32).map(|t| t * 7 + 1).collect::<Vec<_>>());
    let qo = d.device_buf(tokens * qh * hd * BF16);
    let ko = d.device_buf(tokens * kh * hd * BF16);
    let params = RopeParams { rotary_dim: 64, rope_theta: 1e7, rope_scale: 1.0, interleave: false };
    let body = |e: &hal_api::Executor| {
        e.rope(
            d.tmut(qo, DType::Bf16, &[tokens, qh, hd]),
            d.tmut(ko, DType::Bf16, &[tokens, kh, hd]),
            d.tref(q, DType::Bf16, &[tokens, qh, hd]),
            d.tref(k, DType::Bf16, &[tokens, kh, hd]),
            d.tref(pos, DType::I32, &[tokens]),
            params,
        )
        .map(|_| ())
    };
    // The position ids change every decode step; the graph must read them live.
    let change = |d: &Dev| d.write(pos, &(0..tokens as i32).flat_map(|t| (t * 11 + 5).to_le_bytes()).collect::<Vec<_>>());
    let outs: [Out; 2] = [(qo, tokens * qh * hd * BF16), (ko, tokens * kh * hd * BF16)];
    expect_capturable("rope", check_capturable(&d, "rope", &outs, &body, Some(&change)));
}

#[cfg(feature = "velos_kernels")]
#[test]
fn elementwise_ops_are_capturable() {
    let Some(d) = dev0() else { return };
    let (rows, n) = (8, 4096);
    let a = d.upload_bf16(&data(rows * n, 11));
    let b = d.upload_bf16(&data(rows * n, 12));
    let wide = d.upload_bf16(&data(rows * 2 * n, 13));
    let (o_add, o_sig, o_silu) = (
        d.device_buf(rows * n * BF16),
        d.device_buf(rows * n * BF16),
        d.device_buf(rows * n * BF16),
    );
    let body = |e: &hal_api::Executor| {
        e.add(d.tmut(o_add, DType::Bf16, &[rows, n]), d.tref(a, DType::Bf16, &[rows, n]), d.tref(b, DType::Bf16, &[rows, n]))?;
        e.sigmoid_and_mul(d.tmut(o_sig, DType::Bf16, &[rows, n]), d.tref(a, DType::Bf16, &[rows, n]), d.tref(b, DType::Bf16, &[rows, n]))?;
        e.silu_and_mul(d.tmut(o_silu, DType::Bf16, &[rows, n]), d.tref(wide, DType::Bf16, &[rows, 2 * n]))?;
        Ok(())
    };
    let change = |d: &Dev| {
        d.write(a, &bf16_bytes(&data(rows * n, 21)));
        d.write(wide, &bf16_bytes(&data(rows * 2 * n, 23)));
    };
    let outs: [Out; 3] = [(o_add, rows * n * BF16), (o_sig, rows * n * BF16), (o_silu, rows * n * BF16)];
    expect_capturable("add + sigmoid_and_mul + silu_and_mul", check_capturable(&d, "elementwise", &outs, &body, Some(&change)));
}

#[cfg(feature = "velos_kernels")]
#[test]
fn cast_and_materialize_are_capturable() {
    let Some(d) = dev0() else { return };
    let (rows, cols) = (8, 4096);
    let src = d.upload_bf16(&data(rows * cols, 31));
    let casted = d.device_buf(rows * cols * 4);
    // `strided` reads the same storage as the transpose of a [cols, rows] matrix.
    let packed = d.device_buf(rows * cols * BF16);
    let mut st = [0isize; hal_api::shape::MAX_RANK];
    st[0] = 1;
    st[1] = rows as isize;
    let view = {
        let mut t = d.tref(src, DType::Bf16, &[rows, cols]);
        t.desc.layout = Layout::Strided(Strides { rank: 2, strides: st });
        t
    };
    let body = |e: &hal_api::Executor| {
        e.cast(d.tmut(casted, DType::F32, &[rows, cols]), d.tref(src, DType::Bf16, &[rows, cols]))?;
        e.materialize(d.tmut(packed, DType::Bf16, &[rows, cols]), view)?;
        Ok(())
    };
    let change = |d: &Dev| d.write(src, &bf16_bytes(&data(rows * cols, 41)));
    let outs: [Out; 2] = [(casted, rows * cols * 4), (packed, rows * cols * BF16)];
    expect_capturable("cast + materialize", check_capturable(&d, "cast+materialize", &outs, &body, Some(&change)));
}

/// Ragged shapes select scalar tails and strided repacking. Every downstream
/// operator consumes a GPU-written intermediate, exercising programmatic edges.
#[cfg(feature = "velos_kernels")]
#[test]
fn ragged_operator_chain_matches_eager() {
    use hal_api::ops::sampling::ArgmaxArgs;

    let Some(d) = dev0() else { return };
    let (rows, cols, width) = (129usize, 257usize, 33usize);
    let input = d.upload_f32(&data(rows * cols * 2, 101));
    let wide = d.device_buf(rows * cols * 2 * BF16);
    let silu = d.device_buf(rows * cols * BF16);
    let added = d.device_buf(rows * cols * BF16);
    let gated = d.device_buf(rows * cols * BF16);
    let casted = d.device_buf(rows * cols * 4);
    let packed = d.device_buf(rows * cols * 4);
    let ids = d.device_buf(cols * 4);
    let valid = d.device_buf(cols);
    let table = d.upload_f32(&data(rows * width, 102));
    let embedded = d.device_buf(cols * width * 4);
    let mut strides = [0isize; hal_api::shape::MAX_RANK];
    strides[..2].copy_from_slice(&[1, cols as isize]);
    let mut transposed = d.tref(casted, DType::F32, &[cols, rows]);
    transposed.desc.layout = Layout::Strided(Strides { rank: 2, strides });

    let body = |e: &hal_api::Executor| {
        e.cast(d.tmut(wide, DType::Bf16, &[rows, cols * 2]), d.tref(input, DType::F32, &[rows, cols * 2]))?;
        e.silu_and_mul(d.tmut(silu, DType::Bf16, &[rows, cols]), d.tref(wide, DType::Bf16, &[rows, cols * 2]))?;
        e.add(d.tmut(added, DType::Bf16, &[rows, cols]), d.tref(silu, DType::Bf16, &[rows, cols]), d.tref(silu, DType::Bf16, &[rows, cols]))?;
        e.sigmoid_and_mul(d.tmut(gated, DType::Bf16, &[rows, cols]), d.tref(added, DType::Bf16, &[rows, cols]), d.tref(silu, DType::Bf16, &[rows, cols]))?;
        e.cast(d.tmut(casted, DType::F32, &[rows, cols]), d.tref(gated, DType::Bf16, &[rows, cols]))?;
        e.materialize(d.tmut(packed, DType::F32, &[cols, rows]), transposed)?;
        e.argmax(ArgmaxArgs {
            out: d.tmut(ids, DType::I32, &[cols]),
            valid: d.tmut(valid, DType::Bool, &[cols]),
            input: d.tref(packed, DType::F32, &[cols, rows]),
            indices: None,
        })?;
        e.embedding(d.tmut(embedded, DType::F32, &[cols, width]), d.tref(table, DType::F32, &[rows, width]), d.tref(ids, DType::I32, &[cols]), 0)?;
        Ok(())
    };
    let change = |d: &Dev| {
        let bytes = data(rows * cols * 2, 103).iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        d.write(input, &bytes);
    };
    let outputs = [(packed, rows * cols * 4), (ids, cols * 4), (valid, cols), (embedded, cols * width * 4)];
    expect_capturable("ragged operator chain", check_capturable(&d, "ragged chain", &outputs, &body, Some(&change)));
}

#[cfg(feature = "velos_kernels")]
#[test]
fn quantize_fp8_activation_is_capturable() {
    let Some(d) = dev0() else { return };
    let (m, k, cols): (usize, usize, usize) = (8, 1024, 128);
    let layout = ScaleLayout::MnMajorTmaAligned;
    let nscale = layout.num_scales(m, k.div_ceil(cols));
    let x = d.upload_bf16(&data(m * k, 51));
    let packed = d.device_buf(m * k);
    let scales = d.device_buf(nscale * 4);
    let body = |e: &hal_api::Executor| {
        let mut logical = hal_api::shape::Shape { rank: 2, dims: [0; hal_api::shape::MAX_RANK] };
        logical.dims[..2].copy_from_slice(&[m, k]);
        e.quantize(
            QuantizedTensorMut {
                packed: d.tmut(packed, DType::F8E4M3, &[m, k]),
                scales: d.tmut(scales, DType::F32, &[nscale]),
                zero_points: None,
                scheme: QuantScheme::Fp8E4M3 { granularity: QuantGranularity::Block { rows: 1, cols } },
                pack: PackFormat::Linear,
                scale_layout: layout,
                logical_shape: logical,
            },
            d.tref(x, DType::Bf16, &[m, k]),
        )
        .map(|_| ())
    };
    let change = |d: &Dev| d.write(x, &bf16_bytes(&data(m * k, 61)));
    let outs: [Out; 2] = [(packed, m * k), (scales, nscale * 4)];
    expect_capturable("quantize (fp8 activation)", check_capturable(&d, "quantize", &outs, &body, Some(&change)));
}

/// The point of the device-side gather: the token ids change every step, and a
/// replay must gather the rows of the *current* ids.
#[cfg(feature = "velos_kernels")]
#[test]
fn embedding_gather_reads_ids_at_replay() {
    let Some(d) = dev0() else { return };
    let (vocab, width, tokens) = (512, 1024, 8);
    let table = d.upload_bf16(&data(vocab * width, 71));
    let ids = d.upload_i32(&[3, 99, 511, 0, 42, 7, 300, 128]);
    let out = d.device_buf(tokens * width * BF16);
    let body = |e: &hal_api::Executor| {
        e.embedding(
            d.tmut(out, DType::Bf16, &[tokens, width]),
            d.tref(table, DType::Bf16, &[vocab, width]),
            d.tref(ids, DType::I32, &[tokens]),
            0,
        )
        .map(|_| ())
    };
    let change = |d: &Dev| d.write(ids, &[9i32, 8, 7, 6, 5, 4, 3, 2].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
    expect_capturable(
        "embedding gather",
        check_capturable(&d, "embedding", &[(out, tokens * width * BF16)], &body, Some(&change)),
    );
}

/// The device-side KV append: the slots change every step, and a replay must
/// write each token's row at the *current* slot.
#[cfg(feature = "velos_kernels")]
#[test]
fn paged_kv_append_reads_slots_at_replay() {
    use hal_api::ops::transform::PagedKvAppend;
    let Some(d) = dev0() else { return };
    let (tokens, heads, dim, page_size, pages) = (4usize, 2usize, 256usize, 16usize, 8usize);
    let row = heads * dim;
    let k = d.upload_bf16(&data(tokens * row, 81));
    let v = d.upload_bf16(&data(tokens * row, 82));
    let slots_of = |s: [i32; 8]| s.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
    let slots = d.upload(&slots_of([1, 0, 5, 3, 7, 15, 2, 9]));
    let (kc, vc) = (d.device_buf(pages * page_size * row * BF16), d.device_buf(pages * page_size * row * BF16));
    let strides = [(page_size * row) as i64, row as i64, dim as i64];
    let body = |e: &hal_api::Executor| {
        e.paged_kv_append(PagedKvAppend {
            k: d.tref(k, DType::Bf16, &[tokens, heads, dim]),
            v: d.tref(v, DType::Bf16, &[tokens, heads, dim]),
            slots: d.tref(slots, DType::I32, &[tokens, 2]),
            k_cache: d.tref(kc, DType::Bf16, &[pages, page_size, heads, dim]),
            v_cache: d.tref(vc, DType::Bf16, &[pages, page_size, heads, dim]),
            k_strides: strides,
            v_strides: strides,
        })
        .map(|_| ())
    };
    // Different slots on the second launch; the zeroed cache makes the check see
    // only what this launch wrote.
    let change = |d: &Dev| d.write(slots, &slots_of([6, 1, 4, 4, 0, 8, 3, 12]));
    let cache = pages * page_size * row * BF16;
    expect_capturable(
        "paged_kv_append",
        check_capturable(&d, "paged_kv_append", &[(kc, cache), (vc, cache)], &body, Some(&change)),
    );
}
