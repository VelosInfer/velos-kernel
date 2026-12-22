//! Centralized operator tests for all Qwen4 HAL ops.
//!
//! Every op is exercised through the public `hal_api::Executor` -> `Kernels`
//! call chain against the CPU reference backend on every host, verified against
//! independent reference math, multi-step prefill vs. chunked-prefill+decode
//! equivalence, padding-slot handling, and contract error rejections.
//!
//! Under `--features velos_kernels`, a matching parity suite compares the CUDA
//! backend against the CPU reference backend on every new op (skipping cleanly
//! if no CUDA device is visible).

use std::marker::PhantomData;
use std::sync::Arc;

use hal_api::backend::{DeviceContext, KernelBackend};
use hal_api::device::DeviceId;
use hal_api::dtype::DType;
use hal_api::element::{Element, bf16, f16};
use hal_api::error::{KernelError, Result};
use hal_api::memory::{Allocation, MemoryKind};
use hal_api::ops::attention::{
    KvLayout, PagedRagged, QsaCompressKArgs, QsaIndexerSelectArgs, QsaSparseAttentionArgs,
};
use hal_api::ops::gated_delta::{
    CausalConv1dData, CausalConv1dOpts, CausalConv1dOut, CausalConv1dState, GatedDeltaRagged,
    PAD_STATE_SLOT, PleNgramHashData, PleNgramState,
};
use hal_api::ops::norm::GateActivation;
use hal_api::ops::position::RopeParams;
use hal_api::shape::{Layout, MAX_RANK, Shape, Strides};
use hal_api::stream::Stream;
use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};
use hal_api::Executor;
use hal_api_cpu::CpuBackend;

const DTYPES: [DType; 3] = [DType::F32, DType::F16, DType::Bf16];

fn tol_of(dtype: DType) -> f32 {
    match dtype {
        DType::F16 => 5e-3,
        DType::Bf16 => 3e-2,
        _ => 1e-5,
    }
}

fn desc(dims: &[usize], dtype: DType) -> TensorDesc {
    let mut shape = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
    shape.dims[..dims.len()].copy_from_slice(dims);
    TensorDesc { dtype, shape, layout: Layout::Contiguous }
}

fn tref<'a>(ptr: DevicePtr, dims: &[usize], dtype: DType, device: DeviceId) -> TensorRef<'a> {
    TensorRef { ptr, desc: desc(dims, dtype), device, lifetime: PhantomData }
}

fn tmut<'a>(ptr: DevicePtr, dims: &[usize], dtype: DType, device: DeviceId) -> TensorMut<'a> {
    TensorMut { ptr, desc: desc(dims, dtype), device, lifetime: PhantomData }
}

fn tview<'a>(
    ptr: DevicePtr,
    offset_elems: usize,
    dims: &[usize],
    strides: &[isize],
    dtype: DType,
    device: DeviceId,
) -> TensorRef<'a> {
    let mut d = desc(dims, dtype);
    let mut st = [0isize; MAX_RANK];
    st[..strides.len()].copy_from_slice(strides);
    d.layout = Layout::Strided(Strides { rank: dims.len() as u8, strides: st });
    let ptr = DevicePtr {
        base: ptr.base,
        byte_offset: ptr.byte_offset + offset_elems * dtype.size_bytes(),
    };
    TensorRef { ptr, desc: d, device, lifetime: PhantomData }
}

fn sample(seed: usize) -> f32 {
    let mut x = (seed as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5
}

fn values(n: usize, salt: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|i| sample(i * 7919 + salt) * scale).collect()
}

fn round_to(v: f32, dtype: DType) -> f32 {
    match dtype {
        DType::F32 => v,
        DType::F16 => f16::from_f32(v).to_f32(),
        DType::Bf16 => bf16::from_f32(v).to_f32(),
        other => panic!("unexpected float dtype {other:?}"),
    }
}

fn round_vec(v: &[f32], dtype: DType) -> Vec<f32> {
    v.iter().map(|&x| round_to(x, dtype)).collect()
}

fn assert_close(label: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{label}: index {i}: expected NaN, got {g}");
        } else {
            let err = (g - w).abs();
            assert!(
                err <= tol + tol * w.abs(),
                "{label}: index {i}: got {g} vs want {w} (|err|={err}, tol={tol})"
            );
        }
    }
}

struct Arena {
    ctx: Arc<dyn DeviceContext>,
    live: Vec<Allocation>,
}

impl Arena {
    fn new(ctx: &Arc<dyn DeviceContext>) -> Self {
        Self { ctx: Arc::clone(ctx), live: Vec::new() }
    }

    fn alloc(&mut self, bytes: usize, kind: MemoryKind) -> Result<DevicePtr> {
        let align = self.ctx.allocator().preferred_alignment();
        let a = self.ctx.allocator().allocate(bytes.max(1), align, kind)?;
        let ptr = a.ptr;
        self.live.push(a);
        Ok(ptr)
    }

    fn upload_bytes(&mut self, s: &dyn Stream, data: &[u8]) -> Result<DevicePtr> {
        let n = data.len();
        if n == 0 {
            return self.alloc(1, MemoryKind::Device);
        }
        let stage = self.alloc(n, MemoryKind::HostPinned)?;
        unsafe {
            core::ptr::copy_nonoverlapping(data.as_ptr(), stage.base as *mut u8, n);
        }
        let dev = self.alloc(n, MemoryKind::Device)?;
        s.copy_h2d(dev, stage, n)?;
        Ok(dev)
    }

    fn upload_f(&mut self, s: &dyn Stream, v: &[f32], dtype: DType) -> Result<DevicePtr> {
        match dtype {
            DType::F32 => self.upload_typed::<f32>(s, v),
            DType::F16 => self.upload_typed::<f16>(s, v),
            DType::Bf16 => self.upload_typed::<bf16>(s, v),
            other => panic!("upload_f does not support {other:?}"),
        }
    }

    fn upload_typed<E: Element>(&mut self, s: &dyn Stream, v: &[f32]) -> Result<DevicePtr> {
        let n = v.len();
        let bytes = n * size_of::<E>();
        if bytes == 0 {
            return self.alloc(1, MemoryKind::Device);
        }
        let stage = self.alloc(bytes, MemoryKind::HostPinned)?;
        unsafe {
            let dst = stage.base as *mut E;
            for (i, &x) in v.iter().enumerate() {
                *dst.add(i) = E::from_f32(x);
            }
        }
        let dev = self.alloc(bytes, MemoryKind::Device)?;
        s.copy_h2d(dev, stage, bytes)?;
        Ok(dev)
    }

    fn upload_i32(&mut self, s: &dyn Stream, v: &[i32]) -> Result<DevicePtr> {
        let bytes = v.len() * size_of::<i32>();
        if bytes == 0 {
            return self.alloc(1, MemoryKind::Device);
        }
        let stage = self.alloc(bytes, MemoryKind::HostPinned)?;
        unsafe {
            core::ptr::copy_nonoverlapping(v.as_ptr(), stage.base as *mut i32, v.len());
        }
        let dev = self.alloc(bytes, MemoryKind::Device)?;
        s.copy_h2d(dev, stage, bytes)?;
        Ok(dev)
    }

    fn upload_i64(&mut self, s: &dyn Stream, v: &[i64]) -> Result<DevicePtr> {
        let bytes = v.len() * size_of::<i64>();
        if bytes == 0 {
            return self.alloc(1, MemoryKind::Device);
        }
        let stage = self.alloc(bytes, MemoryKind::HostPinned)?;
        unsafe {
            core::ptr::copy_nonoverlapping(v.as_ptr(), stage.base as *mut i64, v.len());
        }
        let dev = self.alloc(bytes, MemoryKind::Device)?;
        s.copy_h2d(dev, stage, bytes)?;
        Ok(dev)
    }

    fn download_f(&mut self, s: &dyn Stream, p: DevicePtr, n: usize, dtype: DType) -> Vec<f32> {
        if n == 0 {
            return Vec::new();
        }
        let bytes = n * dtype.size_bytes();
        let stage = self.alloc(bytes, MemoryKind::HostPinned).expect("stage");
        s.copy_d2h(stage, p, bytes).expect("d2h");
        s.synchronize().expect("sync");
        unsafe {
            match dtype {
                DType::F32 => (0..n).map(|i| *(stage.base as *const f32).add(i)).collect(),
                DType::F16 => (0..n).map(|i| (*(stage.base as *const f16).add(i)).to_f32()).collect(),
                DType::Bf16 => (0..n).map(|i| (*(stage.base as *const bf16).add(i)).to_f32()).collect(),
                other => panic!("download_f does not support {other:?}"),
            }
        }
    }

    fn download_i32(&mut self, s: &dyn Stream, p: DevicePtr, n: usize) -> Vec<i32> {
        if n == 0 {
            return Vec::new();
        }
        let bytes = n * size_of::<i32>();
        let stage = self.alloc(bytes, MemoryKind::HostPinned).expect("stage");
        s.copy_d2h(stage, p, bytes).expect("d2h");
        s.synchronize().expect("sync");
        let mut out = vec![0i32; n];
        unsafe {
            core::ptr::copy_nonoverlapping(stage.base as *const i32, out.as_mut_ptr(), n);
        }
        out
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        for a in self.live.drain(..) {
            unsafe {
                let _ = self.ctx.allocator().deallocate(a);
            }
        }
    }
}

struct Env {
    ctx: Arc<dyn DeviceContext>,
    stream: Arc<dyn Stream>,
    exec: Executor,
}

impl Env {
    fn with(backend: impl KernelBackend) -> Result<Self> {
        let device = backend.devices()?.first().copied().ok_or_else(|| {
            KernelError::BackendUnavailable(format!("{} has no device", backend.name()))
        })?;
        let ctx = backend.open(device)?;
        let stream = ctx.default_stream().clone();
        let exec = Executor::new(Arc::clone(&ctx), Arc::clone(&stream));
        Ok(Self { ctx, stream, exec })
    }

    fn device(&self) -> DeviceId {
        self.ctx.device()
    }
}

fn cpu_env() -> Env {
    Env::with(CpuBackend).expect("cpu backend")
}

// ── Independent reference helpers ────────────────────────────────────────────

fn ref_sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn ref_silu(x: f32) -> f32 {
    x * ref_sigmoid(x)
}

fn ref_e4m3_to_f32(byte: u8) -> f32 {
    let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = ((byte >> 3) & 0x0F) as i32;
    let mant = (byte & 0x07) as f32;
    if exp == 0 {
        sign * (mant / 8.0) * 2.0f32.powi(-6)
    } else if exp == 15 && (byte & 0x07) == 7 {
        f32::NAN
    } else {
        sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    }
}

fn ref_rope_vec(x: &[f32], pos: i32, params: RopeParams, dtype: DType) -> Vec<f32> {
    let mut out = x.to_vec();
    let half = params.rotary_dim / 2;
    let p = pos as f32 / params.rope_scale;
    for j in 0..half {
        let inv_freq = params.rope_theta.powf(-2.0 * j as f32 / params.rotary_dim as f32);
        let (sin, cos) = (p * inv_freq).sin_cos();
        let (i0, i1) = if params.interleave { (2 * j, 2 * j + 1) } else { (j, j + half) };
        let x0 = x[i0];
        let x1 = x[i1];
        out[i0] = round_to(x0 * cos - x1 * sin, dtype);
        out[i1] = round_to(x1 * cos + x0 * sin, dtype);
    }
    out
}

fn ref_ple_ngram_hash(
    tokens: &[i32],
    prev_encoded: &[i32],
    eos: i32,
    ngram_size: usize,
    heads_per_ngram: usize,
    mult: &[i64],
    vocab_sizes: &[i64],
    offsets: &[i64],
) -> (Vec<i32>, Vec<i32>) {
    let ctx_len = ngram_size - 1;
    let ngram_heads = ctx_len * heads_per_ngram;
    let decode = |v: i32| if v == 0 { eos } else { v - 1 };
    let encode = |tok: i32| if tok == eos { 0 } else { tok + 1 };

    let mut hist: Vec<i32> = prev_encoded.iter().copied().map(decode).collect();
    hist.extend_from_slice(tokens);

    let mut out = vec![0i32; tokens.len() * ngram_heads];
    for step in 0..tokens.len() {
        let p = ctx_len + step;
        let mut shifted = vec![0i32; ngram_size];
        shifted[0] = hist[p];
        for s in 1..ngram_size {
            let mut blocked = false;
            for k in 1..=s {
                if hist[p - k] == eos {
                    blocked = true;
                    break;
                }
            }
            shifted[s] = if blocked { eos } else { hist[p - s] };
        }
        for ngram in 2..=ngram_size {
            let mut mixed = (shifted[0] as i64).wrapping_mul(mult[0]);
            for pos in 1..ngram {
                mixed ^= (shifted[pos] as i64).wrapping_mul(mult[pos]);
            }
            for k in 0..heads_per_ngram {
                let h = (ngram - 2) * heads_per_ngram + k;
                let rem = mixed.rem_euclid(vocab_sizes[h]);
                out[step * ngram_heads + h] = (rem + offsets[h]) as i32;
            }
        }
    }
    let next_state: Vec<i32> = hist[tokens.len()..tokens.len() + ctx_len]
        .iter()
        .copied()
        .map(encode)
        .collect();
    (out, next_state)
}

// ── 1. NormOps ───────────────────────────────────────────────────────────────

#[test]
fn gemma_rms_norm_grouped_matches_reference_and_aliases() {
    let env = cpu_env();
    let eps = 1e-6;
    for dtype in DTYPES {
        for (rows, hidden, group_size) in [(3usize, 16usize, 4usize), (2, 128, 128), (5, 12, 1), (4, 24, 8)] {
            let x = round_vec(&values(rows * hidden, 101 + hidden, 3.0), dtype);
            let w = round_vec(&values(hidden, 202 + group_size, 0.5), dtype);
            let mut want = vec![0.0f32; rows * hidden];
            for r in 0..rows {
                for g in 0..(hidden / group_size) {
                    let off = r * hidden + g * group_size;
                    let ms: f32 = x[off..off + group_size].iter().map(|v| v * v).sum::<f32>()
                        / group_size as f32;
                    let inv = 1.0 / (ms + eps).sqrt();
                    for d in 0..group_size {
                        want[off + d] =
                            round_to(x[off + d] * inv * (1.0 + w[g * group_size + d]), dtype);
                    }
                }
            }
            for alias in [false, true] {
                let mut arena = Arena::new(&env.ctx);
                let (s, dev) = (env.stream.as_ref(), env.device());
                let xp = arena.upload_f(s, &x, dtype).unwrap();
                let wp = arena.upload_f(s, &w, dtype).unwrap();
                let op = if alias { xp } else { arena.upload_f(s, &vec![0.0; rows * hidden], dtype).unwrap() };
                env.exec
                    .gemma_rms_norm_grouped(
                        tmut(op, &[rows, hidden], dtype, dev),
                        tref(xp, &[rows, hidden], dtype, dev),
                        tref(wp, &[hidden], dtype, dev),
                        group_size,
                        eps,
                    )
                    .unwrap();
                let got = arena.download_f(s, op, rows * hidden, dtype);
                assert_close(&format!("gemma_grouped {dtype:?} {rows}x{hidden}/g{group_size} alias={alias}"), &got, &want, tol_of(dtype));
            }
        }
    }
}

#[test]
fn gemma_rms_norm_grouped_rejects_bad_args() {
    let env = cpu_env();
    let mut arena = Arena::new(&env.ctx);
    let (s, dev, dt) = (env.stream.as_ref(), env.device(), DType::F32);
    let x = arena.upload_f(s, &[1.0; 12], dt).unwrap();
    let w = arena.upload_f(s, &[0.0; 6], dt).unwrap();
    let out = arena.upload_f(s, &[0.0; 12], dt).unwrap();
    for group_size in [0, 4] {
        let err = env
            .exec
            .gemma_rms_norm_grouped(
                tmut(out, &[2, 6], dt, dev),
                tref(x, &[2, 6], dt, dev),
                tref(w, &[6], dt, dev),
                group_size,
                1e-6,
            )
            .expect_err("invalid group_size");
        assert!(matches!(err, KernelError::InvalidArgument { .. }), "{err:?}");
    }
}

#[test]
fn rms_norm_gated_with_act_matches_reference_and_strided_gate() {
    let env = cpu_env();
    let eps = 1e-6;
    for dtype in DTYPES {
        let (t, heads, hidden) = (3usize, 4usize, 16usize);
        let (lead, trail) = (5usize, 3usize);
        let width = heads * hidden;
        let wide = lead + width + trail;
        let n = t * width;
        let x = round_vec(&values(n, 11, 3.0), dtype);
        let z = round_vec(&values(n, 22, 4.0), dtype);
        let w = round_vec(&values(hidden, 33, 1.5), dtype);
        let mut z_wide = vec![99.0f32; t * wide];
        for tok in 0..t {
            z_wide[tok * wide + lead..tok * wide + lead + width]
                .copy_from_slice(&z[tok * width..(tok + 1) * width]);
        }

        for act in [GateActivation::Silu, GateActivation::Sigmoid] {
            let mut want = vec![0.0f32; n];
            for r in 0..(t * heads) {
                let off = r * hidden;
                let ms: f32 = x[off..off + hidden].iter().map(|v| v * v).sum::<f32>() / hidden as f32;
                let inv = 1.0 / (ms + eps).sqrt();
                for d in 0..hidden {
                    let g = z[off + d];
                    let gv = match act {
                        GateActivation::Silu => ref_silu(g),
                        GateActivation::Sigmoid => ref_sigmoid(g),
                    };
                    want[off + d] = round_to(x[off + d] * inv * w[d] * gv, dtype);
                }
            }
            for alias in [false, true] {
                let mut arena = Arena::new(&env.ctx);
                let (s, dev) = (env.stream.as_ref(), env.device());
                let xp = arena.upload_f(s, &x, dtype).unwrap();
                let zwp = arena.upload_f(s, &z_wide, dtype).unwrap();
                let wp = arena.upload_f(s, &w, dtype).unwrap();
                let op = if alias { xp } else { arena.upload_f(s, &vec![0.0; n], dtype).unwrap() };
                let gview = tview(zwp, lead, &[t, heads, hidden], &[wide as isize, hidden as isize, 1], dtype, dev);
                env.exec
                    .rms_norm_gated_with_act(
                        tmut(op, &[t, heads, hidden], dtype, dev),
                        tref(xp, &[t, heads, hidden], dtype, dev),
                        gview,
                        tref(wp, &[hidden], dtype, dev),
                        eps,
                        act,
                    )
                    .unwrap();
                let got = arena.download_f(s, op, n, dtype);
                assert_close(&format!("gated {dtype:?} {act:?} alias={alias}"), &got, &want, tol_of(dtype));

                if act == GateActivation::Silu && !alias {
                    let op2 = arena.upload_f(s, &vec![0.0; n], dtype).unwrap();
                    let gview2 = tview(zwp, lead, &[t, heads, hidden], &[wide as isize, hidden as isize, 1], dtype, dev);
                    env.exec
                        .rms_norm_gated(
                            tmut(op2, &[t, heads, hidden], dtype, dev),
                            tref(xp, &[t, heads, hidden], dtype, dev),
                            gview2,
                            tref(wp, &[hidden], dtype, dev),
                            eps,
                        )
                        .unwrap();
                    assert_eq!(arena.download_f(s, op2, n, dtype), got);
                }
            }
        }
    }
}

// ── 2. ElementwiseOps ────────────────────────────────────────────────────────

#[test]
fn elementwise_qwen4_ops_match_reference() {
    let env = cpu_env();
    for dtype in DTYPES {
        // scaled_silu (in-place and out-of-place)
        {
            let x = round_vec(&values(37, 41, 8.0), dtype);
            let scale = 0.25f32;
            let want: Vec<f32> = x.iter().map(|&v| round_to(ref_silu(v * scale), dtype)).collect();
            for alias in [false, true] {
                let mut arena = Arena::new(&env.ctx);
                let (s, dev) = (env.stream.as_ref(), env.device());
                let xp = arena.upload_f(s, &x, dtype).unwrap();
                let op = if alias { xp } else { arena.upload_f(s, &vec![0.0; 37], dtype).unwrap() };
                env.exec
                    .scaled_silu(tmut(op, &[37], dtype, dev), tref(xp, &[37], dtype, dev), scale)
                    .unwrap();
                assert_close("scaled_silu", &arena.download_f(s, op, 37, dtype), &want, tol_of(dtype));
            }
        }

        // hc_widen, hc_mix_reduce, hc_combine
        let (t, c, h) = (5usize, 4usize, 13usize);
        let inp = round_vec(&values(t * h, 51, 3.0), dtype);
        let mix = round_vec(&values(t * c * h, 52, 4.0), dtype);
        let branch = round_vec(&values(t * h, 53, 2.0), dtype);
        let inject = round_vec(&values(t * c, 54, 5.0), dtype);
        let mut widened_want = vec![0.0f32; t * c * h];
        for tok in 0..t {
            for st in 0..c {
                widened_want[(tok * c + st) * h..(tok * c + st + 1) * h]
                    .copy_from_slice(&inp[tok * h..(tok + 1) * h]);
            }
        }
        let mut mix_want = vec![0.0f32; t * h];
        for tok in 0..t {
            for d in 0..h {
                let sum: f32 = (0..c)
                    .map(|st| {
                        let idx = (tok * c + st) * h + d;
                        ref_sigmoid(mix[idx]) * widened_want[idx]
                    })
                    .sum();
                mix_want[tok * h + d] = round_to(sum / c as f32, dtype);
            }
        }
        let mut combine_want = vec![0.0f32; t * c * h];
        for tok in 0..t {
            for st in 0..c {
                let w = 2.0 * ref_sigmoid(inject[tok * c + st] / c as f32);
                for d in 0..h {
                    let idx = (tok * c + st) * h + d;
                    combine_want[idx] = round_to(widened_want[idx] + w * branch[tok * h + d], dtype);
                }
            }
        }

        let mut arena = Arena::new(&env.ctx);
        let (s, dev) = (env.stream.as_ref(), env.device());
        let ip = arena.upload_f(s, &inp, dtype).unwrap();
        let wp = arena.upload_f(s, &vec![0.0; t * c * h], dtype).unwrap();
        env.exec
            .hc_widen(tmut(wp, &[t, c * h], dtype, dev), tref(ip, &[t, h], dtype, dev), c)
            .unwrap();
        assert_close("hc_widen", &arena.download_f(s, wp, t * c * h, dtype), &widened_want, 0.0);

        let mp = arena.upload_f(s, &mix, dtype).unwrap();
        let out_m = arena.upload_f(s, &vec![0.0; t * h], dtype).unwrap();
        env.exec
            .hc_mix_reduce(
                tmut(out_m, &[t, h], dtype, dev),
                tref(wp, &[t, c * h], dtype, dev),
                tref(mp, &[t, c * h], dtype, dev),
                c,
            )
            .unwrap();
        assert_close("hc_mix_reduce", &arena.download_f(s, out_m, t * h, dtype), &mix_want, tol_of(dtype));

        let bp = arena.upload_f(s, &branch, dtype).unwrap();
        let injp = arena.upload_f(s, &inject, dtype).unwrap();
        let out_c = arena.upload_f(s, &vec![0.0; t * c * h], dtype).unwrap();
        env.exec
            .hc_combine(
                tmut(out_c, &[t, c * h], dtype, dev),
                tref(wp, &[t, c * h], dtype, dev),
                tref(bp, &[t, h], dtype, dev),
                tref(injp, &[t, c], dtype, dev),
                c,
            )
            .unwrap();
        assert_close("hc_combine", &arena.download_f(s, out_c, t * c * h, dtype), &combine_want, tol_of(dtype));
        // Exact in-place aliasing on residual.
        env.exec
            .hc_combine(
                tmut(wp, &[t, c * h], dtype, dev),
                tref(wp, &[t, c * h], dtype, dev),
                tref(bp, &[t, h], dtype, dev),
                tref(injp, &[t, c], dtype, dev),
                c,
            )
            .unwrap();
        assert_close("hc_combine_inplace", &arena.download_f(s, wp, t * c * h, dtype), &combine_want, tol_of(dtype));

        // ple_gate_mul including an exact dot == 0.0 stream (sign(0) == 0 -> sigmoid(0) == 0.5)
        let mut key = round_vec(&values(t * c * h, 61, 2.0), dtype);
        let mut qry = round_vec(&values(t * c * h, 62, 2.0), dtype);
        let val = round_vec(&values(t * h, 63, 2.0), dtype);
        // Force (tok=0, stream=1) dot product to exact 0.0.
        for d in 0..h {
            key[h + d] = 0.0;
            qry[h + d] = 1.0;
        }
        let mut ple_want = vec![0.0f32; t * c * h];
        for tok in 0..t {
            for st in 0..c {
                let off = (tok * c + st) * h;
                let dot: f32 = (0..h).map(|d| key[off + d] * qry[off + d]).sum::<f32>() / (h as f32).sqrt();
                let sign = if dot > 0.0 { 1.0 } else if dot < 0.0 { -1.0 } else { 0.0 };
                let g = sign * dot.abs().max(1e-6).sqrt();
                let s = ref_sigmoid(g);
                for d in 0..h {
                    ple_want[off + d] = round_to(s * val[tok * h + d], dtype);
                }
            }
        }
        // Confirm our forced-zero stream really produced exact 0.5 * val.
        for d in 0..h {
            assert_eq!(ple_want[h + d], round_to(0.5 * val[d], dtype));
        }
        let kp = arena.upload_f(s, &key, dtype).unwrap();
        let qp = arena.upload_f(s, &qry, dtype).unwrap();
        let vp = arena.upload_f(s, &val, dtype).unwrap();
        let out_p = arena.upload_f(s, &vec![0.0; t * c * h], dtype).unwrap();
        env.exec
            .ple_gate_mul(
                tmut(out_p, &[t, c * h], dtype, dev),
                tref(kp, &[t, c * h], dtype, dev),
                tref(qp, &[t, c * h], dtype, dev),
                tref(vp, &[t, h], dtype, dev),
                c,
            )
            .unwrap();
        assert_close("ple_gate_mul", &arena.download_f(s, out_p, t * c * h, dtype), &ple_want, tol_of(dtype));
    }
}

#[test]
fn elementwise_qwen4_rejects_bad_contracts() {
    let env = cpu_env();
    let mut arena = Arena::new(&env.ctx);
    let (s, dev, dt) = (env.stream.as_ref(), env.device(), DType::F32);
    let a = arena.upload_f(s, &[1.0; 16], dt).unwrap();
    let b = arena.upload_f(s, &[1.0; 16], dt).unwrap();
    let c = arena.upload_f(s, &[1.0; 8], dt).unwrap();
    assert!(matches!(
        env.exec.hc_widen(tmut(b, &[2, 8], dt, dev), tref(a, &[2, 4], dt, dev), 0),
        Err(KernelError::InvalidArgument { .. })
    ));
    assert!(matches!(
        env.exec.hc_widen(tmut(a, &[2, 4], dt, dev), tref(a, &[2, 4], dt, dev), 1),
        Err(KernelError::InvalidArgument { .. })
    ));
    assert!(matches!(
        env.exec.hc_mix_reduce(tmut(a, &[2, 5], dt, dev), tref(b, &[2, 5], dt, dev), tref(b, &[2, 5], dt, dev), 2),
        Err(KernelError::InvalidArgument { .. })
    ));
    assert!(matches!(
        env.exec.ple_gate_mul(tmut(a, &[2, 0], dt, dev), tref(a, &[2, 0], dt, dev), tref(b, &[2, 0], dt, dev), tref(c, &[2, 0], dt, dev), 2),
        Err(KernelError::InvalidArgument { .. })
    ));
}

// ── 3. TransformOps::embedding_fp8 ───────────────────────────────────────────

#[test]
fn embedding_fp8_matches_reference_across_dtypes_and_shards() {
    let env = cpu_env();
    let rows = 32usize;
    let width = 8usize;
    // Cover all 256 OCP E4M3 byte values (normals, subnormals, ±0, ±448, NaNs).
    let table: Vec<u8> = (0..rows * width).map(|i| (i % 256) as u8).collect();
    let vocab_start = 10u32;
    let ids = [10i32, 11, 9, 42, -3, 41, 15, 25];

    for scale_dt in [DType::F32, DType::Bf16] {
        let scale_f = round_to(0.125, scale_dt);
        for out_dt in DTYPES {
            let mut want = vec![0.0f32; ids.len() * width];
            for (ti, &id) in ids.iter().enumerate() {
                let local = i64::from(id) - i64::from(vocab_start);
                if id >= 0 && (0..rows as i64).contains(&local) {
                    for d in 0..width {
                        let byte = table[local as usize * width + d];
                        let v = ref_e4m3_to_f32(byte) * scale_f;
                        want[ti * width + d] = if v.is_nan() { f32::NAN } else { round_to(v, out_dt) };
                    }
                }
            }
            let mut arena = Arena::new(&env.ctx);
            let (s, dev) = (env.stream.as_ref(), env.device());
            let tp = arena.upload_bytes(s, &table).unwrap();
            let sp = arena.upload_f(s, &[scale_f], scale_dt).unwrap();
            let ip = arena.upload_i32(s, &ids).unwrap();
            let op = arena.upload_f(s, &vec![99.0; ids.len() * width], out_dt).unwrap();
            env.exec
                .embedding_fp8(
                    tmut(op, &[ids.len(), width], out_dt, dev),
                    tref(tp, &[rows, width], DType::F8E4M3, dev),
                    tref(sp, &[1], scale_dt, dev),
                    tref(ip, &[ids.len()], DType::I32, dev),
                    vocab_start,
                )
                .unwrap();
            let got = arena.download_f(s, op, ids.len() * width, out_dt);
            assert_close(&format!("embedding_fp8 scale={scale_dt:?} out={out_dt:?}"), &got, &want, 0.0);
        }
    }

    // Zero tokens no-op and contract rejections.
    let mut arena = Arena::new(&env.ctx);
    let (s, dev) = (env.stream.as_ref(), env.device());
    let tp = arena.upload_bytes(s, &table).unwrap();
    let sp_bad = arena.upload_f(s, &[1.0], DType::F16).unwrap();
    let ip = arena.upload_i32(s, &ids).unwrap();
    let op = arena.upload_f(s, &vec![0.0; ids.len() * width], DType::F32).unwrap();
    assert!(matches!(
        env.exec.embedding_fp8(
            tmut(op, &[ids.len(), width], DType::F32, dev),
            tref(tp, &[rows, width], DType::F8E4M3, dev),
            tref(sp_bad, &[1], DType::F16, dev),
            tref(ip, &[ids.len()], DType::I32, dev),
            0,
        ),
        Err(KernelError::UnsupportedConfig { .. })
    ));
}

#[test]
fn embedding_and_fp8_read_host_pinned_and_registered_tables() {
    let env = cpu_env();
    let (rows, width) = (16usize, 8usize);
    let ids = [2i32, 0, 5, -1, 18, 15];
    let vocab_start = 2u32;
    let scale_f = 0.25f32;
    let bf16_table: Vec<bf16> = (0..rows * width)
        .map(|i| bf16::from_f32((i as f32 * 0.37).sin() * 2.0))
        .collect();
    let bf16_bytes: Vec<u8> = bf16_table.iter().flat_map(|v| v.to_le_bytes()).collect();
    let fp8_table: Vec<u8> = (0..rows * width).map(|i| ((i * 19 + 3) % 256) as u8).collect();

    let mut want_bf16 = vec![0.0f32; ids.len() * width];
    let mut want_fp8 = vec![0.0f32; ids.len() * width];
    for (ti, &id) in ids.iter().enumerate() {
        let local = i64::from(id) - i64::from(vocab_start);
        if id >= 0 && (0..rows as i64).contains(&local) {
            for d in 0..width {
                want_bf16[ti * width + d] = bf16_table[local as usize * width + d].to_f32();
                let v = ref_e4m3_to_f32(fp8_table[local as usize * width + d]) * scale_f;
                want_fp8[ti * width + d] = if v.is_nan() { f32::NAN } else { v };
            }
        }
    }

    let mut arena = Arena::new(&env.ctx);
    let (s, dev) = (env.stream.as_ref(), env.device());
    let ip = arena.upload_i32(s, &ids).unwrap();
    let sp = arena.upload_f(s, &[scale_f], DType::F32).unwrap();

    // 1. HostPinned allocation backing BF16 embedding and FP8 embedding tables.
    let hp_bf16 = arena.alloc(bf16_bytes.len(), MemoryKind::HostPinned).unwrap();
    let hp_fp8 = arena.alloc(fp8_table.len(), MemoryKind::HostPinned).unwrap();
    unsafe {
        core::ptr::copy_nonoverlapping(bf16_bytes.as_ptr(), hp_bf16.base as *mut u8, bf16_bytes.len());
        core::ptr::copy_nonoverlapping(fp8_table.as_ptr(), hp_fp8.base as *mut u8, fp8_table.len());
    }
    let out_bf16 = arena.upload_f(s, &vec![99.0; ids.len() * width], DType::Bf16).unwrap();
    let out_fp8 = arena.upload_f(s, &vec![99.0; ids.len() * width], DType::F32).unwrap();
    env.exec
        .embedding(
            tmut(out_bf16, &[ids.len(), width], DType::Bf16, dev),
            tref(hp_bf16, &[rows, width], DType::Bf16, dev),
            tref(ip, &[ids.len()], DType::I32, dev),
            vocab_start,
        )
        .unwrap();
    env.exec
        .embedding_fp8(
            tmut(out_fp8, &[ids.len(), width], DType::F32, dev),
            tref(hp_fp8, &[rows, width], DType::F8E4M3, dev),
            tref(sp, &[1], DType::F32, dev),
            tref(ip, &[ids.len()], DType::I32, dev),
            vocab_start,
        )
        .unwrap();
    assert_close("host_pinned embedding bf16", &arena.download_f(s, out_bf16, ids.len() * width, DType::Bf16), &want_bf16, 0.0);
    assert_close("host_pinned embedding_fp8", &arena.download_f(s, out_fp8, ids.len() * width, DType::F32), &want_fp8, 0.0);

    // 2. External OS-page-aligned buffer registered via register_host_memory.
    const PAGE_SIZE: usize = 16 * 1024;
    let layout = std::alloc::Layout::from_size_align(PAGE_SIZE, PAGE_SIZE).unwrap();
    let raw = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!raw.is_null());
    let fp8_off = 512usize;
    unsafe {
        core::ptr::copy_nonoverlapping(bf16_bytes.as_ptr(), raw, bf16_bytes.len());
        core::ptr::copy_nonoverlapping(fp8_table.as_ptr(), raw.add(fp8_off), fp8_table.len());
    }
    let reg_ptr = unsafe { env.ctx.allocator().register_host_memory(raw, PAGE_SIZE) }.unwrap();
    assert_eq!(reg_ptr.base, raw as u64);
    assert_eq!(reg_ptr.byte_offset, 0);
    let reg_fp8 = DevicePtr { base: reg_ptr.base, byte_offset: fp8_off };

    env.exec
        .embedding(
            tmut(out_bf16, &[ids.len(), width], DType::Bf16, dev),
            tref(reg_ptr, &[rows, width], DType::Bf16, dev),
            tref(ip, &[ids.len()], DType::I32, dev),
            vocab_start,
        )
        .unwrap();
    env.exec
        .embedding_fp8(
            tmut(out_fp8, &[ids.len(), width], DType::F32, dev),
            tref(reg_fp8, &[rows, width], DType::F8E4M3, dev),
            tref(sp, &[1], DType::F32, dev),
            tref(ip, &[ids.len()], DType::I32, dev),
            vocab_start,
        )
        .unwrap();
    assert_close("registered embedding bf16", &arena.download_f(s, out_bf16, ids.len() * width, DType::Bf16), &want_bf16, 0.0);
    assert_close("registered embedding_fp8", &arena.download_f(s, out_fp8, ids.len() * width, DType::F32), &want_fp8, 0.0);

    unsafe {
        env.ctx.allocator().unregister_host_memory(raw).unwrap();
        // Error checks: null ptr and zero size rejected.
        assert!(matches!(
            env.ctx.allocator().register_host_memory(core::ptr::null_mut(), PAGE_SIZE),
            Err(KernelError::InvalidArgument { .. })
        ));
        assert!(matches!(
            env.ctx.allocator().register_host_memory(raw, 0),
            Err(KernelError::InvalidArgument { .. })
        ));
        assert!(matches!(
            env.ctx.allocator().unregister_host_memory(core::ptr::null_mut()),
            Err(KernelError::InvalidArgument { .. })
        ));
        std::alloc::dealloc(raw, layout);
    }
}

// ── 4. GatedDeltaOps: dilated causal_conv1d & ple_ngram_hash ────────────────

#[test]
fn causal_conv1d_dilated_matches_reference_and_chunks_identically() {
    let env = cpu_env();
    let (c, width, dilation) = (6usize, 4usize, 3usize);
    let state_len = (width - 1) * dilation; // 9 (exact Qwen4 PLE geometry)

    for dtype in DTYPES {
        let seq_len = 14usize;
        let x = round_vec(&values(seq_len * c, 70, 2.0), dtype);
        let w = round_vec(&values(c * width, 71, 1.5), dtype);
        let init_pool = round_vec(&values(3 * c * state_len, 72, 1.0), dtype);

        for silu in [false, true] {
            for use_init in [false, true] {
                // Independent oracle on slot 1.
                let mut want_out = vec![0.0f32; seq_len * c];
                let mut want_pool = init_pool.clone();
                for ch in 0..c {
                    let st = (c + ch) * state_len;
                    let mut u: Vec<f32> = (0..state_len)
                        .map(|j| if use_init { init_pool[st + j] } else { 0.0 })
                        .collect();
                    u.extend((0..seq_len).map(|tok| x[tok * c + ch]));
                    for tok in 0..seq_len {
                        let p = state_len + tok;
                        let mut acc = 0.0f32;
                        for k in 0..width {
                            acc += w[ch * width + k] * u[p - (width - 1 - k) * dilation];
                        }
                        if silu {
                            acc = ref_silu(acc);
                        }
                        want_out[tok * c + ch] = round_to(acc, dtype);
                    }
                    want_pool[st..st + state_len].copy_from_slice(&u[seq_len..seq_len + state_len]);
                }

                // Single-pass run (with PAD_STATE_SLOT = -1 sequence alongside).
                let run_conv = |lens: &[usize], slots: &[i32], x_data: &[f32], pool_data: &[f32], use_initial_state: bool| {
                    let mut arena = Arena::new(&env.ctx);
                    let (s, dev) = (env.stream.as_ref(), env.device());
                    let mut cu = vec![0i32];
                    for &l in lens {
                        cu.push(cu.last().unwrap() + l as i32);
                    }
                    let t = *cu.last().unwrap() as usize;
                    let xp = arena.upload_f(s, x_data, dtype).unwrap();
                    let wp = arena.upload_f(s, &w, dtype).unwrap();
                    let op = arena.upload_f(s, &vec![0.0; t * c], dtype).unwrap();
                    let pp = arena.upload_f(s, pool_data, dtype).unwrap();
                    let cup = arena.upload_i32(s, &cu).unwrap();
                    let sp = arena.upload_i32(s, slots).unwrap();
                    let ragged = GatedDeltaRagged {
                        cu_seqlens_host: &cu,
                        cu_seqlens: cup,
                        num_sequences: lens.len() as u32,
                        total_tokens: t as u32,
                    };
                    let data = CausalConv1dData {
                        x: tref(xp, &[t, c], dtype, dev),
                        weight: tref(wp, &[c, width], dtype, dev),
                        out: CausalConv1dOut::Packed(tmut(op, &[t, c], dtype, dev)),
                    };
                    let state = CausalConv1dState {
                        pool: tmut(pp, &[3, c, state_len], dtype, dev),
                        state_indices: sp,
                        state_indices_host: slots,
                        pool_size: 3,
                    };
                    let mut opts = CausalConv1dOpts::default();
                    assert_eq!(opts.dilation, 1);
                    opts.dilation = dilation;
                    opts.silu = silu;
                    opts.use_initial_state = use_initial_state;
                    env.exec.causal_conv1d(&ragged, &data, state, &opts).unwrap();
                    (arena.download_f(s, op, t * c, dtype), arena.download_f(s, pp, pool_data.len(), dtype))
                };

                let (got_out, got_pool) = run_conv(&[seq_len], &[1], &x, &init_pool, use_init);
                assert_close(&format!("dilated conv {dtype:?} silu={silu} init={use_init}"), &got_out, &want_out, tol_of(dtype));
                assert_eq!(got_pool, want_pool);

                // Chunked prefill + single-token decode equivalence.
                let mut cur_pool = init_pool.clone();
                let mut chunked_out = Vec::new();
                let mut offset = 0usize;
                for (ci, &clen) in [1usize, 3, 0, 4, 1, 5].iter().enumerate() {
                    let (co, cp) = run_conv(
                        &[clen],
                        &[1],
                        &x[offset * c..(offset + clen) * c],
                        &cur_pool,
                        if ci == 0 { use_init } else { true },
                    );
                    chunked_out.extend(co);
                    cur_pool = cp;
                    offset += clen;
                }
                assert_eq!(chunked_out, got_out, "chunked dilated conv output");
                assert_eq!(cur_pool, got_pool, "chunked dilated conv state");
            }
        }

        // PAD_STATE_SLOT = -1 leaves pool untouched and matches zero-seeded run.
        let mut arena = Arena::new(&env.ctx);
        let (s, dev) = (env.stream.as_ref(), env.device());
        let cu = [0i32, 3, 6];
        let slots = [PAD_STATE_SLOT, 2];
        let xp = arena.upload_f(s, &x[..6 * c], dtype).unwrap();
        let wp = arena.upload_f(s, &w, dtype).unwrap();
        let op = arena.upload_f(s, &vec![0.0; 6 * c], dtype).unwrap();
        let pp = arena.upload_f(s, &init_pool, dtype).unwrap();
        let cup = arena.upload_i32(s, &cu).unwrap();
        let sp = arena.upload_i32(s, &slots).unwrap();
        let mut opts = CausalConv1dOpts::default();
        opts.dilation = dilation;
        opts.use_initial_state = true;
        env.exec
            .causal_conv1d(
                &GatedDeltaRagged { cu_seqlens_host: &cu, cu_seqlens: cup, num_sequences: 2, total_tokens: 6 },
                &CausalConv1dData {
                    x: tref(xp, &[6, c], dtype, dev),
                    weight: tref(wp, &[c, width], dtype, dev),
                    out: CausalConv1dOut::Packed(tmut(op, &[6, c], dtype, dev)),
                },
                CausalConv1dState {
                    pool: tmut(pp, &[3, c, state_len], dtype, dev),
                    state_indices: sp,
                    state_indices_host: &slots,
                    pool_size: 3,
                },
                &opts,
            )
            .unwrap();
        let got_pool = arena.download_f(s, pp, init_pool.len(), dtype);
        // Slots 0 and 1 must be untouched.
        assert_eq!(&got_pool[..2 * c * state_len], &init_pool[..2 * c * state_len]);
    }

    // Reject dilation = 0 and wrong pool state_len.
    let mut arena = Arena::new(&env.ctx);
    let (s, dev, dt) = (env.stream.as_ref(), env.device(), DType::F32);
    let cu = [0i32, 2];
    let slots = [0i32];
    let xp = arena.upload_f(s, &vec![0.0; 2 * c], dt).unwrap();
    let wp = arena.upload_f(s, &vec![0.0; c * width], dt).unwrap();
    let op = arena.upload_f(s, &vec![0.0; 2 * c], dt).unwrap();
    let pp = arena.upload_f(s, &vec![0.0; c * (width - 1)], dt).unwrap();
    let cup = arena.upload_i32(s, &cu).unwrap();
    let sp = arena.upload_i32(s, &slots).unwrap();
    let mut opts = CausalConv1dOpts::default();
    opts.dilation = 0;
    assert!(matches!(
        env.exec.causal_conv1d(
            &GatedDeltaRagged { cu_seqlens_host: &cu, cu_seqlens: cup, num_sequences: 1, total_tokens: 2 },
            &CausalConv1dData {
                x: tref(xp, &[2, c], dt, dev),
                weight: tref(wp, &[c, width], dt, dev),
                out: CausalConv1dOut::Packed(tmut(op, &[2, c], dt, dev)),
            },
            CausalConv1dState { pool: tmut(pp, &[1, c, width - 1], dt, dev), state_indices: sp, state_indices_host: &slots, pool_size: 1 },
            &opts,
        ),
        Err(KernelError::InvalidArgument { .. })
    ));
    opts.dilation = 3;
    assert!(matches!(
        env.exec.causal_conv1d(
            &GatedDeltaRagged { cu_seqlens_host: &cu, cu_seqlens: cup, num_sequences: 1, total_tokens: 2 },
            &CausalConv1dData {
                x: tref(xp, &[2, c], dt, dev),
                weight: tref(wp, &[c, width], dt, dev),
                out: CausalConv1dOut::Packed(tmut(op, &[2, c], dt, dev)),
            },
            CausalConv1dState { pool: tmut(pp, &[1, c, width - 1], dt, dev), state_indices: sp, state_indices_host: &slots, pool_size: 1 },
            &opts,
        ),
        Err(KernelError::ShapeMismatch { .. })
    ));
}

#[test]
fn ple_ngram_hash_matches_reference_chunks_and_skips_pad_slot() {
    let env = cpu_env();
    let eos = 60i32;
    let ngram_size = 3usize;
    let heads_per_ngram = 4usize;
    let ctx_len = ngram_size - 1;
    let ngram_heads = ctx_len * heads_per_ngram;
    // Large multipliers including negative bit patterns so signed mixed values occur.
    let mult = [0x1234_5678_9ABC_DEF1i64, -0x0FED_CBA9_8765_4321i64, 0x2468_ACE0_1357_9BDFi64];
    let vocab_sizes = [67i64, 71, 73, 79, 83, 89, 97, 101];
    let mut offsets = vec![0i64; ngram_heads];
    for h in 1..ngram_heads {
        offsets[h] = offsets[h - 1] + vocab_sizes[h - 1];
    }

    // Sequence containing EOS boundaries at multiple spots (including token 0 == EOS and consecutive EOS).
    let seq_tokens = [5i32, 7, eos, 9, 11, eos, eos, 13, 17, 19];
    let (want_out, want_state) = ref_ple_ngram_hash(
        &seq_tokens,
        &[0, 0], // zero-cleared pages decode to [eos, eos]
        eos,
        ngram_size,
        heads_per_ngram,
        &mult,
        &vocab_sizes,
        &offsets,
    );

    let run_hash = |cu: &[i32], slots: &[i32], tokens: &[i32], init_pool: &[i32]| {
        let mut arena = Arena::new(&env.ctx);
        let (s, dev) = (env.stream.as_ref(), env.device());
        let t = tokens.len();
        let pool_size = init_pool.len() / ctx_len;
        let tp = arena.upload_i32(s, tokens).unwrap();
        let mp = arena.upload_i64(s, &mult).unwrap();
        let vp = arena.upload_i64(s, &vocab_sizes).unwrap();
        let ofp = arena.upload_i64(s, &offsets).unwrap();
        let outp = arena.upload_i32(s, &vec![-7; t * ngram_heads]).unwrap();
        let pp = arena.upload_i32(s, init_pool).unwrap();
        let cup = arena.upload_i32(s, cu).unwrap();
        let sp = arena.upload_i32(s, slots).unwrap();
        env.exec
            .ple_ngram_hash(
                &GatedDeltaRagged {
                    cu_seqlens_host: cu,
                    cu_seqlens: cup,
                    num_sequences: (cu.len() - 1) as u32,
                    total_tokens: t as u32,
                },
                &PleNgramHashData {
                    token_ids: tref(tp, &[t], DType::I32, dev),
                    layer_multipliers: tref(mp, &[ngram_size], DType::I64, dev),
                    head_vocab_sizes: tref(vp, &[ngram_heads], DType::I64, dev),
                    head_offsets: tref(ofp, &[ngram_heads], DType::I64, dev),
                    out_ids: tmut(outp, &[t, ngram_heads], DType::I32, dev),
                    eos_token_id: eos,
                    ngram_size,
                    heads_per_ngram,
                },
                PleNgramState {
                    pool: tmut(pp, &[pool_size, ctx_len], DType::I32, dev),
                    state_indices: sp,
                    state_indices_host: slots,
                    pool_size: pool_size as u32,
                },
            )
            .unwrap();
        (arena.download_i32(s, outp, t * ngram_heads), arena.download_i32(s, pp, init_pool.len()))
    };

    // Single pass with pad seq and empty seq alongside real seq.
    let mut mixed_tokens = vec![1, 2, 3]; // pad seq
    mixed_tokens.extend_from_slice(&seq_tokens);
    let cu = [0i32, 3, 3, (3 + seq_tokens.len()) as i32];
    let slots = [PAD_STATE_SLOT, 0, 1];
    let init_pool = [42i32, 43, 0, 0];
    let (got_mixed, got_pool) = run_hash(&cu, &slots, &mixed_tokens, &init_pool);
    assert!(got_mixed[..3 * ngram_heads].iter().all(|&v| v == 0), "pad seq outputs must be zero");
    assert_eq!(&got_mixed[3 * ngram_heads..], &want_out[..]);
    assert_eq!(&got_pool[..2], &[42, 43], "empty seq must leave slot 0 untouched");
    assert_eq!(&got_pool[2..4], &want_state[..]);

    // Chunked prefill + single-token decode equivalence.
    let mut pool = [0i32; 2];
    let mut chunked_out = Vec::new();
    let mut off = 0usize;
    for &clen in &[1usize, 2, 0, 3, 1, 1, 2] {
        let (co, cp) = run_hash(&[0, clen as i32], &[0], &seq_tokens[off..off + clen], &pool);
        chunked_out.extend(co);
        pool.copy_from_slice(&cp);
        off += clen;
    }
    assert_eq!(chunked_out, want_out);
    assert_eq!(pool.to_vec(), want_state);

    // Reject zero head_vocab_size.
    let mut arena = Arena::new(&env.ctx);
    let (s, dev) = (env.stream.as_ref(), env.device());
    let tp = arena.upload_i32(s, &[1]).unwrap();
    let mp = arena.upload_i64(s, &mult).unwrap();
    let mut bad_vocab = vocab_sizes;
    bad_vocab[3] = 0;
    let vp = arena.upload_i64(s, &bad_vocab).unwrap();
    let ofp = arena.upload_i64(s, &offsets).unwrap();
    let outp = arena.upload_i32(s, &vec![0; ngram_heads]).unwrap();
    let pp = arena.upload_i32(s, &[0, 0]).unwrap();
    let cup = arena.upload_i32(s, &[0, 1]).unwrap();
    let sp = arena.upload_i32(s, &[0]).unwrap();
    assert!(matches!(
        env.exec.ple_ngram_hash(
            &GatedDeltaRagged { cu_seqlens_host: &[0, 1], cu_seqlens: cup, num_sequences: 1, total_tokens: 1 },
            &PleNgramHashData {
                token_ids: tref(tp, &[1], DType::I32, dev),
                layer_multipliers: tref(mp, &[ngram_size], DType::I64, dev),
                head_vocab_sizes: tref(vp, &[ngram_heads], DType::I64, dev),
                head_offsets: tref(ofp, &[ngram_heads], DType::I64, dev),
                out_ids: tmut(outp, &[1, ngram_heads], DType::I32, dev),
                eos_token_id: eos,
                ngram_size,
                heads_per_ngram,
            },
            PleNgramState { pool: tmut(pp, &[1, ctx_len], DType::I32, dev), state_indices: sp, state_indices_host: &[0], pool_size: 1 },
        ),
        Err(KernelError::InvalidArgument { .. })
    ));
}

// ── 5. PositionOps::rope_single ──────────────────────────────────────────────

#[test]
fn rope_single_matches_rope_and_supports_inplace() {
    let env = cpu_env();
    let (t, h, d) = (5usize, 3usize, 16usize);
    let pos = [0i32, 3, 7, 15, 22];
    for dtype in DTYPES {
        let inp = round_vec(&values(t * h * d, 90, 2.0), dtype);
        for interleave in [false, true] {
            for rotary_dim in [8usize, 16] {
                let params = RopeParams { rotary_dim, rope_theta: 10_000.0, rope_scale: 1.5, interleave };
                let mut want = vec![0.0f32; t * h * d];
                for tok in 0..t {
                    for head in 0..h {
                        let off = (tok * h + head) * d;
                        want[off..off + d].copy_from_slice(&ref_rope_vec(&inp[off..off + d], pos[tok], params, dtype));
                    }
                }
                for alias in [false, true] {
                    let mut arena = Arena::new(&env.ctx);
                    let (s, dev) = (env.stream.as_ref(), env.device());
                    let ip = arena.upload_f(s, &inp, dtype).unwrap();
                    let pp = arena.upload_i32(s, &pos).unwrap();
                    let op = if alias { ip } else { arena.upload_f(s, &vec![0.0; t * h * d], dtype).unwrap() };
                    env.exec
                        .rope_single(
                            tmut(op, &[t, h, d], dtype, dev),
                            tref(ip, &[t, h, d], dtype, dev),
                            tref(pp, &[t], DType::I32, dev),
                            params,
                        )
                        .unwrap();
                    assert_close(&format!("rope_single {dtype:?} interleave={interleave} rot={rotary_dim} alias={alias}"), &arena.download_f(s, op, t * h * d, dtype), &want, tol_of(dtype));
                }
                // Match PositionOps::rope on Q.
                let mut arena = Arena::new(&env.ctx);
                let (s, dev) = (env.stream.as_ref(), env.device());
                let ip = arena.upload_f(s, &inp, dtype).unwrap();
                let kp = arena.upload_f(s, &inp[..t * d], dtype).unwrap();
                let pp = arena.upload_i32(s, &pos).unwrap();
                let oq = arena.upload_f(s, &vec![0.0; t * h * d], dtype).unwrap();
                let ok = arena.upload_f(s, &vec![0.0; t * d], dtype).unwrap();
                env.exec
                    .rope(
                        tmut(oq, &[t, h, d], dtype, dev),
                        tmut(ok, &[t, 1, d], dtype, dev),
                        tref(ip, &[t, h, d], dtype, dev),
                        tref(kp, &[t, 1, d], dtype, dev),
                        tref(pp, &[t], DType::I32, dev),
                        params,
                    )
                    .unwrap();
                assert_close(&format!("rope_single==rope {dtype:?}"), &arena.download_f(s, oq, t * h * d, dtype), &want, tol_of(dtype));
            }
        }
    }

    // Reject odd rotary_dim and zero rope_scale.
    let mut arena = Arena::new(&env.ctx);
    let (s, dev, dt) = (env.stream.as_ref(), env.device(), DType::F32);
    let ip = arena.upload_f(s, &vec![0.0; d], dt).unwrap();
    let op = arena.upload_f(s, &vec![0.0; d], dt).unwrap();
    let pp = arena.upload_i32(s, &[0]).unwrap();
    for bad in [
        RopeParams { rotary_dim: 3, rope_theta: 10_000.0, rope_scale: 1.0, interleave: false },
        RopeParams { rotary_dim: 8, rope_theta: 10_000.0, rope_scale: 0.0, interleave: false },
    ] {
        assert!(matches!(
            env.exec.rope_single(tmut(op, &[1, 1, d], dt, dev), tref(ip, &[1, 1, d], dt, dev), tref(pp, &[1], DType::I32, dev), bad),
            Err(KernelError::InvalidArgument { .. })
        ));
    }
}

// ── 6. AttentionOps: QSA compress / indexer select / sparse attention ────────

#[test]
fn qsa_pipeline_prefill_vs_chunked_decode_and_budget_selection() {
    let env = cpu_env();
    let g = 4usize;
    let units_per_page = 4usize; // compressed-K pool pages hold 4 blocks (16 raw tokens)
    let kv_page_size = 8usize;
    let h_q = 4usize;
    let h_kv = 2usize;
    let head_dim = 16usize;
    let h_idx = 2usize;
    let d_idx = 16usize;
    let eps = 1e-6f32;
    let rope = RopeParams { rotary_dim: 8, rope_theta: 100_000.0, rope_scale: 1.0, interleave: false };
    let seq_len = 27usize; // 6 complete blocks (24 tokens) + 3 tail tokens
    let budget = 3usize; // 6 > 3 exercises top-k selection!

    // Shuffled physical pages so page-table indirection is genuinely tested.
    let comp_phys_pages = [2i32, 0, 3, 1];
    let kv_phys_pages = [4i32, 1, 5, 0, 2, 3];
    let num_comp_pages = comp_phys_pages.len();
    let num_kv_pages = kv_phys_pages.len();

    for dtype in DTYPES {
        let k_raw = round_vec(&values(seq_len * d_idx, 120, 2.0), dtype);
        let k_norm_w = round_vec(&values(d_idx, 121, 0.3), dtype);
        let q_idx = round_vec(&values(seq_len * h_idx * d_idx, 122, 2.0), dtype);
        let q_attn = round_vec(&values(seq_len * h_q * head_dim, 123, 1.5), dtype);
        let k_full = round_vec(&values(seq_len * h_kv * head_dim, 124, 1.5), dtype);
        let v_full = round_vec(&values(seq_len * h_kv * head_dim, 125, 1.5), dtype);

        // Stage full KV cache into shuffled physical pages (NHD).
        let mut k_cache_host = vec![0.0f32; num_kv_pages * kv_page_size * h_kv * head_dim];
        let mut v_cache_host = vec![0.0f32; num_kv_pages * kv_page_size * h_kv * head_dim];
        for tok in 0..seq_len {
            let page = kv_phys_pages[tok / kv_page_size] as usize;
            let slot = tok % kv_page_size;
            let dst = (page * kv_page_size + slot) * h_kv * head_dim;
            let src = tok * h_kv * head_dim;
            k_cache_host[dst..dst + h_kv * head_dim].copy_from_slice(&k_full[src..src + h_kv * head_dim]);
            v_cache_host[dst..dst + h_kv * head_dim].copy_from_slice(&v_full[src..src + h_kv * head_dim]);
        }

        // Independent reference for compressed keys, selected blocks, and sparse attention.
        let mut want_comp = vec![0.0f32; num_comp_pages * units_per_page * d_idx];
        let total_complete = seq_len / g;
        for b in 0..total_complete {
            let mut mean = vec![0.0f32; d_idx];
            for j in 0..g {
                for d in 0..d_idx {
                    mean[d] += k_raw[(b * g + j) * d_idx + d];
                }
            }
            for v in &mut mean {
                *v = round_to(*v / g as f32, dtype);
            }
            let ms: f32 = mean.iter().map(|v| v * v).sum::<f32>() / d_idx as f32;
            let inv = 1.0 / (ms + eps).sqrt();
            let normed: Vec<f32> = (0..d_idx).map(|d| round_to(mean[d] * inv * (1.0 + k_norm_w[d]), dtype)).collect();
            let roped = ref_rope_vec(&normed, (b * g) as i32, rope, dtype);
            let page = comp_phys_pages[b / units_per_page] as usize;
            let slot = b % units_per_page;
            let dst = (page * units_per_page + slot) * d_idx;
            want_comp[dst..dst + d_idx].copy_from_slice(&roped);
        }

        let mut want_sel = vec![-1i32; seq_len * budget];
        for tok in 0..seq_len {
            let nc = (tok + 1) / g;
            if nc <= budget {
                for i in 0..nc {
                    want_sel[tok * budget + i] = i as i32;
                }
            } else {
                let mut sc: Vec<(f32, usize)> = (0..nc)
                    .map(|b| {
                        let page = comp_phys_pages[b / units_per_page] as usize;
                        let slot = b % units_per_page;
                        let krow = &want_comp[(page * units_per_page + slot) * d_idx..(page * units_per_page + slot + 1) * d_idx];
                        let mut sum_relu = 0.0f32;
                        for h in 0..h_idx {
                            let qrow = &q_idx[(tok * h_idx + h) * d_idx..(tok * h_idx + h + 1) * d_idx];
                            let dot: f32 = (0..d_idx).map(|d| qrow[d] * krow[d]).sum();
                            if dot > 0.0 {
                                sum_relu += dot;
                            }
                        }
                        (sum_relu / (d_idx as f32).sqrt(), b)
                    })
                    .collect();
                sc.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                for i in 0..budget {
                    want_sel[tok * budget + i] = sc[i].1 as i32;
                }
            }
        }

        let sm_scale = 1.0 / (head_dim as f32).sqrt();
        let mut want_out = vec![0.0f32; seq_len * h_q * head_dim];
        for tok in 0..seq_len {
            let visible = tok + 1;
            let nc = visible / g;
            let mut attended = Vec::new();
            for i in 0..budget {
                let b = want_sel[tok * budget + i];
                if b >= 0 {
                    for j in 0..g {
                        attended.push(b as usize * g + j);
                    }
                }
            }
            for kt in (nc * g)..visible {
                attended.push(kt);
            }
            for h in 0..h_q {
                let kvh = h / (h_q / h_kv);
                let qrow = &q_attn[(tok * h_q + h) * head_dim..(tok * h_q + h + 1) * head_dim];
                let scores: Vec<f32> = attended
                    .iter()
                    .map(|&kt| {
                        let dot: f32 = (0..head_dim).map(|d| qrow[d] * k_full[(kt * h_kv + kvh) * head_dim + d]).sum();
                        dot * sm_scale
                    })
                    .collect();
                let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let weights: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
                let denom: f32 = weights.iter().sum();
                for d in 0..head_dim {
                    let num: f32 = attended
                        .iter()
                        .zip(&weights)
                        .map(|(&kt, &wt)| wt * v_full[(kt * h_kv + kvh) * head_dim + d])
                        .sum();
                    want_out[(tok * h_q + h) * head_dim + d] = round_to(num / denom, dtype);
                }
            }
        }

        // Run full pipeline over chunks (verifying equivalence with single-pass prefill).
        let run_qsa_chunks = |chunk_lens: &[usize]| {
            let mut arena = Arena::new(&env.ctx);
            let (s, dev) = (env.stream.as_ref(), env.device());
            let pool_size = 2usize;
            let comp_cache = arena.upload_f(s, &vec![0.0; num_comp_pages * units_per_page * d_idx], dtype).unwrap();
            let tail_k = arena.upload_f(s, &vec![0.0; pool_size * (g - 1) * d_idx], dtype).unwrap();
            let tail_pos = arena.upload_i32(s, &vec![0; pool_size * (g - 1)]).unwrap();
            let knw = arena.upload_f(s, &k_norm_w, dtype).unwrap();
            let k_dev = arena.upload_f(s, &k_cache_host, dtype).unwrap();
            let v_dev = arena.upload_f(s, &v_cache_host, dtype).unwrap();
            let comp_pg_dev = arena.upload_i32(s, &comp_phys_pages).unwrap();
            let kv_pg_dev = arena.upload_i32(s, &kv_phys_pages).unwrap();
            let pg_indptr = [0i32, num_comp_pages as i32];
            let pg_indptr_dev = arena.upload_i32(s, &pg_indptr).unwrap();
            let kv_pg_indptr = [0i32, num_kv_pages as i32];
            let kv_pg_indptr_dev = arena.upload_i32(s, &kv_pg_indptr).unwrap();
            let last_page = [units_per_page as i32];
            let last_page_dev = arena.upload_i32(s, &last_page).unwrap();
            let kv_last_page = [kv_page_size as i32];
            let kv_last_page_dev = arena.upload_i32(s, &kv_last_page).unwrap();
            let slots = [1i32];
            let slots_dev = arena.upload_i32(s, &slots).unwrap();

            let mut all_sel = Vec::new();
            let mut all_out = Vec::new();
            let mut off = 0usize;
            for &clen in chunk_lens {
                if clen == 0 {
                    continue;
                }
                let positions: Vec<i32> = (off..off + clen).map(|p| p as i32).collect();
                let qo = [0i32, clen as i32];
                let qo_dev = arena.upload_i32(s, &qo).unwrap();
                let pos_dev = arena.upload_i32(s, &positions).unwrap();
                let kraw_dev = arena.upload_f(s, &k_raw[off * d_idx..(off + clen) * d_idx], dtype).unwrap();
                let qidx_dev = arena.upload_f(s, &q_idx[off * h_idx * d_idx..(off + clen) * h_idx * d_idx], dtype).unwrap();
                let qattn_dev = arena.upload_f(s, &q_attn[off * h_q * head_dim..(off + clen) * h_q * head_dim], dtype).unwrap();
                let sel_dev = arena.upload_i32(s, &vec![-9; clen * budget]).unwrap();
                let out_dev = arena.upload_f(s, &vec![0.0; clen * h_q * head_dim], dtype).unwrap();

                let comp_strides = [(units_per_page * d_idx) as i64, d_idx as i64];
                env.exec
                    .qsa_compress_k_append(QsaCompressKArgs {
                        k_raw: tref(kraw_dev, &[clen, d_idx], dtype, dev),
                        positions: tref(pos_dev, &[clen], DType::I32, dev),
                        k_norm_weight: tref(knw, &[d_idx], dtype, dev),
                        eps,
                        rope,
                        compress_ratio: g as u32,
                        ragged: PagedRagged {
                            qo_indptr_host: &qo,
                            kv_page_indptr_host: &pg_indptr,
                            kv_last_page_len_host: &last_page,
                            qo_indptr: qo_dev,
                            page_indptr: pg_indptr_dev,
                            page_indices: comp_pg_dev,
                            last_page_len: last_page_dev,
                            page_size: units_per_page as u32,
                            layout: KvLayout::Nhd,
                        },
                        comp_k_cache: tmut(comp_cache, &[num_comp_pages, units_per_page, 1, d_idx], dtype, dev),
                        comp_k_strides: comp_strides,
                        tail_k_pool: tmut(tail_k, &[pool_size, g - 1, d_idx], dtype, dev),
                        tail_pos_pool: tmut(tail_pos, &[pool_size, g - 1], DType::I32, dev),
                        tail_slots: slots_dev,
                        tail_slots_host: &slots,
                        pool_size: pool_size as u32,
                    })
                    .unwrap();

                env.exec
                    .qsa_indexer_select(QsaIndexerSelectArgs {
                        q: tref(qidx_dev, &[clen, h_idx, d_idx], dtype, dev),
                        positions: tref(pos_dev, &[clen], DType::I32, dev),
                        ragged: PagedRagged {
                            qo_indptr_host: &qo,
                            kv_page_indptr_host: &pg_indptr,
                            kv_last_page_len_host: &last_page,
                            qo_indptr: qo_dev,
                            page_indptr: pg_indptr_dev,
                            page_indices: comp_pg_dev,
                            last_page_len: last_page_dev,
                            page_size: units_per_page as u32,
                            layout: KvLayout::Nhd,
                        },
                        comp_k_cache: tref(comp_cache, &[num_comp_pages, units_per_page, 1, d_idx], dtype, dev),
                        comp_k_strides: comp_strides,
                        out_blocks: tmut(sel_dev, &[clen, budget], DType::I32, dev),
                        compress_ratio: g as u32,
                        block_budget: budget as u32,
                    })
                    .unwrap();

                let kv_strides = [
                    (kv_page_size * h_kv * head_dim) as i64,
                    (h_kv * head_dim) as i64,
                    head_dim as i64,
                ];
                env.exec
                    .qsa_sparse_paged_attention(QsaSparseAttentionArgs {
                        q: tref(qattn_dev, &[clen, h_q, head_dim], dtype, dev),
                        positions: tref(pos_dev, &[clen], DType::I32, dev),
                        selected_blocks: tref(sel_dev, &[clen, budget], DType::I32, dev),
                        ragged: PagedRagged {
                            qo_indptr_host: &qo,
                            kv_page_indptr_host: &kv_pg_indptr,
                            kv_last_page_len_host: &kv_last_page,
                            qo_indptr: qo_dev,
                            page_indptr: kv_pg_indptr_dev,
                            page_indices: kv_pg_dev,
                            last_page_len: kv_last_page_dev,
                            page_size: kv_page_size as u32,
                            layout: KvLayout::Nhd,
                        },
                        k_cache: tref(k_dev, &[num_kv_pages, kv_page_size, h_kv, head_dim], dtype, dev),
                        v_cache: tref(v_dev, &[num_kv_pages, kv_page_size, h_kv, head_dim], dtype, dev),
                        k_strides: kv_strides,
                        v_strides: kv_strides,
                        out: tmut(out_dev, &[clen, h_q, head_dim], dtype, dev),
                        compress_ratio: g as u32,
                        sm_scale: 0.0, // default 1 / sqrt(D)
                    })
                    .unwrap();

                all_sel.extend(arena.download_i32(s, sel_dev, clen * budget));
                all_out.extend(arena.download_f(s, out_dev, clen * h_q * head_dim, dtype));
                off += clen;
            }
            let got_comp = arena.download_f(s, comp_cache, num_comp_pages * units_per_page * d_idx, dtype);
            (got_comp, all_sel, all_out)
        };

        let (prefill_comp, prefill_sel, prefill_out) = run_qsa_chunks(&[seq_len]);
        assert_close(&format!("qsa comp {dtype:?}"), &prefill_comp, &want_comp, tol_of(dtype));
        assert_eq!(prefill_sel, want_sel, "qsa indexer_select {dtype:?}");
        assert_close(&format!("qsa attn {dtype:?}"), &prefill_out, &want_out, tol_of(dtype));

        // Chunked prefill (crossing and staying inside block boundaries) + single-token decode.
        let (chunk_comp, chunk_sel, chunk_out) = run_qsa_chunks(&[2, 1, 0, 5, 4, 3, 1, 1, 10]);
        assert_eq!(chunk_comp, prefill_comp, "chunked qsa comp {dtype:?}");
        assert_eq!(chunk_sel, prefill_sel, "chunked qsa sel {dtype:?}");
        assert_eq!(chunk_out, prefill_out, "chunked qsa out {dtype:?}");
    }
}

#[test]
fn qsa_edge_cases_ties_pad_slot_neg_pos_and_hnd() {
    let env = cpu_env();
    let mut arena = Arena::new(&env.ctx);
    let (s, dev, dt) = (env.stream.as_ref(), env.device(), DType::F32);

    // 1. Tie-breaking in qsa_indexer_select: all compressed keys identical -> select lowest indices 0, 1, 2.
    let (g, units_per_page, num_blocks, budget, h_idx, d_idx) = (4usize, 4usize, 6usize, 3usize, 2usize, 8usize);
    let comp_k = arena.upload_f(s, &vec![1.0f32; 2 * units_per_page * d_idx], dt).unwrap();
    let q_idx = arena.upload_f(s, &vec![1.0f32; 2 * h_idx * d_idx], dt).unwrap();
    let positions = [-1i32, (num_blocks * g - 1) as i32];
    let pos_dev = arena.upload_i32(s, &positions).unwrap();
    let out_sel = arena.upload_i32(s, &vec![99; 2 * budget]).unwrap();
    let qo = [0i32, 2];
    let pg = [0i32, 2];
    let pg_idx = [0i32, 1];
    let last = [2i32];
    env.exec
        .qsa_indexer_select(QsaIndexerSelectArgs {
            q: tref(q_idx, &[2, h_idx, d_idx], dt, dev),
            positions: tref(pos_dev, &[2], DType::I32, dev),
            ragged: PagedRagged {
                qo_indptr_host: &qo,
                kv_page_indptr_host: &pg,
                kv_last_page_len_host: &last,
                qo_indptr: arena.upload_i32(s, &qo).unwrap(),
                page_indptr: arena.upload_i32(s, &pg).unwrap(),
                page_indices: arena.upload_i32(s, &pg_idx).unwrap(),
                last_page_len: arena.upload_i32(s, &last).unwrap(),
                page_size: units_per_page as u32,
                layout: KvLayout::Nhd,
            },
            comp_k_cache: tref(comp_k, &[2, units_per_page, d_idx], dt, dev),
            comp_k_strides: [(units_per_page * d_idx) as i64, d_idx as i64],
            out_blocks: tmut(out_sel, &[2, budget], DType::I32, dev),
            compress_ratio: g as u32,
            block_budget: budget as u32,
        })
        .unwrap();
    assert_eq!(arena.download_i32(s, out_sel, 2 * budget), vec![-1, -1, -1, 0, 1, 2]);

    // 2. qsa_sparse_paged_attention with pos < 0 writes exact zeros (no NaN), and HND layout works.
    let (page_size, h_q, h_kv, head_dim) = (8usize, 4usize, 2usize, 8usize);
    let q_attn = arena.upload_f(s, &values(2 * h_q * head_dim, 200, 1.0), dt).unwrap();
    let k_hnd = arena.upload_f(s, &values(page_size * h_kv * head_dim, 201, 1.0), dt).unwrap();
    let v_hnd = arena.upload_f(s, &values(page_size * h_kv * head_dim, 202, 1.0), dt).unwrap();
    // Row 1 has pos=5 => num_complete=1, so block 5 is out-of-causal (and out-of-page-table) and must be skipped.
    let sel = arena.upload_i32(s, &[-1, -1, -1, 0, 5, -1]).unwrap();
    let pos2 = [-1i32, 5];
    let pos2_dev = arena.upload_i32(s, &pos2).unwrap();
    let out_attn = arena.upload_f(s, &vec![99.0; 2 * h_q * head_dim], dt).unwrap();
    let kv_pg = [0i32, 1];
    let kv_idx = [0i32];
    let kv_last = [6i32];
    env.exec
        .qsa_sparse_paged_attention(QsaSparseAttentionArgs {
            q: tref(q_attn, &[2, h_q, head_dim], dt, dev),
            positions: tref(pos2_dev, &[2], DType::I32, dev),
            selected_blocks: tref(sel, &[2, budget], DType::I32, dev),
            ragged: PagedRagged {
                qo_indptr_host: &qo,
                kv_page_indptr_host: &kv_pg,
                kv_last_page_len_host: &kv_last,
                qo_indptr: arena.upload_i32(s, &qo).unwrap(),
                page_indptr: arena.upload_i32(s, &kv_pg).unwrap(),
                page_indices: arena.upload_i32(s, &kv_idx).unwrap(),
                last_page_len: arena.upload_i32(s, &kv_last).unwrap(),
                page_size: page_size as u32,
                layout: KvLayout::Hnd,
            },
            k_cache: tref(k_hnd, &[1, h_kv, page_size, head_dim], dt, dev),
            v_cache: tref(v_hnd, &[1, h_kv, page_size, head_dim], dt, dev),
            // [page, slot, head] strides for HND storage [1, h_kv, page_size, head_dim]
            k_strides: [(h_kv * page_size * head_dim) as i64, head_dim as i64, (page_size * head_dim) as i64],
            v_strides: [(h_kv * page_size * head_dim) as i64, head_dim as i64, (page_size * head_dim) as i64],
            out: tmut(out_attn, &[2, h_q, head_dim], dt, dev),
            compress_ratio: g as u32,
            sm_scale: 0.25,
        })
        .unwrap();
    let got_attn = arena.download_f(s, out_attn, 2 * h_q * head_dim, dt);
    assert!(got_attn[..h_q * head_dim].iter().all(|&v| v == 0.0), "pos < 0 must produce exact zeros");
    assert!(got_attn[h_q * head_dim..].iter().all(|v| v.is_finite()), "HND output must be finite");

    // 3. qsa_compress_k_append skips PAD_STATE_SLOT = -1.
    let tail_k_init = vec![7.0f32; (g - 1) * d_idx];
    let tail_pos_init = vec![77i32; g - 1];
    let tk_dev = arena.upload_f(s, &tail_k_init, dt).unwrap();
    let tp_dev = arena.upload_i32(s, &tail_pos_init).unwrap();
    let ck_dev = arena.upload_f(s, &vec![5.0f32; units_per_page * d_idx], dt).unwrap();
    let knw = arena.upload_f(s, &vec![0.0f32; d_idx], dt).unwrap();
    let kraw = arena.upload_f(s, &vec![1.0f32; 4 * d_idx], dt).unwrap();
    let p_seq = [0i32, 1, 2, 3];
    let qo_p = [0i32, 4];
    let pg_p = [0i32, 1];
    let pad_slots = [PAD_STATE_SLOT];
    env.exec
        .qsa_compress_k_append(QsaCompressKArgs {
            k_raw: tref(kraw, &[4, d_idx], dt, dev),
            positions: tref(arena.upload_i32(s, &p_seq).unwrap(), &[4], DType::I32, dev),
            k_norm_weight: tref(knw, &[d_idx], dt, dev),
            eps: 1e-6,
            rope: RopeParams { rotary_dim: 4, rope_theta: 10_000.0, rope_scale: 1.0, interleave: false },
            compress_ratio: g as u32,
            ragged: PagedRagged {
                qo_indptr_host: &qo_p,
                kv_page_indptr_host: &pg_p,
                kv_last_page_len_host: &last,
                qo_indptr: arena.upload_i32(s, &qo_p).unwrap(),
                page_indptr: arena.upload_i32(s, &pg_p).unwrap(),
                page_indices: arena.upload_i32(s, &kv_idx).unwrap(),
                last_page_len: arena.upload_i32(s, &last).unwrap(),
                page_size: units_per_page as u32,
                layout: KvLayout::Nhd,
            },
            comp_k_cache: tmut(ck_dev, &[1, units_per_page, d_idx], dt, dev),
            comp_k_strides: [(units_per_page * d_idx) as i64, d_idx as i64],
            tail_k_pool: tmut(tk_dev, &[1, g - 1, d_idx], dt, dev),
            tail_pos_pool: tmut(tp_dev, &[1, g - 1], DType::I32, dev),
            tail_slots: arena.upload_i32(s, &pad_slots).unwrap(),
            tail_slots_host: &pad_slots,
            pool_size: 1,
        })
        .unwrap();
    assert_eq!(arena.download_f(s, ck_dev, units_per_page * d_idx, dt), vec![5.0f32; units_per_page * d_idx]);
    assert_eq!(arena.download_f(s, tk_dev, (g - 1) * d_idx, dt), tail_k_init);
    assert_eq!(arena.download_i32(s, tp_dev, g - 1), tail_pos_init);

    // 4. Reject invalid compress_ratio and block_budget.
    assert!(matches!(
        env.exec.qsa_indexer_select(QsaIndexerSelectArgs {
            q: tref(q_idx, &[2, h_idx, d_idx], dt, dev),
            positions: tref(pos_dev, &[2], DType::I32, dev),
            ragged: PagedRagged {
                qo_indptr_host: &qo,
                kv_page_indptr_host: &pg,
                kv_last_page_len_host: &last,
                qo_indptr: arena.upload_i32(s, &qo).unwrap(),
                page_indptr: arena.upload_i32(s, &pg).unwrap(),
                page_indices: arena.upload_i32(s, &pg_idx).unwrap(),
                last_page_len: arena.upload_i32(s, &last).unwrap(),
                page_size: units_per_page as u32,
                layout: KvLayout::Nhd,
            },
            comp_k_cache: tref(comp_k, &[2, units_per_page, d_idx], dt, dev),
            comp_k_strides: [(units_per_page * d_idx) as i64, d_idx as i64],
            out_blocks: tmut(out_sel, &[2, budget], DType::I32, dev),
            compress_ratio: 1,
            block_budget: budget as u32,
        }),
        Err(KernelError::InvalidArgument { .. })
    ));
    assert!(matches!(
        env.exec.qsa_indexer_select(QsaIndexerSelectArgs {
            q: tref(q_idx, &[2, h_idx, d_idx], dt, dev),
            positions: tref(pos_dev, &[2], DType::I32, dev),
            ragged: PagedRagged {
                qo_indptr_host: &qo,
                kv_page_indptr_host: &pg,
                kv_last_page_len_host: &last,
                qo_indptr: arena.upload_i32(s, &qo).unwrap(),
                page_indptr: arena.upload_i32(s, &pg).unwrap(),
                page_indices: arena.upload_i32(s, &pg_idx).unwrap(),
                last_page_len: arena.upload_i32(s, &last).unwrap(),
                page_size: units_per_page as u32,
                layout: KvLayout::Nhd,
            },
            comp_k_cache: tref(comp_k, &[2, units_per_page, d_idx], dt, dev),
            comp_k_strides: [(units_per_page * d_idx) as i64, d_idx as i64],
            out_blocks: tmut(out_sel, &[2, budget], DType::I32, dev),
            compress_ratio: g as u32,
            block_budget: 0,
        }),
        Err(KernelError::InvalidArgument { .. })
    ));
}

// ── CUDA Parity Legs (`--features velos_kernels`) ────────────────────────────

#[cfg(feature = "velos_kernels")]
mod cuda_parity {
    use super::*;
    use hal_api_cuda::CudaBackend;

    fn cuda_env() -> Option<Env> {
        let backend = CudaBackend;
        let device = backend.devices().ok()?.first().copied()?;
        let ctx = backend.open(device).ok()?;
        let stream = ctx.default_stream().clone();
        let exec = Executor::new(Arc::clone(&ctx), Arc::clone(&stream));
        Some(Env { ctx, stream, exec })
    }

    fn parity_f(label: &str, tol: f32, f: impl Fn(&Env, &mut Arena) -> Result<Vec<Vec<f32>>>) {
        let Some(cuda) = cuda_env() else {
            eprintln!("[cuda:{label}] no CUDA device visible — skipping");
            return;
        };
        let cpu = cpu_env();
        let want = f(&cpu, &mut Arena::new(&cpu.ctx)).expect("cpu run");
        let got = f(&cuda, &mut Arena::new(&cuda.ctx)).expect("cuda run");
        assert_eq!(got.len(), want.len(), "{label}: buffer count");
        for (k, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_close(&format!("{label} buf{k}"), g, w, tol);
        }
    }

    fn parity_i32(label: &str, f: impl Fn(&Env, &mut Arena) -> Result<Vec<Vec<i32>>>) {
        let Some(cuda) = cuda_env() else {
            eprintln!("[cuda:{label}] no CUDA device visible — skipping");
            return;
        };
        let cpu = cpu_env();
        let want = f(&cpu, &mut Arena::new(&cpu.ctx)).expect("cpu run");
        let got = f(&cuda, &mut Arena::new(&cuda.ctx)).expect("cuda run");
        assert_eq!(got, want, "{label}");
    }

    #[test]
    fn cuda_gemma_rms_norm_grouped_matches_cpu() {
        for dtype in DTYPES {
            parity_f(&format!("gemma_rms_norm_grouped {dtype:?}"), tol_of(dtype), |env, arena| {
                let (s, dev) = (env.stream.as_ref(), env.device());
                let (rows, hidden, group_size) = (6, 256, 64);
                let x = arena.upload_f(s, &values(rows * hidden, 301, 3.0), dtype)?;
                let w = arena.upload_f(s, &values(hidden, 302, 0.3), dtype)?;
                let out = arena.upload_f(s, &vec![0.0; rows * hidden], dtype)?;
                env.exec.gemma_rms_norm_grouped(
                    tmut(out, &[rows, hidden], dtype, dev),
                    tref(x, &[rows, hidden], dtype, dev),
                    tref(w, &[hidden], dtype, dev),
                    group_size,
                    1e-6,
                )?;
                Ok(vec![arena.download_f(s, out, rows * hidden, dtype)])
            });
        }
    }

    #[test]
    fn cuda_rms_norm_gated_sigmoid_matches_cpu() {
        for dtype in DTYPES {
            parity_f(&format!("rms_norm_gated_sigmoid {dtype:?}"), tol_of(dtype), |env, arena| {
                let (s, dev) = (env.stream.as_ref(), env.device());
                let (rows, hidden) = (5, 128);
                let x = arena.upload_f(s, &values(rows * hidden, 311, 3.0), dtype)?;
                let g = arena.upload_f(s, &values(rows * hidden, 312, 5.0), dtype)?;
                let w = arena.upload_f(s, &values(hidden, 313, 1.5), dtype)?;
                let out = arena.upload_f(s, &vec![0.0; rows * hidden], dtype)?;
                env.exec.rms_norm_gated_with_act(
                    tmut(out, &[rows, hidden], dtype, dev),
                    tref(x, &[rows, hidden], dtype, dev),
                    tref(g, &[rows, hidden], dtype, dev),
                    tref(w, &[hidden], dtype, dev),
                    1e-6,
                    GateActivation::Sigmoid,
                )?;
                Ok(vec![arena.download_f(s, out, rows * hidden, dtype)])
            });
        }
    }

    #[test]
    fn cuda_elementwise_qwen4_matches_cpu() {
        for dtype in DTYPES {
            parity_f(&format!("elementwise_qwen4 {dtype:?}"), tol_of(dtype), |env, arena| {
                let (s, dev) = (env.stream.as_ref(), env.device());
                let (t, c, h) = (4, 4, 64);
                let inp = arena.upload_f(s, &values(t * h, 321, 3.0), dtype)?;
                let ss = arena.upload_f(s, &vec![0.0; t * h], dtype)?;
                let wid = arena.upload_f(s, &vec![0.0; t * c * h], dtype)?;
                let mix = arena.upload_f(s, &values(t * c * h, 322, 4.0), dtype)?;
                let red = arena.upload_f(s, &vec![0.0; t * h], dtype)?;
                let br = arena.upload_f(s, &values(t * h, 323, 2.0), dtype)?;
                let inj = arena.upload_f(s, &values(t * c, 324, 5.0), dtype)?;
                let comb = arena.upload_f(s, &vec![0.0; t * c * h], dtype)?;
                let pk = arena.upload_f(s, &values(t * c * h, 325, 2.0), dtype)?;
                let pq = arena.upload_f(s, &values(t * c * h, 326, 2.0), dtype)?;
                let ple = arena.upload_f(s, &vec![0.0; t * c * h], dtype)?;

                env.exec.scaled_silu(tmut(ss, &[t, h], dtype, dev), tref(inp, &[t, h], dtype, dev), 0.25)?;
                env.exec.hc_widen(tmut(wid, &[t, c * h], dtype, dev), tref(inp, &[t, h], dtype, dev), c)?;
                env.exec.hc_mix_reduce(tmut(red, &[t, h], dtype, dev), tref(wid, &[t, c * h], dtype, dev), tref(mix, &[t, c * h], dtype, dev), c)?;
                env.exec.hc_combine(tmut(comb, &[t, c * h], dtype, dev), tref(wid, &[t, c * h], dtype, dev), tref(br, &[t, h], dtype, dev), tref(inj, &[t, c], dtype, dev), c)?;
                env.exec.ple_gate_mul(tmut(ple, &[t, c * h], dtype, dev), tref(pk, &[t, c * h], dtype, dev), tref(pq, &[t, c * h], dtype, dev), tref(inp, &[t, h], dtype, dev), c)?;
                Ok(vec![
                    arena.download_f(s, ss, t * h, dtype),
                    arena.download_f(s, wid, t * c * h, dtype),
                    arena.download_f(s, red, t * h, dtype),
                    arena.download_f(s, comb, t * c * h, dtype),
                    arena.download_f(s, ple, t * c * h, dtype),
                ])
            });
        }
    }

    #[test]
    fn cuda_embedding_fp8_matches_cpu() {
        let table: Vec<u8> = (0..16 * 32).map(|i| ((i * 37) % 256) as u8).map(|b| if (b & 0x7F) == 0x7F { 0x7E } else { b }).collect();
        let ids = [0i32, 3, -1, 15, 20];
        for scale_dt in [DType::F32, DType::Bf16] {
            for out_dt in DTYPES {
                parity_f(&format!("embedding_fp8 {scale_dt:?}->{out_dt:?}"), tol_of(out_dt), |env, arena| {
                    let (s, dev) = (env.stream.as_ref(), env.device());
                    let tp = arena.upload_bytes(s, &table)?;
                    let sp = arena.upload_f(s, &[0.25], scale_dt)?;
                    let ip = arena.upload_i32(s, &ids)?;
                    let op = arena.upload_f(s, &vec![0.0; ids.len() * 32], out_dt)?;
                    env.exec.embedding_fp8(
                        tmut(op, &[ids.len(), 32], out_dt, dev),
                        tref(tp, &[16, 32], DType::F8E4M3, dev),
                        tref(sp, &[1], scale_dt, dev),
                        tref(ip, &[ids.len()], DType::I32, dev),
                        0,
                    )?;
                    Ok(vec![arena.download_f(s, op, ids.len() * 32, out_dt)])
                });
            }
        }
    }

    #[test]
    fn cuda_embedding_and_fp8_host_offload_match_cpu() {
        let (rows, width) = (16usize, 32usize);
        let ids = [0i32, 3, -1, 15, 20];
        let bf16_table: Vec<bf16> = (0..rows * width)
            .map(|i| bf16::from_f32((i as f32 * 0.13).sin() * 2.0))
            .collect();
        let bf16_bytes: Vec<u8> = bf16_table.iter().flat_map(|v| v.to_le_bytes()).collect();
        let fp8_table: Vec<u8> = (0..rows * width)
            .map(|i| ((i * 37) % 256) as u8)
            .map(|b| if (b & 0x7F) == 0x7F { 0x7E } else { b })
            .collect();

        // 1. HostPinned table gather.
        parity_f("embedding_host_pinned", 0.0, |env, arena| {
            let (s, dev) = (env.stream.as_ref(), env.device());
            let hp_bf16 = arena.alloc(bf16_bytes.len(), MemoryKind::HostPinned)?;
            let hp_fp8 = arena.alloc(fp8_table.len(), MemoryKind::HostPinned)?;
            unsafe {
                core::ptr::copy_nonoverlapping(bf16_bytes.as_ptr(), hp_bf16.base as *mut u8, bf16_bytes.len());
                core::ptr::copy_nonoverlapping(fp8_table.as_ptr(), hp_fp8.base as *mut u8, fp8_table.len());
            }
            let ip = arena.upload_i32(s, &ids)?;
            let sp = arena.upload_f(s, &[0.25], DType::F32)?;
            let out_bf16 = arena.upload_f(s, &vec![0.0; ids.len() * width], DType::Bf16)?;
            let out_fp8 = arena.upload_f(s, &vec![0.0; ids.len() * width], DType::F32)?;
            env.exec.embedding(
                tmut(out_bf16, &[ids.len(), width], DType::Bf16, dev),
                tref(hp_bf16, &[rows, width], DType::Bf16, dev),
                tref(ip, &[ids.len()], DType::I32, dev),
                0,
            )?;
            env.exec.embedding_fp8(
                tmut(out_fp8, &[ids.len(), width], DType::F32, dev),
                tref(hp_fp8, &[rows, width], DType::F8E4M3, dev),
                tref(sp, &[1], DType::F32, dev),
                tref(ip, &[ids.len()], DType::I32, dev),
                0,
            )?;
            Ok(vec![
                arena.download_f(s, out_bf16, ids.len() * width, DType::Bf16),
                arena.download_f(s, out_fp8, ids.len() * width, DType::F32),
            ])
        });

        // 2. Registered OS-page-aligned host memory table gather.
        const PAGE_SIZE: usize = 16 * 1024;
        let fp8_off = 2048usize;
        parity_f("embedding_registered_host", 0.0, |env, arena| {
            let (s, dev) = (env.stream.as_ref(), env.device());
            let layout = std::alloc::Layout::from_size_align(PAGE_SIZE, PAGE_SIZE).unwrap();
            let raw = unsafe { std::alloc::alloc_zeroed(layout) };
            assert!(!raw.is_null());
            unsafe {
                core::ptr::copy_nonoverlapping(bf16_bytes.as_ptr(), raw, bf16_bytes.len());
                core::ptr::copy_nonoverlapping(fp8_table.as_ptr(), raw.add(fp8_off), fp8_table.len());
            }
            let reg_ptr = unsafe { env.ctx.allocator().register_host_memory(raw, PAGE_SIZE) }?;
            let reg_fp8 = DevicePtr { base: reg_ptr.base, byte_offset: fp8_off };
            let ip = arena.upload_i32(s, &ids)?;
            let sp = arena.upload_f(s, &[0.25], DType::F32)?;
            let out_bf16 = arena.upload_f(s, &vec![0.0; ids.len() * width], DType::Bf16)?;
            let out_fp8 = arena.upload_f(s, &vec![0.0; ids.len() * width], DType::F32)?;
            env.exec.embedding(
                tmut(out_bf16, &[ids.len(), width], DType::Bf16, dev),
                tref(reg_ptr, &[rows, width], DType::Bf16, dev),
                tref(ip, &[ids.len()], DType::I32, dev),
                0,
            )?;
            env.exec.embedding_fp8(
                tmut(out_fp8, &[ids.len(), width], DType::F32, dev),
                tref(reg_fp8, &[rows, width], DType::F8E4M3, dev),
                tref(sp, &[1], DType::F32, dev),
                tref(ip, &[ids.len()], DType::I32, dev),
                0,
            )?;
            let res = vec![
                arena.download_f(s, out_bf16, ids.len() * width, DType::Bf16),
                arena.download_f(s, out_fp8, ids.len() * width, DType::F32),
            ];
            s.synchronize()?;
            unsafe {
                env.ctx.allocator().unregister_host_memory(raw)?;
                std::alloc::dealloc(raw, layout);
            }
            Ok(res)
        });
    }

    #[test]
    fn cuda_dilated_conv1d_matches_cpu() {
        for dtype in DTYPES {
            parity_f(&format!("causal_conv1d_dilated {dtype:?}"), tol_of(dtype), |env, arena| {
                let (s, dev) = (env.stream.as_ref(), env.device());
                let (c, width, dilation) = (64, 4, 3);
                let state_len = (width - 1) * dilation;
                let cu = [0i32, 5, 6, 6, 10];
                let slots = [2i32, -1, 0, 1];
                let t = 10usize;
                let xp = arena.upload_f(s, &values(t * c, 341, 2.0), dtype)?;
                let wp = arena.upload_f(s, &values(c * width, 342, 1.5), dtype)?;
                let op = arena.upload_f(s, &vec![0.0; t * c], dtype)?;
                let pp = arena.upload_f(s, &values(3 * c * state_len, 343, 1.0), dtype)?;
                let mut opts = CausalConv1dOpts::default();
                opts.dilation = dilation;
                opts.use_initial_state = true;
                opts.silu = true;
                env.exec.causal_conv1d(
                    &GatedDeltaRagged { cu_seqlens_host: &cu, cu_seqlens: arena.upload_i32(s, &cu)?, num_sequences: 4, total_tokens: t as u32 },
                    &CausalConv1dData {
                        x: tref(xp, &[t, c], dtype, dev),
                        weight: tref(wp, &[c, width], dtype, dev),
                        out: CausalConv1dOut::Packed(tmut(op, &[t, c], dtype, dev)),
                    },
                    CausalConv1dState {
                        pool: tmut(pp, &[3, c, state_len], dtype, dev),
                        state_indices: arena.upload_i32(s, &slots)?,
                        state_indices_host: &slots,
                        pool_size: 3,
                    },
                    &opts,
                )?;
                Ok(vec![
                    arena.download_f(s, op, t * c, dtype),
                    arena.download_f(s, pp, 3 * c * state_len, dtype),
                ])
            });
        }
    }

    #[test]
    fn cuda_ple_ngram_hash_matches_cpu() {
        let eos = 60i32;
        let mult = [0x1234_5678_9ABC_DEF1i64, -0x0FED_CBA9_8765_4321i64, 0x2468_ACE0_1357_9BDFi64];
        let vocab = [67i64, 71, 73, 79, 83, 89, 97, 101];
        let mut offsets = vec![0i64; 8];
        for h in 1..8 {
            offsets[h] = offsets[h - 1] + vocab[h - 1];
        }
        let tokens = [3i32, 4, eos, 5, 6, 7, eos, 8];
        let cu = [0i32, 2, 8];
        let slots = [PAD_STATE_SLOT, 0];
        parity_i32("ple_ngram_hash", |env, arena| {
            let (s, dev) = (env.stream.as_ref(), env.device());
            let outp = arena.upload_i32(s, &vec![0; tokens.len() * 8])?;
            let pp = arena.upload_i32(s, &[0, 0])?;
            env.exec.ple_ngram_hash(
                &GatedDeltaRagged { cu_seqlens_host: &cu, cu_seqlens: arena.upload_i32(s, &cu)?, num_sequences: 2, total_tokens: tokens.len() as u32 },
                &PleNgramHashData {
                    token_ids: tref(arena.upload_i32(s, &tokens)?, &[tokens.len()], DType::I32, dev),
                    layer_multipliers: tref(arena.upload_i64(s, &mult)?, &[3], DType::I64, dev),
                    head_vocab_sizes: tref(arena.upload_i64(s, &vocab)?, &[8], DType::I64, dev),
                    head_offsets: tref(arena.upload_i64(s, &offsets)?, &[8], DType::I64, dev),
                    out_ids: tmut(outp, &[tokens.len(), 8], DType::I32, dev),
                    eos_token_id: eos,
                    ngram_size: 3,
                    heads_per_ngram: 4,
                },
                PleNgramState {
                    pool: tmut(pp, &[1, 2], DType::I32, dev),
                    state_indices: arena.upload_i32(s, &slots)?,
                    state_indices_host: &slots,
                    pool_size: 1,
                },
            )?;
            Ok(vec![
                arena.download_i32(s, outp, tokens.len() * 8),
                arena.download_i32(s, pp, 2),
            ])
        });
    }

    #[test]
    fn cuda_rope_single_matches_cpu() {
        for dtype in DTYPES {
            parity_f(&format!("rope_single {dtype:?}"), tol_of(dtype), |env, arena| {
                let (s, dev) = (env.stream.as_ref(), env.device());
                let (t, h, d) = (4, 4, 32);
                let inp = arena.upload_f(s, &values(t * h * d, 351, 2.0), dtype)?;
                let pos = arena.upload_i32(s, &[0, 5, 11, 20])?;
                let out = arena.upload_f(s, &vec![0.0; t * h * d], dtype)?;
                env.exec.rope_single(
                    tmut(out, &[t, h, d], dtype, dev),
                    tref(inp, &[t, h, d], dtype, dev),
                    tref(pos, &[t], DType::I32, dev),
                    RopeParams { rotary_dim: 8, rope_theta: 10_000_000.0, rope_scale: 1.0, interleave: false },
                )?;
                Ok(vec![arena.download_f(s, out, t * h * d, dtype)])
            });
        }
    }

    #[test]
    fn cuda_qsa_pipeline_matches_cpu() {
        let (g, upp, kv_ps, h_q, h_kv, head_dim, h_idx, d_idx, seq_len, budget) = (4, 4, 16, 4, 2, 32, 2, 32, 26, 3);
        let rope = RopeParams { rotary_dim: 8, rope_theta: 10_000_000.0, rope_scale: 1.0, interleave: false };
        for dtype in DTYPES {
            parity_f(&format!("qsa_pipeline {dtype:?}"), tol_of(dtype), |env, arena| {
                let (s, dev) = (env.stream.as_ref(), env.device());
                let positions: Vec<i32> = (0..seq_len as i32).collect();
                let qo = [0i32, seq_len as i32];
                let comp_pg = [0i32, 2];
                let comp_idx = [1i32, 0];
                let comp_last = [4i32];
                let kv_pg = [0i32, 2];
                let kv_idx = [1i32, 0];
                let kv_last = [10i32];
                let slots = [0i32];

                let comp_k = arena.upload_f(s, &vec![0.0; 2 * upp * d_idx], dtype)?;
                let tail_k = arena.upload_f(s, &vec![0.0; (g - 1) * d_idx], dtype)?;
                let tail_pos = arena.upload_i32(s, &vec![0; g - 1])?;
                let sel = arena.upload_i32(s, &vec![-1; seq_len * budget])?;
                let out = arena.upload_f(s, &vec![0.0; seq_len * h_q * head_dim], dtype)?;
                let pos_dev = arena.upload_i32(s, &positions)?;
                let qo_dev = arena.upload_i32(s, &qo)?;

                env.exec.qsa_compress_k_append(QsaCompressKArgs {
                    k_raw: tref(arena.upload_f(s, &values(seq_len * d_idx, 361, 2.0), dtype)?, &[seq_len, d_idx], dtype, dev),
                    positions: tref(pos_dev, &[seq_len], DType::I32, dev),
                    k_norm_weight: tref(arena.upload_f(s, &values(d_idx, 362, 0.2), dtype)?, &[d_idx], dtype, dev),
                    eps: 1e-6,
                    rope,
                    compress_ratio: g as u32,
                    ragged: PagedRagged {
                        qo_indptr_host: &qo,
                        kv_page_indptr_host: &comp_pg,
                        kv_last_page_len_host: &comp_last,
                        qo_indptr: qo_dev,
                        page_indptr: arena.upload_i32(s, &comp_pg)?,
                        page_indices: arena.upload_i32(s, &comp_idx)?,
                        last_page_len: arena.upload_i32(s, &comp_last)?,
                        page_size: upp as u32,
                        layout: KvLayout::Nhd,
                    },
                    comp_k_cache: tmut(comp_k, &[2, upp, 1, d_idx], dtype, dev),
                    comp_k_strides: [(upp * d_idx) as i64, d_idx as i64],
                    tail_k_pool: tmut(tail_k, &[1, g - 1, d_idx], dtype, dev),
                    tail_pos_pool: tmut(tail_pos, &[1, g - 1], DType::I32, dev),
                    tail_slots: arena.upload_i32(s, &slots)?,
                    tail_slots_host: &slots,
                    pool_size: 1,
                })?;

                env.exec.qsa_indexer_select(QsaIndexerSelectArgs {
                    q: tref(arena.upload_f(s, &values(seq_len * h_idx * d_idx, 363, 2.0), dtype)?, &[seq_len, h_idx, d_idx], dtype, dev),
                    positions: tref(pos_dev, &[seq_len], DType::I32, dev),
                    ragged: PagedRagged {
                        qo_indptr_host: &qo,
                        kv_page_indptr_host: &comp_pg,
                        kv_last_page_len_host: &comp_last,
                        qo_indptr: qo_dev,
                        page_indptr: arena.upload_i32(s, &comp_pg)?,
                        page_indices: arena.upload_i32(s, &comp_idx)?,
                        last_page_len: arena.upload_i32(s, &comp_last)?,
                        page_size: upp as u32,
                        layout: KvLayout::Nhd,
                    },
                    comp_k_cache: tref(comp_k, &[2, upp, 1, d_idx], dtype, dev),
                    comp_k_strides: [(upp * d_idx) as i64, d_idx as i64],
                    out_blocks: tmut(sel, &[seq_len, budget], DType::I32, dev),
                    compress_ratio: g as u32,
                    block_budget: budget as u32,
                })?;

                let kv_strides = [(kv_ps * h_kv * head_dim) as i64, (h_kv * head_dim) as i64, head_dim as i64];
                env.exec.qsa_sparse_paged_attention(QsaSparseAttentionArgs {
                    q: tref(arena.upload_f(s, &values(seq_len * h_q * head_dim, 364, 1.5), dtype)?, &[seq_len, h_q, head_dim], dtype, dev),
                    positions: tref(pos_dev, &[seq_len], DType::I32, dev),
                    selected_blocks: tref(sel, &[seq_len, budget], DType::I32, dev),
                    ragged: PagedRagged {
                        qo_indptr_host: &qo,
                        kv_page_indptr_host: &kv_pg,
                        kv_last_page_len_host: &kv_last,
                        qo_indptr: qo_dev,
                        page_indptr: arena.upload_i32(s, &kv_pg)?,
                        page_indices: arena.upload_i32(s, &kv_idx)?,
                        last_page_len: arena.upload_i32(s, &kv_last)?,
                        page_size: kv_ps as u32,
                        layout: KvLayout::Nhd,
                    },
                    k_cache: tref(arena.upload_f(s, &values(2 * kv_ps * h_kv * head_dim, 365, 1.5), dtype)?, &[2, kv_ps, h_kv, head_dim], dtype, dev),
                    v_cache: tref(arena.upload_f(s, &values(2 * kv_ps * h_kv * head_dim, 366, 1.5), dtype)?, &[2, kv_ps, h_kv, head_dim], dtype, dev),
                    k_strides: kv_strides,
                    v_strides: kv_strides,
                    out: tmut(out, &[seq_len, h_q, head_dim], dtype, dev),
                    compress_ratio: g as u32,
                    sm_scale: 0.0,
                })?;

                Ok(vec![
                    arena.download_f(s, comp_k, 2 * upp * d_idx, dtype),
                    arena.download_f(s, out, seq_len * h_q * head_dim, dtype),
                ])
            });
        }
    }
}
