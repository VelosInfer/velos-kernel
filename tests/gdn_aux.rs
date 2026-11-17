//! CUDA-vs-CPU parity for the four Gated-DeltaNet auxiliary ops
//! (`causal_conv1d`, `gdn_gating`, `l2_norm`, `rms_norm_gated`), driven through
//! `Executor` -> `Kernels`. Inputs are staged through the storage dtype, so both
//! backends consume bit-identical operands; the CPU backend is the oracle.
#![cfg(feature = "velos_kernels")]

use std::marker::PhantomData;
use std::sync::Arc;

use hal_api::Executor;
use hal_api::backend::{DeviceContext, KernelBackend};
use hal_api::device::DeviceId;
use hal_api::dtype::DType;
use hal_api::element::{Element, bf16, f16};
use hal_api::error::{KernelError, Result};
use hal_api::memory::{Allocation, MemoryKind};
use hal_api::ops::gated_delta::{
    CausalConv1dData, CausalConv1dOpts, CausalConv1dState, GatedDeltaRagged, GdnGatingData,
};
use hal_api::shape::{Layout, MAX_RANK, Shape};
use hal_api::stream::Stream;
use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};
use hal_api_cpu::CpuBackend;
use hal_api_cuda::CudaBackend;

const DTYPES: [DType; 3] = [DType::F32, DType::F16, DType::Bf16];

fn tol_of(dtype: DType) -> f32 {
    match dtype {
        DType::F16 => 5e-3,
        DType::Bf16 => 2e-2,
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

fn dtype_bytes(dtype: DType) -> usize {
    match dtype {
        DType::F32 => 4,
        _ => 2,
    }
}

/// Deterministic pseudo-random value in roughly [-0.5, 0.5].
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

fn assert_close(label: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tol, "{label}: index {i}: got {g} vs expected {w} (tol {tol})");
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

    fn upload(&mut self, s: &dyn Stream, v: &[f32], dtype: DType) -> Result<DevicePtr> {
        match dtype {
            DType::F32 => self.upload_typed::<f32>(s, v),
            DType::F16 => self.upload_typed::<f16>(s, v),
            DType::Bf16 => self.upload_typed::<bf16>(s, v),
            other => panic!("tests never stage {other:?}"),
        }
    }

    fn upload_typed<E: Element>(&mut self, s: &dyn Stream, v: &[f32]) -> Result<DevicePtr> {
        let bytes = v.len() * size_of::<E>();
        let stage = self.alloc(bytes, MemoryKind::HostPinned)?;
        // SAFETY: pinned staging buffer of exactly `v.len()` elements.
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
        let stage = self.alloc(bytes, MemoryKind::HostPinned)?;
        // SAFETY: pinned staging buffer of exactly `v.len()` i32s.
        unsafe {
            let dst = stage.base as *mut i32;
            for (i, &x) in v.iter().enumerate() {
                *dst.add(i) = x;
            }
        }
        let dev = self.alloc(bytes, MemoryKind::Device)?;
        s.copy_h2d(dev, stage, bytes)?;
        Ok(dev)
    }

    fn download(&mut self, s: &dyn Stream, p: DevicePtr, n: usize, dtype: DType) -> Vec<f32> {
        let bytes = n * dtype_bytes(dtype);
        let stage = self.alloc(bytes, MemoryKind::HostPinned).expect("stage");
        s.copy_d2h(stage, p, bytes).expect("d2h");
        s.synchronize().expect("sync");
        // SAFETY: synchronised pinned buffer of `n` elements of `dtype`.
        unsafe {
            match dtype {
                DType::F32 => (0..n).map(|i| *(stage.base as *const f32).add(i)).collect(),
                DType::F16 => (0..n).map(|i| (*(stage.base as *const f16).add(i)).to_f32()).collect(),
                _ => (0..n).map(|i| (*(stage.base as *const bf16).add(i)).to_f32()).collect(),
            }
        }
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        for a in self.live.drain(..) {
            // SAFETY: allocated by this allocator; every runner synchronises first.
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

/// Runs `f` on the CPU oracle and on CUDA and compares every returned buffer.
fn parity(label: &str, tol: f32, f: impl Fn(&Env, &mut Arena) -> Result<Vec<Vec<f32>>>) {
    let cpu = Env::with(CpuBackend).expect("cpu backend");
    let want = f(&cpu, &mut Arena::new(&cpu.ctx)).expect("cpu run");
    let cuda = Env::with(CudaBackend).expect("cuda backend");
    let got = f(&cuda, &mut Arena::new(&cuda.ctx)).expect("cuda run");
    assert_eq!(got.len(), want.len(), "{label}: buffer count");
    for (k, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_close(&format!("{label} buf{k}"), g, w, tol);
    }
}

fn l2_case(dtype: DType, rows: usize, hidden: usize, alias: bool) {
    let label = format!("l2_norm {dtype:?} {rows}x{hidden} alias={alias}");
    parity(&label, tol_of(dtype), |env, arena| {
        let (s, dev) = (env.stream.as_ref(), env.device());
        let n = rows * hidden;
        let x = arena.upload(s, &values(n, 1, 4.0), dtype)?;
        let out = if alias { x } else { arena.upload(s, &vec![0.0; n], dtype)? };
        env.exec.l2_norm(
            tmut(out, &[rows, hidden], dtype, dev),
            tref(x, &[rows, hidden], dtype, dev),
            1e-6,
            0.25,
        )?;
        Ok(vec![arena.download(s, out, n, dtype)])
    });
}

#[test]
fn l2_norm_matches_cpu() {
    for dtype in DTYPES {
        for (rows, hidden) in [(7, 128), (3, 100), (1, 1), (4, 1024)] {
            l2_case(dtype, rows, hidden, false);
        }
    }
}

#[test]
fn l2_norm_tolerates_aliasing() {
    for dtype in DTYPES {
        l2_case(dtype, 6, 128, true);
    }
}

#[test]
fn rms_norm_gated_matches_cpu() {
    for dtype in DTYPES {
        for (rows, hidden) in [(5, 128), (3, 96), (2, 1000)] {
            for alias in [false, true] {
                parity(&format!("rms_norm_gated {dtype:?} {rows}x{hidden} alias={alias}"), tol_of(dtype), |env, arena| {
                    let (s, dev) = (env.stream.as_ref(), env.device());
                    let n = rows * hidden;
                    let x = arena.upload(s, &values(n, 2, 4.0), dtype)?;
                    let z = arena.upload(s, &values(n, 3, 6.0), dtype)?;
                    let w = arena.upload(s, &values(hidden, 4, 2.0), dtype)?;
                    let out = if alias { x } else { arena.upload(s, &vec![0.0; n], dtype)? };
                    env.exec.rms_norm_gated(
                        tmut(out, &[rows, hidden], dtype, dev),
                        tref(x, &[rows, hidden], dtype, dev),
                        tref(z, &[rows, hidden], dtype, dev),
                        tref(w, &[hidden], dtype, dev),
                        1e-6,
                    )?;
                    Ok(vec![arena.download(s, out, n, dtype)])
                });
            }
        }
    }
}

#[test]
fn rms_norm_gated_rejects_gate_shape_mismatch() {
    let env = Env::with(CudaBackend).expect("cuda backend");
    let mut arena = Arena::new(&env.ctx);
    let (s, dev, dt) = (env.stream.as_ref(), env.device(), DType::Bf16);
    let x = arena.upload(s, &values(4 * 64, 1, 1.0), dt).unwrap();
    let z = arena.upload(s, &values(3 * 64, 2, 1.0), dt).unwrap();
    let w = arena.upload(s, &values(64, 3, 1.0), dt).unwrap();
    let out = arena.upload(s, &values(4 * 64, 4, 1.0), dt).unwrap();
    let err = env
        .exec
        .rms_norm_gated(
            tmut(out, &[4, 64], dt, dev),
            tref(x, &[4, 64], dt, dev),
            tref(z, &[3, 64], dt, dev),
            tref(w, &[64], dt, dev),
            1e-6,
        )
        .expect_err("gate shape mismatch must be rejected");
    assert!(matches!(err, KernelError::ShapeMismatch { .. }), "{err:?}");
}

#[test]
fn gdn_gating_matches_cpu() {
    for dtype in DTYPES {
        for (t, hv) in [(9, 32), (1, 1), (5, 48)] {
            parity(&format!("gdn_gating {dtype:?} {t}x{hv}"), 1e-5, |env, arena| {
                let (s, dev) = (env.stream.as_ref(), env.device());
                let n = t * hv;
                let a = arena.upload(s, &values(n, 5, 16.0), dtype)?;
                let b = arena.upload(s, &values(n, 6, 16.0), dtype)?;
                let a_log = arena.upload(s, &values(hv, 7, 3.0), DType::F32)?;
                let dt_bias = arena.upload(s, &values(hv, 8, 3.0), DType::F32)?;
                let g = arena.upload(s, &vec![0.0; n], DType::F32)?;
                let beta = arena.upload(s, &vec![0.0; n], DType::F32)?;
                env.exec.gdn_gating(&GdnGatingData {
                    a: tref(a, &[t, hv], dtype, dev),
                    b: tref(b, &[t, hv], dtype, dev),
                    a_log: tref(a_log, &[hv], DType::F32, dev),
                    dt_bias: tref(dt_bias, &[hv], DType::F32, dev),
                    g: tmut(g, &[t, hv], DType::F32, dev),
                    beta: tmut(beta, &[t, hv], DType::F32, dev),
                })?;
                Ok(vec![
                    arena.download(s, g, n, DType::F32),
                    arena.download(s, beta, n, DType::F32),
                ])
            });
        }
    }
}

#[derive(Clone)]
struct ConvSpec {
    dtype: DType,
    lens: Vec<usize>,
    slots: Vec<i32>,
    pool_size: usize,
    c: usize,
    w: usize,
    silu: bool,
    use_initial_state: bool,
}

impl ConvSpec {
    fn new(dtype: DType, lens: &[usize], slots: &[i32], w: usize) -> Self {
        Self {
            dtype,
            lens: lens.to_vec(),
            slots: slots.to_vec(),
            pool_size: slots.iter().max().map_or(1, |m| *m as usize + 2),
            c: 130,
            w,
            silu: true,
            use_initial_state: true,
        }
    }
}

/// Returns `[out, pool]` read back after the launch.
fn run_conv(env: &Env, arena: &mut Arena, sp: &ConvSpec) -> Result<Vec<Vec<f32>>> {
    let (s, dev, dt) = (env.stream.as_ref(), env.device(), sp.dtype);
    let mut cu = vec![0i32];
    for l in &sp.lens {
        cu.push(cu.last().unwrap() + *l as i32);
    }
    let t = *cu.last().unwrap() as usize;
    let pool_n = sp.pool_size * sp.c * (sp.w - 1);
    let x = arena.upload(s, &values(t * sp.c, 11, 4.0), dt)?;
    let weight = arena.upload(s, &values(sp.c * sp.w, 12, 2.0), dt)?;
    let out = arena.upload(s, &vec![0.0; t * sp.c], dt)?;
    let pool = if pool_n == 0 {
        arena.alloc(1, MemoryKind::Device)?
    } else {
        arena.upload(s, &values(pool_n, 13, 4.0), dt)?
    };
    let cu_dev = arena.upload_i32(s, &cu)?;
    let idx_dev = arena.upload_i32(s, &sp.slots)?;
    let ragged = GatedDeltaRagged {
        cu_seqlens_host: &cu,
        cu_seqlens: cu_dev,
        num_sequences: sp.lens.len() as u32,
        total_tokens: t as u32,
    };
    let data = CausalConv1dData {
        x: tref(x, &[t, sp.c], dt, dev),
        weight: tref(weight, &[sp.c, sp.w], dt, dev),
        out: tmut(out, &[t, sp.c], dt, dev),
    };
    let state = CausalConv1dState {
        pool: tmut(pool, &[sp.pool_size, sp.c, sp.w - 1], dt, dev),
        state_indices: idx_dev,
        state_indices_host: &sp.slots,
        pool_size: sp.pool_size as u32,
    };
    let mut opts = CausalConv1dOpts::default();
    opts.use_initial_state = sp.use_initial_state;
    opts.silu = sp.silu;
    env.exec.causal_conv1d(&ragged, &data, state, &opts)?;
    Ok(vec![arena.download(s, out, t * sp.c, dt), arena.download(s, pool, pool_n, dt)])
}

fn check_conv(label: &str, sp: &ConvSpec) {
    parity(label, tol_of(sp.dtype), |env, arena| run_conv(env, arena, sp));
}

#[test]
fn conv_matches_cpu_ragged_with_short_chunks() {
    for dtype in DTYPES {
        // Chunks of 5, 1, 0 and 2 tokens against W-1 = 3: the short ones reach
        // back into the seeded state when the window is written back.
        check_conv("ragged", &ConvSpec::new(dtype, &[5, 1, 0, 2], &[2, 0, 1, 3], 4));
    }
}

#[test]
fn conv_matches_cpu_without_silu_and_without_initial_state() {
    for dtype in DTYPES {
        let mut sp = ConvSpec::new(dtype, &[6, 3], &[1, 0], 4);
        sp.silu = false;
        check_conv("no silu", &sp);
        sp.silu = true;
        sp.use_initial_state = false;
        check_conv("zero-seeded", &sp);
    }
}

#[test]
fn conv_matches_cpu_at_edge_widths() {
    for w in [1, 2, 8] {
        check_conv(&format!("w={w}"), &ConvSpec::new(DType::F32, &[4, 9], &[0, 1], w));
    }
}

#[test]
fn conv_matches_cpu_across_token_tiles() {
    // Sequences that span several 64-token tiles, sit exactly on a tile edge or one
    // token past it, and ones shorter than the window, all in one launch.
    let lens = [150, 64, 65, 7, 0, 130, 2];
    let slots = [5, 0, 3, 1, 2, 4, 6];
    for dtype in DTYPES {
        for w in [1, 4, 8] {
            for use_initial_state in [true, false] {
                let mut sp = ConvSpec::new(dtype, &lens, &slots, w);
                sp.use_initial_state = use_initial_state;
                check_conv(&format!("tiles w={w} init={use_initial_state}"), &sp);
            }
        }
    }
}

#[test]
fn conv_matches_cpu_at_model_geometry() {
    // conv_dim = 2*16*128 + 32*128 = 8192, kernel 4, a decode-style batch.
    let mut sp = ConvSpec::new(DType::Bf16, &[1, 1, 1], &[4, 0, 2], 4);
    sp.c = 8192;
    check_conv("model geometry", &sp);
}

#[test]
fn conv_rejects_a_width_beyond_the_register_window() {
    let env = Env::with(CudaBackend).expect("cuda backend");
    let mut arena = Arena::new(&env.ctx);
    let err = run_conv(&env, &mut arena, &ConvSpec::new(DType::F32, &[3], &[0], 9))
        .expect_err("width 9 must be rejected");
    assert!(matches!(err, KernelError::UnsupportedConfig { .. }), "{err:?}");
}
