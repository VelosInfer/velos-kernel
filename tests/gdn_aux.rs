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
    CausalConv1dData, CausalConv1dOpts, CausalConv1dOut, CausalConv1dState, GatedDeltaRagged, GdnGatingData,
};
use hal_api::shape::{Layout, MAX_RANK, Shape, Strides};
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

/// A view of `dims` with element `strides`, starting `offset` elements into the buffer at
/// `ptr`: a window of a wider matrix.
fn tview<'a>(
    ptr: DevicePtr,
    offset: usize,
    dims: &[usize],
    strides: &[isize],
    dtype: DType,
    device: DeviceId,
) -> TensorRef<'a> {
    let mut d = desc(dims, dtype);
    let mut st = [0isize; MAX_RANK];
    st[..strides.len()].copy_from_slice(strides);
    d.layout = Layout::Strided(Strides { rank: dims.len() as u8, strides: st });
    let ptr = DevicePtr { base: ptr.base, byte_offset: ptr.byte_offset + offset * dtype_bytes(dtype) };
    TensorRef { ptr, desc: d, device, lifetime: PhantomData }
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
        for (rows, hidden) in [(5, 128), (515, 128), (3, 96), (2, 1000)] {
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
    /// Sizes the launch by this instead of the longest sequence.
    bound: Option<u32>,
    /// `x` lies in a `[T, pad + c + pad]` buffer whose other columns hold junk, and the
    /// op is given the `c`-wide window in the middle.
    x_pad: usize,
    /// `Some((c_q, c_k))`: the output goes to `[T, c_q]`, `[T, c_k]` and `[T, c - c_q - c_k]`
    /// tensors instead of one `[T, c]`. `run_conv` still returns it as `[T, c]`.
    split: Option<(usize, usize)>,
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
            bound: None,
            x_pad: 0,
            split: None,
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
    let xv = values(t * sp.c, 11, 4.0);
    let wide = sp.c + 2 * sp.x_pad;
    let (x, x_view) = if sp.x_pad == 0 {
        (arena.upload(s, &xv, dt)?, None)
    } else {
        let mut buf = vec![99.0f32; t * wide];
        for r in 0..t {
            buf[r * wide + sp.x_pad..r * wide + sp.x_pad + sp.c].copy_from_slice(&xv[r * sp.c..(r + 1) * sp.c]);
        }
        let ptr = arena.upload(s, &buf, dt)?;
        (ptr, Some(tview(ptr, sp.x_pad, &[t, sp.c], &[wide as isize, 1], dt, dev)))
    };
    let weight = arena.upload(s, &values(sp.c * sp.w, 12, 2.0), dt)?;
    let out = arena.upload(s, &vec![0.0; t * sp.c], dt)?;
    let (cq, ck) = sp.split.unwrap_or((sp.c, 0));
    let cv = sp.c - cq - ck;
    let parts = sp.split.map(|_| -> Result<[DevicePtr; 3]> {
        Ok([
            arena.upload(s, &vec![0.0; t * cq], dt)?,
            arena.upload(s, &vec![0.0; t * ck], dt)?,
            arena.upload(s, &vec![0.0; t * cv], dt)?,
        ])
    });
    let parts = parts.transpose()?;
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
        x: x_view.unwrap_or_else(|| tref(x, &[t, sp.c], dt, dev)),
        weight: tref(weight, &[sp.c, sp.w], dt, dev),
        out: match parts {
            Some([q, k, v]) => CausalConv1dOut::Split {
                q: tmut(q, &[t, cq], dt, dev),
                k: tmut(k, &[t, ck], dt, dev),
                v: tmut(v, &[t, cv], dt, dev),
            },
            None => tmut(out, &[t, sp.c], dt, dev).into(),
        },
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
    opts.max_seq_len_bound = sp.bound;
    env.exec.causal_conv1d(&ragged, &data, state, &opts)?;
    let out_v = match parts {
        None => arena.download(s, out, t * sp.c, dt),
        Some([q, k, v]) => {
            // Back to `[T, c]`: each row is its q, k and v columns in turn.
            let (q, k, v) = (arena.download(s, q, t * cq, dt), arena.download(s, k, t * ck, dt), arena.download(s, v, t * cv, dt));
            (0..t)
                .flat_map(|r| {
                    let (q, k, v) = (&q[r * cq..(r + 1) * cq], &k[r * ck..(r + 1) * ck], &v[r * cv..(r + 1) * cv]);
                    q.iter().chain(k).chain(v).copied().collect::<Vec<_>>()
                })
                .collect()
        }
    };
    Ok(vec![out_v, arena.download(s, pool, pool_n, dt)])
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

/// A padding sequence (slot `-1`) starts from zeros and keeps nothing, and the
/// real sequences around it are unaffected. CPU and CUDA must agree on all of it.
#[test]
fn conv_padding_sequence_holds_no_state() {
    for dtype in DTYPES {
        check_conv("padding", &ConvSpec::new(dtype, &[1, 1, 1, 1], &[2, -1, 0, -1], 4));
    }
}

/// A launch sized by a bound above the longest sequence computes the same as one
/// sized by the longest: the extra blocks have nothing to do.
#[test]
fn conv_with_a_length_bound_matches_cpu() {
    for dtype in DTYPES {
        let mut sp = ConvSpec::new(dtype, &[5, 70, 0, 2], &[2, 0, 1, 3], 4);
        sp.bound = Some(300);
        check_conv("bound", &sp);
    }
}

/// A bound below the longest sequence would drop tokens: refused by both backends.
#[test]
fn conv_rejects_a_bound_below_the_longest_sequence() {
    let mut sp = ConvSpec::new(DTYPES[0], &[5, 70], &[1, 0], 4);
    sp.bound = Some(69);
    for backend in [Env::with(CpuBackend), Env::with(CudaBackend)] {
        let env = backend.expect("backend");
        let err = run_conv(&env, &mut Arena::new(&env.ctx), &sp).expect_err("a bound below the longest must be refused");
        assert!(matches!(err, KernelError::InvalidArgument { .. }), "{err:?}");
    }
}

/// Where `x` lies and where the result goes change nothing about the numbers: a conv
/// that reads a `c`-wide window of a wider buffer and writes `q | k | v` apart returns
/// exactly what the packed run does, on each backend and from both of them alike.
#[test]
fn conv_reads_a_strided_window_and_writes_split_outputs() {
    for backend in [Env::with(CpuBackend), Env::with(CudaBackend)] {
        let env = backend.expect("backend");
        for dtype in DTYPES {
            for (lens, slots) in [(vec![1, 1, 1], vec![4, 0, 2]), (vec![5, 1, 0, 2], vec![2, 0, 1, 3]), (vec![70, 3], vec![1, 0])] {
                let plain = ConvSpec::new(dtype, &lens, &slots, 4);
                let want = run_conv(&env, &mut Arena::new(&env.ctx), &plain).expect("packed run");
                for (pad, split) in [(0, Some((64, 32))), (16, None), (16, Some((64, 32))), (8, Some((1, 1)))] {
                    let mut sp = plain.clone();
                    sp.x_pad = pad;
                    sp.split = split;
                    let got = run_conv(&env, &mut Arena::new(&env.ctx), &sp).expect("strided or split run");
                    assert_eq!(got, want, "{dtype:?} lens {lens:?} pad {pad} split {split:?}");
                }
            }
        }
    }
}

/// A window with a gap inside a row, or one whose rows overlap, is not a layout the conv
/// reads: both backends say so instead of reading the wrong elements.
#[test]
fn conv_rejects_an_input_that_is_not_a_window_of_rows() {
    for backend in [Env::with(CpuBackend), Env::with(CudaBackend)] {
        let env = backend.expect("backend");
        let mut arena = Arena::new(&env.ctx);
        let (s, dev, dt) = (env.stream.as_ref(), env.device(), DType::F32);
        let (t, c, w) = (3usize, 8usize, 4usize);
        let x = arena.upload(s, &values(2 * t * c, 1, 1.0), dt).unwrap();
        let weight = arena.upload(s, &values(c * w, 2, 1.0), dt).unwrap();
        let out = arena.upload(s, &vec![0.0; t * c], dt).unwrap();
        let pool = arena.upload(s, &vec![0.0; c * (w - 1)], dt).unwrap();
        let cu = vec![0i32, t as i32];
        let cu_dev = arena.upload_i32(s, &cu).unwrap();
        let slots = vec![0i32];
        let idx_dev = arena.upload_i32(s, &slots).unwrap();
        for strides in [[2isize, 2], [4, 1]] {
            let ragged = GatedDeltaRagged { cu_seqlens_host: &cu, cu_seqlens: cu_dev, num_sequences: 1, total_tokens: t as u32 };
            let data = CausalConv1dData {
                x: tview(x, 0, &[t, c], &strides, dt, dev), // a gap between columns, then rows that overlap
                weight: tref(weight, &[c, w], dt, dev),
                out: tmut(out, &[t, c], dt, dev).into(),
            };
            let state = CausalConv1dState {
                pool: tmut(pool, &[1, c, w - 1], dt, dev),
                state_indices: idx_dev,
                state_indices_host: &slots,
                pool_size: 1,
            };
            let err = env.exec.causal_conv1d(&ragged, &data, state, &CausalConv1dOpts::default()).expect_err("not a window of rows");
            assert!(matches!(err, KernelError::UnsupportedConfig { .. }), "strides {strides:?}: {err:?}");
        }
    }
}

/// `rms_norm_gated` with its gate in the middle columns of a wider matrix, per-head rows
/// and all, gives what it does with a packed copy of that gate.
#[test]
fn rms_norm_gated_reads_a_strided_gate() {
    for backend in [Env::with(CpuBackend), Env::with(CudaBackend)] {
        let env = backend.expect("backend");
        for dtype in DTYPES {
            for (t, heads, hidden, lead, trail) in [
                (3, 4, 128, 64, 32),
                (1, 2, 96, 8, 0),
                (5, 1, 100, 0, 12),
                (4, 32, 128, 8192, 0),
                (17, 32, 128, 8192, 0),
                (17, 32, 128, 2, 2),
            ] {
                let mut arena = Arena::new(&env.ctx);
                let (s, dev) = (env.stream.as_ref(), env.device());
                let (width, wide) = (heads * hidden, lead + heads * hidden + trail);
                let n = t * width;
                let x = arena.upload(s, &values(n, 2, 4.0), dtype).unwrap();
                let w = arena.upload(s, &values(hidden, 4, 2.0), dtype).unwrap();
                let z = values(n, 3, 6.0);
                let mut buf = vec![77.0f32; t * wide];
                for r in 0..t {
                    buf[r * wide + lead..r * wide + lead + width].copy_from_slice(&z[r * width..(r + 1) * width]);
                }
                let (zw, zp) = (arena.upload(s, &buf, dtype).unwrap(), arena.upload(s, &z, dtype).unwrap());
                let dims = [t, heads, hidden];
                let mut run = |gate: TensorRef<'_>| {
                    let out = arena.upload(s, &vec![0.0; n], dtype).unwrap();
                    env.exec
                        .rms_norm_gated(tmut(out, &dims, dtype, dev), tref(x, &dims, dtype, dev), gate, tref(w, &[hidden], dtype, dev), 1e-6)
                        .expect("rms_norm_gated");
                    arena.download(s, out, n, dtype)
                };
                let want = run(tref(zp, &dims, dtype, dev));
                let got = run(tview(zw, lead, &dims, &[wide as isize, hidden as isize, 1], dtype, dev));
                assert_eq!(got, want, "{dtype:?} t{t} heads{heads} hidden{hidden} lead{lead}");
            }
        }
    }
}

/// `gdn_gating` over `a` and `b` taken from the two halves of one `[T, 2·HV]` buffer (the
/// fused `b|a` projection's output) gives what it does with packed copies of them.
#[test]
fn gdn_gating_reads_strided_a_and_b() {
    for backend in [Env::with(CpuBackend), Env::with(CudaBackend)] {
        let env = backend.expect("backend");
        for dtype in DTYPES {
            for (t, hv) in [(5, 32), (1, 4), (9, 48)] {
                let mut arena = Arena::new(&env.ctx);
                let (s, dev) = (env.stream.as_ref(), env.device());
                let (b_vals, a_vals) = (values(t * hv, 5, 16.0), values(t * hv, 6, 16.0));
                let mut ba = vec![0.0f32; t * 2 * hv];
                for r in 0..t {
                    ba[r * 2 * hv..r * 2 * hv + hv].copy_from_slice(&b_vals[r * hv..(r + 1) * hv]);
                    ba[r * 2 * hv + hv..(r + 1) * 2 * hv].copy_from_slice(&a_vals[r * hv..(r + 1) * hv]);
                }
                let (fused, a_p, b_p) = (
                    arena.upload(s, &ba, dtype).unwrap(),
                    arena.upload(s, &a_vals, dtype).unwrap(),
                    arena.upload(s, &b_vals, dtype).unwrap(),
                );
                let a_log = arena.upload(s, &values(hv, 7, 3.0), DType::F32).unwrap();
                let dt_bias = arena.upload(s, &values(hv, 8, 3.0), DType::F32).unwrap();
                let mut run = |a: TensorRef<'_>, b: TensorRef<'_>| {
                    let g = arena.upload(s, &vec![0.0; t * hv], DType::F32).unwrap();
                    let beta = arena.upload(s, &vec![0.0; t * hv], DType::F32).unwrap();
                    env.exec
                        .gdn_gating(&GdnGatingData {
                            a,
                            b,
                            a_log: tref(a_log, &[hv], DType::F32, dev),
                            dt_bias: tref(dt_bias, &[hv], DType::F32, dev),
                            g: tmut(g, &[t, hv], DType::F32, dev),
                            beta: tmut(beta, &[t, hv], DType::F32, dev),
                        })
                        .expect("gdn_gating");
                    (arena.download(s, g, t * hv, DType::F32), arena.download(s, beta, t * hv, DType::F32))
                };
                let want = run(tref(a_p, &[t, hv], dtype, dev), tref(b_p, &[t, hv], dtype, dev));
                let st = [(2 * hv) as isize, 1];
                let got = run(tview(fused, hv, &[t, hv], &st, dtype, dev), tview(fused, 0, &[t, hv], &st, dtype, dev));
                assert_eq!(got, want, "{dtype:?} {t}x{hv}");
            }
        }
    }
}

/// Four-wide bf16 loads/stores, plus misaligned input and split-output fallbacks.
/// Cover the seed window, padding, empty sequences and both sides of tile edges.
#[test]
fn conv_bf16_prefill_window_matches_cpu() {
    let lengths = [0, 1, 2, 3, 15, 16, 17, 33, 129];
    let slots = [3, 6, 1, 4, -1, 2, 0, 5, 7];
    for init in [false, true] {
        for (pad, split) in [(4, None), (4, Some((64, 64))), (2, None), (4, Some((63, 65)))] {
            let mut sp = ConvSpec::new(DType::Bf16, &lengths, &slots, 4);
            sp.c = 260;
            sp.x_pad = pad;
            sp.split = split;
            sp.use_initial_state = init;
            check_conv(&format!("bf16 init={init} pad={pad} split={split:?}"), &sp);
        }
    }
}
