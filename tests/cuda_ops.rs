//! Cross-backend tests for the operators this backend's hand-written CUDA
//! kernels implement: rms_norm, and rms_norm chained into the gated delta rule
//! the way a transformer layer uses them.
//!
//! Every case runs on the CUDA backend and the CPU reference through the same
//! chain (`Registry` -> `Executor` -> `Kernels` -> op), with the operands built
//! once and uploaded to each, so the only thing that differs between the two runs
//! is the implementation — which is the whole of the claim being tested. A
//! GPU-side oracle would instead be a third implementation to reconcile.
//!
//! Gated on `native-kernels`, so a plain `--workspace` run compiles it away.
//! Run it on a GPU host with
//! `cargo test -p velos-kernel --features native-kernels --test cuda_ops`.

#![cfg(feature = "native-kernels")]

use std::marker::PhantomData;
use std::sync::Arc;

use hal_api::backend::{DeviceContext, KernelBackend};
use hal_api::device::DeviceId;
use hal_api::ops::gated_delta::{
    GatedDeltaDecodeData, GatedDeltaPrefillData, GatedDeltaPrefillOpts, GatedDeltaRagged,
    GatedDeltaShape, GatedDeltaState,
};
use hal_api::dtype::DType;
use hal_api::element::{bf16, f16, Element};
use hal_api::error::{KernelError, Result};
use hal_api::memory::{Allocation, DeviceAllocator, MemoryKind};
use hal_api::shape::{Layout, MAX_RANK, Shape};
use hal_api::stream::Stream;
use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};
use hal_api::{Executor, Registry};
use hal_api_cpu::CpuPlugin;
use hal_api_cuda::CudaPlugin;

// CuTe DSL performs process-global JIT/MLIR setup. Keep the two FlashInfer
// smoke tests from entering that setup concurrently when libtest uses its
// default worker pool; ordinary native CUDA tests remain parallel.
#[cfg(feature = "flashinfer-gdn")]
static FLASHINFER_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Tolerances per storage dtype for a **single** operator, matching the gated
/// delta suite's: f32 differs from the reference only in summation order, the
/// narrow dtypes additionally round every operand and result.
const TOL_F32: f32 = 1e-5;
const TOL_F16: f32 = 2e-2;
const TOL_BF16: f32 = 1e-1;

/// Tolerances for the **chained** case, deliberately looser than the above.
///
/// The chain hands the normaliser's output to the scan, so the second operator's
/// input already differs from the reference's by the first operator's error —
/// about 1e-7 relative for f32 — and the recurrence then carries that difference
/// forward through every token, which the gate does not promise to damp and here
/// does not. Measured at f32 with the gate values below: ~1e-4 on the prefill
/// rows, three orders of amplification over twelve tokens.
///
/// This does not mean either kernel is being compared more loosely. Both are
/// pinned at the per-operator tolerances by the cases above, which feed them
/// identical inputs; these bounds only cover the composition, which is the thing
/// a chain test can say and a per-operator one cannot.
const CHAIN_TOL_F32: f32 = 1e-3;
const CHAIN_TOL_F16: f32 = 5e-2;
const CHAIN_TOL_BF16: f32 = 2e-1;

fn chain_tol_of(dtype: DType) -> f32 {
    match dtype {
        DType::F16 => CHAIN_TOL_F16,
        DType::Bf16 => CHAIN_TOL_BF16,
        _ => CHAIN_TOL_F32,
    }
}

fn tol_of(dtype: DType) -> f32 {
    match dtype {
        DType::F16 => TOL_F16,
        DType::Bf16 => TOL_BF16,
        _ => TOL_F32,
    }
}

// ── harness ─────────────────────────────────────────────────────────────────

/// An opened backend plus an arena of live allocations. One of these per backend
/// is what lets the same operands go to both.
struct Dev {
    ctx: Arc<dyn DeviceContext>,
    stream: Arc<dyn Stream>,
    exec: Executor,
    live: Vec<Allocation>,
}

impl Dev {
    fn open(plugin: impl hal_api::backend::BackendPlugin + 'static) -> Result<Self> {
        let registry = Registry::new();
        registry.register(Arc::new(plugin));
        let backend = registry.select_best()?;
        let device = backend.devices()?[0];
        let ctx = backend.open(device)?;
        let stream = ctx.default_stream().clone();
        let exec = Executor::new(Arc::clone(&ctx), Arc::clone(&stream));
        Ok(Self {
            ctx,
            stream,
            exec,
            live: Vec::new(),
        })
    }

    fn device(&self) -> DeviceId {
        self.ctx.device()
    }

    fn alloc(&mut self, bytes: usize, kind: MemoryKind) -> Result<DevicePtr> {
        let align = self.ctx.allocator().preferred_alignment();
        let a = self.ctx.allocator().allocate(bytes.max(1), align, kind)?;
        let ptr = a.ptr;
        self.live.push(a);
        Ok(ptr)
    }

    /// Stages `values` through a pinned host buffer, rounding them onto `dtype`'s
    /// grid on the way, and copies them up.
    fn upload<E: Element>(&mut self, values: &[f32]) -> Result<DevicePtr> {
        let bytes = values.len() * size_of::<E>();
        let stage = self.alloc(bytes, MemoryKind::HostPinned)?;
        // SAFETY: just-allocated pinned buffer of exactly `values.len()` `E`s.
        unsafe {
            let dst = stage.base as *mut E;
            for (i, &v) in values.iter().enumerate() {
                *dst.add(i) = E::from_f32(v);
            }
        }
        let dev = self.alloc(bytes, MemoryKind::Device)?;
        self.stream.copy_h2d(dev, stage, bytes)?;
        Ok(dev)
    }

    /// Stages an `i32` array — sequence boundaries, slot indices — like [`upload`].
    fn upload_i32(&mut self, values: &[i32]) -> Result<DevicePtr> {
        let bytes = values.len() * size_of::<i32>();
        let stage = self.alloc(bytes, MemoryKind::HostPinned)?;
        // SAFETY: just-allocated pinned buffer of exactly `values.len()` i32s.
        unsafe {
            let dst = stage.base as *mut i32;
            for (i, &v) in values.iter().enumerate() {
                *dst.add(i) = v;
            }
        }
        let dev = self.alloc(bytes, MemoryKind::Device)?;
        self.stream.copy_h2d(dev, stage, bytes)?;
        Ok(dev)
    }

    fn download<E: Element>(&mut self, ptr: DevicePtr, n: usize) -> Result<Vec<f32>> {
        let bytes = n * size_of::<E>();
        let stage = self.alloc(bytes, MemoryKind::HostPinned)?;
        self.stream.copy_d2h(stage, ptr, bytes)?;
        self.stream.synchronize()?;
        // SAFETY: `stage` is a pinned buffer of at least `bytes` and the stream is
        // synchronised, so the kernel's writes are visible.
        Ok(unsafe { (0..n).map(|i| (*(stage.base as *const E).add(i)).to_f32()).collect() })
    }
}

impl Drop for Dev {
    fn drop(&mut self) {
        for a in self.live.drain(..) {
            // SAFETY: each `a` came from this allocator, and every run
            // synchronises before reading, so no launch still touches it.
            unsafe {
                let _ = self.ctx.allocator().deallocate(a);
            }
        }
    }
}

fn shape_of(dims: &[usize]) -> Shape {
    let mut shape = Shape {
        rank: dims.len() as u8,
        dims: [0; MAX_RANK],
    };
    shape.dims[..dims.len()].copy_from_slice(dims);
    shape
}

fn desc(dims: &[usize], dtype: DType) -> TensorDesc {
    TensorDesc {
        dtype,
        shape: shape_of(dims),
        layout: Layout::Contiguous,
    }
}

fn tref<'a>(ptr: DevicePtr, dims: &[usize], dtype: DType, device: DeviceId) -> TensorRef<'a> {
    TensorRef {
        ptr,
        desc: desc(dims, dtype),
        device,
        lifetime: PhantomData,
    }
}

fn tmut<'a>(ptr: DevicePtr, dims: &[usize], dtype: DType, device: DeviceId) -> TensorMut<'a> {
    TensorMut {
        ptr,
        desc: desc(dims, dtype),
        device,
        lifetime: PhantomData,
    }
}

/// Deterministic fill, spread either side of zero so the mean square is a real
/// reduction rather than a sum of one sign.
fn sample(seed: usize) -> f32 {
    let mut x = (seed as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    ((x & 0xFFFF) as f32 / 65535.0) - 0.5
}

/// Runs one rms_norm on `dev` and returns the flattened output.
///
/// `in_place` writes the output over the input allocation, which the contract
/// explicitly permits and the kernel has to get right lane by lane.
fn run<D: Element>(
    dev: &mut Dev,
    dims: &[usize],
    hidden: usize,
    input: &[f32],
    weight: &[f32],
    in_place: bool,
) -> Result<Vec<f32>> {
    let device = dev.device();
    let n = dims.iter().product::<usize>();
    let x = dev.upload::<D>(input)?;
    // A separate output unless in-place was asked for; either way it starts from
    // something the kernel is expected to overwrite entirely.
    let y = if in_place {
        x
    } else {
        dev.upload::<D>(&vec![0.0f32; n])?
    };
    let w = dev.upload::<D>(weight)?;

    dev.exec.rms_norm(
        tmut(y, dims, D::DTYPE, device),
        tref(x, dims, D::DTYPE, device),
        tref(w, &[hidden], D::DTYPE, device),
        1e-6,
    )?;
    dev.download::<D>(y, n)
}

/// Dispatches [`run`] by storage dtype, so a case can name the dtype as data
/// rather than as a monomorphisation.
fn run_dyn(
    dev: &mut Dev,
    dtype: DType,
    dims: &[usize],
    hidden: usize,
    input: &[f32],
    weight: &[f32],
    in_place: bool,
) -> Result<Vec<f32>> {
    match dtype {
        DType::F16 => run::<f16>(dev, dims, hidden, input, weight, in_place),
        DType::Bf16 => run::<bf16>(dev, dims, hidden, input, weight, in_place),
        _ => run::<f32>(dev, dims, hidden, input, weight, in_place),
    }
}

/// Asserts the CUDA kernel and the CPU reference agree on one case.
fn check(dims: &[usize], dtype: DType, in_place: bool) {
    let hidden = *dims.last().unwrap();
    let n: usize = dims.iter().product();
    let input: Vec<f32> = (0..n).map(sample).collect();
    let weight: Vec<f32> = (0..hidden).map(|i| 1.0 + 0.25 * sample(i + 7_777)).collect();

    let mut cpu = Dev::open(CpuPlugin).expect("cpu backend");
    let want = run_dyn(&mut cpu, dtype, dims, hidden, &input, &weight, in_place)
        .expect("cpu rms_norm");

    let mut gpu = Dev::open(CudaPlugin).expect("cuda backend");
    let got = run_dyn(&mut gpu, dtype, dims, hidden, &input, &weight, in_place)
        .expect("cuda rms_norm");

    let tol = tol_of(dtype);
    let worst = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        worst <= tol,
        "cuda rms_norm diverges from the cpu reference: dims={dims:?} {dtype:?} \
         in_place={in_place}, max|d| = {worst:e}, tol = {tol:e}\n  \
         got[..4]  = {:?}\n  want[..4] = {:?}",
        &got[..4.min(got.len())],
        &want[..4.min(want.len())],
    );
}

// ── cases ───────────────────────────────────────────────────────────────────

/// A rank-2 batch at the width the target model normalises over.
#[test]
fn matches_cpu_rank2() {
    for dtype in [DType::F32, DType::F16, DType::Bf16] {
        check(&[64, 512], dtype, false);
    }
}

/// Rank 3, so the leading extents have to collapse into rows correctly.
#[test]
fn matches_cpu_rank3() {
    for dtype in [DType::F32, DType::F16, DType::Bf16] {
        check(&[8, 16, 128], dtype, false);
    }
}

/// A rank-1 input is a single row — the case where the row count is the empty
/// product and would be zero without the `max(1)`.
#[test]
fn matches_cpu_rank1() {
    for dtype in [DType::F32, DType::F16, DType::Bf16] {
        check(&[256], dtype, false);
    }
}

/// The output written over the input allocation, which the contract allows and
/// which only works if each lane reads and writes exactly its own elements.
#[test]
fn matches_cpu_in_place() {
    for dtype in [DType::F32, DType::F16, DType::Bf16] {
        check(&[32, 512], dtype, true);
    }
}

/// A row far longer than the warp, so the strided walk and its reduction are
/// exercised at a width where a single lane carries many elements.
#[test]
fn matches_cpu_wide_row() {
    check(&[4, 4096], DType::F32, false);
}

/// The kernel must reject a mismatched weight rather than read past it.
#[test]
fn rejects_a_mismatched_weight() {
    let mut dev = Dev::open(CudaPlugin).expect("cuda backend");
    let device = dev.device();
    let x = dev.upload::<f32>(&vec![0.5f32; 16]).expect("input");
    let y = dev.upload::<f32>(&vec![0.0f32; 16]).expect("out");
    let w = dev.upload::<f32>(&vec![1.0f32; 3]).expect("weight");
    let err = dev
        .exec
        .rms_norm(
            tmut(y, &[4, 4], DType::F32, device),
            tref(x, &[4, 4], DType::F32, device),
            tref(w, &[3], DType::F32, device),
            1e-6,
        )
        .expect_err("a weight that is not `hidden` long must be refused");
    assert!(
        matches!(err, KernelError::ShapeMismatch { op, .. } if op == "rms_norm"),
        "{err:?}"
    );
}

// ── the chain ───────────────────────────────────────────────────────────────
//
// A layer-shaped composition rather than a single operator: normalise the raw
// activations, then hand the normalised rows *by offset* to the gated delta scan
// as its q/k/v, then advance decode steps against the state pool prefill left.
//
// This is what the single-operator cases above cannot reach. There the second
// operand is its own buffer; here it is the first operator's output, so a kernel
// that writes the right bytes to the wrong place, or a launch that is enqueued
// without the stream ordering that makes the first result visible to the second,
// fails here while passing in isolation.

/// A sub-region of a device buffer, addressed by byte offset — what
/// `DevicePtr::byte_offset` is for, and what lets the chain hand the normaliser's
/// output to the next kernel with no copy between them.
fn view(base: DevicePtr, byte_offset: usize) -> DevicePtr {
    DevicePtr {
        base: base.base,
        byte_offset: base.byte_offset + byte_offset,
    }
}

/// One run of the chain, in host terms.
struct ChainCase {
    shape: GatedDeltaShape,
    tokens: usize,
    steps: usize,
    /// `[tokens, width]` — the prefill rows, before normalisation.
    raw_prefill: Vec<f32>,
    /// `[steps, width]` — one row per decode step, before normalisation.
    raw_decode: Vec<f32>,
    g: Vec<f32>,
    beta: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    pool_init: Vec<f32>,
}

impl ChainCase {
    /// The width the normaliser sees: q, k and v concatenated, which is what the
    /// chain then slices back apart.
    fn width(&self) -> usize {
        let s = self.shape;
        (s.num_q_heads * s.head_k_dim
            + s.num_k_heads * s.head_k_dim
            + s.num_v_heads * s.head_v_dim) as usize
    }

    fn hv(&self) -> usize {
        self.shape.num_state_heads() as usize
    }
}

/// Runs the whole chain on `dev`, returning the prefill outputs, the decode
/// outputs and the final pool, all flattened.
fn run_chain<D: Element>(
    dev: &mut Dev,
    case: &ChainCase,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let s = case.shape;
    let (nq, nk, nv) = (
        s.num_q_heads as usize,
        s.num_k_heads as usize,
        s.num_v_heads as usize,
    );
    let (kd, vd) = (s.head_k_dim as usize, s.head_v_dim as usize);
    let hv = case.hv();
    let width = case.width();
    let step_bytes = width * size_of::<D>();
    let device = dev.device();

    let weight: Vec<f32> = (0..width).map(|i| 1.0 + 0.25 * sample(i + 31)).collect();
    let w = dev.upload::<D>(&weight)?;

    // The state pool is f32 by contract whatever the operand dtype.
    let pool_init: Vec<f32> = case.pool_init.clone();
    let pool = dev.upload::<f32>(&pool_init)?;
    let pool_desc = [1usize, hv, vd, kd];
    let slots_host = [0i32];
    let slots = dev.upload_i32(&slots_host)?;

    // ── prefill: normalise the rows, then scan the normalised values ──
    let raw = dev.upload::<D>(&case.raw_prefill)?;
    let normed = dev.upload::<D>(&vec![0.0f32; case.tokens * width])?;
    dev.exec.rms_norm(
        tmut(normed, &[case.tokens, width], D::DTYPE, device),
        tref(raw, &[case.tokens, width], D::DTYPE, device),
        tref(w, &[width], D::DTYPE, device),
        1e-6,
    )?;

    let cu_host = [0i32, case.tokens as i32];
    let cu = dev.upload_i32(&cu_host)?;
    let g = dev.upload::<f32>(&case.g)?;
    let beta = dev.upload::<f32>(&case.beta)?;
    let out = dev.upload::<D>(&vec![0.0f32; case.tokens * hv * vd])?;

    let (q, k, v) = (
        view(normed, 0),
        view(normed, nq * kd * size_of::<D>()),
        view(normed, (nq * kd + nk * kd) * size_of::<D>()),
    );
    dev.exec.gated_delta_prefill(
        &s,
        &GatedDeltaRagged {
            cu_seqlens_host: &cu_host,
            cu_seqlens: cu,
            num_sequences: 1,
            total_tokens: case.tokens as u32,
        },
        &GatedDeltaPrefillData {
            q: tref(q, &[case.tokens, nq, kd], D::DTYPE, device),
            k: tref(k, &[case.tokens, nk, kd], D::DTYPE, device),
            v: tref(v, &[case.tokens, nv, vd], D::DTYPE, device),
            g: tref(g, &[case.tokens, hv], DType::F32, device),
            beta: tref(beta, &[case.tokens, hv], DType::F32, device),
            out: tmut(out, &[case.tokens, hv, vd], D::DTYPE, device),
        },
        GatedDeltaState {
            pool: tmut(pool, &pool_desc, DType::F32, device),
            state_indices: slots,
            state_indices_host: &slots_host,
            pool_size: 1,
        },
        &GatedDeltaPrefillOpts::default(),
    )?;
    let prefill_out = dev.download::<D>(out, case.tokens * hv * vd)?;

    // ── decode: one normalised row per step, continuing the same pool slab ──
    let raw_dec = dev.upload::<D>(&case.raw_decode)?;
    let normed_dec = dev.upload::<D>(&vec![0.0f32; case.steps * width])?;
    dev.exec.rms_norm(
        tmut(normed_dec, &[case.steps, width], D::DTYPE, device),
        tref(raw_dec, &[case.steps, width], D::DTYPE, device),
        tref(w, &[width], D::DTYPE, device),
        1e-6,
    )?;

    let a = dev.upload::<f32>(&case.a)?;
    let b = dev.upload::<f32>(&case.b)?;
    let a_log = dev.upload::<f32>(&case.a_log)?;
    let dt_bias = dev.upload::<f32>(&case.dt_bias)?;

    let mut decode_out = Vec::with_capacity(case.steps * hv * vd);
    for step in 0..case.steps {
        let row = step * step_bytes;
        let (q, k, v) = (
            view(normed_dec, row),
            view(normed_dec, row + nq * kd * size_of::<D>()),
            view(normed_dec, row + (nq * kd + nk * kd) * size_of::<D>()),
        );
        // The raw gate projections are `[steps, hv]` f32, so step `s` lives at a
        // byte offset into the same array.
        let gates = step * hv * size_of::<f32>();
        let step_out = dev.upload::<D>(&vec![0.0f32; hv * vd])?;

        dev.exec.gated_delta_decode(
            &s,
            &GatedDeltaDecodeData {
                q: tref(q, &[1, nq, kd], D::DTYPE, device),
                k: tref(k, &[1, nk, kd], D::DTYPE, device),
                v: tref(v, &[1, nv, vd], D::DTYPE, device),
                out: tmut(step_out, &[1, hv, vd], D::DTYPE, device),
                a: tref(view(a, gates), &[1, hv], DType::F32, device),
                b: tref(view(b, gates), &[1, hv], DType::F32, device),
                a_log: tref(a_log, &[hv], DType::F32, device),
                dt_bias: tref(dt_bias, &[hv], DType::F32, device),
            },
            GatedDeltaState {
                pool: tmut(pool, &pool_desc, DType::F32, device),
                state_indices: slots,
                state_indices_host: &slots_host,
                pool_size: 1,
            },
        )?;
        decode_out.extend(dev.download::<D>(step_out, hv * vd)?);
    }

    let final_pool = dev.download::<f32>(pool, hv * vd * kd)?;
    Ok((prefill_out, decode_out, final_pool))
}

fn run_chain_dyn(
    dev: &mut Dev,
    dtype: DType,
    case: &ChainCase,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    match dtype {
        DType::F16 => run_chain::<f16>(dev, case),
        DType::Bf16 => run_chain::<bf16>(dev, case),
        _ => run_chain::<f32>(dev, case),
    }
}

/// A normalise-then-scan chain, prefill followed by decode steps, against the
/// same reference chain run on the CPU.
#[test]
fn matches_cpu_chained_norm_then_gated_delta() {
    // Grouped-query: four query heads over two key/value heads, so HV = 4.
    let shape = GatedDeltaShape {
        num_q_heads: 4,
        num_k_heads: 2,
        num_v_heads: 2,
        head_k_dim: 8,
        head_v_dim: 8,
    };
    let (tokens, steps) = (12usize, 5usize);
    let hv = shape.num_state_heads() as usize;
    let width = (shape.num_q_heads * shape.head_k_dim
        + shape.num_k_heads * shape.head_k_dim
        + shape.num_v_heads * shape.head_v_dim) as usize;

    let case = ChainCase {
        shape,
        tokens,
        steps,
        raw_prefill: (0..tokens * width).map(|i| 0.5 * sample(i)).collect(),
        raw_decode: (0..steps * width).map(|i| 0.5 * sample(i + 999)).collect(),
        // alpha in (0, 1] and beta in [0, 1], the contract's ranges.
        g: (0..tokens * hv).map(|i| 0.5 + 0.45 * ((i % 7) as f32 / 7.0)).collect(),
        beta: (0..tokens * hv).map(|i| 0.5 + 0.45 * ((i % 5) as f32 / 5.0)).collect(),
        a: (0..steps * hv).map(|i| 3.0 * sample(i + 3)).collect(),
        b: (0..steps * hv).map(|i| 2.0 * sample(i + 5)).collect(),
        a_log: (0..hv).map(|h| -1.2 + 0.15 * h as f32).collect(),
        dt_bias: (0..hv).map(|h| 0.1 * h as f32 - 0.2).collect(),
        pool_init: (0..hv * 8 * 8).map(|i| 0.25 * sample(i + 71)).collect(),
    };

    for dtype in [DType::F32, DType::F16, DType::Bf16] {
        let mut cpu = Dev::open(CpuPlugin).expect("cpu backend");
        let want = run_chain_dyn(&mut cpu, dtype, &case).expect("cpu chain");
        let mut gpu = Dev::open(CudaPlugin).expect("cuda backend");
        let got = run_chain_dyn(&mut gpu, dtype, &case).expect("cuda chain");

        let tol = chain_tol_of(dtype);
        // Printed rather than only asserted on: a chain bound is only meaningful
        // next to the number it was chosen against, and a headroom that has
        // silently grown is worth seeing.
        for (name, a, b) in [
            ("prefill out", &got.0, &want.0),
            ("decode out", &got.1, &want.1),
            ("final state", &got.2, &want.2),
        ] {
            let worst = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            println!("  chained {name:<12} {dtype:?}  max|d| = {worst:e}  (tol {tol:e})");
            assert!(
                worst <= tol,
                "chained {name} diverges at {dtype:?}: max|d| = {worst:e}, tol = {tol:e}"
            );
        }
    }
}

#[cfg(feature = "flashinfer-gdn")]
#[test]
fn flashinfer_gdn_is_preferred_for_sm90_decode_and_prefill() {
    let _flashinfer_guard = FLASHINFER_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    // The vendor's SM90 GDN kernels require 128-wide heads and f16/bf16
    // activations.  Keep this smoke case deliberately small in the batch/token
    // dimensions while still exercising an indexed decode pool and the dense
    // sequential prefill pool.
    let shape = GatedDeltaShape {
        num_q_heads: 1,
        num_k_heads: 1,
        num_v_heads: 1,
        head_k_dim: 128,
        head_v_dim: 128,
    };
    let hv = 1usize;
    let kd = 128usize;
    let vd = 128usize;
    let device = {
        let probe = Dev::open(CudaPlugin).expect("cuda backend");
        probe.device()
    };

    // Decode uses arbitrary, distinct state slots.  The result is checked
    // against the scalar recurrence with activations rounded to f16, which is
    // the dtype FlashInfer requires for its a/b projections as well.
    let mut gpu = Dev::open(CudaPlugin).expect("cuda backend");
    let batch = 2usize;
    let q_host: Vec<f32> = (0..batch * kd).map(|i| 0.01 * sample(i + 10)).collect();
    let k_host: Vec<f32> = (0..batch * kd).map(|i| 0.01 * sample(i + 20)).collect();
    let v_host: Vec<f32> = (0..batch * vd).map(|i| 0.01 * sample(i + 30)).collect();
    let a_host = vec![0.15f32, -0.35];
    let b_host = vec![0.4f32, -0.2];
    let a_log_host = vec![-1.1f32];
    let dt_host = vec![0.05f32];
    let slots_host = vec![1i32, 0];
    let q = gpu.upload::<f16>(&q_host).unwrap();
    let k = gpu.upload::<f16>(&k_host).unwrap();
    let v = gpu.upload::<f16>(&v_host).unwrap();
    let out = gpu.upload::<f16>(&vec![0.0; batch * hv * vd]).unwrap();
    let a = gpu.upload::<f32>(&a_host).unwrap();
    let b = gpu.upload::<f32>(&b_host).unwrap();
    let a_log = gpu.upload::<f32>(&a_log_host).unwrap();
    let dt = gpu.upload::<f32>(&dt_host).unwrap();
    let pool = gpu.upload::<f32>(&vec![0.0; 2 * hv * vd * kd]).unwrap();
    let slots = gpu.upload_i32(&slots_host).unwrap();
    let info = gpu
        .exec
        .gated_delta_decode(
            &shape,
            &GatedDeltaDecodeData {
                q: tref(q, &[batch, 1, kd], DType::F16, device),
                k: tref(k, &[batch, 1, kd], DType::F16, device),
                v: tref(v, &[batch, 1, vd], DType::F16, device),
                out: tmut(out, &[batch, 1, vd], DType::F16, device),
                a: tref(a, &[batch, hv], DType::F32, device),
                b: tref(b, &[batch, hv], DType::F32, device),
                a_log: tref(a_log, &[hv], DType::F32, device),
                dt_bias: tref(dt, &[hv], DType::F32, device),
            },
            GatedDeltaState {
                pool: tmut(pool, &[2, hv, vd, kd], DType::F32, device),
                state_indices: slots,
                state_indices_host: &slots_host,
                pool_size: 2,
            },
        )
        .expect("flashinfer decode");
    assert_eq!(info.variant, Some("flashinfer_gdn_decode_pretranspose"));
    let got_out = gpu.download::<f16>(out, batch * hv * vd).unwrap();
    let got_pool = gpu.download::<f32>(pool, 2 * hv * vd * kd).unwrap();
    let mut want_pool = vec![0.0f32; 2 * hv * vd * kd];
    let mut want_out = vec![0.0f32; batch * hv * vd];
    for row in 0..batch {
        let qrow: Vec<f32> = q_host[row * kd..(row + 1) * kd]
            .iter()
            .map(|&x| f16::from_f32(x).to_f32())
            .collect();
        let krow: Vec<f32> = k_host[row * kd..(row + 1) * kd]
            .iter()
            .map(|&x| f16::from_f32(x).to_f32())
            .collect();
        let vrow: Vec<f32> = v_host[row * vd..(row + 1) * vd]
            .iter()
            .map(|&x| f16::from_f32(x).to_f32())
            .collect();
        let a_rounded = f16::from_f32(a_host[row]).to_f32();
        let b_rounded = f16::from_f32(b_host[row]).to_f32();
        let gate_x = a_rounded + dt_host[0];
        let alpha = (-a_log_host[0].exp()
            * (gate_x.max(0.0) + (-gate_x.abs()).exp().ln_1p()))
            .exp();
        let beta = 1.0 / (1.0 + (-b_rounded).exp());
        let slot = slots_host[row] as usize;
        let kq = krow.iter().zip(&qrow).map(|(x, y)| x * y).sum::<f32>();
        for vi in 0..vd {
            let bu = beta * vrow[vi];
            want_out[row * vd + vi] = (bu * kq) as f32;
            for ki in 0..kd {
                want_pool[((slot * hv * vd + vi) * kd) + ki] = bu * krow[ki];
            }
        }
        assert!(alpha > 0.0); // also pins the same gate branch as the contract.
    }
    let max_out = got_out
        .iter()
        .zip(&want_out)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    let max_state = got_pool
        .iter()
        .zip(&want_pool)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(max_out < 2e-2, "decode output max diff {max_out:e}");
    assert!(max_state < 2e-4, "decode state max diff {max_state:e}");

    // Prefill is enabled only for a dense sequential state pool on SM90.
    let mut gpu = Dev::open(CudaPlugin).expect("cuda backend");
    let tokens = 4usize;
    let ns = 2usize;
    let q_host: Vec<f32> = (0..tokens * kd).map(|i| 0.01 * sample(i + 100)).collect();
    let k_host: Vec<f32> = (0..tokens * kd).map(|i| 0.01 * sample(i + 200)).collect();
    let v_host: Vec<f32> = (0..tokens * vd).map(|i| 0.01 * sample(i + 300)).collect();
    let g_host: Vec<f32> = (0..tokens).map(|i| 0.7 + 0.02 * i as f32).collect();
    let beta_host: Vec<f32> = (0..tokens).map(|i| 0.4 + 0.03 * i as f32).collect();
    let cu_host = vec![0i32, 2, 4];
    let slots_host = vec![0i32, 1];
    let q = gpu.upload::<f16>(&q_host).unwrap();
    let k = gpu.upload::<f16>(&k_host).unwrap();
    let v = gpu.upload::<f16>(&v_host).unwrap();
    let g = gpu.upload::<f32>(&g_host).unwrap();
    let beta = gpu.upload::<f32>(&beta_host).unwrap();
    let out = gpu.upload::<f16>(&vec![0.0; tokens * hv * vd]).unwrap();
    let pool = gpu.upload::<f32>(&vec![0.0; ns * hv * vd * kd]).unwrap();
    let cu = gpu.upload_i32(&cu_host).unwrap();
    let slots = gpu.upload_i32(&slots_host).unwrap();
    let info = gpu
        .exec
        .gated_delta_prefill(
            &shape,
            &GatedDeltaRagged {
                cu_seqlens_host: &cu_host,
                cu_seqlens: cu,
                num_sequences: ns as u32,
                total_tokens: tokens as u32,
            },
            &GatedDeltaPrefillData {
                q: tref(q, &[tokens, 1, kd], DType::F16, device),
                k: tref(k, &[tokens, 1, kd], DType::F16, device),
                v: tref(v, &[tokens, 1, vd], DType::F16, device),
                g: tref(g, &[tokens, hv], DType::F32, device),
                beta: tref(beta, &[tokens, hv], DType::F32, device),
                out: tmut(out, &[tokens, hv, vd], DType::F16, device),
            },
            GatedDeltaState {
                pool: tmut(pool, &[ns, hv, vd, kd], DType::F32, device),
                state_indices: slots,
                state_indices_host: &slots_host,
                pool_size: ns as u32,
            },
            &GatedDeltaPrefillOpts::default(),
        )
        .expect("flashinfer prefill");
    assert_eq!(info.variant, Some("flashinfer_gdn_chunk_sm90"));
    let got_out = gpu.download::<f16>(out, tokens * hv * vd).unwrap();
    let got_pool = gpu.download::<f32>(pool, ns * hv * vd * kd).unwrap();
    let mut want_out = vec![0.0f32; tokens * hv * vd];
    let mut want_pool = vec![0.0f32; ns * hv * vd * kd];
    for seq in 0..ns {
        for token in cu_host[seq] as usize..cu_host[seq + 1] as usize {
            let qrow: Vec<f32> = q_host[token * kd..(token + 1) * kd]
                .iter()
                .map(|&x| f16::from_f32(x).to_f32())
                .collect();
            let krow: Vec<f32> = k_host[token * kd..(token + 1) * kd]
                .iter()
                .map(|&x| f16::from_f32(x).to_f32())
                .collect();
            let vrow: Vec<f32> = v_host[token * vd..(token + 1) * vd]
                .iter()
                .map(|&x| f16::from_f32(x).to_f32())
                .collect();
            for vi in 0..vd {
                let base = (seq * hv * vd + vi) * kd;
                let mut sk = 0.0f32;
                for ki in 0..kd {
                    want_pool[base + ki] *= g_host[token];
                    sk += want_pool[base + ki] * krow[ki];
                }
                let bu = beta_host[token] * (vrow[vi] - sk);
                let mut oq = 0.0f32;
                for ki in 0..kd {
                    want_pool[base + ki] += bu * krow[ki];
                    oq += want_pool[base + ki] * qrow[ki];
                }
                want_out[token * hv * vd + vi] = f16::from_f32(oq).to_f32();
            }
        }
    }
    let max_out = got_out
        .iter()
        .zip(&want_out)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    let max_state = got_pool
        .iter()
        .zip(&want_pool)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(max_out < 2e-2, "prefill output max diff {max_out:e}");
    assert!(max_state < 2e-4, "prefill state max diff {max_state:e}");
}

#[cfg(feature = "flashinfer-gdn")]
#[test]
fn flashinfer_gdn_decode_accepts_bf16_activations() {
    let _flashinfer_guard = FLASHINFER_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let shape = GatedDeltaShape {
        num_q_heads: 2,
        num_k_heads: 2,
        num_v_heads: 2,
        head_k_dim: 128,
        head_v_dim: 128,
    };
    let mut gpu = Dev::open(CudaPlugin).expect("cuda backend");
    let device = gpu.device();
    let q = gpu.upload::<bf16>(&vec![0.01; 2 * 128]).unwrap();
    let k = gpu.upload::<bf16>(&vec![0.02; 2 * 128]).unwrap();
    let v = gpu.upload::<bf16>(&vec![0.03; 2 * 128]).unwrap();
    let out = gpu.upload::<bf16>(&vec![0.0; 2 * 128]).unwrap();
    let a = gpu.upload::<f32>(&[0.1, 0.2]).unwrap();
    let b = gpu.upload::<f32>(&[-0.2, 0.3]).unwrap();
    let a_log = gpu.upload::<f32>(&[-1.0, -0.9]).unwrap();
    let dt_bias = gpu.upload::<f32>(&[0.0, 0.1]).unwrap();
    let pool = gpu.upload::<f32>(&vec![0.0; 2 * 128 * 128]).unwrap();
    let slots = gpu.upload_i32(&[0]).unwrap();
    let info = gpu
        .exec
        .gated_delta_decode(
            &shape,
            &GatedDeltaDecodeData {
                q: tref(q, &[1, 2, 128], DType::Bf16, device),
                k: tref(k, &[1, 2, 128], DType::Bf16, device),
                v: tref(v, &[1, 2, 128], DType::Bf16, device),
                out: tmut(out, &[1, 2, 128], DType::Bf16, device),
                a: tref(a, &[1, 2], DType::F32, device),
                b: tref(b, &[1, 2], DType::F32, device),
                a_log: tref(a_log, &[2], DType::F32, device),
                dt_bias: tref(dt_bias, &[2], DType::F32, device),
            },
            GatedDeltaState {
                pool: tmut(pool, &[1, 2, 128, 128], DType::F32, device),
                state_indices: slots,
                state_indices_host: &[0],
                pool_size: 1,
            },
        )
        .expect("flashinfer bf16 decode");
    assert_eq!(info.variant, Some("flashinfer_gdn_decode_pretranspose"));
    let output = gpu.download::<bf16>(out, 2 * 128).unwrap();
    assert!(output.iter().all(|x| x.is_finite()));
}
