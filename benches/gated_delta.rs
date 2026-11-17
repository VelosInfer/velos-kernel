//! Steady-state timing for the CUDA gated delta kernels.
//!
//! Not a correctness harness — `tests/gated_delta.rs` owns that, through the same
//! call chain. What this measures is the op itself: everything is uploaded once
//! and the loop stages nothing, so the number excludes the staging a real caller
//! pays only once per request. Warm-up iterations are discarded because the first
//! launches on a stream carry context/paging costs that never recur.
//!
//! Timing is by CUDA events on the same stream the work is enqueued on, so what
//! is reported is device time, not host loop time — an enqueue-only op would
//! otherwise appear to cost whatever the host took to submit it.
//!
//! Run it on a Hopper host:
//!
//! ```text
//! cargo bench -p velos-kernel --features velos_kernels --bench gated_delta
//! ```

use std::sync::Arc;
use std::time::Duration;

use hal_api::backend::{DeviceContext, KernelBackend};
use hal_api::device::DeviceId;
use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::memory::{Allocation, DeviceAllocator, MemoryKind, Workspace};
use hal_api::ops::gated_delta::{
    GatedDeltaDecodeData, GatedDeltaPrefillData, GatedDeltaPrefillOpts, GatedDeltaRagged,
    GatedDeltaShape, GatedDeltaState,
};

use hal_api::stream::Stream;
use hal_api::shape::{Layout, MAX_RANK, Shape};
use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};
use hal_api::{Executor, Registry};
use hal_api_cuda::CudaPlugin;

use std::marker::PhantomData;

/// H20 HBM3 peak, in GB/s. There is no device attribute for peak bandwidth, so
/// this is the datasheet figure for the part rather than a queried one; the
/// percentages below are therefore against the part's rating, which no kernel
/// reaches and only a pure copy comes close to.
const PEAK_GBPS: f64 = 4_000.0;

/// Warm-up launches discarded before timing, timed iterations per round, and the
/// number of timed rounds.
const WARMUP: usize = 5;
const ITERS: usize = 50;

/// Rounds to time; the fastest is reported.
///
/// The GPU here is shared with other tenants, and a neighbour's kernel can
/// stretch a round by several times — enough to reorder two configurations that
/// are nothing like each other. The minimum is the standard remedy: contention
/// can only ever make a round slower, never faster, so the fastest round is the
/// one least polluted by anyone else.
const ROUNDS: usize = 5;

// ── device plumbing ─────────────────────────────────────────────────────────

/// An opened device plus an arena of live allocations, so a case can be built
/// once and reused across iterations.
struct Dev {
    ctx: Arc<dyn DeviceContext>,
    stream: Arc<dyn Stream>,
    exec: Executor,
    live: Vec<Allocation>,
}

impl Dev {
    fn open() -> Result<Self> {
        let registry = Registry::new();
        registry.register(Arc::new(CudaPlugin));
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

    /// Stages `values` through a pinned host buffer and copies them up. The
    /// staging buffer stays live in the arena until `Dev` drops, as the async
    /// copy contract requires.
    fn upload_f32(&mut self, values: &[f32]) -> Result<DevicePtr> {
        let bytes = std::mem::size_of_val(values);
        let stage = self.alloc(bytes, MemoryKind::HostPinned)?;
        // SAFETY: just-allocated pinned buffer of exactly `bytes`.
        unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), stage.base as *mut f32, values.len()) };
        let dev = self.alloc(bytes, MemoryKind::Device)?;
        self.stream.copy_h2d(dev, stage, bytes)?;
        Ok(dev)
    }

    /// `values` rounded to bf16, uploaded the same way.
    fn upload_bf16(&mut self, values: &[f32]) -> Result<DevicePtr> {
        let bits: Vec<u16> = values.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect();
        let bytes = std::mem::size_of_val(bits.as_slice());
        let stage = self.alloc(bytes, MemoryKind::HostPinned)?;
        // SAFETY: just-allocated pinned buffer of exactly `bytes`.
        unsafe { std::ptr::copy_nonoverlapping(bits.as_ptr(), stage.base as *mut u16, bits.len()) };
        let dev = self.alloc(bytes, MemoryKind::Device)?;
        self.stream.copy_h2d(dev, stage, bytes)?;
        Ok(dev)
    }

    fn upload_i32(&mut self, values: &[i32]) -> Result<DevicePtr> {
        let bytes = std::mem::size_of_val(values);
        let stage = self.alloc(bytes, MemoryKind::HostPinned)?;
        // SAFETY: just-allocated pinned buffer of exactly `bytes`.
        unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), stage.base as *mut i32, values.len()) };
        let dev = self.alloc(bytes, MemoryKind::Device)?;
        self.stream.copy_h2d(dev, stage, bytes)?;
        Ok(dev)
    }

    fn zeros_f32(&mut self, n: usize) -> Result<DevicePtr> {
        self.upload_f32(&vec![0.0f32; n])
    }
}

impl Drop for Dev {
    fn drop(&mut self) {
        for a in self.live.drain(..) {
            // SAFETY: each `a` came from this allocator, and every timing helper
            // synchronises before returning, so no launch still reads it.
            unsafe {
                let _ = self.ctx.allocator().deallocate(a);
            }
        }
    }
}

// ── timing ──────────────────────────────────────────────────────────────────

/// Device time for one round of `ITERS` calls: `WARMUP` discarded launches, then
/// `ROUNDS` timed rounds of which the fastest is returned.
fn timed(mut body: impl FnMut() -> Result<()>, stream: &dyn Stream) -> Result<Duration> {
    for _ in 0..WARMUP {
        body()?;
    }
    stream.synchronize()?;

    let mut best: Option<Duration> = None;
    for _ in 0..ROUNDS {
        let start = stream.record_event()?;
        for _ in 0..ITERS {
            body()?;
        }
        let end = stream.record_event()?;
        // Waiting on the end event is what makes the measurement valid: nothing
        // before it has been observed to finish otherwise.
        end.synchronize()?;
        let dt = end.elapsed_since(&*start)?;
        best = Some(best.map_or(dt, |b| b.min(dt)));
    }
    Ok(best.expect("ROUNDS is nonzero, so at least one round ran"))
}

/// Bytes one launch must move to DRAM, for the bandwidth figure.
///
/// The recurrent state is charged **once per slab per launch, not once per
/// token**. A CTA's slab is one head's `[V, K]` — 64 KiB at `K = V = 128` — and a
/// sequence's tokens re-read and re-write it, so most of that traffic never
/// leaves the cache. Charging it per token (as the first version of this file
/// did) drives the prefill rows past peak, which is how the mistake surfaced:
/// >100% of a datasheet figure is not a fast kernel, it is a wrong denominator.
///
/// Nsight Compute on one launch at 64 seq x 64 tok settles which model is right:
/// DRAM traffic measured 643 MB, against 538 MB charged here and 17.45 GB charged
/// per token — the first within 20%, the second 27x too high. The slab is
/// L2-resident rather than L1, though: L1 hit rate is 56.7% and L2's is 99.15%,
/// so it is L2 that keeps the re-reads off DRAM. An earlier version of this
/// comment said L1, which the counters do not support.
///
/// Decode is the case where a per-token charge *is* right: one token per row and
/// one slot per row, so each slab is touched exactly once per launch. Passing
/// `slabs == tokens` there charges it once per token, which is the same thing.
fn bytes_per_launch(slabs: usize, tokens: usize, hv: usize, kd: usize, vd: usize) -> usize {
    const ELEM: usize = 4; // f32; the state is f32 regardless of operand dtype
    let state = 2 * slabs * hv * vd * kd * ELEM; // read + write, once per slab
    // Operands are charged as *issued*: one `q`, `k` and `v` row and one `out` row
    // per state head, which is what the CTAs ask for. Grouped heads share a source
    // row and L2 may serve those repeats, so charging the distinct rows instead
    // would make this a best case — the wrong denominator for asking whether a
    // kernel is leaving bandwidth on the table.
    let per_token = hv * (2 * kd + 2 * vd + 2) * ELEM;
    state + tokens * per_token
}

/// Prints one result row: per-call latency, tokens/s, and the effective
/// bandwidth against the traffic the op must move.
fn report(label: String, tokens: usize, dt: Duration, bytes: usize) {
    let per_call = dt / ITERS as u32;
    let secs = per_call.as_secs_f64();
    let tps = tokens as f64 / secs;
    let gbps = bytes as f64 / secs / 1e9;
    println!(
        "  {label:<34} {:>8.3} ms {:>12.0} tok/s {:>9.1} GB/s {:>6.1}%",
        per_call.as_secs_f64() * 1e3,
        tps,
        gbps,
        100.0 * gbps / PEAK_GBPS,
    );
}

/// Prints a prefill row under *both* candidate traffic denominators: the state
/// charged once per slab per launch (what this file charges) and once per token.
///
/// They are the two possible truths for whether a CTA's slab outlives its token
/// loop, and the sweep below exists to decide between them, so the row shows
/// them side by side instead of one already chosen. The denominators differ by
/// `tokens`: the once-per-slab column rises with sequence length for free, and
/// the per-token column is the one that stays flat if the slab is not cached.
fn report_dual(label: String, tokens: usize, ns: usize, hv: usize, kd: usize, vd: usize,
               dt: Duration) {
    let per_call = dt / ITERS as u32;
    let secs = per_call.as_secs_f64();
    let once = bytes_per_launch(ns, tokens, hv, kd, vd);
    let per_tok = bytes_per_launch(tokens, tokens, hv, kd, vd);
    let ms = per_call.as_secs_f64() * 1e3;
    println!(
        "  {label:<30} {ms:>8.3} ms   once/slab {:>8.1} GB/s {:>5.1}%   per-token {:>8.1} GB/s {:>5.1}%",
        once as f64 / secs / 1e9,
        100.0 * (once as f64 / secs / 1e9) / PEAK_GBPS,
        per_tok as f64 / secs / 1e9,
        100.0 * (per_tok as f64 / secs / 1e9) / PEAK_GBPS,
    );
}

// ── cases ───────────────────────────────────────────────────────────────────

fn tref<'a>(ptr: DevicePtr, dims: &[usize], device: DeviceId) -> TensorRef<'a> {
    TensorRef {
        ptr,
        desc: desc(dims, DType::F32),
        device,
        lifetime: PhantomData,
    }
}

fn tmut<'a>(ptr: DevicePtr, dims: &[usize], device: DeviceId) -> TensorMut<'a> {
    TensorMut {
        ptr,
        desc: desc(dims, DType::F32),
        device,
        lifetime: PhantomData,
    }
}

fn bref<'a>(ptr: DevicePtr, dims: &[usize], device: DeviceId) -> TensorRef<'a> {
    TensorRef { ptr, desc: desc(dims, DType::Bf16), device, lifetime: PhantomData }
}

fn bmut<'a>(ptr: DevicePtr, dims: &[usize], device: DeviceId) -> TensorMut<'a> {
    TensorMut { ptr, desc: desc(dims, DType::Bf16), device, lifetime: PhantomData }
}

fn desc(dims: &[usize], dtype: DType) -> TensorDesc {
    let mut shape = Shape {
        rank: dims.len() as u8,
        dims: [0; MAX_RANK],
    };
    shape.dims[..dims.len()].copy_from_slice(dims);
    TensorDesc {
        dtype,
        shape,
        layout: Layout::Contiguous,
    }
}

/// Deterministic fill; the values only have to be legal, never the same twice.
fn fill(n: usize, phase: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i + phase) as f32 * 0.017).sin() * 0.5)
        .collect()
}

fn decode_case(dev: &mut Dev, shape: GatedDeltaShape, batch: usize) -> Result<()> {
    let hv = shape.num_state_heads() as usize;
    let (nq, nk, nv) = (
        shape.num_q_heads as usize,
        shape.num_k_heads as usize,
        shape.num_v_heads as usize,
    );
    let (kd, vd) = (shape.head_k_dim as usize, shape.head_v_dim as usize);

    let slots: Vec<i32> = (0..batch as i32).collect();
    let a_log: Vec<f32> = (0..hv).map(|h| -1.2 + 0.05 * h as f32).collect();
    let dt_bias: Vec<f32> = (0..hv).map(|h| 0.05 * h as f32).collect();

    let q = dev.upload_f32(&fill(batch * nq * kd, 0))?;
    let k = dev.upload_f32(&fill(batch * nk * kd, 11))?;
    let v = dev.upload_f32(&fill(batch * nv * vd, 23))?;
    let out = dev.zeros_f32(batch * hv * vd)?;
    let a = dev.upload_f32(&fill(batch * hv, 31))?;
    let b = dev.upload_f32(&fill(batch * hv, 41))?;
    let a_log = dev.upload_f32(&a_log)?;
    let dt_bias = dev.upload_f32(&dt_bias)?;
    let pool = dev.upload_f32(&fill(batch * hv * vd * kd, 53))?;
    let state_indices = dev.upload_i32(&slots)?;
    let device = dev.device();

    // One token per row and one slot per row, so every slab is touched once.
    let bytes = bytes_per_launch(batch, batch, hv, kd, vd);
    let pool_size = batch as u32;
    let data = GatedDeltaDecodeData {
        q: tref(q, &[batch, nq, kd], device),
        k: tref(k, &[batch, nk, kd], device),
        v: tref(v, &[batch, nv, vd], device),
        out: tmut(out, &[batch, hv, vd], device),
        a: tref(a, &[batch, hv], device),
        b: tref(b, &[batch, hv], device),
        a_log: tref(a_log, &[hv], device),
        dt_bias: tref(dt_bias, &[hv], device),
    };

    let dt = timed(
        || {
            dev.exec.gated_delta_decode(
                &shape,
                &data,
                GatedDeltaState {
                    pool: tmut(pool, &[pool_size as usize, hv, vd, kd], device),
                    state_indices,
                    state_indices_host: &slots,
                    pool_size,
                },
            )?;
            Ok(())
        },
        &*dev.stream,
    )?;

    report(
        format!("decode  batch={batch:<6} HV={hv} K=V={kd}"),
        batch,
        dt,
        bytes,
    );
    Ok(())
}

fn prefill_case(dev: &mut Dev, shape: GatedDeltaShape, cu: Vec<i32>, label: String) -> Result<()> {
    let hv = shape.num_state_heads() as usize;
    let (nq, nk, nv) = (
        shape.num_q_heads as usize,
        shape.num_k_heads as usize,
        shape.num_v_heads as usize,
    );
    let (kd, vd) = (shape.head_k_dim as usize, shape.head_v_dim as usize);
    let t = *cu.last().unwrap() as usize;
    let ns = cu.len() - 1;
    let pool_size = ns as u32;
    let slots: Vec<i32> = (0..ns as i32).collect();

    // α ∈ (0,1], β ∈ [0,1] — the contract's ranges, since the kernel does not
    // check them and a value outside would be a different (invalid) problem.
    let g: Vec<f32> = (0..t * hv).map(|i| 0.5 + 0.45 * ((i % 7) as f32 / 7.0)).collect();
    let beta: Vec<f32> = (0..t * hv).map(|i| 0.5 + 0.45 * ((i % 5) as f32 / 5.0)).collect();

    // bf16 operands, the one prefill dtype; `k` stays short of unit norm so the
    // delta rule is in its stable regime over thousands of tokens.
    let q = dev.upload_bf16(&fill(t * nq * kd, 0))?;
    let k = dev.upload_bf16(&fill(t * nk * kd, 11).iter().map(|x| x * 0.1).collect::<Vec<_>>())?;
    let v = dev.upload_bf16(&fill(t * nv * vd, 23))?;
    let g = dev.upload_f32(&g)?;
    let beta = dev.upload_f32(&beta)?;
    let out = dev.zeros_f32((t * hv * vd).div_ceil(2))?; // bf16 rows, two per f32
    let pool = dev.zeros_f32(pool_size as usize * hv * vd * kd)?;
    let cu_dev = dev.upload_i32(&cu)?;
    let state_indices = dev.upload_i32(&slots)?;
    let device = dev.device();

    let ragged = GatedDeltaRagged {
        cu_seqlens_host: &cu,
        cu_seqlens: cu_dev,
        num_sequences: ns as u32,
        total_tokens: t as u32,
    };
    let data = GatedDeltaPrefillData {
        q: bref(q, &[t, nq, kd], device),
        k: bref(k, &[t, nk, kd], device),
        v: bref(v, &[t, nv, vd], device),
        g: tref(g, &[t, hv], device),
        beta: tref(beta, &[t, hv], device),
        out: bmut(out, &[t, hv, vd], device),
    };
    let opts = GatedDeltaPrefillOpts::default();

    let ws_bytes = dev.exec.gated_delta_prefill_workspace_size(&shape, DType::Bf16, t);
    let ws_ptr = dev.alloc(ws_bytes, MemoryKind::Device)?;
    let dt = timed(
        || {
            dev.exec.gated_delta_prefill(
                &shape,
                &ragged,
                &data,
                GatedDeltaState {
                    pool: tmut(pool, &[pool_size as usize, hv, vd, kd], device),
                    state_indices,
                    state_indices_host: &slots,
                    pool_size,
                },
                &opts,
                Workspace { ptr: ws_ptr, size: ws_bytes, lifetime: PhantomData },
            )?;
            Ok(())
        },
        &*dev.stream,
    )?;

    report_dual(format!("prefill {label}"), t, ns, hv, kd, vd, dt);
    Ok(())
}

/// Prefill configurations used by the traffic sweep: `(sequences, tokens each)`.
///
/// Two sweeps, chosen so that the *time* of a row reads directly off the state
/// slab's real cost. The first holds the token count fixed and lengthens the
/// sequences, which shrinks the number of distinct slabs a launch must touch; if
/// a slab stayed resident for its scan, those rows would get faster as the slab
/// count falls. The second holds the grid fixed (same CTA count, same distinct
/// slabs) and lengthens the sequences, so the number of token re-reads per slab
/// grows while nothing else does; if the re-reads were DRAM traffic those rows
/// would get linearly slower, and if they were cache traffic they would not.
const SWEEP_FIXED_TOKENS: &[(usize, usize)] = &[(16, 256), (64, 64), (256, 16), (1024, 4), (4096, 1)];
const SWEEP_FIXED_GRID: &[(usize, usize)] =
    &[(64, 1), (64, 4), (64, 16), (64, 64), (64, 256), (64, 1024), (64, 4096)];

/// Runs one sweep; see [`SWEEP_FIXED_TOKENS`] for what the rows mean.
fn prefill_sweep(dev: &mut Dev, shape: GatedDeltaShape, plan: &[(usize, usize)], label: &str)
    -> Result<()> {
    println!("\n{label}");
    for &(ns, tok) in plan {
        let cu: Vec<i32> = (0..=ns as i32).map(|i| i * tok as i32).collect();
        prefill_case(dev, shape, cu, format!("{ns} seq x {tok} tok"))?;
    }
    Ok(())
}

/// `GD_PREFILL_ONLY="<sequences>:<tokens>[,<sequences>:<tokens>...]"` runs exactly
/// the named prefill configurations, each launched `ITERS` times, and nothing
/// else.
///
/// It exists so a profiler can be aimed at a single launch without having to
/// count the decode rows and prefill rows that would otherwise precede it, and
/// so an edit-and-measure cycle can time three configurations instead of
/// rebuilding the whole sweep around them. Each row it produces is the same row
/// the sweep produces. Absent the variable nothing changes.
fn prefill_only_specs() -> Option<Vec<(usize, usize)>> {
    let spec = std::env::var("GD_PREFILL_ONLY").ok()?;
    Some(
        spec.split(',')
            .map(|row| {
                let (ns, tok) =
                    row.split_once(':').expect("GD_PREFILL_ONLY row must be \"<seqs>:<tokens>\"");
                (ns.trim().parse().expect("sequences"), tok.trim().parse().expect("tokens"))
            })
            .collect(),
    )
}

fn main() -> Result<()> {
    let mut dev = Dev::open()?;

    // Qwen3-Next-class GDN geometry: 16 key/query heads, 32 value heads, so
    // HV = 32, with 128-wide key and value. Not read off the target
    // checkpoint — a representative shape, held fixed so the rows are comparable.
    let target = GatedDeltaShape {
        num_q_heads: 16,
        num_k_heads: 16,
        num_v_heads: 32,
        head_k_dim: 128,
        head_v_dim: 128,
    };
    // A small grouped-value shape, for contrast at toy extents.
    let small = GatedDeltaShape {
        num_q_heads: 2,
        num_k_heads: 2,
        num_v_heads: 4,
        head_k_dim: 64,
        head_v_dim: 64,
    };

    println!(
        "gated delta — {} iters, {} warm-up; peak {:.0} GB/s (H20 datasheet)\n",
        ITERS, WARMUP, PEAK_GBPS
    );

    // Profile hook: the named rows, alone, for a launch filter to land on.
    if let Some(specs) = prefill_only_specs() {
        for (ns, tok) in specs {
            let cu: Vec<i32> = (0..=ns as i32).map(|i| i * tok as i32).collect();
            prefill_case(&mut dev, target, cu, format!("{ns} seq x {tok} tok"))?;
        }
        return Ok(());
    }

    println!("decode (one token per batch row)");
    for batch in [1, 8, 64, 256] {
        decode_case(&mut dev, target, batch)?;
    }
    decode_case(&mut dev, small, 64)?;

    println!("\nprefill (ragged scan)");
    // The axis that matters: parallelism is (sequences x heads), so one long
    // sequence is the configuration the sequential scan should lose on.
    let long: Vec<i32> = vec![0, 4096];
    prefill_case(&mut dev, target, long, "1 seq x 4096 tok".into())?;

    let chunks: Vec<i32> = (0..=64).map(|i| i * 64).collect();
    prefill_case(&mut dev, target, chunks, "64 seq x 64 tok".into())?;

    let many: Vec<i32> = (0..=512).map(|i| i * 8).collect();
    prefill_case(&mut dev, target, many, "512 seq x 8 tok".into())?;


    prefill_sweep(
        &mut dev,
        target,
        SWEEP_FIXED_TOKENS,
        "prefill traffic sweep: 4096 tokens total, sequence length varied",
    )?;
    prefill_sweep(
        &mut dev,
        target,
        SWEEP_FIXED_GRID,
        "prefill traffic sweep: 64 sequences, tokens per sequence varied",
    )?;

    Ok(())
}
