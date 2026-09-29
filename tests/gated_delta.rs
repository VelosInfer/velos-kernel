//! Centralized operator UT for the `LinearAttention` (gated delta) group, driven
//! through the formal call chain: `Registry` -> `DeviceContext` -> `Executor` ->
//! `Kernels` -> the backend entry point. Nothing here pokes backend internals.
//!
//! # Why this file exists
//!
//! The backend's own unit tests call the registered variant kernels directly
//! with hand-built raw argument structs. That pins the recurrence's arithmetic,
//! but it leaves the entry point — operand validation and the host-API →
//! raw-args assembly, the two places a swapped operand hides — entirely outside
//! their reach. Here every operand is a real device allocation, staged up with
//! [`Stream::copy_h2d`], described by public `TensorRef` / `TensorMut` handles
//! and read back with `Stream::copy_d2h`, so a mis-wired operand or a missing
//! check fails a test.
//!
//! The oracle is the naive f32 implementation below: it re-derives the
//! recurrence, the head-grouping rule and the decode gate formula from the
//! interface docs (`hal_api::ops::gated_delta`) instead of reusing backend code,
//! which is what makes it an independent check rather than a copy.
//!
//! # Scope
//!
//! CPU-only, because the reference backend is the only one implementing the
//! group — but written against the backend-agnostic chain, so pointing it at a
//! GPU plugin is the only change a port would need. No feature gate: this runs
//! on a plain `cargo test`.

use std::marker::PhantomData;
use std::sync::{Arc, Mutex, PoisonError};

use hal_api::backend::{BackendPlugin, DeviceContext, KernelBackend};
use hal_api::device::{DeviceId, DeviceKind, OpGroup};
use hal_api::dtype::DType;
use hal_api::element::{bf16, f16, Element};
use hal_api::error::{KernelError, Result};
use hal_api::memory::{Allocation, DeviceAllocator, MemoryKind};
use hal_api::ops::gated_delta::{
    GatedDeltaDecodeData, GatedDeltaPrefillData, GatedDeltaPrefillOpts, GatedDeltaRagged,
    GatedDeltaShape, GatedDeltaState,
};
use hal_api::shape::{Layout, LayoutRequirement, Shape, Strides, MAX_RANK};
use hal_api::stream::{LaunchInfo, Stream};
use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};
use hal_api::trace::{self, OpCall, OpTrace};
use hal_api::{Executor, Registry};
use hal_api_cpu::CpuPlugin;

/// Tolerances per storage dtype. f32 differs from the oracle only in operation
/// order; the narrow dtypes additionally round every operand and output row.
const TOL_F32: f32 = 1e-5;
const TOL_F16: f32 = 2e-2;
const TOL_BF16: f32 = 1e-1;

/// The operand dtypes the CPU backend registers variants for.
const DTYPES: [DType; 3] = [DType::F32, DType::F16, DType::Bf16];

fn tol_of(dtype: DType) -> f32 {
    match dtype {
        DType::F16 => TOL_F16,
        DType::Bf16 => TOL_BF16,
        _ => TOL_F32,
    }
}

fn variant_of(dtype: DType) -> &'static str {
    match dtype {
        DType::F16 => "scalar_f16",
        DType::Bf16 => "scalar_bf16",
        _ => "scalar_f32",
    }
}

// ── descriptions and value helpers ──────────────────────────────────────────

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

/// Bytes per element, for sizing a buffer from a *declared* dtype (which for the
/// rejection tests need not be a dtype this backend can store).
fn dtype_bytes(dtype: DType) -> usize {
    match dtype {
        DType::F64 | DType::I64 | DType::U64 => 8,
        DType::F32 | DType::Tf32 | DType::I32 | DType::U32 => 4,
        DType::F16 | DType::Bf16 | DType::I16 | DType::U16 => 2,
        _ => 1, // f8 pair, i8/u8, bool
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

/// Deterministic pseudo-random value in roughly [-0.5, 0.5]; reproducible
/// operands with no data file. (Same splitmix-style hash the attention tests
/// use, so the two files read alike.)
fn sample(seed: usize) -> f32 {
    let mut x = (seed as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    ((x & 0xFFFF) as f32 / 65535.0) - 0.5
}

/// Rounds a value to the storage dtype's grid. Applied to the spec's operands so
/// the oracle (plain f32 arithmetic) and the kernel (which stages operands
/// through `Element::from_f32`) consume bit-identical inputs.
fn round_to_grid(dtype: DType, v: f32) -> f32 {
    match dtype {
        DType::F16 => f16::from_f32(v).to_f32(),
        DType::Bf16 => bf16::from_f32(v).to_f32(),
        _ => v,
    }
}

fn round_all(dtype: DType, values: &mut [f32]) {
    for v in values.iter_mut() {
        *v = round_to_grid(dtype, *v);
    }
}

// ── gates ───────────────────────────────────────────────────────────────────

/// The raw gate projections of one batch, plus the derived prefill form.
///
/// Both entry points must describe the same gates: prefill takes `α`/`β` already
/// formed, decode takes the raw projections and forms them in-kernel. Building
/// both from one source here is what lets the prefill and decode cases be
/// compared against each other.
struct GateSource {
    a: Vec<f32>,
    b: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
}

impl GateSource {
    /// `tokens` rows of raw projections over `hv` state heads.
    fn new(tokens: usize, hv: usize) -> Self {
        let a = (0..tokens * hv).map(|i| 3.0 * sample(i + 11)).collect();
        let b = (0..tokens * hv).map(|i| 2.0 * sample(i + 5_003)).collect();
        let a_log = (0..hv).map(|h| -1.2 + 0.15 * h as f32).collect();
        let dt_bias = (0..hv).map(|h| 0.1 * h as f32 - 0.2).collect();
        Self {
            a,
            b,
            a_log,
            dt_bias,
        }
    }

    /// `α`/`β` as prefill expects them, one per (token, head).
    fn prefill_gates(&self, tokens: usize, hv: usize) -> (Vec<f32>, Vec<f32>) {
        let mut g = Vec::with_capacity(tokens * hv);
        let mut beta = Vec::with_capacity(tokens * hv);
        for t in 0..tokens {
            for h in 0..hv {
                let (alpha, b) = decode_gates(
                    self.a[t * hv + h],
                    self.b[t * hv + h],
                    self.a_log[h],
                    self.dt_bias[h],
                );
                g.push(alpha);
                beta.push(b);
            }
        }
        (g, beta)
    }
}

/// `softplus` in the overflow-safe `max(x,0) + ln(1 + e^-|x|)` form.
fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// The decode path's gate formula, reimplemented from the interface docs:
/// `α = exp(−exp(A_log)·softplus(a + dt_bias))`, `β = σ(b)`.
fn decode_gates(a: f32, b: f32, a_log: f32, dt_bias: f32) -> (f32, f32) {
    let alpha = (-a_log.exp() * softplus(a + dt_bias)).exp();
    let beta = 1.0 / (1.0 + (-b).exp());
    (alpha, beta)
}

// ── device memory ───────────────────────────────────────────────────────────

/// Owns every allocation of one test and frees them together on drop, so a
/// failing assertion still releases both device and staging memory.
struct Arena {
    ctx: Arc<dyn DeviceContext>,
    live: Vec<Allocation>,
}

impl Arena {
    fn new(ctx: &Arc<dyn DeviceContext>) -> Self {
        Self {
            ctx: Arc::clone(ctx),
            live: Vec::new(),
        }
    }

    fn alloc(&mut self, bytes: usize, kind: MemoryKind) -> Result<DevicePtr> {
        let align = self.ctx.allocator().preferred_alignment();
        let a = self.ctx.allocator().allocate(bytes.max(1), align, kind)?;
        let ptr = a.ptr;
        self.live.push(a);
        Ok(ptr)
    }

    /// Stages `values` into a pinned host buffer, rounds them through the
    /// storage dtype, and copies them up to a fresh `Device` buffer. The staging
    /// buffer stays alive in the arena until the arena drops, as the async copy
    /// contract requires.
    ///
    /// A dtype this backend cannot store is written as zeros of the declared
    /// element size: the call under test must reject the configuration before
    /// reading those bytes.
    fn upload(&mut self, stream: &dyn Stream, values: &[f32], dtype: DType) -> Result<DevicePtr> {
        match dtype {
            DType::F32 => self.upload_typed::<f32>(stream, values),
            DType::F16 => self.upload_typed::<f16>(stream, values),
            DType::Bf16 => self.upload_typed::<bf16>(stream, values),
            other => {
                let bytes = values.len() * dtype_bytes(other);
                let stage = self.alloc(bytes, MemoryKind::HostPinned)?;
                // SAFETY: just-allocated pinned buffer of exactly `bytes`.
                unsafe { std::ptr::write_bytes(stage.base as *mut u8, 0, bytes) };
                let dev = self.alloc(bytes, MemoryKind::Device)?;
                stream.copy_h2d(dev, stage, bytes)?;
                Ok(dev)
            }
        }
    }

    fn upload_typed<E: Element>(
        &mut self,
        stream: &dyn Stream,
        values: &[f32],
    ) -> Result<DevicePtr> {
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
        stream.copy_h2d(dev, stage, bytes)?;
        Ok(dev)
    }

    /// Stages an `i32` array — sequence boundaries, slot indices — the same way.
    fn upload_i32(&mut self, stream: &dyn Stream, values: &[i32]) -> Result<DevicePtr> {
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
        stream.copy_h2d(dev, stage, bytes)?;
        Ok(dev)
    }

    /// A fresh `Device` buffer of `n` elements of `dtype`, zero-filled so a
    /// read-back is well defined even where the kernel writes nothing.
    fn device_zeros(&mut self, stream: &dyn Stream, n: usize, dtype: DType) -> Result<DevicePtr> {
        let zeros = vec![0.0f32; n];
        self.upload(stream, &zeros, dtype)
    }

    /// Copies `n` elements of `dtype` back to a pinned buffer and returns them as
    /// f32, narrowing first so the caller sees exactly what the kernel stored.
    fn download(
        &mut self,
        stream: &dyn Stream,
        ptr: DevicePtr,
        n: usize,
        dtype: DType,
    ) -> Result<Vec<f32>> {
        let bytes = n * dtype_bytes(dtype);
        let stage = self.alloc(bytes, MemoryKind::HostPinned)?;
        stream.copy_d2h(stage, ptr, bytes)?;
        stream.synchronize()?;
        // SAFETY: `stage` is a pinned buffer of at least `bytes`, and the stream
        // has been synchronised, so the kernel's writes are visible.
        Ok(unsafe {
            match dtype {
                DType::F32 => (0..n).map(|i| *(stage.base as *const f32).add(i)).collect(),
                DType::F16 => (0..n)
                    .map(|i| (*(stage.base as *const f16).add(i)).to_f32())
                    .collect(),
                DType::Bf16 => (0..n)
                    .map(|i| (*(stage.base as *const bf16).add(i)).to_f32())
                    .collect(),
                other => unreachable!("no test downloads {other:?}"),
            }
        })
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        for a in self.live.drain(..) {
            // SAFETY: each `a` came from this allocator, and every runner
            // synchronises the stream before returning, so no launch still reads
            // it.
            unsafe {
                let _ = self.ctx.allocator().deallocate(a);
            }
        }
    }
}

// ── the call chain ──────────────────────────────────────────────────────────

/// A registry, an opened device and an `Executor` bound to its default stream:
/// the chain the engine itself uses.
struct Env {
    _registry: Registry,
    ctx: Arc<dyn DeviceContext>,
    stream: Arc<dyn Stream>,
    exec: Executor,
}

impl Env {
    /// The CPU reference backend: every case that compares against the exact
    /// oracle runs here.
    fn new() -> Result<Self> {
        Self::with(CpuPlugin)
    }

    /// Opens `plugin`'s backend instead. The cross-backend cases use this to
    /// drive one spec through two implementations, which states the equivalence
    /// claim without needing a second operand generator to state it with.
    fn with(plugin: impl BackendPlugin + 'static) -> Result<Self> {
        // Own registry: registrations must not leak into other test binaries.
        let registry = Registry::new();
        registry.register(Arc::new(plugin));
        let backend = registry.select_best()?;
        let device = backend.devices()?[0];
        let ctx = backend.open(device)?;
        let stream = ctx.default_stream().clone();
        let exec = Executor::new(Arc::clone(&ctx), Arc::clone(&stream));
        Ok(Self {
            _registry: registry,
            ctx,
            stream,
            exec,
        })
    }

    fn device(&self) -> DeviceId {
        self.ctx.device()
    }
}

// ── prefill ─────────────────────────────────────────────────────────────────

/// Descriptor perturbations, for the rejection cases only. Every field defaults
/// to the valid value, so a spec that sets none is a legal call.
#[derive(Clone, Default)]
struct Perturb {
    q_dtype: Option<DType>,
    v_dtype: Option<DType>,
    g_dtype: Option<DType>,
    beta_dtype: Option<DType>,
    pool_dtype: Option<DType>,
    a_dtype: Option<DType>,
    b_dtype: Option<DType>,
    a_log_dtype: Option<DType>,
    dt_bias_dtype: Option<DType>,
    q_layout: Option<Layout>,
    q_device: Option<DeviceId>,
    q_shape: Option<Shape>,
    beta_shape: Option<Shape>,
    pool_shape: Option<Shape>,
    /// Replaces the host copy of the slot indices while the device array keeps
    /// its length. The two are separate inputs, so a caller really can hand the
    /// op a host array of the wrong length — which is what the length check is
    /// for.
    slots_host: Option<Vec<i32>>,
}

/// One prefill call in host terms: the shapes, the ragged structure, the pool
/// seeding and the operand values. The runner turns it into device buffers and
/// descriptors; the oracle turns it into expected numbers.
#[derive(Clone)]
struct PrefillSpec {
    shape: GatedDeltaShape,
    /// Sequence boundaries. Defaults to a single sequence of `total_tokens`.
    cu: Vec<i32>,
    /// Defaults to `cu.len() - 1`; set it to violate the length contract.
    num_sequences: Option<u32>,
    /// Defaults to `cu.last()`; set it to violate the boundary contract.
    total_tokens: Option<u32>,
    slots: Vec<i32>,
    pool_size: u32,
    use_initial_state: bool,
    /// Storage dtype of `q`/`k`/`v`/`out`; gates and pool are f32 by contract.
    dtype: DType,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    g: Vec<f32>,
    beta: Vec<f32>,
    pool_init: Vec<f32>,
    perturb: Perturb,
}

impl PrefillSpec {
    /// A legal spec over `cu`/`slots`: operands sized from the shape and filled
    /// with deterministic values, gates derived from a shared raw source.
    fn new(shape: GatedDeltaShape, cu: Vec<i32>, slots: Vec<i32>, pool_size: u32) -> Self {
        let t = *cu.last().unwrap() as usize;
        let hv = shape.num_state_heads() as usize;
        let (nq, nk, nv) = (
            shape.num_q_heads as usize,
            shape.num_k_heads as usize,
            shape.num_v_heads as usize,
        );
        let (kd, vd) = (shape.head_k_dim as usize, shape.head_v_dim as usize);

        let gates = GateSource::new(t, hv);
        let (g, beta) = gates.prefill_gates(t, hv);
        let pool_init = (0..pool_size as usize * hv * vd * kd)
            .map(|i| 0.25 * sample(i + 701))
            .collect();

        Self {
            shape,
            cu,
            num_sequences: None,
            total_tokens: None,
            slots,
            pool_size,
            use_initial_state: false,
            dtype: DType::F32,
            q: (0..t * nq * kd).map(|i| sample(i)).collect(),
            k: (0..t * nk * kd).map(|i| sample(i + 2_003)).collect(),
            v: (0..t * nv * vd).map(|i| sample(i + 4_001)).collect(),
            g,
            beta,
            pool_init,
            perturb: Perturb::default(),
        }
    }

    /// Restricts the spec to token rows `[from, to)` of a wider batch, keeping
    /// `slots` to the single sequence it now covers. Used to feed one sequence
    /// to the op in chunks.
    fn slice_tokens(&mut self, from: usize, to: usize) {
        let shape = self.shape;
        let (nq, nk, nv) = (
            shape.num_q_heads as usize,
            shape.num_k_heads as usize,
            shape.num_v_heads as usize,
        );
        let hv = shape.num_state_heads() as usize;
        let (kd, vd) = (shape.head_k_dim as usize, shape.head_v_dim as usize);
        self.q = self.q[from * nq * kd..to * nq * kd].to_vec();
        self.k = self.k[from * nk * kd..to * nk * kd].to_vec();
        self.v = self.v[from * nv * vd..to * nv * vd].to_vec();
        self.g = self.g[from * hv..to * hv].to_vec();
        self.beta = self.beta[from * hv..to * hv].to_vec();
        self.cu = vec![0, (to - from) as i32];
        self.slots = vec![self.slots[0]];
        self.num_sequences = None;
        self.total_tokens = None;
    }

    /// Rounds every stored operand to `dtype`'s grid (see [`round_to_grid`]).
    fn rounded(mut self, dtype: DType) -> Self {
        self.dtype = dtype;
        for values in [
            &mut self.q,
            &mut self.k,
            &mut self.v,
            &mut self.g,
            &mut self.beta,
        ] {
            round_all(dtype, values);
        }
        self
    }

    fn num_sequences(&self) -> usize {
        self.num_sequences.unwrap_or(self.cu.len() as u32 - 1) as usize
    }

    fn total_tokens(&self) -> usize {
        self.total_tokens
            .unwrap_or(*self.cu.last().unwrap() as u32) as usize
    }

    fn hv(&self) -> usize {
        self.shape.num_state_heads() as usize
    }

    fn dims(&self) -> (usize, usize, usize, usize, usize) {
        let s = self.shape;
        (
            s.num_q_heads as usize,
            s.num_k_heads as usize,
            s.num_v_heads as usize,
            s.head_k_dim as usize,
            s.head_v_dim as usize,
        )
    }
}

/// What one prefill launch produced.
struct PrefillOut {
    out: Vec<f32>,
    pool: Vec<f32>,
    info: LaunchInfo,
}

/// Allocates a pool, then runs the spec over it.
fn run_prefill(env: &Env, arena: &mut Arena, spec: &PrefillSpec) -> Result<PrefillOut> {
    let pool = arena.upload(&*env.stream, &spec.pool_init, DType::F32)?;
    run_prefill_at(env, arena, spec, pool)
}

/// Runs the spec over an existing pool buffer — the shape a chunked-prefill
/// caller uses when the second chunk must continue the first one's state.
fn run_prefill_at(
    env: &Env,
    arena: &mut Arena,
    spec: &PrefillSpec,
    pool: DevicePtr,
) -> Result<PrefillOut> {
    let (nq, nk, nv, kd, vd) = spec.dims();
    let hv = spec.hv();
    let t = spec.total_tokens();
    let ns = spec.num_sequences();
    let ps = spec.pool_size as usize;
    let device = env.device();
    let stream = &*env.stream;

    let dtype = spec.dtype;
    let q = arena.upload(stream, &spec.q, spec.perturb.q_dtype.unwrap_or(dtype))?;
    let k = arena.upload(stream, &spec.k, dtype)?;
    let v = arena.upload(stream, &spec.v, spec.perturb.v_dtype.unwrap_or(dtype))?;
    let g = arena.upload(stream, &spec.g, spec.perturb.g_dtype.unwrap_or(DType::F32))?;
    let beta = arena.upload(
        stream,
        &spec.beta,
        spec.perturb.beta_dtype.unwrap_or(DType::F32),
    )?;
    let out = arena.device_zeros(stream, t * hv * vd, dtype)?;
    // The device-side boundary and slot arrays are never dereferenced by this
    // backend — it scans on the host — but a real caller stages them anyway, and
    // the fixture should look like a real caller.
    let cu_seqlens = arena.upload_i32(stream, &spec.cu)?;
    let state_indices = arena.upload_i32(stream, &spec.slots)?;
    let slots_host: &[i32] = spec
        .perturb
        .slots_host
        .as_deref()
        .unwrap_or(&spec.slots);

    let mut q_desc = desc(&[t, nq, kd], spec.perturb.q_dtype.unwrap_or(dtype));
    if let Some(shape) = spec.perturb.q_shape {
        q_desc.shape = shape;
    }
    if let Some(layout) = spec.perturb.q_layout {
        q_desc.layout = layout;
    }
    let q = TensorRef {
        ptr: q,
        desc: q_desc,
        device: spec.perturb.q_device.unwrap_or(device),
        lifetime: PhantomData,
    };
    let mut beta_desc = desc(&[t, hv], spec.perturb.beta_dtype.unwrap_or(DType::F32));
    if let Some(shape) = spec.perturb.beta_shape {
        beta_desc.shape = shape;
    }
    let mut pool_desc = desc(&[ps, hv, vd, kd], spec.perturb.pool_dtype.unwrap_or(DType::F32));
    if let Some(shape) = spec.perturb.pool_shape {
        pool_desc.shape = shape;
    }

    let ragged = GatedDeltaRagged {
        cu_seqlens_host: &spec.cu,
        cu_seqlens,
        num_sequences: ns as u32,
        total_tokens: t as u32,
    };
    let data = GatedDeltaPrefillData {
        q,
        k: tref(k, &[t, nk, kd], dtype, device),
        v: tref(v, &[t, nv, vd], spec.perturb.v_dtype.unwrap_or(dtype), device),
        g: tref(g, &[t, hv], spec.perturb.g_dtype.unwrap_or(DType::F32), device),
        beta: TensorRef {
            ptr: beta,
            desc: beta_desc,
            device,
            lifetime: PhantomData,
        },
        out: tmut(out, &[t, hv, vd], dtype, device),
    };
    let state = GatedDeltaState {
        pool: TensorMut {
            ptr: pool,
            desc: pool_desc,
            device,
            lifetime: PhantomData,
        },
        state_indices,
        state_indices_host: slots_host,
        pool_size: spec.pool_size,
    };
    // `GatedDeltaPrefillOpts` is `#[non_exhaustive]`, so it is built through
    // `Default` plus a field assignment rather than a struct literal.
    let mut opts = GatedDeltaPrefillOpts::default();
    opts.use_initial_state = spec.use_initial_state;

    let info = env.exec.gated_delta_prefill(&spec.shape, &ragged, &data, state, &opts)?;

    Ok(PrefillOut {
        out: arena.download(stream, out, t * hv * vd, dtype)?,
        pool: arena.download(stream, pool, ps * hv * vd * kd, DType::F32)?,
        info,
    })
}

// ── decode ──────────────────────────────────────────────────────────────────

/// One decode call in host terms: `batch` rows, one token each.
#[derive(Clone)]
struct DecodeSpec {
    shape: GatedDeltaShape,
    slots: Vec<i32>,
    pool_size: u32,
    dtype: DType,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    /// Raw gate projections, formed in-kernel.
    a: Vec<f32>,
    b: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    pool_init: Vec<f32>,
    perturb: Perturb,
}

impl DecodeSpec {
    /// A legal spec: `batch` rows over `slots`, operands from the raw gate
    /// source shared with the prefill cases.
    fn new(shape: GatedDeltaShape, slots: Vec<i32>, pool_size: u32) -> Self {
        let batch = slots.len();
        let hv = shape.num_state_heads() as usize;
        let (nq, nk, nv) = (
            shape.num_q_heads as usize,
            shape.num_k_heads as usize,
            shape.num_v_heads as usize,
        );
        let (kd, vd) = (shape.head_k_dim as usize, shape.head_v_dim as usize);
        let gates = GateSource::new(batch, hv);

        Self {
            shape,
            slots,
            pool_size,
            dtype: DType::F32,
            q: (0..batch * nq * kd).map(|i| sample(i + 31)).collect(),
            k: (0..batch * nk * kd).map(|i| sample(i + 2_011)).collect(),
            v: (0..batch * nv * vd).map(|i| sample(i + 4_009)).collect(),
            a: gates.a,
            b: gates.b,
            a_log: gates.a_log,
            dt_bias: gates.dt_bias,
            pool_init: (0..pool_size as usize * hv * vd * kd)
                .map(|i| 0.25 * sample(i + 709))
                .collect(),
            perturb: Perturb::default(),
        }
    }

    /// Rounds every stored operand to `dtype`'s grid.
    fn rounded(mut self, dtype: DType) -> Self {
        self.dtype = dtype;
        for values in [&mut self.q, &mut self.k, &mut self.v] {
            round_all(dtype, values);
        }
        self
    }

    fn batch(&self) -> usize {
        self.slots.len()
    }

    fn hv(&self) -> usize {
        self.shape.num_state_heads() as usize
    }

    fn dims(&self) -> (usize, usize, usize, usize, usize) {
        let s = self.shape;
        (
            s.num_q_heads as usize,
            s.num_k_heads as usize,
            s.num_v_heads as usize,
            s.head_k_dim as usize,
            s.head_v_dim as usize,
        )
    }
}

struct DecodeOut {
    out: Vec<f32>,
    pool: Vec<f32>,
    info: LaunchInfo,
}

fn run_decode(env: &Env, arena: &mut Arena, spec: &DecodeSpec) -> Result<DecodeOut> {
    let pool = arena.upload(&*env.stream, &spec.pool_init, DType::F32)?;
    run_decode_at(env, arena, spec, pool)
}

fn run_decode_at(
    env: &Env,
    arena: &mut Arena,
    spec: &DecodeSpec,
    pool: DevicePtr,
) -> Result<DecodeOut> {
    let (nq, nk, nv, kd, vd) = spec.dims();
    let hv = spec.hv();
    let batch = spec.batch();
    let ps = spec.pool_size as usize;
    let device = env.device();
    let stream = &*env.stream;
    let dtype = spec.dtype;

    let q = arena.upload(stream, &spec.q, spec.perturb.q_dtype.unwrap_or(dtype))?;
    let k = arena.upload(stream, &spec.k, dtype)?;
    let v = arena.upload(stream, &spec.v, spec.perturb.v_dtype.unwrap_or(dtype))?;
    let out = arena.device_zeros(stream, batch * hv * vd, dtype)?;
    let a = arena.upload(stream, &spec.a, spec.perturb.a_dtype.unwrap_or(DType::F32))?;
    let b = arena.upload(stream, &spec.b, spec.perturb.b_dtype.unwrap_or(DType::F32))?;
    let a_log = arena.upload(
        stream,
        &spec.a_log,
        spec.perturb.a_log_dtype.unwrap_or(DType::F32),
    )?;
    let dt_bias = arena.upload(
        stream,
        &spec.dt_bias,
        spec.perturb.dt_bias_dtype.unwrap_or(DType::F32),
    )?;
    let state_indices = arena.upload_i32(stream, &spec.slots)?;
    let slots_host: &[i32] = spec
        .perturb
        .slots_host
        .as_deref()
        .unwrap_or(&spec.slots);

    let mut q_desc = desc(&[batch, nq, kd], spec.perturb.q_dtype.unwrap_or(dtype));
    if let Some(shape) = spec.perturb.q_shape {
        q_desc.shape = shape;
    }
    if let Some(layout) = spec.perturb.q_layout {
        q_desc.layout = layout;
    }
    let mut pool_desc = desc(&[ps, hv, vd, kd], spec.perturb.pool_dtype.unwrap_or(DType::F32));
    if let Some(shape) = spec.perturb.pool_shape {
        pool_desc.shape = shape;
    }

    let data = GatedDeltaDecodeData {
        q: TensorRef {
            ptr: q,
            desc: q_desc,
            device: spec.perturb.q_device.unwrap_or(device),
            lifetime: PhantomData,
        },
        k: tref(k, &[batch, nk, kd], dtype, device),
        v: tref(v, &[batch, nv, vd], spec.perturb.v_dtype.unwrap_or(dtype), device),
        out: tmut(out, &[batch, hv, vd], dtype, device),
        a: tref(a, &[batch, hv], spec.perturb.a_dtype.unwrap_or(DType::F32), device),
        b: tref(b, &[batch, hv], spec.perturb.b_dtype.unwrap_or(DType::F32), device),
        a_log: tref(
            a_log,
            &[hv],
            spec.perturb.a_log_dtype.unwrap_or(DType::F32),
            device,
        ),
        dt_bias: tref(
            dt_bias,
            &[hv],
            spec.perturb.dt_bias_dtype.unwrap_or(DType::F32),
            device,
        ),
    };
    let state = GatedDeltaState {
        pool: TensorMut {
            ptr: pool,
            desc: pool_desc,
            device,
            lifetime: PhantomData,
        },
        state_indices,
        state_indices_host: slots_host,
        pool_size: spec.pool_size,
    };

    let info = env.exec.gated_delta_decode(&spec.shape, &data, state)?;

    Ok(DecodeOut {
        out: arena.download(stream, out, batch * hv * vd, dtype)?,
        pool: arena.download(stream, pool, ps * hv * vd * kd, DType::F32)?,
        info,
    })
}

// ── oracles ─────────────────────────────────────────────────────────────────

/// One gated delta step over the `[V, K]` state slab at `slab`: decay, prediction
/// error against the decayed state, rank-1 write, readout. Plain f32 throughout,
/// exactly as the op contract states.
fn oracle_step(
    pool: &mut [f32],
    slab: usize,
    kd: usize,
    vd: usize,
    q_row: &[f32],
    k_row: &[f32],
    v_row: &[f32],
    out_row: &mut [f32],
    alpha: f32,
    beta: f32,
) {
    let mut u = vec![0.0f32; vd];
    for vi in 0..vd {
        let mut sk = 0.0f32;
        for ki in 0..kd {
            let sval = pool[slab + vi * kd + ki] * alpha;
            pool[slab + vi * kd + ki] = sval;
            sk += sval * k_row[ki];
        }
        u[vi] = v_row[vi] - sk;
    }
    for vi in 0..vd {
        let bu = beta * u[vi];
        let mut oq = 0.0f32;
        for ki in 0..kd {
            let sval = pool[slab + vi * kd + ki] + bu * k_row[ki];
            pool[slab + vi * kd + ki] = sval;
            oq += sval * q_row[ki];
        }
        out_row[vi] = oq;
    }
}

/// Where state head `h` reads its `q`/`k`/`v` from, per the grouping rule: a
/// smaller head count is shared across a contiguous group of state heads.
fn source_head(h: usize, heads: usize, hv: usize) -> usize {
    h / (hv / heads)
}

/// Expected output rows and final pool for one prefill spec.
fn oracle_prefill(spec: &PrefillSpec) -> (Vec<f32>, Vec<f32>) {
    let (nq, nk, nv, kd, vd) = spec.dims();
    let hv = spec.hv();
    let ns = spec.num_sequences();
    let t = spec.total_tokens();
    let slab_len = hv * vd * kd;

    let mut out = vec![0.0f32; t * hv * vd];
    let mut pool = spec.pool_init.clone();

    for seq in 0..ns {
        let (t0, t1) = (spec.cu[seq] as usize, spec.cu[seq + 1] as usize);
        let slab0 = spec.slots[seq] as usize * slab_len;
        for h in 0..hv {
            let slab = slab0 + h * vd * kd;
            if !spec.use_initial_state {
                for i in 0..vd * kd {
                    pool[slab + i] = 0.0;
                }
            }
            let (qh, kh, vh) = (
                source_head(h, nq, hv),
                source_head(h, nk, hv),
                source_head(h, nv, hv),
            );
            for tok in t0..t1 {
                let q_row = &spec.q[(tok * nq + qh) * kd..][..kd];
                let k_row = &spec.k[(tok * nk + kh) * kd..][..kd];
                let v_row = &spec.v[(tok * nv + vh) * vd..][..vd];
                let out_row = &mut out[(tok * hv + h) * vd..][..vd];
                oracle_step(
                    &mut pool,
                    slab,
                    kd,
                    vd,
                    q_row,
                    k_row,
                    v_row,
                    out_row,
                    spec.g[tok * hv + h],
                    spec.beta[tok * hv + h],
                );
            }
        }
    }
    round_all(spec.dtype, &mut out);
    (out, pool)
}

/// Expected output rows and updated pool for one decode spec.
fn oracle_decode(spec: &DecodeSpec) -> (Vec<f32>, Vec<f32>) {
    let (nq, nk, nv, kd, vd) = spec.dims();
    let hv = spec.hv();
    let batch = spec.batch();
    let slab_len = hv * vd * kd;

    let mut out = vec![0.0f32; batch * hv * vd];
    let mut pool = spec.pool_init.clone();

    for row in 0..batch {
        let slab0 = spec.slots[row] as usize * slab_len;
        for h in 0..hv {
            let slab = slab0 + h * vd * kd;
            let (qh, kh, vh) = (
                source_head(h, nq, hv),
                source_head(h, nk, hv),
                source_head(h, nv, hv),
            );
            let (alpha, beta) = decode_gates(
                spec.a[row * hv + h],
                spec.b[row * hv + h],
                spec.a_log[h],
                spec.dt_bias[h],
            );
            let q_row = &spec.q[(row * nq + qh) * kd..][..kd];
            let k_row = &spec.k[(row * nk + kh) * kd..][..kd];
            let v_row = &spec.v[(row * nv + vh) * vd..][..vd];
            let out_row = &mut out[(row * hv + h) * vd..][..vd];
            oracle_step(
                &mut pool,
                slab,
                kd,
                vd,
                q_row,
                k_row,
                v_row,
                out_row,
                alpha,
                beta,
            );
        }
    }
    round_all(spec.dtype, &mut out);
    (out, pool)
}

// ── assertions ──────────────────────────────────────────────────────────────

fn assert_close(label: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tol,
            "{label}: index {i}: kernel {g} vs oracle {w} (tol {tol})"
        );
    }
}

/// Runs a prefill spec that must be rejected, returning the error to inspect.
fn prefill_err(env: &Env, arena: &mut Arena, spec: &PrefillSpec) -> KernelError {
    match run_prefill(env, arena, spec) {
        Ok(_) => panic!("expected gated_delta_prefill to reject the call"),
        Err(e) => e,
    }
}

fn decode_err(env: &Env, arena: &mut Arena, spec: &DecodeSpec) -> KernelError {
    match run_decode(env, arena, spec) {
        Ok(_) => panic!("expected gated_delta_decode to reject the call"),
        Err(e) => e,
    }
}

// ── shapes used by the cases ────────────────────────────────────────────────

/// Grouped-query layout: 4 query heads share 2 key/value heads, so `HV = 4`.
const GQA: GatedDeltaShape = GatedDeltaShape {
    num_q_heads: 4,
    num_k_heads: 2,
    num_v_heads: 2,
    head_k_dim: 3,
    head_v_dim: 2,
};

/// Grouped-value layout: 2 query/key heads feed 4 value heads, so `HV = 4`.
const GVA: GatedDeltaShape = GatedDeltaShape {
    num_q_heads: 2,
    num_k_heads: 2,
    num_v_heads: 4,
    head_k_dim: 3,
    head_v_dim: 2,
};

// ── cases: correctness ──────────────────────────────────────────────────────

/// Two ragged sequences scanned from zero: output rows, the final state left in
/// each sequence's slot, and the slots no sequence referenced left untouched.
#[test]
fn prefill_two_ragged_sequences() -> Result<()> {
    let env = Env::new()?;
    let mut arena = Arena::new(&env.ctx);
    let spec = PrefillSpec::new(GQA, vec![0, 2, 5], vec![1, 0], 2);

    let got = run_prefill(&env, &mut arena, &spec)?;
    let (want_out, want_pool) = oracle_prefill(&spec);

    assert_eq!(got.info.variant, Some("scalar_f32"));
    assert_close("prefill out", &got.out, &want_out, TOL_F32);
    assert_close("prefill pool", &got.pool, &want_pool, TOL_F32);
    Ok(())
}

/// One sequence fed in two chunks: the second call must continue the first one's
/// pooled state, and the pair must land where a single pass over the whole
/// sequence lands. This is the chunked-prefill path an engine actually walks.
#[test]
fn prefill_chunked_continuation() -> Result<()> {
    let env = Env::new()?;
    let mut arena = Arena::new(&env.ctx);

    let whole = PrefillSpec::new(GVA, vec![0, 6], vec![0], 1);
    let whole_run = run_prefill(&env, &mut arena, &whole)?;

    // Chunk 1 seeds the pool; chunk 2 continues it in the same slot.
    let mut first = whole.clone();
    first.slice_tokens(0, 3);
    let mut second = whole.clone();
    second.slice_tokens(3, 6);
    second.use_initial_state = true;

    let pool = arena.upload(&*env.stream, &first.pool_init, DType::F32)?;
    let first_run = run_prefill_at(&env, &mut arena, &first, pool)?;
    let second_run = run_prefill_at(&env, &mut arena, &second, pool)?;

    // The second chunk's own state must have started from the first one's, not
    // from zero: compare against a run whose seed is that intermediate state.
    let mut seeded = second.clone();
    seeded.pool_init = first_run.pool.clone();
    let (_, seeded_pool) = oracle_prefill(&seeded);
    assert_close("chunk 2 state", &second_run.pool, &seeded_pool, TOL_F32);

    // And the pair must agree with scanning the whole sequence in one go.
    assert_close("chunked vs single-pass state", &second_run.pool, &whole_run.pool, TOL_F32);

    let (want_out, want_pool) = oracle_prefill(&whole);
    assert_close("single-pass out", &whole_run.out, &want_out, TOL_F32);
    assert_close("single-pass pool", &whole_run.pool, &want_pool, TOL_F32);
    Ok(())
}

/// One decode step per batch row, slots out of order, pooled state updated in
/// place — and slots no row referenced left alone.
#[test]
fn decode_updates_state_in_place() -> Result<()> {
    let env = Env::new()?;
    let mut arena = Arena::new(&env.ctx);
    let spec = DecodeSpec::new(GVA, vec![2, 0, 1], 3);

    let got = run_decode(&env, &mut arena, &spec)?;
    let (want_out, want_pool) = oracle_decode(&spec);

    assert_eq!(got.info.variant, Some("scalar_f32"));
    assert_close("decode out", &got.out, &want_out, TOL_F32);
    assert_close("decode pool", &got.pool, &want_pool, TOL_F32);
    Ok(())
}

/// The two entry points must describe one recurrence: prefill a sequence's first
/// tokens, then advance the rest through decode, and the pooled state must land
/// where a single prefill pass over the whole sequence lands. The decode rows'
/// outputs must be the same rows the single pass would have emitted.
#[test]
fn prefill_then_decode_matches_single_pass() -> Result<()> {
    const TOTAL: usize = 6;
    const PREFILLED: usize = 3;

    let env = Env::new()?;
    let mut arena = Arena::new(&env.ctx);

    let whole = PrefillSpec::new(GVA, vec![0, TOTAL as i32], vec![0], 1);
    let whole_run = run_prefill(&env, &mut arena, &whole)?;
    let (whole_out, _) = oracle_prefill(&whole);
    let hv = whole.hv();

    // Prefill the head of the sequence, leaving its state in the slot.
    let mut head = whole.clone();
    head.slice_tokens(0, PREFILLED);
    let pool = arena.upload(&*env.stream, &head.pool_init, DType::F32)?;
    run_prefill_at(&env, &mut arena, &head, pool)?;

    // Advance the tail one token at a time, in the same slot. The raw
    // projections come from the same `GateSource` the prefill spec derived its
    // α/β from, which is what makes the two paths comparable at all.
    let gates = GateSource::new(TOTAL, hv);
    let (nq, nk, nv, kd, vd) = whole.dims();
    for step in 0..(TOTAL - PREFILLED) {
        let tok = PREFILLED + step;
        let mut spec = DecodeSpec::new(GVA, vec![0], 1);
        spec.q = whole.q[tok * nq * kd..(tok + 1) * nq * kd].to_vec();
        spec.k = whole.k[tok * nk * kd..(tok + 1) * nk * kd].to_vec();
        spec.v = whole.v[tok * nv * vd..(tok + 1) * nv * vd].to_vec();
        spec.a = gates.a[tok * hv..(tok + 1) * hv].to_vec();
        spec.b = gates.b[tok * hv..(tok + 1) * hv].to_vec();
        spec.a_log = gates.a_log.clone();
        spec.dt_bias = gates.dt_bias.clone();

        let got = run_decode_at(&env, &mut arena, &spec, pool)?;
        let want_row = &whole_out[tok * hv * vd..(tok + 1) * hv * vd];
        assert_close(&format!("decode step {step} out"), &got.out, want_row, TOL_F32);
        if step + 1 == TOTAL - PREFILLED {
            assert_close("decode tail state", &got.pool, &whole_run.pool, TOL_F32);
        }
    }
    Ok(())
}

/// Every registered dtype dispatches to its own variant and agrees with the
/// oracle on both entry points. Asserting the variant name also catches a
/// dispatch key wired to the wrong field.
#[test]
fn dtype_variants_match_oracle() -> Result<()> {
    let env = Env::new()?;
    for dtype in DTYPES {
        let mut arena = Arena::new(&env.ctx);
        let tol = tol_of(dtype);

        let spec = PrefillSpec::new(GQA, vec![0, 2, 5], vec![1, 0], 2).rounded(dtype);
        let got = run_prefill(&env, &mut arena, &spec)?;
        let (want_out, want_pool) = oracle_prefill(&spec);
        assert_eq!(got.info.variant, Some(variant_of(dtype)), "prefill {dtype:?}");
        assert_close(&format!("prefill out {dtype:?}"), &got.out, &want_out, tol);
        assert_close(&format!("prefill pool {dtype:?}"), &got.pool, &want_pool, tol);

        let spec = DecodeSpec::new(GVA, vec![0, 1], 2).rounded(dtype);
        let got = run_decode(&env, &mut arena, &spec)?;
        let (want_out, want_pool) = oracle_decode(&spec);
        assert_eq!(got.info.variant, Some(variant_of(dtype)), "decode {dtype:?}");
        assert_close(&format!("decode out {dtype:?}"), &got.out, &want_out, tol);
        assert_close(&format!("decode pool {dtype:?}"), &got.pool, &want_pool, tol);
    }
    Ok(())
}

/// Capability reporting and the implementation must agree: the group is claimed,
/// it demands contiguous operands, and every entry point of a claimed group
/// actually runs. Claiming a group we cannot run turns a start-up configuration
/// error into a mid-inference failure.
#[test]
fn capabilities_and_entry_points_agree() -> Result<()> {
    let env = Env::new()?;
    let caps = env.ctx.capabilities();

    assert!(
        caps.op_groups.contains(&OpGroup::LinearAttention),
        "the backend implements the group and must say so: {:?}",
        caps.op_groups
    );
    assert!(
        caps.layout_requirements
            .contains(&(OpGroup::LinearAttention, LayoutRequirement::Contiguous)),
        "the group's operands are contiguous-only: {:?}",
        caps.layout_requirements
    );

    // Both entry points must run rather than report `Unsupported`.
    let mut arena = Arena::new(&env.ctx);
    let prefill = PrefillSpec::new(GQA, vec![0, 2], vec![0], 1);
    run_prefill(&env, &mut arena, &prefill).expect("prefill entry point must run");
    let decode = DecodeSpec::new(GVA, vec![0], 1);
    run_decode(&env, &mut arena, &decode).expect("decode entry point must run");
    Ok(())
}

/// Degenerate batches are legal, not panics: an empty sequence inside a batch,
/// and a decode batch of zero rows.
#[test]
fn degenerate_batches_do_not_panic() -> Result<()> {
    let env = Env::new()?;
    let mut arena = Arena::new(&env.ctx);

    // Sequence 0 covers no tokens; sequence 1 covers both rows.
    let spec = PrefillSpec::new(GQA, vec![0, 0, 2], vec![1, 0], 2);
    let got = run_prefill(&env, &mut arena, &spec)?;
    let (want_out, _) = oracle_prefill(&spec);
    assert_close("empty-sequence out", &got.out, &want_out, TOL_F32);
    // The empty sequence's own slot is deliberately not asserted: whether an
    // empty sequence still resets the slot it names is not part of the contract.

    let spec = DecodeSpec::new(GVA, Vec::new(), 1);
    let got = run_decode(&env, &mut arena, &spec)?;
    assert!(got.out.is_empty());
    assert_close(
        "empty-batch pool",
        &got.pool,
        &spec.pool_init,
        TOL_F32,
    );
    Ok(())
}

// ── cases: rejected calls ───────────────────────────────────────────────────

/// Operands must share the executing device.
#[test]
fn rejects_device_mismatch() -> Result<()> {
    let env = Env::new()?;
    let mut arena = Arena::new(&env.ctx);
    let mut spec = PrefillSpec::new(GQA, vec![0, 2], vec![0], 1);
    spec.perturb.q_device = Some(DeviceId {
        kind: DeviceKind::Cpu,
        index: 1,
    });

    let err = prefill_err(&env, &mut arena, &spec);
    assert!(
        matches!(err, KernelError::DeviceMismatch { actual, .. } if actual.index == 1),
        "{err:?}"
    );
    Ok(())
}

/// This backend declares itself contiguous-only, and must reject a strided
/// operand rather than read it as if it were packed.
#[test]
fn rejects_strided_operand() -> Result<()> {
    let env = Env::new()?;
    let mut arena = Arena::new(&env.ctx);
    let mut spec = PrefillSpec::new(GQA, vec![0, 2], vec![0], 1);
    spec.perturb.q_layout = Some(Layout::Strided(Strides {
        rank: 3,
        strides: [6, 3, 1, 0, 0, 0, 0, 0],
    }));

    let err = prefill_err(&env, &mut arena, &spec);
    assert!(
        matches!(err, KernelError::UnsupportedConfig { ref detail, .. } if detail.contains("contiguous")),
        "{err:?}"
    );
    Ok(())
}

/// `q`/`k`/`v`/`out` share one dtype; the first operand sets the expectation.
#[test]
fn rejects_mixed_operand_dtypes() -> Result<()> {
    let env = Env::new()?;
    let mut arena = Arena::new(&env.ctx);
    let mut spec = PrefillSpec::new(GQA, vec![0, 2], vec![0], 1);
    spec.perturb.v_dtype = Some(DType::F16);

    let err = prefill_err(&env, &mut arena, &spec);
    assert!(
        matches!(
            err,
            KernelError::DTypeMismatch {
                expected: DType::F32,
                actual: DType::F16,
                ..
            }
        ),
        "{err:?}"
    );
    Ok(())
}

/// The gates and the state pool are f32 by contract, and that must be checked
/// directly — the operand-list check only establishes that they agree with each
/// other, so a uniformly f16 gate set has to be caught by the f32 check itself.
#[test]
fn rejects_non_f32_gates_and_pool() -> Result<()> {
    let env = Env::new()?;
    let mut arena = Arena::new(&env.ctx);

    let mut spec = PrefillSpec::new(GQA, vec![0, 2], vec![0], 1);
    spec.perturb.g_dtype = Some(DType::F16);
    spec.perturb.beta_dtype = Some(DType::F16);
    spec.perturb.pool_dtype = Some(DType::F16);
    let err = prefill_err(&env, &mut arena, &spec);
    assert!(
        matches!(
            err,
            KernelError::DTypeMismatch {
                expected: DType::F32,
                actual: DType::F16,
                ..
            }
        ),
        "prefill gates: {err:?}"
    );

    let mut spec = DecodeSpec::new(GVA, vec![0], 1);
    spec.perturb.a_dtype = Some(DType::F16);
    spec.perturb.b_dtype = Some(DType::F16);
    spec.perturb.a_log_dtype = Some(DType::F16);
    spec.perturb.dt_bias_dtype = Some(DType::F16);
    spec.perturb.pool_dtype = Some(DType::F16);
    let err = decode_err(&env, &mut arena, &spec);
    assert!(
        matches!(
            err,
            KernelError::DTypeMismatch {
                expected: DType::F32,
                actual: DType::F16,
                ..
            }
        ),
        "decode gates: {err:?}"
    );
    Ok(())
}

/// A dtype the backend registers no variant for is an unsupported
/// *configuration*, not an unsupported operation: the group is implemented, this
/// instantiation of it is not.
#[test]
fn rejects_unsupported_dtype() -> Result<()> {
    let env = Env::new()?;
    let mut arena = Arena::new(&env.ctx);

    let mut spec = PrefillSpec::new(GQA, vec![0, 2], vec![0], 1);
    spec.dtype = DType::F64;
    let err = prefill_err(&env, &mut arena, &spec);
    assert!(
        matches!(err, KernelError::UnsupportedConfig { op, .. } if op == "gated_delta_prefill"),
        "{err:?}"
    );

    let mut spec = DecodeSpec::new(GVA, vec![0], 1);
    spec.dtype = DType::F64;
    let err = decode_err(&env, &mut arena, &spec);
    assert!(
        matches!(err, KernelError::UnsupportedConfig { op, .. } if op == "gated_delta_decode"),
        "{err:?}"
    );
    Ok(())
}

/// Operand shapes are checked against the declared batch, and the diagnostic
/// names the offending operand.
#[test]
fn rejects_shape_mismatches() -> Result<()> {
    let env = Env::new()?;
    let mut arena = Arena::new(&env.ctx);

    let mut spec = PrefillSpec::new(GQA, vec![0, 2], vec![0], 1);
    spec.perturb.q_shape = Some(shape_of(&[3, 4, 3]));
    let err = prefill_err(&env, &mut arena, &spec);
    assert!(
        matches!(err, KernelError::ShapeMismatch { ref expected, .. } if expected.contains("q ")),
        "{err:?}"
    );

    let mut spec = PrefillSpec::new(GQA, vec![0, 2], vec![0], 1);
    spec.perturb.beta_shape = Some(shape_of(&[2, 3]));
    let err = prefill_err(&env, &mut arena, &spec);
    assert!(
        matches!(err, KernelError::ShapeMismatch { ref expected, .. } if expected.contains("beta")),
        "{err:?}"
    );

    let mut spec = PrefillSpec::new(GQA, vec![0, 2], vec![0], 1);
    spec.perturb.pool_shape = Some(shape_of(&[1, 4, 2, 4]));
    let err = prefill_err(&env, &mut arena, &spec);
    assert!(
        matches!(err, KernelError::ShapeMismatch { ref expected, .. } if expected.contains("state")),
        "{err:?}"
    );

    let mut spec = DecodeSpec::new(GVA, vec![0], 1);
    spec.perturb.q_shape = Some(shape_of(&[2, 2, 3]));
    let err = decode_err(&env, &mut arena, &spec);
    assert!(matches!(err, KernelError::ShapeMismatch { op, .. } if op == "gated_delta_decode"), "{err:?}");
    Ok(())
}

/// Every head count must be nonzero and divide `HV`, since each state head maps
/// to a source head by integer division.
#[test]
fn rejects_bad_head_grouping() -> Result<()> {
    let env = Env::new()?;
    let mut arena = Arena::new(&env.ctx);

    // 3 does not divide HV = 4, so the query heads cannot be broadcast.
    let bad = GatedDeltaShape {
        num_q_heads: 3,
        ..GVA
    };
    let spec = PrefillSpec::new(bad, vec![0, 2], vec![0], 1);
    let err = prefill_err(&env, &mut arena, &spec);
    assert!(
        matches!(err, KernelError::InvalidArgument { ref detail, .. } if detail.contains("num_q_heads=3")),
        "{err:?}"
    );

    let bad = GatedDeltaShape {
        num_q_heads: 0,
        ..GQA
    };
    let spec = PrefillSpec::new(bad, vec![0, 2], vec![0], 1);
    let err = prefill_err(&env, &mut arena, &spec);
    assert!(
        matches!(err, KernelError::InvalidArgument { .. }),
        "{err:?}"
    );

    let bad = GatedDeltaShape {
        num_v_heads: 3,
        ..GVA
    };
    let spec = DecodeSpec::new(bad, vec![0], 1);
    let err = decode_err(&env, &mut arena, &spec);
    assert!(
        matches!(err, KernelError::InvalidArgument { op, .. } if op == "gated_delta_decode"),
        "{err:?}"
    );
    Ok(())
}

/// The sequence boundaries index the token rows directly, so a malformed array is
/// an out-of-bounds scan, not a wrong answer. Each violation must be rejected.
#[test]
fn rejects_bad_cu_seqlens() -> Result<()> {
    let env = Env::new()?;
    let mut arena = Arena::new(&env.ctx);

    // Length must be num_sequences + 1.
    let mut spec = PrefillSpec::new(GQA, vec![0, 2, 5], vec![0, 1], 2);
    spec.num_sequences = Some(3);
    let err = prefill_err(&env, &mut arena, &spec);
    assert!(
        matches!(err, KernelError::InvalidArgument { ref detail, .. } if detail.contains("cu_seqlens_host len")),
        "{err:?}"
    );

    // Must start at 0.
    let spec = PrefillSpec::new(GQA, vec![1, 3, 5], vec![0, 1], 2);
    let err = prefill_err(&env, &mut arena, &spec);
    assert!(
        matches!(err, KernelError::InvalidArgument { ref detail, .. } if detail.contains("start at 0")),
        "{err:?}"
    );

    // Must end at total_tokens.
    let mut spec = PrefillSpec::new(GQA, vec![0, 3, 5], vec![0, 1], 2);
    spec.total_tokens = Some(4);
    let err = prefill_err(&env, &mut arena, &spec);
    assert!(
        matches!(err, KernelError::InvalidArgument { ref detail, .. } if detail.contains("end at total_tokens")),
        "{err:?}"
    );

    // Must be non-decreasing.
    let mut spec = PrefillSpec::new(GQA, vec![0, 3, 2], vec![0], 1);
    let err = prefill_err(&env, &mut arena, &spec);
    assert!(
        matches!(err, KernelError::InvalidArgument { ref detail, .. } if detail.contains("non-decreasing")),
        "{err:?}"
    );
    Ok(())
}

/// Slot indices select the pool slab, so a negative or oversized index is an
/// out-of-bounds access. Lengths must match the sequences / rows naming them.
#[test]
fn rejects_bad_state_indices() -> Result<()> {
    let env = Env::new()?;
    let mut arena = Arena::new(&env.ctx);

    // Negative slot.
    let spec = PrefillSpec::new(GQA, vec![0, 2, 5], vec![-1, 0], 2);
    let err = prefill_err(&env, &mut arena, &spec);
    assert!(
        matches!(err, KernelError::InvalidArgument { ref detail, .. } if detail.contains("out of range")),
        "{err:?}"
    );

    // Slot past the pool.
    let spec = PrefillSpec::new(GQA, vec![0, 2, 5], vec![2, 0], 2);
    let err = prefill_err(&env, &mut arena, &spec);
    assert!(
        matches!(err, KernelError::InvalidArgument { ref detail, .. } if detail.contains("out of range")),
        "{err:?}"
    );

    // One slot per sequence, exactly.
    let mut spec = PrefillSpec::new(GQA, vec![0, 2, 5], vec![0, 1], 2);
    spec.perturb.slots_host = Some(vec![0]);
    let err = prefill_err(&env, &mut arena, &spec);
    assert!(
        matches!(err, KernelError::InvalidArgument { ref detail, .. } if detail.contains("state_indices_host len")),
        "{err:?}"
    );

    // One slot per decode row, exactly.
    let mut spec = DecodeSpec::new(GVA, vec![0, 1], 2);
    spec.perturb.slots_host = Some(vec![0]);
    let err = decode_err(&env, &mut arena, &spec);
    assert!(
        matches!(err, KernelError::InvalidArgument { ref detail, .. } if detail.contains("state_indices_host len")),
        "{err:?}"
    );

    // Negative decode slot.
    let spec = DecodeSpec::new(GVA, vec![0, -3], 2);
    let err = decode_err(&env, &mut arena, &spec);
    assert!(
        matches!(err, KernelError::InvalidArgument { op, .. } if op == "gated_delta_decode"),
        "{err:?}"
    );
    Ok(())
}

// ── cases: tracing ──────────────────────────────────────────────────────────

/// Keeps every reported line, so a case can assert on what the trace carried.
#[derive(Default)]
struct Recorder(Mutex<Vec<String>>);

impl OpTrace for Recorder {
    fn on_launch(&self, call: &OpCall<'_>) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(call.to_string());
    }
}

/// Removes the process-wide hook even when an assertion unwinds.
struct TraceGuard;

impl Drop for TraceGuard {
    fn drop(&mut self) {
        trace::clear();
    }
}

/// Both entry points report the op name, every operand's shape and the selected
/// variant. Asserted by containment, not by exact sequence: the hook is
/// process-wide and `cargo test` runs this file's other cases on parallel
/// threads, so their launches land in the same recorder.
#[test]
fn trace_reports_both_ops() -> Result<()> {
    let env = Env::new()?;
    let mut arena = Arena::new(&env.ctx);

    let recorder = Arc::new(Recorder::default());
    trace::set(Arc::clone(&recorder) as Arc<dyn OpTrace>);
    let _guard = TraceGuard;

    let spec = PrefillSpec::new(GQA, vec![0, 2, 5], vec![1, 0], 2);
    run_prefill(&env, &mut arena, &spec)?;
    let spec = DecodeSpec::new(GVA, vec![0, 1], 2);
    run_decode(&env, &mut arena, &spec)?;

    let lines = recorder.0.lock().unwrap_or_else(PoisonError::into_inner).clone();
    // The hook is process-wide, so sibling cases' launches land in this recorder
    // too, and `q` alone does not identify a launch: a 1-sequence and a
    // 2-sequence decode both trace `q=F32[2,2,3]` and differ only in `v`/`a`/
    // `state`. So each search keys on an operand that distinguishes this case's
    // batch from every other case's, not merely on the shared prefix — otherwise
    // the assertions below run against whichever sibling the scheduler happened
    // to interleave.
    let prefill = lines
        .iter()
        .find(|l| {
            l.starts_with("gated_delta_prefill cpu:0 q=F32[5,4,3]")
                && l.contains("state=F32[2,4,2,3]")
        })
        .unwrap_or_else(|| panic!("no prefill trace line in {lines:?}"));
    assert!(prefill.starts_with("gated_delta_prefill cpu:0 q=F32[5,4,3]"), "{prefill}");
    assert!(prefill.contains("g=F32[5,4]"), "{prefill}");
    assert!(prefill.contains("out=F32[5,4,2]"), "{prefill}");
    assert!(prefill.ends_with("variant=scalar_f32"), "{prefill}");

    let decode = lines
        .iter()
        .find(|l| {
            l.starts_with("gated_delta_decode cpu:0 q=F32[2,2,3]")
                && l.contains("v=F32[2,4,2]")
        })
        .unwrap_or_else(|| panic!("no decode trace line in {lines:?}"));
    assert!(decode.starts_with("gated_delta_decode cpu:0 q=F32[2,2,3]"), "{decode}");
    assert!(decode.contains("a=F32[2,4]"), "{decode}");
    assert!(decode.contains("a_log=F32[4]"), "{decode}");
    assert!(decode.ends_with("variant=scalar_f32"), "{decode}");
    Ok(())
}

// ── cases: CUDA equivalence ─────────────────────────────────────────────────
//
// The CUDA decode kernel against the CPU reference, driven through the same
// chain (`Executor` -> `Kernels` -> op) with the operands generated once and
// uploaded to each backend. The only thing that differs between the two runs is
// the implementation, which is the whole of the claim being tested — a separate
// GPU-side oracle would instead be testing a third implementation against the
// first two.
//
// Gated on `native-kernels`, since it needs both a GPU host and the
// nvcc-compiled archive: run `cargo test --features native-kernels` on a Hopper
// box. Without the feature the module is empty, so a plain `--workspace` run
// compiles it away.
//
// Every equivalence case gives each sequence (prefill) or batch row (decode) its
// own slot. That is what the engine does — a slot is bound to a request for its
// lifetime — and it is also what the kernels require; see
// `decode_rejects_a_slot_used_by_two_rows` and its prefill twin.
#[cfg(feature = "native-kernels")]
mod cuda_equivalence {
    use super::*;
    use hal_api_cuda::CudaPlugin;

    /// Largest absolute difference between two equal-length result vectors.
    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    /// Runs one decode spec on both backends and asserts they agree to `tol`.
    ///
    /// The pool is compared alongside the output rows: decode's contract is
    /// that it updates the pooled state in place, so an implementation that got
    /// the outputs right while leaving the state stale would still be wrong for
    /// the next token.
    fn check_decode(spec: &DecodeSpec, tol: f32) {
        let cpu = Env::new().expect("cpu backend");
        let gpu = Env::with(CudaPlugin).expect("cuda backend");
        let mut cpu_arena = Arena::new(&cpu.ctx);
        let mut gpu_arena = Arena::new(&gpu.ctx);

        let want = run_decode(&cpu, &mut cpu_arena, spec).expect("cpu decode");
        let got = run_decode(&gpu, &mut gpu_arena, spec).expect("cuda decode");

        let (d_out, d_pool) = (max_diff(&want.out, &got.out), max_diff(&want.pool, &got.pool));
        assert!(
            d_out <= tol && d_pool <= tol,
            "cuda decode diverges from the cpu oracle at {:?}: max|d out| = {d_out:e}, \
             max|d state| = {d_pool:e}, tol = {tol:e}",
            spec.dtype,
        );
    }

    /// The grouped-value layout, where one query/key head feeds four state heads.
    #[test]
    fn decode_matches_cpu_gva() {
        for dtype in DTYPES {
            check_decode(&DecodeSpec::new(GVA, vec![2, 0, 1], 3).rounded(dtype), tol_of(dtype));
        }
    }

    /// The grouped-query layout, where four query heads share one state head.
    #[test]
    fn decode_matches_cpu_gqa() {
        for dtype in DTYPES {
            check_decode(&DecodeSpec::new(GQA, vec![1, 0, 3, 2], 4).rounded(dtype), tol_of(dtype));
        }
    }

    /// A batch that names one pool slot twice is refused rather than raced on.
    ///
    /// The kernel gives one CTA per `(row, head)` slab and updates it in place,
    /// so two rows sharing a slot would have two CTAs writing the same state
    /// with no ordering between them. The CPU reference, walking rows one at a
    /// time, would instead produce an order-dependent answer — so this is a
    /// batch the entry point cannot honour, not one backend being stricter.
    /// Exercised here because it is the one rejection that is *not* shared with
    /// the CPU backend's validation.
    #[test]
    fn decode_rejects_a_slot_used_by_two_rows() {
        let env = Env::with(CudaPlugin).expect("cuda backend");
        let mut arena = Arena::new(&env.ctx);
        let spec = DecodeSpec::new(GVA, vec![0, 1, 0], 2);
        let err = decode_err(&env, &mut arena, &spec);
        assert!(
            matches!(err, KernelError::InvalidArgument { ref detail, .. }
                if detail.contains("more than one batch row")),
            "{err:?}"
        );
    }

    /// The target model's head geometry (`K = V = 128`), so the kernel is
    /// exercised at the extents it exists for rather than only at toy ones —
    /// those are what make the per-thread `k` loop and the shared-memory staging
    /// of `q`/`k` load-bearing.
    #[test]
    fn decode_matches_cpu_at_full_head_dim() {
        let wide = GatedDeltaShape {
            num_q_heads: 8,
            num_k_heads: 2,
            num_v_heads: 2,
            head_k_dim: 128,
            head_v_dim: 128,
        };
        check_decode(&DecodeSpec::new(wide, vec![0, 1, 2], 4), TOL_F32);
    }

    /// Runs one prefill spec on both backends and asserts they agree to `tol`.
    ///
    /// Both halves of prefill's contract are compared: the output row it emits
    /// for every token, and the final state it leaves in the pool. The second is
    /// what a following decode reads, so agreeing on the rows alone would still
    /// leave a prompt whose generation starts out wrong.
    fn check_prefill(spec: &PrefillSpec, tol: f32) {
        let cpu = Env::new().expect("cpu backend");
        let gpu = Env::with(CudaPlugin).expect("cuda backend");
        let mut cpu_arena = Arena::new(&cpu.ctx);
        let mut gpu_arena = Arena::new(&gpu.ctx);

        let want = run_prefill(&cpu, &mut cpu_arena, spec).expect("cpu prefill");
        let got = run_prefill(&gpu, &mut gpu_arena, spec).expect("cuda prefill");

        let (d_out, d_pool) = (max_diff(&want.out, &got.out), max_diff(&want.pool, &got.pool));
        assert!(
            d_out <= tol && d_pool <= tol,
            "cuda prefill diverges from the cpu oracle at {:?}: max|d out| = {d_out:e}, \
             max|d state| = {d_pool:e}, tol = {tol:e}",
            spec.dtype,
        );
    }

    /// Two ragged sequences scanned from zero — the ordinary prompt path, and the
    /// one where the per-sequence boundaries the kernel walks are load-bearing.
    #[test]
    fn prefill_matches_cpu_two_ragged_sequences() {
        for dtype in DTYPES {
            let spec = PrefillSpec::new(GQA, vec![0, 2, 5], vec![1, 0], 2).rounded(dtype);
            check_prefill(&spec, tol_of(dtype));
        }
    }

    /// A scan seeded from the slot's existing state: the chunked-continuation
    /// path, where a prompt too long for one launch is split and each launch
    /// picks up the state the previous one left. This is the one place the kernel
    /// branches, so it is the one place a from-zero case cannot reach.
    #[test]
    fn prefill_matches_cpu_seeded_continuation() {
        for dtype in DTYPES {
            let mut spec = PrefillSpec::new(GQA, vec![0, 2, 5], vec![1, 0], 2).rounded(dtype);
            spec.use_initial_state = true;
            check_prefill(&spec, tol_of(dtype));
        }
    }

    /// The target model's head geometry, for the same reason the decode case uses
    /// it: `K = V = 128` is what makes the per-token shared-memory staging and
    /// the per-thread `k` loop load-bearing.
    #[test]
    fn prefill_matches_cpu_at_full_head_dim() {
        let wide = GatedDeltaShape {
            num_q_heads: 8,
            num_k_heads: 2,
            num_v_heads: 2,
            head_k_dim: 128,
            head_v_dim: 128,
        };
        check_prefill(&PrefillSpec::new(wide, vec![0, 4, 9], vec![0, 1], 2), TOL_F32);
    }

    /// The one-slot-per-row rule covers prefill too: each sequence's scan owns its
    /// slab for the whole launch, so two sequences sharing one would race exactly
    /// as two decode rows would.
    #[test]
    fn prefill_rejects_a_slot_used_by_two_sequences() {
        let env = Env::with(CudaPlugin).expect("cuda backend");
        let mut arena = Arena::new(&env.ctx);
        let spec = PrefillSpec::new(GQA, vec![0, 2, 5], vec![0, 0], 2);
        let err = prefill_err(&env, &mut arena, &spec);
        assert!(
            matches!(err, KernelError::InvalidArgument { ref detail, .. }
                if detail.contains("more than one")),
            "{err:?}"
        );
    }
}
