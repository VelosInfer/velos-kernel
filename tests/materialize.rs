//! Centralized operator test for `materialize`, comparing backends.
//!
//! Drives the strided→contiguous repack through the public call chain the
//! engine uses ([`hal_api::Executor`] → `Kernels` → the backend op), staging
//! every operand through `Device` memory exactly as a real launch does. Lives
//! at the workspace root (`tests/`) so every operator's tests sit together.
//!
//! Unlike the arithmetic ops, `materialize` only *moves* elements — so this
//! file makes an independent numeric claim on **every** host: the CPU reference
//! output must equal a plain host-computed row-major gather, bit for bit (bf16
//! values are moved, never recomputed). With the `velos_kernels` feature (which
//! links our hand-written `velos_materialize`) and a visible GPU the **CUDA
//! backend** runs the same operands and must match the CPU output exactly.

use std::marker::PhantomData;
use std::sync::Arc;

use half::bf16;
use hal_api::Executor;
use hal_api::backend::{DeviceContext, KernelBackend};
use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::memory::{Allocation, DeviceAllocator, MemoryKind};
use hal_api::shape::{DimRange, Layout, MAX_RANK, Shape, Strides};
use hal_api::stream::Stream;
use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};
use hal_api_cpu::CpuBackend;

/// Deterministic pseudo-random value in roughly [-0.5, 0.5] from an integer
/// seed — reproducible operands without a data file.
fn sample(seed: usize) -> f32 {
    let mut x = (seed as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    ((x & 0xFFFF) as f32 / 65535.0) - 0.5
}

/// A bf16 `TensorDesc` over `dims` with the given `layout`.
fn desc(dims: &[usize], layout: Layout) -> TensorDesc {
    let mut shape = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
    shape.dims[..dims.len()].copy_from_slice(dims);
    TensorDesc { dtype: DType::Bf16, shape, layout }
}

/// A `Layout::Strided` carrying explicit element `strides` (one per axis).
fn strided(dims: &[usize], strides: &[isize]) -> Layout {
    let mut s = [0isize; MAX_RANK];
    s[..strides.len()].copy_from_slice(strides);
    Layout::Strided(Strides { rank: dims.len() as u8, strides: s })
}

/// Owns every allocation for one run and frees them together on drop, so a
/// failing assertion still releases device + pinned memory.
struct Arena<'a> {
    allocator: &'a dyn DeviceAllocator,
    live: Vec<Allocation>,
}

impl<'a> Arena<'a> {
    fn new(ctx: &'a dyn DeviceContext) -> Self {
        Self { allocator: ctx.allocator(), live: Vec::new() }
    }

    fn alloc(&mut self, bytes: usize, kind: MemoryKind) -> Result<DevicePtr> {
        let a = self.allocator.allocate(bytes.max(1), 256, kind)?;
        let ptr = a.ptr;
        self.live.push(a);
        Ok(ptr)
    }

    /// Stages `data` (cast to bf16) into pinned host memory and copies it up to a
    /// fresh `Device` buffer on `stream`. Staging stays alive until the caller
    /// synchronises, as the async copy requires.
    fn upload_bf16(&mut self, stream: &dyn Stream, data: &[f32]) -> Result<DevicePtr> {
        let bytes = data.len() * size_of::<bf16>();
        let stage = self.alloc(bytes, MemoryKind::HostPinned)?;
        // SAFETY: just-allocated pinned buffer of exactly `data.len()` bf16s.
        unsafe {
            let dst = stage.base as *mut bf16;
            for (i, &v) in data.iter().enumerate() {
                *dst.add(i) = bf16::from_f32(v);
            }
        }
        let dev = self.alloc(bytes, MemoryKind::Device)?;
        stream.copy_h2d(dev, stage, bytes)?;
        Ok(dev)
    }

    fn device_bf16(&mut self, n: usize) -> Result<DevicePtr> {
        self.alloc(n * size_of::<bf16>(), MemoryKind::Device)
    }

    fn pinned_bf16(&mut self, n: usize) -> Result<DevicePtr> {
        self.alloc(n * size_of::<bf16>(), MemoryKind::HostPinned)
    }
}

impl Drop for Arena<'_> {
    fn drop(&mut self) {
        for a in self.live.drain(..) {
            // SAFETY: each `a` came from this allocator; the caller synchronises
            // the stream before the arena drops, so no launch still reads it.
            unsafe {
                let _ = self.allocator.deallocate(a);
            }
        }
    }
}

/// Reads `n` bf16 values back from a (pinned, host-addressable) pointer.
fn read_bf16(ptr: DevicePtr, n: usize) -> Vec<f32> {
    // SAFETY: `ptr` is a pinned host buffer of at least `n` bf16s, and the
    // stream has been synchronised so the kernel's writes are visible.
    unsafe {
        let src = ptr.base as *const bf16;
        (0..n).map(|i| (*src.add(i)).to_f32()).collect()
    }
}

/// Independent host oracle: the row-major gather `materialize` must produce.
/// For each output position (linear over `dims`, innermost fastest), reads
/// `storage[Σ idx[d]·strides[d]]` — the bf16-rounded storage value.
fn gather(storage: &[f32], dims: &[usize], strides: &[isize]) -> Vec<f32> {
    let n: usize = dims.iter().product();
    let rank = dims.len();
    let mut out = vec![0f32; n];
    for (o, slot) in out.iter_mut().enumerate() {
        let mut rem = o;
        let mut off: isize = 0;
        for d in (0..rank).rev() {
            off += (rem % dims[d]) as isize * strides[d];
            rem /= dims[d];
        }
        *slot = storage[off as usize];
    }
    out
}

/// Materializes the strided view `(src_dims, src_strides)` over the dense
/// `storage` on `ctx`, returning the packed output as f32. Backend-agnostic:
/// the CPU reference uses heap "device" memory, the CUDA backend real device
/// memory and DMA.
fn execute(
    ctx: &Arc<dyn DeviceContext>,
    storage: &[f32],
    src_dims: &[usize],
    src_strides: &[isize],
) -> Result<Vec<f32>> {
    let device = ctx.device();
    let n: usize = src_dims.iter().product();

    let stream = Arc::clone(ctx.default_stream());
    let exec = Executor::new(Arc::clone(ctx), Arc::clone(&stream));

    let mut arena = Arena::new(&**ctx);
    let src_ptr = arena.upload_bf16(&*stream, storage)?;
    let out_ptr = arena.device_bf16(n)?;

    exec.materialize(
        TensorMut { ptr: out_ptr, desc: desc(src_dims, Layout::Contiguous), device, lifetime: PhantomData },
        TensorRef { ptr: src_ptr, desc: desc(src_dims, strided(src_dims, src_strides)), device, lifetime: PhantomData },
    )?;

    let out_host = arena.pinned_bf16(n)?;
    stream.copy_d2h(out_host, out_ptr, n * size_of::<bf16>())?;
    stream.synchronize()?;
    Ok(read_bf16(out_host, n))
}

/// Runs one strided view: the CPU reference must match the host gather exactly,
/// and — under `velos_kernels` with a visible GPU — the CUDA backend must match
/// the CPU output exactly (both moves are bit-for-bit, no arithmetic).
fn run_case(name: &str, storage_len: usize, src_dims: &[usize], src_strides: &[isize]) -> Result<()> {
    let round = |x: f32| bf16::from_f32(x).to_f32();
    let storage: Vec<f32> = (0..storage_len).map(|i| round(sample(i))).collect();
    let want = gather(&storage, src_dims, src_strides);

    let cpu = CpuBackend;
    let device = *cpu.devices()?.first().expect("cpu backend always has a device");
    let cpu_ctx = cpu.open(device)?;
    let cpu_out = execute(&cpu_ctx, &storage, src_dims, src_strides)?;
    assert_eq!(cpu_out, want, "[cpu:{name}] materialize != host gather");
    eprintln!("[cpu:{name}] ok — {} elements match the host gather", want.len());

    #[cfg(feature = "velos_kernels")]
    {
        use hal_api_cuda::CudaBackend;
        let backend = CudaBackend;
        if let Some(&device) = backend.devices()?.first() {
            let cuda_ctx = backend.open(device)?;
            let cuda_out = execute(&cuda_ctx, &storage, src_dims, src_strides)?;
            assert_eq!(cuda_out, cpu_out, "[cuda-vs-cpu:{name}] mismatch");
            eprintln!("[cuda:{name}] ok — matches cpu bit-for-bit");
        } else {
            eprintln!("[cuda:{name}] no CUDA device visible — skipping");
        }
    }
    Ok(())
}

/// Fast path: a `[rows, hidden]` window over a wider `[rows, wide]` buffer
/// (innermost stride 1) — a slice of a padded row.
#[test]
fn materialize_strided_rows() -> Result<()> {
    // storage [4, 8]; view [4, 5] strides [8, 1]
    run_case("strided_rows", 4 * 8, &[4, 5], &[8, 1])
}

/// Rank-3 fused-QKV: the Q slab `[tokens, n_q, head_dim]` of a wider
/// `[tokens, total_dim]` projection, strides `[total_dim, head_dim, 1]`.
#[test]
fn materialize_rank3_qkv() -> Result<()> {
    // storage [3, 20]; view [3, 2, 4] strides [20, 4, 1]
    run_case("rank3_qkv", 3 * 20, &[3, 2, 4], &[20, 4, 1])
}

/// The 16-byte vector path and the shapes that must stay off it. Model-sized rows
/// (a `[tokens, heads, 128]` window over a wider projection, and a plain `[n]` run)
/// take the vector path; an inner extent that is not a whole vector, and a row
/// stride that is not a multiple of one, fall back to the per-element kernel.
#[test]
fn materialize_vector_path_and_fallbacks() -> Result<()> {
    // Vector path: [37, 16, 128] over [37, 12288], strides [12288, 128, 1].
    run_case("vec_rank3", 37 * 12288, &[37, 16, 128], &[12288, 128, 1])?;
    // Vector path: a one-axis run, n a multiple of 8.
    run_case("vec_rank1", 1000, &[1000], &[1])?;
    // Fallback: inner extent 12 is not a multiple of 8 bf16 elements.
    run_case("inner_not_vector", 10 * 72, &[10, 6, 12], &[72, 12, 1])?;
    // Fallback: row stride 100 is not a multiple of 8 elements.
    run_case("row_stride_unaligned", 9 * 100, &[9, 64], &[100, 1])
}

/// General path (innermost stride ≠ 1): a transpose view `[b, a]` over a
/// contiguous `[a, b]`, strides `[1, b]`.
#[test]
fn materialize_transpose() -> Result<()> {
    // storage [3, 5] contiguous; view [5, 3] strides [1, 5]
    run_case("transpose", 3 * 5, &[5, 3], &[1, 5])
}

// ─────────────────────────────────────────────────────────────────────────────
// View builders + `materialize`: the `TensorDesc`/`TensorRef` helpers in action.
//
// These show the exact sequence an engine writes: take a contiguous view of a
// staged buffer, carve a (strided) sub-view out of it with a builder
// (`slice`/`permute`/`as_strided` — all pure metadata, no bytes move), describe
// the pack target with `TensorDesc::contiguous()`, and let `materialize` do the
// one real copy. There is no auto-materialisation: the builders only reshape the
// descriptor; the `materialize` call is what moves data. CPU is the oracle on
// every host; the CUDA backend cross-checks under `velos_kernels`.
// ─────────────────────────────────────────────────────────────────────────────

/// A dense contiguous buffer of `len` bf16-rounded pseudo-random values — the
/// backing store a view is carved from.
fn make_storage(len: usize) -> Vec<f32> {
    (0..len).map(|i| bf16::from_f32(sample(i)).to_f32()).collect()
}

// APPEND-MARKER-VIEW-HELPERS

/// Stages `storage` as one contiguous `[base_dims]` buffer on `ctx`, lets
/// `build` carve a (possibly strided) sub-view out of it with the public view
/// builders, then materializes that view into a fresh contiguous buffer — the
/// exact "build a view → materialize" sequence an engine writes. Returns the
/// packed output as f32. Backend-agnostic, like [`execute`].
fn execute_view(
    ctx: &Arc<dyn DeviceContext>,
    storage: &[f32],
    base_dims: &[usize],
    build: &dyn for<'v> Fn(TensorRef<'v>) -> TensorRef<'v>,
) -> Result<Vec<f32>> {
    let device = ctx.device();
    let stream = Arc::clone(ctx.default_stream());
    let exec = Executor::new(Arc::clone(ctx), Arc::clone(&stream));

    let mut arena = Arena::new(&**ctx);
    let src_ptr = arena.upload_bf16(&*stream, storage)?;

    // A contiguous view over the whole staged buffer …
    let base = TensorRef {
        ptr: src_ptr,
        desc: desc(base_dims, Layout::Contiguous),
        device,
        lifetime: PhantomData,
    };
    // … which the caller narrows / permutes / reinterprets into the view to pack.
    let src = build(base);

    // The pack target: the view's shape laid out gap-free — exactly what
    // `TensorDesc::contiguous()` describes, no strides spelled by hand.
    let out_desc = src.desc.contiguous();
    let n: usize = out_desc.shape.dims[..out_desc.shape.rank as usize].iter().product();
    let out_ptr = arena.device_bf16(n)?;

    exec.materialize(
        TensorMut { ptr: out_ptr, desc: out_desc, device, lifetime: PhantomData },
        src,
    )?;

    let out_host = arena.pinned_bf16(n)?;
    stream.copy_d2h(out_host, out_ptr, n * size_of::<bf16>())?;
    stream.synchronize()?;
    Ok(read_bf16(out_host, n))
}

// APPEND-MARKER-RUN-VIEW

/// Runs one builder-driven view on every backend: the CPU reference must equal
/// `want` (computed by the caller straight from `storage`); under
/// `velos_kernels` with a visible GPU the CUDA backend must match the CPU output
/// bit-for-bit. Mirrors [`run_case`], but the source view is built with the
/// public builders rather than a hand-written stride list.
fn run_view_case(
    name: &str,
    storage: &[f32],
    base_dims: &[usize],
    build: impl for<'v> Fn(TensorRef<'v>) -> TensorRef<'v>,
    want: &[f32],
) -> Result<()> {
    let cpu = CpuBackend;
    let device = *cpu.devices()?.first().expect("cpu backend always has a device");
    let cpu_ctx = cpu.open(device)?;
    let cpu_out = execute_view(&cpu_ctx, storage, base_dims, &build)?;
    assert_eq!(cpu_out, want, "[cpu:{name}] materialize(view) != oracle");
    eprintln!("[cpu:{name}] ok — {} elements match the oracle", want.len());

    #[cfg(feature = "velos_kernels")]
    {
        use hal_api_cuda::CudaBackend;
        let backend = CudaBackend;
        if let Some(&device) = backend.devices()?.first() {
            let cuda_ctx = backend.open(device)?;
            let cuda_out = execute_view(&cuda_ctx, storage, base_dims, &build)?;
            assert_eq!(cuda_out, cpu_out, "[cuda-vs-cpu:{name}] mismatch");
            eprintln!("[cuda:{name}] ok — matches cpu bit-for-bit");
        } else {
            eprintln!("[cuda:{name}] no CUDA device visible — skipping");
        }
    }
    Ok(())
}

// Constants shared by each view builder and its oracle, so the two never drift.
// slice: a HIDDEN-wide window starting at column START of each padded WIDE row.
const SLICE_ROWS: usize = 4;
const SLICE_WIDE: usize = 8;
const SLICE_START: usize = 2;
const SLICE_HIDDEN: usize = 5;
// permute: a 2-D transpose [T_A, T_B] -> [T_B, T_A].
const T_A: usize = 3;
const T_B: usize = 5;
// as_strided: the Q slab [TOKENS, N_Q, HEAD_DIM] of a fused [TOKENS, TOTAL] QKV.
const QKV_TOKENS: usize = 3;
const QKV_N_Q: usize = 2;
const QKV_HEAD_DIM: usize = 4;
const QKV_TOTAL: usize = 20; // N_Q*HEAD_DIM (8) + a K/V tail (12)

// APPEND-MARKER-BUILDERS

// The view builders under test. Free fns (not inline closures) so each is
// higher-ranked over the view lifetime, which `run_view_case`'s `for<'v>` bound
// needs; all three are pure metadata — they move no data.

/// `slice`: narrow each contiguous `[ROWS, WIDE]` row to `HIDDEN` columns
/// starting at `START`. Shifts the origin (`byte_offset`) and inherits the
/// parent's row stride (`WIDE`), so the packed rows have their gaps removed.
fn slice_window(t: TensorRef<'_>) -> TensorRef<'_> {
    t.slice(1, DimRange { start: SLICE_START, end: SLICE_START + SLICE_HIDDEN })
}

/// `permute`: transpose `[A, B] -> [B, A]`. Innermost stride becomes `B` (≠ 1),
/// so `materialize` takes the general per-element gather path.
fn transpose(t: TensorRef<'_>) -> TensorRef<'_> {
    t.permute(&[1, 0])
}

/// `as_strided`: lift the rank-3 Q slab out of the rank-2 fused projection — a
/// rank-raising reinterpret the other builders can't express.
fn qkv_q_slab(t: TensorRef<'_>) -> TensorRef<'_> {
    t.as_strided(
        &[QKV_TOKENS, QKV_N_Q, QKV_HEAD_DIM],
        &[QKV_TOTAL as isize, QKV_HEAD_DIM as isize, 1],
    )
}

// APPEND-MARKER-VIEW-TESTS

/// `slice` → `materialize`: a `HIDDEN`-wide window offset `START` columns into
/// each padded `[ROWS, WIDE]` row packs to the same bytes as reading those
/// columns directly.
#[test]
fn view_slice_then_materialize() -> Result<()> {
    let storage = make_storage(SLICE_ROWS * SLICE_WIDE);
    let mut want = vec![0f32; SLICE_ROWS * SLICE_HIDDEN];
    for r in 0..SLICE_ROWS {
        for c in 0..SLICE_HIDDEN {
            want[r * SLICE_HIDDEN + c] = storage[r * SLICE_WIDE + (SLICE_START + c)];
        }
    }
    run_view_case("slice", &storage, &[SLICE_ROWS, SLICE_WIDE], slice_window, &want)
}

/// `permute` → `materialize`: transposing `[A, B]` then packing yields the
/// row-major transpose.
#[test]
fn view_permute_then_materialize() -> Result<()> {
    let storage = make_storage(T_A * T_B);
    let mut want = vec![0f32; T_A * T_B];
    for i in 0..T_B {
        for j in 0..T_A {
            want[i * T_A + j] = storage[j * T_B + i];
        }
    }
    run_view_case("permute", &storage, &[T_A, T_B], transpose, &want)
}

/// `as_strided` → `materialize`: the fused-QKV per-head case the op exists for —
/// the Q slab `[TOKENS, N_Q, HEAD_DIM]` of a `[TOKENS, TOTAL]` projection packs
/// to a dense per-head tensor.
#[test]
fn view_as_strided_then_materialize() -> Result<()> {
    let storage = make_storage(QKV_TOKENS * QKV_TOTAL);
    let mut want = vec![0f32; QKV_TOKENS * QKV_N_Q * QKV_HEAD_DIM];
    for t in 0..QKV_TOKENS {
        for h in 0..QKV_N_Q {
            for d in 0..QKV_HEAD_DIM {
                want[(t * QKV_N_Q + h) * QKV_HEAD_DIM + d] =
                    storage[t * QKV_TOTAL + h * QKV_HEAD_DIM + d];
            }
        }
    }
    run_view_case(
        "as_strided",
        &storage,
        &[QKV_TOKENS, QKV_TOTAL],
        qkv_q_slab,
        &want,
    )
}

/// `reshape` is reserved but not yet implemented, so a call site can be written
/// against it today while it cleanly rejects — no silent wrong answer.
#[test]
fn view_reshape_is_reserved() {
    let d = desc(&[3, 4], Layout::Contiguous);
    assert!(matches!(
        d.reshape(&[12]),
        Err(hal_api::error::KernelError::InvalidArgument { op: "reshape", .. })
    ));
}


