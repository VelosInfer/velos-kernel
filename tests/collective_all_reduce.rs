//! Centralized operator test for `all_reduce` (the `Collective` group), run over
//! **both backends with one harness** and checked against the true value.
//!
//! A collective is intrinsically multi-rank, so each rank is an OS thread with
//! its own device context; velos-kernel owns the communicator lifecycle
//! ([`hal_api::ops::collective`]). The main thread mints one [`CommId`], then
//! every rank thread opens its own device (`devices()[rank]`), joins the group
//! with that shared id and its own rank, and launches `all_reduce(Sum)`. Rank
//! `r` fills its input with `r + 1`, so every rank must hold
//! `Σ_{r=0}^{world-1} (r+1) = world·(world+1)/2` in every element — the true
//! value the harness compares against.
//!
//! The generic [`run_all_reduce`] drives any [`KernelBackend`]:
//! - the **CPU backend** runs on every host (a real in-process collective over
//!   its four logical devices) — always exercised;
//! - the **CUDA backend** runs a real NCCL sum across every visible GPU, under
//!   the `nccl` feature and only when ≥ 2 GPUs are present.

use std::marker::PhantomData;
use std::sync::Arc;

use half::bf16;
use hal_api::backend::{DeviceContext, KernelBackend};
use hal_api::device::DeviceId;
use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::memory::{Allocation, DeviceAllocator, MemoryKind};
use hal_api::ops::collective::{CommId, ReduceOp};
use hal_api::shape::{Layout, Shape, MAX_RANK};
use hal_api::stream::Stream;
use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};
use hal_api::Executor;
use hal_api_cpu::CpuBackend;

/// A bf16 sum accumulates loosely, so the tolerance is a touch wider than the
/// f32-accumulating elementwise ops; the contributed values are small integers.
const TOL: f32 = 5e-2;
const ROWS: usize = 4;
const COLS: usize = 512;

fn desc(dims: &[usize]) -> TensorDesc {
    let mut shape = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
    shape.dims[..dims.len()].copy_from_slice(dims);
    TensorDesc { dtype: DType::Bf16, shape, layout: Layout::Contiguous }
}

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
            // SAFETY: each `a` came from this allocator; the rank thread
            // synchronises its stream before the arena drops.
            unsafe {
                let _ = self.allocator.deallocate(a);
            }
        }
    }
}

fn read_bf16(ptr: DevicePtr, n: usize) -> Vec<f32> {
    // SAFETY: `ptr` is a pinned host buffer of at least `n` bf16s, read after sync.
    unsafe {
        let src = ptr.base as *const bf16;
        (0..n).map(|i| (*src.add(i)).to_f32()).collect()
    }
}
// RUN_PLACEHOLDER
/// One rank: open its device, join the group with the shared `id`, all-reduce a
/// constant `rank + 1` input, and return the max deviation from the known sum.
/// Runs on its own thread so every rank rendezvouses in `create_communicator`.
fn run_rank<B: KernelBackend>(
    backend: B,
    device: DeviceId,
    world_size: i32,
    rank: i32,
    id: CommId,
) -> Result<f32> {
    let ctx = backend.open(device)?;
    let provider = ctx.comm_provider().expect("backend must expose a comm_provider");
    // Rendezvous: returns only once all `world_size` ranks have joined.
    let comm = provider.create_communicator(world_size, rank, &id)?;

    let n = ROWS * COLS;
    let stream = Arc::clone(ctx.default_stream());
    let exec = Executor::new(Arc::clone(&ctx), Arc::clone(&stream));

    let mut arena = Arena::new(&*ctx);
    let input: Vec<f32> = vec![(rank + 1) as f32; n];
    let in_ptr = arena.upload_bf16(&*stream, &input)?;
    let out_ptr = arena.device_bf16(n)?;

    exec.all_reduce(
        &*comm,
        TensorMut { ptr: out_ptr, desc: desc(&[ROWS, COLS]), device, lifetime: PhantomData },
        TensorRef { ptr: in_ptr, desc: desc(&[ROWS, COLS]), device, lifetime: PhantomData },
        ReduceOp::Sum,
    )?;

    let out_host = arena.pinned_bf16(n)?;
    stream.copy_d2h(out_host, out_ptr, n * size_of::<bf16>())?;
    stream.synchronize()?;
    let got = read_bf16(out_host, n);

    // Σ_{r=0}^{world-1} (r+1) = world·(world+1)/2, in every element.
    let expected = (world_size * (world_size + 1) / 2) as f32;
    let mut max_err = 0.0f32;
    for (i, &g) in got.iter().enumerate() {
        let err = (g - expected).abs();
        max_err = max_err.max(err);
        assert!(
            err <= TOL + TOL * expected.abs(),
            "[rank {rank}] element {i}: got {g}, want {expected} (|err| {err})",
        );
    }
    Ok(max_err)
}

/// Drives the whole all-reduce over `backend` (minted fresh per rank by `make`):
/// one rank per device, each on its own thread, checked against the true sum.
/// Skips with a note when fewer than two devices are present — a single rank
/// would reduce to a plain copy and prove nothing.
fn run_all_reduce<B: KernelBackend>(make: impl Fn() -> B + Sync, label: &str) -> Result<()> {
    let backend = make();
    let devices = backend.devices()?;
    if devices.len() < 2 {
        eprintln!(
            "[all_reduce/{label}] {} device(s) — need >= 2 for a cross-rank sum; skipping",
            devices.len()
        );
        return Ok(());
    }
    let world_size = devices.len() as i32;

    // Mint one group id up front; every rank joins with this same id.
    let id = {
        let ctx0 = backend.open(devices[0])?;
        ctx0.comm_provider()
            .expect("backend must expose a comm_provider")
            .new_comm_id()?
    };

    // One thread per rank; the joins must happen concurrently to rendezvous.
    let make = &make;
    let results: Vec<Result<f32>> = std::thread::scope(|scope| {
        let handles: Vec<_> = devices
            .iter()
            .enumerate()
            .map(|(rank, &device)| {
                scope.spawn(move || run_rank(make(), device, world_size, rank as i32, id))
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("rank thread panicked")).collect()
    });

    let mut worst = 0.0f32;
    for (rank, r) in results.into_iter().enumerate() {
        worst = worst.max(r.unwrap_or_else(|e| panic!("[{label} rank {rank}] failed: {e:?}")));
    }
    eprintln!("[all_reduce/{label}] ok — {world_size} ranks agree on the sum within {worst:.2e}");
    Ok(())
}

/// The CPU backend's real in-process collective — runs on every host.
#[test]
fn all_reduce_sum_cpu() -> Result<()> {
    run_all_reduce(|| CpuBackend, "cpu")
}

/// The same harness over the CUDA backend's NCCL collective, under the `nccl`
/// feature and only when at least two GPUs are visible.
#[cfg(feature = "nccl")]
#[test]
fn all_reduce_sum_cuda() -> Result<()> {
    use hal_api_cuda::CudaBackend;
    run_all_reduce(|| CudaBackend, "cuda")
}
