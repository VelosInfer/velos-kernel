//! Real in-process `Collective` over the CPU backend, device-per-rank.
//!
//! The CPU backend reports one logical device per core (`cpu:0`, `cpu:1`, …),
//! mirroring a multi-GPU box. A tensor-parallel group binds **one rank to one
//! device**, exactly as on GPUs: rank `r` opens `devices()[r]`, joins the group
//! by a shared [`CommId`], and runs `all_reduce(Sum)`. With one rank the
//! reduction is the identity; with several it genuinely sums across ranks — the
//! same effect as GPU/NCCL, on a host with no GPU.

use std::marker::PhantomData;
use std::sync::Arc;
use std::thread;

use hal_api::backend::KernelBackend;
use hal_api::device::{DeviceId, OpGroup};
use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::memory::MemoryKind;
use hal_api::ops::collective::ReduceOp;
use hal_api::shape::{Layout, Shape, MAX_RANK};
use hal_api::tensor::{TensorDesc, TensorMut, TensorRef};
use hal_api::{CommId, Executor};
use hal_api_cpu::CpuBackend;

fn desc(dims: &[usize]) -> TensorDesc {
    let mut shape = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
    shape.dims[..dims.len()].copy_from_slice(dims);
    TensorDesc { dtype: DType::F32, shape, layout: Layout::Contiguous }
}

/// One rank bound to `device`: open it, join `id`'s group, all-reduce a buffer
/// of `fill`, return the result. `world_size == 1` exercises the identity path.
fn rank_all_reduce(
    device: DeviceId,
    world_size: i32,
    rank: i32,
    id: CommId,
    n: usize,
    fill: f32,
) -> Result<Vec<f32>> {
    let ctx = CpuBackend.open(device)?;
    assert!(ctx.capabilities().op_groups.contains(&OpGroup::Collective));

    let provider = ctx.comm_provider().expect("cpu exposes a comm_provider");
    let comm = provider.create_communicator(world_size, rank, &id)?;

    let alloc = ctx.allocator();
    let in_buf = alloc.allocate(n * size_of::<f32>(), 64, MemoryKind::Device)?;
    let out_buf = alloc.allocate(n * size_of::<f32>(), 64, MemoryKind::Device)?;
    // SAFETY: freshly allocated host buffers of `n` f32s.
    unsafe {
        for i in 0..n {
            *(in_buf.ptr.base as *mut f32).add(i) = fill;
            *(out_buf.ptr.base as *mut f32).add(i) = 0.0;
        }
    }

    let stream = ctx.default_stream();
    let exec = Executor::new(Arc::clone(&ctx), Arc::clone(stream));
    let input = TensorRef { ptr: in_buf.ptr, desc: desc(&[n]), device, lifetime: PhantomData };
    let out = TensorMut { ptr: out_buf.ptr, desc: desc(&[n]), device, lifetime: PhantomData };
    exec.all_reduce(&*comm, out, input, ReduceOp::Sum)?;
    stream.synchronize()?;

    // SAFETY: out_buf holds `n` f32s and the stream has drained.
    let got = unsafe { std::slice::from_raw_parts(out_buf.ptr.base as *const f32, n) }.to_vec();
    unsafe {
        alloc.deallocate(in_buf)?;
        alloc.deallocate(out_buf)?;
    }
    Ok(got)
}

/// A single rank on `cpu:0`: the all-reduce is the identity, `out == input`.
#[test]
fn single_rank_all_reduce_is_identity() -> Result<()> {
    let backend = CpuBackend;
    let device = backend.devices()?[0];
    let id = backend.open(device)?.comm_provider().unwrap().new_comm_id()?;
    let got = rank_all_reduce(device, 1, 0, id, 8, 3.0)?;
    assert!(got.iter().all(|&v| v == 3.0), "single-rank sum is the input: {got:?}");
    Ok(())
}

/// One rank per device (`cpu:0..cpu:{ws}`), each on its own thread, genuinely
/// summing across the group: rank `r` contributes `r + 1`, so every rank ends
/// with `1 + 2 + ... + ws`. `ws` is a subset of the reported devices (as a GPU
/// run may use a subset of visible GPUs), capped for a fast, deterministic test.
#[test]
fn multi_rank_all_reduce_sums_across_devices() -> Result<()> {
    const N: usize = 16;
    let backend = CpuBackend;
    let devices = backend.devices()?;
    let ws = devices.len().min(4) as i32; // one rank per device, up to 4
    let expected: f32 = (1..=ws).map(|r| r as f32).sum();

    // Rank 0 mints the id; every rank joins with the same one (shared here by
    // value, as an engine would share it over its control channel).
    let id = backend.open(devices[0])?.comm_provider().unwrap().new_comm_id()?;

    thread::scope(|scope| {
        let handles: Vec<_> = (0..ws)
            .map(|rank| {
                let device = devices[rank as usize];
                scope.spawn(move || rank_all_reduce(device, ws, rank, id, N, (rank + 1) as f32))
            })
            .collect();
        for h in handles {
            let got = h.join().expect("rank thread panicked").expect("all_reduce failed");
            assert_eq!(got.len(), N);
            assert!(
                got.iter().all(|&v| v == expected),
                "every rank must hold the full sum {expected}, got {got:?}",
            );
        }
    });
    Ok(())
}
