//! Centralized operator test for `submit_group` (NCCL Collective group).
//!
//! Companion to `collective_all_reduce.rs`. Where that test drives the size-one
//! path (`all_reduce`), this one drives the general [`CollectiveBatch`] +
//! [`Executor::submit_group`] path, exercising the two reasons grouping exists:
//!
//! - **fusion**: a batch of *two* all-reduces submitted as one group, showing the
//!   single-op path is just this at size one; and
//! - **point-to-point**: a ring of `send`/`recv` — rank `r` sends to `r+1` and
//!   receives from `r-1` (mod world) — inside one group. This is the case that
//!   *cannot* be expressed without grouping: an ungrouped send blocks waiting for
//!   its matching receive, so the ring would deadlock.
//!
//! Both phases reuse **one** communicator (built once per rank, used for the
//! group's lifetime), so the test also demonstrates the intended comm lifecycle.
//! CUDA-only and self-checking, gated on `nccl`, skipped unless >= 2 GPUs.

#[cfg(feature = "nccl")]
mod nccl_test {
    use std::marker::PhantomData;
    use std::sync::Arc;

    use half::bf16;
    use hal_api::Executor;
    use hal_api::backend::{DeviceContext, KernelBackend};
    use hal_api::dtype::DType;
    use hal_api::error::Result;
    use hal_api::memory::{Allocation, DeviceAllocator, MemoryKind};
    use hal_api::ops::collective::{CollectiveBatch, ReduceOp};
    use hal_api::shape::{Layout, MAX_RANK, Shape};
    use hal_api::stream::Stream;
    use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};
    use hal_api_cuda::CudaBackend;

    const TOL: f32 = 5e-2;
    const ROWS: usize = 4;
    const COLS: usize = 512;
    const N: usize = ROWS * COLS;

    fn desc(dims: &[usize]) -> TensorDesc {
        let mut shape = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
        shape.dims[..dims.len()].copy_from_slice(dims);
        TensorDesc { dtype: DType::Bf16, shape, layout: Layout::Contiguous }
    }

    fn tref<'a>(ptr: DevicePtr, device: hal_api::device::DeviceId) -> TensorRef<'a> {
        TensorRef { ptr, desc: desc(&[ROWS, COLS]), device, lifetime: PhantomData }
    }

    fn tmut<'a>(ptr: DevicePtr, device: hal_api::device::DeviceId) -> TensorMut<'a> {
        TensorMut { ptr, desc: desc(&[ROWS, COLS]), device, lifetime: PhantomData }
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

        /// A device buffer of `N` bf16s, every element set to `fill`.
        fn filled_bf16(&mut self, stream: &dyn Stream, fill: f32) -> Result<DevicePtr> {
            let bytes = N * size_of::<bf16>();
            let stage = self.alloc(bytes, MemoryKind::HostPinned)?;
            // SAFETY: just-allocated pinned buffer of exactly `N` bf16s.
            unsafe {
                let dst = stage.base as *mut bf16;
                for i in 0..N {
                    *dst.add(i) = bf16::from_f32(fill);
                }
            }
            let dev = self.alloc(bytes, MemoryKind::Device)?;
            stream.copy_h2d(dev, stage, bytes)?;
            Ok(dev)
        }

        fn device_bf16(&mut self) -> Result<DevicePtr> {
            self.alloc(N * size_of::<bf16>(), MemoryKind::Device)
        }

        fn pinned_bf16(&mut self) -> Result<DevicePtr> {
            self.alloc(N * size_of::<bf16>(), MemoryKind::HostPinned)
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

    /// Copies `out` (a device buffer) into a fresh pinned buffer, synchronises,
    /// and asserts every element is `expected` within tolerance.
    fn check_all(
        arena: &mut Arena<'_>,
        stream: &dyn Stream,
        out: DevicePtr,
        expected: f32,
        what: &str,
        rank: i32,
    ) -> Result<()> {
        let host = arena.pinned_bf16()?;
        stream.copy_d2h(host, out, N * size_of::<bf16>())?;
        stream.synchronize()?;
        // SAFETY: `host` is a pinned buffer of `N` bf16s; the stream is synced.
        let got: Vec<f32> = unsafe {
            let src = host.base as *const bf16;
            (0..N).map(|i| (*src.add(i)).to_f32()).collect()
        };
        for (i, &g) in got.iter().enumerate() {
            let err = (g - expected).abs();
            assert!(
                err <= TOL + TOL * expected.abs(),
                "[rank {rank}] {what} element {i}: got {g}, want {expected} (|err| {err})",
            );
        }
        Ok(())
    }

    /// One rank: open its device, join the group once, then submit two groups on
    /// the same communicator — a fused pair of all-reduces, then a send/recv ring.
    fn run_rank(
        backend: CudaBackend,
        device: hal_api::device::DeviceId,
        world_size: i32,
        rank: i32,
        id: hal_api::ops::collective::CommId,
    ) -> Result<()> {
        let ctx = backend.open(device)?;
        let provider = ctx
            .comm_provider()
            .expect("nccl build must expose a comm_provider");
        let comm = provider.create_communicator(world_size, rank, &id)?;

        let stream = Arc::clone(ctx.default_stream());
        let exec = Executor::new(Arc::clone(&ctx), Arc::clone(&stream));
        let mut arena = Arena::new(&*ctx);

        // ── Phase 1: one group, two all-reduces (fusion). ───────────────────
        // Buffer A contributes r+1, buffer B contributes 2*(r+1).
        let in_a = arena.filled_bf16(&*stream, (rank + 1) as f32)?;
        let in_b = arena.filled_bf16(&*stream, 2.0 * (rank + 1) as f32)?;
        let out_a = arena.device_bf16()?;
        let out_b = arena.device_bf16()?;

        let mut batch = CollectiveBatch::new();
        batch
            .all_reduce(tmut(out_a, device), tref(in_a, device), ReduceOp::Sum)
            .all_reduce(tmut(out_b, device), tref(in_b, device), ReduceOp::Sum);
        exec.submit_group(&*comm, &batch)?;

        // Σ (r+1) = world·(world+1)/2; buffer B is twice that.
        let sum_a = (world_size * (world_size + 1) / 2) as f32;
        check_all(&mut arena, &*stream, out_a, sum_a, "all_reduce[A]", rank)?;
        check_all(&mut arena, &*stream, out_b, 2.0 * sum_a, "all_reduce[B]", rank)?;

        // ── Phase 2: one group, a send/recv ring (P2P — needs grouping). ─────
        // Rank r sends its constant r+1 to its right neighbour and receives from
        // its left; without the group the send would block on the recv.
        let right = (rank + 1) % world_size;
        let left = (rank + world_size - 1) % world_size;
        let send_buf = arena.filled_bf16(&*stream, (rank + 1) as f32)?;
        let recv_buf = arena.device_bf16()?;

        let mut ring = CollectiveBatch::new();
        ring.send(tref(send_buf, device), right)
            .recv(tmut(recv_buf, device), left);
        exec.submit_group(&*comm, &ring)?;

        // The left neighbour sent its own constant, left+1.
        check_all(&mut arena, &*stream, recv_buf, (left + 1) as f32, "ring recv", rank)?;
        Ok(())
    }

    #[test]
    fn submit_group_across_gpus() -> Result<()> {
        let backend = CudaBackend;
        let devices = backend.devices()?;
        if devices.len() < 2 {
            eprintln!(
                "[submit_group] {} CUDA device(s) visible — need >= 2; skipping",
                devices.len()
            );
            return Ok(());
        }
        let world_size = devices.len() as i32;

        let id = {
            let ctx0 = backend.open(devices[0])?;
            let provider = ctx0
                .comm_provider()
                .expect("nccl build must expose a comm_provider");
            provider.new_comm_id()?
        };

        let results: Vec<Result<()>> = std::thread::scope(|scope| {
            let handles: Vec<_> = devices
                .iter()
                .enumerate()
                .map(|(rank, &device)| {
                    scope.spawn(move || run_rank(CudaBackend, device, world_size, rank as i32, id))
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("rank thread panicked")).collect()
        });

        for (rank, r) in results.into_iter().enumerate() {
            r.unwrap_or_else(|e| panic!("[rank {rank}] failed: {e:?}"));
        }
        eprintln!(
            "[submit_group] ok — {world_size} ranks agree on the fused reduce and the send/recv ring"
        );
        Ok(())
    }
}

/// Without the `nccl` feature there is no communicator to group over; this
/// placeholder keeps the file's intent discoverable and `cargo test` honest.
#[cfg(not(feature = "nccl"))]
#[test]
fn submit_group_requires_nccl_feature() {
    eprintln!("[submit_group] built without the `nccl` feature — nothing to test");
}
