//! Graph capture across streams and ranks (Phase 0 feasibility).
//!
//! 1. **Fork/join** (`velos_kernels`): the engine forks an aux stream per step
//!    (`Executor::fork`) and orders it with `Executor::wait_for`, as the MoE
//!    shared expert does. Inside one capture the aux stream joins the capture
//!    through the event wait and must be joined back before `end_capture`.
//! 2. **NCCL** (`nccl`, >= 2 GPUs): every tensor-parallel rank captures its own
//!    graph on its own thread, with `all_reduce` inside it, and replays it.
//!
//! The harness is `tests/common/mod.rs`; see its docs for what "capturable"
//! means here.
#![cfg(any(feature = "velos_kernels", feature = "nccl"))]

mod common;

#[cfg(feature = "velos_kernels")]
mod fork_join {
    use hal_api::dtype::DType;
    use hal_api::error::Result;
    use hal_api::stream::StreamPriority;

    use super::common::{Dev, check_capturable, expect_capturable};

    const ROWS: usize = 4;
    const COLS: usize = 256;
    const N: usize = ROWS * COLS;
    const BYTES: usize = N * 2;

    fn values(seed: f32) -> Vec<f32> {
        (0..N).map(|i| ((i % 17) as f32 - 8.0) * 0.125 + seed).collect()
    }

    /// Operands of the A -> B -> C chain.
    struct Chain {
        a: hal_api::tensor::DevicePtr,
        b: hal_api::tensor::DevicePtr,
        c: hal_api::tensor::DevicePtr,
        d: hal_api::tensor::DevicePtr,
        t1: hal_api::tensor::DevicePtr,
        t2: hal_api::tensor::DevicePtr,
        t3: hal_api::tensor::DevicePtr,
    }

    impl Chain {
        fn new(dev: &Dev) -> Self {
            Chain {
                a: dev.upload_bf16(&values(0.0)),
                b: dev.upload_bf16(&values(0.5)),
                c: dev.upload_bf16(&values(-0.25)),
                d: dev.upload_bf16(&values(1.0)),
                t1: dev.device_buf(BYTES),
                t2: dev.device_buf(BYTES),
                t3: dev.device_buf(BYTES),
            }
        }
    }

    const BF: DType = DType::Bf16;

    /// A on main; B on aux (after A); C on main (after B).
    fn chain(dev: &Dev, aux: &hal_api::Executor, ch: &Chain, join: bool) -> Result<()> {
        let main = &dev.exec;
        let t = |p| dev.tref(p, BF, &[ROWS, COLS]);
        let m = |p| dev.tmut(p, BF, &[ROWS, COLS]);
        main.add(m(ch.t1), t(ch.a), t(ch.b))?;
        aux.wait_for(main)?;
        aux.sigmoid_and_mul(m(ch.t2), t(ch.t1), t(ch.c))?;
        if join {
            main.wait_for(aux)?;
            main.add(m(ch.t3), t(ch.t2), t(ch.d))?;
        }
        Ok(())
    }

    #[test]
    fn fork_join_is_capturable() {
        let Some(dev) = Dev::open(0) else { return };
        let aux_stream = dev.ctx.create_stream(StreamPriority::Normal).unwrap();
        let ch = Chain::new(&dev);
        let outs = [(ch.t2, BYTES), (ch.t3, BYTES)];
        let body = |_: &hal_api::Executor| {
            let aux = dev.exec.fork(aux_stream.clone());
            chain(&dev, &aux, &ch, true)
        };
        let change = |d: &Dev| d.write(ch.a, &values(2.0).iter().flat_map(|&x| half::bf16::from_f32(x).to_le_bytes()).collect::<Vec<_>>());
        expect_capturable(
            "fork_join(add -> aux sigmoid_and_mul -> add)",
            check_capturable(&dev, "fork_join", &outs, &body, Some(&change)),
        );
    }

    /// The aux stream joins the capture through the event wait and is never
    /// joined back. Expect the driver to refuse `end_capture`; either way the
    /// streams must be usable afterwards. Prints what happens, never fails.
    #[test]
    fn probe_unjoined_aux_stream() {
        let Some(dev) = Dev::open(0) else { return };
        let aux_stream = dev.ctx.create_stream(StreamPriority::Normal).unwrap();
        let ch = Chain::new(&dev);
        let aux = dev.exec.fork(aux_stream.clone());
        // Warm up eagerly so only the capture itself is in question.
        chain(&dev, &aux, &ch, true).unwrap();
        dev.exec.synchronize().unwrap();
        let capture = dev.ctx.graph_capture().unwrap();
        let main = &*dev.stream;

        capture.begin_capture(main).unwrap();
        chain(&dev, &aux, &ch, false).unwrap();
        match capture.end_capture(main) {
            Ok(g) => eprintln!("[graph-ops] unjoined aux: end_capture OK ({} nodes) - unexpected", g.node_count()),
            Err(e) => eprintln!("[graph-ops] unjoined aux: end_capture -> {e}"),
        }
        eprintln!("[graph-ops] unjoined aux: abort_capture(main) -> {:?}", capture.abort_capture(main).map_err(|e| e.to_string()));
        eprintln!("[graph-ops] unjoined aux: abort_capture(aux) -> {:?}", capture.abort_capture(&*aux_stream).map_err(|e| e.to_string()));
        eprintln!("[graph-ops] unjoined aux: main.synchronize -> {:?}", main.synchronize().map_err(|e| e.to_string()));
        eprintln!("[graph-ops] unjoined aux: aux.synchronize -> {:?}", aux_stream.synchronize().map_err(|e| e.to_string()));

        // A fresh, correctly joined capture must still work.
        let outs = [(ch.t2, BYTES), (ch.t3, BYTES)];
        let body = |_: &hal_api::Executor| chain(&dev, &aux, &ch, true);
        eprintln!(
            "[graph-ops] unjoined aux: capture after the failure -> {:?}",
            check_capturable(&dev, "after_unjoined", &outs, &body, None)
        );
    }
}

#[cfg(feature = "nccl")]
mod nccl {
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use hal_api::backend::KernelBackend;
    use hal_api::dtype::DType;
    use hal_api::ops::collective::{CommId, ReduceOp};

    use super::common::Dev;

    const ROWS: usize = 4;
    const COLS: usize = 512;
    const N: usize = ROWS * COLS;
    const BYTES: usize = N * 2;
    /// With `velos_kernels` the graph also holds an `add` before and after the
    /// collective, so the capture mixes NCCL and ordinary kernels.
    const EXTRA: bool = cfg!(feature = "velos_kernels");

    fn bf16_bytes(v: f32) -> Vec<u8> {
        (0..N).flat_map(|_| half::bf16::from_f32(v).to_le_bytes()).collect()
    }

    fn first_bf16(bytes: &[u8]) -> (f32, bool) {
        let at = |i: usize| half::bf16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]).to_f32();
        (at(0), (0..N).all(|i| at(i) == at(0)))
    }

    /// The value every element must hold when rank `r` contributes `base + r`.
    fn expected(base: f32, world: usize) -> f32 {
        let sum: f32 = (0..world).map(|r| base + r as f32 + if EXTRA { 1.0 } else { 0.0 }).sum();
        sum + if EXTRA { 1.0 } else { 0.0 }
    }

    /// Phase gate: every rank reports its own failure, waits for all the others,
    /// and everybody stops together if any failed. Two waits, so a fast rank
    /// cannot set the flag of the next phase before a slow one has read this
    /// phase's.
    fn agree(barrier: &Barrier, failed: &AtomicBool, mine: Option<String>) -> Result<(), String> {
        if mine.is_some() {
            failed.store(true, Ordering::SeqCst);
        }
        barrier.wait();
        let stop = failed.load(Ordering::SeqCst);
        barrier.wait();
        match (mine, stop) {
            (Some(e), _) => Err(e),
            (None, true) => Err("another rank failed this phase".into()),
            (None, false) => Ok(()),
        }
    }

    fn run_rank(rank: usize, world: usize, id: CommId, barrier: &Barrier, failed: &AtomicBool) -> Result<String, String> {
        let dev = Dev::open(rank).ok_or("device missing")?;
        let provider = dev.ctx.comm_provider().ok_or("no comm provider")?;
        let comm = provider
            .create_communicator(world as i32, rank as i32, &id)
            .map_err(|e| format!("create_communicator: {e}"))?;

        let input = dev.upload(&bf16_bytes(1.0 + rank as f32));
        let one = dev.upload(&bf16_bytes(1.0));
        let (tmp, red, res) = (dev.device_buf(BYTES), dev.device_buf(BYTES), dev.device_buf(BYTES));
        let result_ptr = if EXTRA { res } else { red };
        let bf = DType::Bf16;
        let body = || -> hal_api::error::Result<()> {
            let e = &dev.exec;
            let t = |p| dev.tref(p, bf, &[ROWS, COLS]);
            let m = |p| dev.tmut(p, bf, &[ROWS, COLS]);
            let src = if EXTRA {
                e.add(m(tmp), t(input), t(one))?;
                tmp
            } else {
                input
            };
            e.all_reduce(&*comm, m(red), t(src), ReduceOp::Sum)?;
            if EXTRA {
                e.add(m(res), t(red), t(one))?;
            }
            Ok(())
        };
        let read_result = || first_bf16(&dev.read(result_ptr, BYTES));
        let check = |what: &str, base: f32| -> Result<(), String> {
            let (got, uniform) = read_result();
            let want = expected(base, world);
            if got != want || !uniform {
                return Err(format!("{what}: got {got} (uniform={uniform}), want {want}"));
            }
            Ok(())
        };

        // 1) Eager warm-up: NCCL's own lazy setup happens here.
        let warm = body()
            .and_then(|()| dev.exec.synchronize())
            .map_err(|e| format!("eager all_reduce: {e}"))
            .and_then(|()| check("eager", 1.0));
        agree(barrier, failed, warm.err())?;
        dev.write(result_ptr, &vec![0u8; BYTES]);

        // 2) Capture, all ranks in the same order.
        let capture = dev.ctx.graph_capture().ok_or("no graph capture")?;
        barrier.wait();
        let graph = capture.begin_capture(&*dev.stream).map_err(|e| format!("begin_capture: {e}")).and_then(|()| {
            match body() {
                Ok(()) => capture.end_capture(&*dev.stream).map_err(|e| format!("end_capture: {e}")),
                Err(e) => {
                    let _ = capture.abort_capture(&*dev.stream);
                    Err(format!("during capture: {e}"))
                }
            }
        });
        let (graph, err) = match graph {
            Ok(g) => (Some(g), None),
            Err(e) => (None, Some(e)),
        };
        agree(barrier, failed, err)?;
        let graph = graph.expect("agreed that every rank captured");
        let nodes = graph.node_count();
        let (untouched, _) = read_result();
        if untouched != 0.0 {
            return Err(format!("capture executed work eagerly (result {untouched})"));
        }

        // 3) Replays: same input twice, then rewritten inputs.
        for (round, base) in [(1, 1.0f32), (2, 1.0), (3, 11.0)] {
            if round == 3 {
                dev.write(input, &bf16_bytes(base + rank as f32));
            }
            dev.write(result_ptr, &vec![0u8; BYTES]);
            barrier.wait();
            let launched = graph
                .launch(&*dev.stream)
                .map_err(|e| format!("launch #{round}: {e}"))
                .and_then(|()| {
                    dev.stream
                        .synchronize_timeout(Duration::from_secs(60))
                        .map_err(|e| format!("sync after launch #{round}: {e}"))
                })
                .and_then(|()| check(&format!("replay #{round}"), base));
            agree(barrier, failed, launched.err())?;
        }
        drop(graph);
        Ok(format!("rank {rank}: OK ({nodes} nodes)"))
    }

    /// Two ranks, each capturing its own graph that holds an `all_reduce`.
    #[test]
    fn all_reduce_is_capturable_across_ranks() {
        let backend = hal_api_cuda::CudaBackend;
        let devices = backend.devices().unwrap_or_default();
        if devices.len() < 2 {
            eprintln!("[graph-ops] nccl: {} device(s), need >= 2 - skipping", devices.len());
            return;
        }
        let world = 2;
        let id = {
            let ctx = backend.open(devices[0]).unwrap();
            ctx.comm_provider().expect("nccl feature gives a comm provider").new_comm_id().unwrap()
        };
        let (barrier, failed) = (Barrier::new(world), AtomicBool::new(false));
        let results: Vec<Result<String, String>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..world)
                .map(|rank| {
                    let (barrier, failed) = (&barrier, &failed);
                    s.spawn(move || run_rank(rank, world, id, barrier, failed))
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("rank thread panicked")).collect()
        });
        let mut failures = Vec::new();
        for r in results {
            match r {
                Ok(msg) => eprintln!("[graph-ops] nccl all_reduce {msg}"),
                Err(e) => {
                    eprintln!("[graph-ops] nccl all_reduce FAIL - {e}");
                    failures.push(e);
                }
            }
        }
        assert!(failures.is_empty(), "NCCL all_reduce is not graph-capturable: {failures:?}");
    }
}
