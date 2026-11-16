//! Centralized test for graph capture: the recording primitive's contract,
//! driven through the public call chain (`Executor` → `GraphCapture` → stream).
//!
//! Runs on the CPU reference backend, whose software record/replay
//! (`hal_api_cpu`'s `graph.rs`) has the same observable semantics as CUDA stream
//! capture, so everything here holds on any host. What is checked is the
//! primitive and nothing above it (`docs/design/graph-capture.md` §4.5, §7):
//!
//! - a replay re-runs the recorded launches against their recorded addresses,
//!   reading whatever those addresses hold *now*, with the shapes frozen at
//!   capture time;
//! - calls a capture cannot hold are rejected without breaking the capture;
//! - begin/end pair up, captures do not nest, and `Executor::capture` cleans up
//!   on failure and keeps the first error;
//! - for every op group the CPU backend can record, a replay is bit-identical
//!   to running the same launches eagerly.
//!
//! Which ops go into a graph, and in what segments, is the caller's choice;
//! the piecewise test plays that caller.

use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use hal_api::Executor;
use hal_api::backend::{DeviceContext, KernelBackend};
use hal_api::dtype::DType;
use hal_api::error::{KernelError, Result};
use hal_api::memory::{Allocation, MemoryKind, Workspace};
use hal_api::shape::{Layout, MAX_RANK, Shape, Strides};
use hal_api::stream::{CaptureOptions, CaptureStatus, ExecutableGraph, GraphCapture, Stream};
use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};
use hal_api::trace::{OpCall, OpTrace};
use hal_api_cpu::CpuBackend;

// ── harness ─────────────────────────────────────────────────────────────────

fn cpu_ctx() -> Arc<dyn DeviceContext> {
    let cpu = CpuBackend;
    let device = *cpu.devices().unwrap().first().expect("cpu backend always has a device");
    cpu.open(device).unwrap()
}

fn shape(dims: &[usize]) -> Shape {
    let mut s = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
    s.dims[..dims.len()].copy_from_slice(dims);
    s
}

fn f32_desc(dims: &[usize]) -> TensorDesc {
    TensorDesc { dtype: DType::F32, shape: shape(dims), layout: Layout::Contiguous }
}

/// Deterministic values in roughly [-0.5, 0.5].
fn sample(seed: usize) -> f32 {
    let mut x = (seed as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    ((x & 0xFFFF) as f32 / 65535.0) - 0.5
}

fn values(n: usize, seed: usize) -> Vec<f32> {
    (0..n).map(|i| sample(seed + i)).collect()
}

/// Owns every allocation of a test and frees them together on drop. Buffers
/// are fixed-address for the arena's lifetime, which is what a graph needs.
struct Arena {
    ctx: Arc<dyn DeviceContext>,
    live: Vec<Allocation>,
}

impl Arena {
    fn new(ctx: &Arc<dyn DeviceContext>) -> Self {
        Self { ctx: Arc::clone(ctx), live: Vec::new() }
    }

    fn alloc(&mut self, bytes: usize, kind: MemoryKind) -> DevicePtr {
        let a = self.ctx.allocator().allocate(bytes.max(1), 256, kind).unwrap();
        self.live.push(a);
        a.ptr
    }

    /// A device buffer of `n` f32s.
    fn device(&mut self, n: usize) -> DevicePtr {
        self.alloc(n * 4, MemoryKind::Device)
    }

    /// A device buffer holding `data`, written through a pinned stage.
    fn device_with(&mut self, stream: &dyn Stream, data: &[f32]) -> DevicePtr {
        let dst = self.device(data.len());
        self.write(stream, dst, data);
        dst
    }

    /// Overwrites the *contents* of device buffer `dst` — the only thing that
    /// may change between replays. Synchronous, so it must not be called while
    /// the stream is capturing.
    fn write(&mut self, stream: &dyn Stream, dst: DevicePtr, data: &[f32]) {
        let stage = self.alloc(data.len() * 4, MemoryKind::HostPinned);
        // SAFETY: a just-allocated pinned buffer of exactly `data.len()` f32s.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), stage.base as *mut f32, data.len());
        }
        stream.copy_h2d(dst, stage, data.len() * 4).unwrap();
        stream.synchronize().unwrap();
    }

    /// Reads `n` f32s back from device buffer `src`.
    fn read(&mut self, stream: &dyn Stream, src: DevicePtr, n: usize) -> Vec<f32> {
        let stage = self.alloc(n * 4, MemoryKind::HostPinned);
        stream.copy_d2h(stage, src, n * 4).unwrap();
        stream.synchronize().unwrap();
        // SAFETY: the copy above completed into this pinned buffer of `n` f32s.
        unsafe { std::slice::from_raw_parts(stage.base as *const f32, n).to_vec() }
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        for a in self.live.drain(..) {
            // SAFETY: each allocation came from this context's allocator, and
            // every test synchronises before its arena drops.
            unsafe {
                let _ = self.ctx.allocator().deallocate(a);
            }
        }
    }
}

fn view(ptr: DevicePtr, desc: TensorDesc, ctx: &Arc<dyn DeviceContext>) -> TensorRef<'static> {
    TensorRef { ptr, desc, device: ctx.device(), lifetime: PhantomData }
}

fn view_mut(ptr: DevicePtr, desc: TensorDesc, ctx: &Arc<dyn DeviceContext>) -> TensorMut<'static> {
    TensorMut { ptr, desc, device: ctx.device(), lifetime: PhantomData }
}

fn executor(ctx: &Arc<dyn DeviceContext>) -> Executor {
    Executor::new(Arc::clone(ctx), Arc::clone(ctx.default_stream()))
}

fn opts() -> CaptureOptions {
    CaptureOptions::default()
}

/// The zero-sized scratch most ops want; `gemm` in particular keeps its own
/// per-stream cuBLAS workspace, so it takes nothing from the caller.
fn no_workspace() -> Workspace<'static> {
    Workspace { ptr: DevicePtr { base: 0, byte_offset: 0 }, size: 0, lifetime: PhantomData }
}

/// Replays `graph` on `exec`'s stream and waits for it.
fn replay(exec: &Executor, stream: &dyn Stream, graph: &dyn ExecutableGraph) {
    // SAFETY: every address the graph recorded lives in an arena that outlives
    // this call.
    unsafe { exec.launch_graph(graph).unwrap() };
    stream.synchronize().unwrap();
}

fn assert_bits_eq(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "[{label}] length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "[{label}] index {i}: got {g}, want {w}");
    }
}

// ── replay semantics ────────────────────────────────────────────────────────

/// Capturing records instead of running; each replay re-reads the recorded
/// input addresses, so new contents give new results.
#[test]
fn replay_reads_current_contents_of_recorded_addresses() {
    let ctx = cpu_ctx();
    let stream = Arc::clone(ctx.default_stream());
    let exec = executor(&ctx);
    let mut arena = Arena::new(&ctx);
    let n = 64;
    let d = f32_desc(&[n]);
    let (a0, b0) = (values(n, 0), values(n, 1000));
    let a = arena.device_with(&*stream, &a0);
    let b = arena.device_with(&*stream, &b0);
    let out = arena.device_with(&*stream, &vec![0.0; n]);

    let graph = exec
        .capture(opts(), |ex| {
            ex.add(view_mut(out, d, &ctx), view(a, d, &ctx), view(b, d, &ctx)).map(drop)
        })
        .unwrap();
    assert_eq!(graph.node_count(), 1);
    assert_eq!(stream.capture_status().unwrap(), CaptureStatus::Idle);
    // Recorded, not run.
    assert_eq!(arena.read(&*stream, out, n), vec![0.0; n]);

    graph.upload(&*stream).unwrap();
    replay(&exec, &*stream, &*graph);
    let want: Vec<f32> = a0.iter().zip(&b0).map(|(x, y)| x + y).collect();
    assert_bits_eq("first replay", &arena.read(&*stream, out, n), &want);

    // Same addresses, new contents.
    let a1 = values(n, 5000);
    arena.write(&*stream, a, &a1);
    replay(&exec, &*stream, &*graph);
    let want: Vec<f32> = a1.iter().zip(&b0).map(|(x, y)| x + y).collect();
    assert_bits_eq("after rewrite", &arena.read(&*stream, out, n), &want);
}

/// The shapes a launch had at capture time are what every replay uses.
#[test]
fn replay_uses_shapes_frozen_at_capture() {
    let ctx = cpu_ctx();
    let stream = Arc::clone(ctx.default_stream());
    let exec = executor(&ctx);
    let mut arena = Arena::new(&ctx);
    let n = 32;
    let half = f32_desc(&[n / 2]);
    let a = arena.device_with(&*stream, &vec![1.0; n]);
    let b = arena.device_with(&*stream, &vec![2.0; n]);
    let out = arena.device_with(&*stream, &vec![-1.0; n]);

    // Only the first half is described at capture.
    let graph = exec
        .capture(opts(), |ex| {
            ex.add(view_mut(out, half, &ctx), view(a, half, &ctx), view(b, half, &ctx)).map(drop)
        })
        .unwrap();
    arena.write(&*stream, a, &vec![10.0; n]);
    replay(&exec, &*stream, &*graph);

    let got = arena.read(&*stream, out, n);
    assert!(got[..n / 2].iter().all(|&v| v == 12.0), "{got:?}");
    assert!(got[n / 2..].iter().all(|&v| v == -1.0), "tail must stay untouched: {got:?}");
}

/// Stream copies are recorded too, and a recorded host→device copy re-reads
/// its (pinned) source on every replay — the per-step input path.
#[test]
fn recorded_copy_rereads_its_host_source() {
    let ctx = cpu_ctx();
    let stream = Arc::clone(ctx.default_stream());
    let exec = executor(&ctx);
    let mut arena = Arena::new(&ctx);
    let n = 16;
    let d = f32_desc(&[n]);
    let host = arena.alloc(n * 4, MemoryKind::HostPinned);
    let set_host = |v: f32| unsafe {
        // SAFETY: `host` is a live pinned buffer of `n` f32s.
        std::slice::from_raw_parts_mut(host.base as *mut f32, n).fill(v)
    };
    let staged = arena.device(n);
    let b = arena.device_with(&*stream, &vec![1.0; n]);
    let out = arena.device(n);

    let graph = exec
        .capture(opts(), |ex| {
            ex.copy_h2d(view_mut(staged, d, &ctx), hal_api::memory::Workspace {
                ptr: host,
                size: n * 4,
                lifetime: PhantomData,
            })?;
            ex.add(view_mut(out, d, &ctx), view(staged, d, &ctx), view(b, d, &ctx)).map(drop)
        })
        .unwrap();
    assert_eq!(graph.node_count(), 2);

    for step in [3.0, 7.0] {
        set_host(step);
        replay(&exec, &*stream, &*graph);
        assert_bits_eq("step", &arena.read(&*stream, out, n), &vec![step + 1.0; n]);
    }
}

/// A graph launched on a capturing stream is recorded into that capture as a
/// single node.
#[test]
fn graph_launched_inside_a_capture_becomes_one_node() {
    let ctx = cpu_ctx();
    let stream = Arc::clone(ctx.default_stream());
    let exec = executor(&ctx);
    let mut arena = Arena::new(&ctx);
    let n = 8;
    let d = f32_desc(&[n]);
    let x = arena.device_with(&*stream, &vec![1.0; n]);

    // inner: x += x, twice.
    let inner = exec
        .capture(opts(), |ex| {
            ex.add(view_mut(x, d, &ctx), view(x, d, &ctx), view(x, d, &ctx))?;
            ex.add(view_mut(x, d, &ctx), view(x, d, &ctx), view(x, d, &ctx)).map(drop)
        })
        .unwrap();
    let outer = exec
        .capture(opts(), |ex| unsafe { ex.launch_graph(&*inner) })
        .unwrap();
    assert_eq!((inner.node_count(), outer.node_count()), (2, 1));
    assert_eq!(arena.read(&*stream, x, n), vec![1.0; n], "capturing ran nothing");

    replay(&exec, &*stream, &*outer);
    assert_eq!(arena.read(&*stream, x, n), vec![4.0; n]);
}

// ── what a capture rejects ──────────────────────────────────────────────────

/// Waits, queries, host callbacks, page-locked allocation and collectives are
/// rejected while capturing — and the capture survives every rejection.
#[test]
fn unrecordable_calls_are_rejected_and_the_capture_survives() {
    let ctx = cpu_ctx();
    let stream = Arc::clone(ctx.default_stream());
    let exec = executor(&ctx);
    let mut arena = Arena::new(&ctx);
    let n = 8;
    let d = f32_desc(&[n]);
    let x = arena.device_with(&*stream, &vec![1.0; n]);
    let out = arena.device(n);

    let ran = Arc::new(AtomicBool::new(false));
    let graph = exec
        .capture(opts(), |ex| {
            let violation = |r: Result<()>| {
                assert!(matches!(r, Err(KernelError::CaptureViolation { .. })), "{r:?}");
            };
            violation(stream.synchronize());
            violation(stream.synchronize_timeout(std::time::Duration::from_millis(1)));
            violation(stream.is_complete().map(drop));
            let flag = Arc::clone(&ran);
            violation(stream.enqueue_host_callback(Box::new(move || flag.store(true, Ordering::SeqCst))));
            violation(ex.pinned_scratch(64).map(drop));
            // An event recorded inside the capture is a graph marker, not a
            // point in time.
            let ev = stream.record_event()?;
            violation(ev.synchronize());
            violation(ev.is_complete().map(drop));

            assert_eq!(stream.capture_status()?, CaptureStatus::Active);
            ex.add(view_mut(out, d, &ctx), view(x, d, &ctx), view(x, d, &ctx)).map(drop)
        })
        .unwrap();
    assert!(!ran.load(Ordering::SeqCst), "a rejected callback must not run");
    replay(&exec, &*stream, &*graph);
    assert_eq!(arena.read(&*stream, out, n), vec![2.0; n]);
}

/// Cross-stream capture is not offered on the CPU backend: waiting on a
/// captured event from a stream outside the capture is refused.
#[test]
fn cross_stream_wait_on_a_captured_event_is_rejected() {
    let ctx = cpu_ctx();
    let stream = Arc::clone(ctx.default_stream());
    let other = ctx.create_stream(hal_api::stream::StreamPriority::Normal).unwrap();
    let cap = ctx.graph_capture().expect("cpu offers capture");

    cap.begin_capture(&*stream, opts()).unwrap();
    let ev = stream.record_event().unwrap();
    let r = other.wait_event(&*ev);
    assert!(matches!(r, Err(KernelError::CaptureViolation { .. })), "{r:?}");
    cap.abort_capture(&*stream).unwrap();
    // The other stream never entered capture.
    assert_eq!(other.capture_status().unwrap(), CaptureStatus::Idle);
}

// ── convergence of the capture itself ───────────────────────────────────────

#[test]
fn begin_and_end_must_pair_and_do_not_nest() {
    let ctx = cpu_ctx();
    let stream = Arc::clone(ctx.default_stream());
    let other = ctx.create_stream(hal_api::stream::StreamPriority::Normal).unwrap();
    let cap: &dyn GraphCapture = ctx.graph_capture().expect("cpu offers capture");

    // Ending or aborting a stream that is not capturing.
    assert!(matches!(cap.end_capture(&*stream), Err(KernelError::InvalidArgument { .. })));
    assert!(matches!(cap.abort_capture(&*stream), Err(KernelError::InvalidArgument { .. })));

    cap.begin_capture(&*stream, opts()).unwrap();
    // No nesting.
    assert!(matches!(
        cap.begin_capture(&*stream, opts()),
        Err(KernelError::CaptureViolation { .. })
    ));
    // Ending on a stream other than the capturing one.
    assert!(matches!(cap.end_capture(&*other), Err(KernelError::InvalidArgument { .. })));
    assert_eq!(stream.capture_status().unwrap(), CaptureStatus::Active);

    let graph = cap.end_capture(&*stream).unwrap();
    assert_eq!(graph.node_count(), 0);
    assert_eq!(graph.device(), ctx.device());
    assert_eq!(stream.capture_status().unwrap(), CaptureStatus::Idle);
}

/// A failing closure aborts the capture and surfaces its own error, leaving
/// the stream usable.
#[test]
fn executor_capture_aborts_and_keeps_the_first_error() {
    let ctx = cpu_ctx();
    let stream = Arc::clone(ctx.default_stream());
    let exec = executor(&ctx);

    let err = exec
        .capture(opts(), |_| Err(KernelError::Internal("boom".into())))
        .err()
        .unwrap();
    assert_eq!(err, KernelError::Internal("boom".into()));
    assert_eq!(stream.capture_status().unwrap(), CaptureStatus::Idle);

    // A panicking closure is cleaned up on unwind too.
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = exec.capture(opts(), |_| panic!("closure panicked"));
    }));
    assert!(caught.is_err());
    assert_eq!(stream.capture_status().unwrap(), CaptureStatus::Idle);

    // The stream captures again normally afterwards.
    assert!(exec.capture(opts(), |_| Ok(())).is_ok());
}

#[test]
fn sizing_mode_refuses_to_capture() {
    let ctx = cpu_ctx();
    let stream = Arc::clone(ctx.default_stream());
    let exec = Executor::sizing(Arc::clone(&ctx), Arc::clone(&stream));
    let r = exec.capture(opts(), |_| Ok(()));
    assert!(matches!(r, Err(KernelError::CaptureViolation { .. })));
    assert_eq!(stream.capture_status().unwrap(), CaptureStatus::Idle);
}

/// Launches recorded during a capture are traced once, marked `captured`; each
/// replay is traced once as `graph_launch`.
#[test]
fn trace_marks_recorded_launches_and_reports_replays_once() {
    #[derive(Default)]
    struct Recorder(Mutex<Vec<(&'static str, bool)>>);
    impl OpTrace for Recorder {
        fn on_launch(&self, call: &OpCall<'_>) {
            self.0.lock().unwrap().push((call.op, call.captured));
        }
    }

    let ctx = cpu_ctx();
    let stream = Arc::clone(ctx.default_stream());
    let mut exec = executor(&ctx);
    let rec = Arc::new(Recorder::default());
    exec.add_post_hook(rec.clone());
    let mut arena = Arena::new(&ctx);
    let d = f32_desc(&[4]);
    let x = arena.device_with(&*stream, &[1.0; 4]);

    let graph = exec
        .capture(opts(), |ex| {
            ex.add(view_mut(x, d, &ctx), view(x, d, &ctx), view(x, d, &ctx)).map(drop)
        })
        .unwrap();
    replay(&exec, &*stream, &*graph);
    replay(&exec, &*stream, &*graph);

    assert_eq!(
        *rec.0.lock().unwrap(),
        vec![("add", true), ("graph_launch", false), ("graph_launch", false)]
    );
}

// ── the caller's piecewise pattern ──────────────────────────────────────────

/// Two captured segments with an eager launch between them — how a caller
/// leaves an op it chose not to capture outside the graphs — match running
/// the whole sequence eagerly.
#[test]
fn piecewise_segments_around_an_eager_op_match_eager_execution() {
    let ctx = cpu_ctx();
    let stream = Arc::clone(ctx.default_stream());
    let exec = executor(&ctx);
    let mut arena = Arena::new(&ctx);
    let (rows, hidden) = (4, 32);
    let n = rows * hidden;
    let d = f32_desc(&[rows, hidden]);
    let wd = f32_desc(&[hidden]);
    let x = arena.device_with(&*stream, &values(n, 0));
    let y = arena.device_with(&*stream, &values(n, 100));
    let w = arena.device_with(&*stream, &values(hidden, 200));
    let (t, u, out) = (arena.device(n), arena.device(n), arena.device(n));

    // seg1: t = x + y | eager: u = sigmoid(t) * x | seg2: out = rms_norm(u, w)
    let seg1 = |ex: &Executor| ex.add(view_mut(t, d, &ctx), view(x, d, &ctx), view(y, d, &ctx)).map(drop);
    let middle = |ex: &Executor| {
        ex.sigmoid_and_mul(view_mut(u, d, &ctx), view(t, d, &ctx), view(x, d, &ctx)).map(drop)
    };
    let seg2 = |ex: &Executor| {
        ex.rms_norm(view_mut(out, d, &ctx), view(u, d, &ctx), view(w, wd, &ctx), 1e-6).map(drop)
    };

    let g1 = exec.capture(opts(), seg1).unwrap();
    let g2 = exec.capture(opts(), seg2).unwrap();

    for step in 0..2 {
        let xs = values(n, 1000 * (step + 1));
        arena.write(&*stream, x, &xs);

        seg1(&exec).unwrap();
        middle(&exec).unwrap();
        seg2(&exec).unwrap();
        let eager = arena.read(&*stream, out, n);

        arena.write(&*stream, out, &vec![0.0; n]);
        // SAFETY: all recorded buffers live in `arena`.
        unsafe {
            exec.launch_graph(&*g1).unwrap();
            middle(&exec).unwrap();
            exec.launch_graph(&*g2).unwrap();
        }
        let replayed = arena.read(&*stream, out, n);
        assert_bits_eq(&format!("step {step}"), &replayed, &eager);
    }
}

// ── per-group consistency: replay == eager ──────────────────────────────────

/// Runs `launch` eagerly, then captures it once and replays it, resetting the
/// output in between, for two different input contents. The replay must be
/// bit-identical to the eager run each time. `inputs` are rewritten per round;
/// `out` is the region compared.
fn check_replay_matches_eager(
    label: &str,
    arena: &mut Arena,
    exec: &Executor,
    stream: &dyn Stream,
    inputs: &[(DevicePtr, usize)],
    out: (DevicePtr, usize),
    launch: &dyn Fn(&Executor) -> Result<()>,
) {
    let graph = exec.capture(opts(), |ex| launch(ex)).unwrap();
    for round in 0..2 {
        for (i, &(ptr, len)) in inputs.iter().enumerate() {
            arena.write(stream, ptr, &values(len, 10_000 * (round + 1) + 777 * i));
        }
        arena.write(stream, out.0, &vec![0.0; out.1]);
        launch(exec).unwrap();
        let eager = arena.read(stream, out.0, out.1);

        arena.write(stream, out.0, &vec![0.0; out.1]);
        replay(exec, stream, &*graph);
        let replayed = arena.read(stream, out.0, out.1);
        assert_bits_eq(&format!("{label} round {round}"), &replayed, &eager);
    }
}

#[test]
fn elementwise_replay_matches_eager() {
    let ctx = cpu_ctx();
    let stream = Arc::clone(ctx.default_stream());
    let exec = executor(&ctx);
    let mut arena = Arena::new(&ctx);
    let n = 96;
    let d = f32_desc(&[n]);
    let (a, b, out) = (arena.device(n), arena.device(n), arena.device(n));
    check_replay_matches_eager("add", &mut arena, &exec, &*stream, &[(a, n), (b, n)], (out, n), &|ex| {
        ex.add(view_mut(out, d, &ctx), view(a, d, &ctx), view(b, d, &ctx)).map(drop)
    });
    check_replay_matches_eager(
        "sigmoid_and_mul",
        &mut arena,
        &exec,
        &*stream,
        &[(a, n), (b, n)],
        (out, n),
        &|ex| ex.sigmoid_and_mul(view_mut(out, d, &ctx), view(a, d, &ctx), view(b, d, &ctx)).map(drop),
    );
}

#[test]
fn norm_replay_matches_eager() {
    let ctx = cpu_ctx();
    let stream = Arc::clone(ctx.default_stream());
    let exec = executor(&ctx);
    let mut arena = Arena::new(&ctx);
    let (rows, hidden) = (3, 64);
    let n = rows * hidden;
    let (d, wd) = (f32_desc(&[rows, hidden]), f32_desc(&[hidden]));
    let (x, w, out) = (arena.device(n), arena.device(hidden), arena.device(n));
    let inputs = [(x, n), (w, hidden)];
    check_replay_matches_eager("rms_norm", &mut arena, &exec, &*stream, &inputs, (out, n), &|ex| {
        ex.rms_norm(view_mut(out, d, &ctx), view(x, d, &ctx), view(w, wd, &ctx), 1e-6).map(drop)
    });
    check_replay_matches_eager("gemma_rms_norm", &mut arena, &exec, &*stream, &inputs, (out, n), &|ex| {
        ex.gemma_rms_norm(view_mut(out, d, &ctx), view(x, d, &ctx), view(w, wd, &ctx), 1e-6).map(drop)
    });
}

#[test]
fn matmul_replay_matches_eager() {
    let ctx = cpu_ctx();
    let stream = Arc::clone(ctx.default_stream());
    let exec = executor(&ctx);
    let mut arena = Arena::new(&ctx);
    let (m, n, k) = (4, 6, 16);
    let (a, b, out) = (arena.device(m * k), arena.device(n * k), arena.device(m * n));
    let inputs = [(a, m * k), (b, n * k)];
    check_replay_matches_eager("gemm", &mut arena, &exec, &*stream, &inputs, (out, m * n), &|ex| {
        ex.gemm(
            view_mut(out, f32_desc(&[m, n]), &ctx),
            view(a, f32_desc(&[m, k]), &ctx),
            view(b, f32_desc(&[n, k]), &ctx),
            no_workspace(),
        )
        .map(drop)
    });
}

#[test]
fn transform_replay_matches_eager() {
    let ctx = cpu_ctx();
    let stream = Arc::clone(ctx.default_stream());
    let exec = executor(&ctx);
    let mut arena = Arena::new(&ctx);
    let (rows, cols) = (5, 8);
    let n = rows * cols;
    let (src, out) = (arena.device(n), arena.device(n));
    // A transposed view of `src`: the strided repack `materialize` exists for.
    let mut strides = Strides { rank: 2, strides: [0; MAX_RANK] };
    strides.strides[..2].copy_from_slice(&[1, rows as isize]);
    let src_desc = TensorDesc { dtype: DType::F32, shape: shape(&[cols, rows]), layout: Layout::Strided(strides) };
    check_replay_matches_eager("materialize", &mut arena, &exec, &*stream, &[(src, n)], (out, n), &|ex| {
        ex.materialize(view_mut(out, f32_desc(&[cols, rows]), &ctx), view(src, src_desc, &ctx)).map(drop)
    });
}

// ── CUDA leg ────────────────────────────────────────────────────────────────
//
// The same primitive on real stream capture. Built with the `cuda` feature and
// skipped when no device is visible. The primitive itself is driven by stream
// copies only, which need no kernel archive; the per-group consistency and
// piecewise checks below additionally need `velos_kernels` (elementwise,
// transform) and `flashinfer` (norm).

#[cfg(feature = "cuda")]
mod cuda {
    use super::*;
    use hal_api::stream::StreamPriority;
    use hal_api_cuda::CudaBackend;

    fn cuda_ctx() -> Option<Arc<dyn DeviceContext>> {
        let backend = CudaBackend;
        let device = *backend.devices().ok()?.first()?;
        Some(backend.open(device).unwrap())
    }

    macro_rules! ctx_or_skip {
        () => {
            match cuda_ctx() {
                Some(ctx) => ctx,
                None => {
                    eprintln!("no CUDA device visible — skipping");
                    return;
                }
            }
        };
    }

    #[test]
    fn cuda_reports_capture() {
        let ctx = ctx_or_skip!();
        assert!(ctx.capabilities().features.graph_capture);
        assert!(ctx.graph_capture().is_some());
    }

    /// Recorded copies re-read their sources on every replay, and capturing
    /// itself moves no bytes.
    #[test]
    fn cuda_replay_rereads_recorded_sources() {
        let ctx = ctx_or_skip!();
        let stream = ctx.create_stream(StreamPriority::Normal).unwrap();
        let exec = Executor::new(Arc::clone(&ctx), Arc::clone(&stream));
        let mut arena = Arena::new(&ctx);
        let n = 256;
        let host = arena.alloc(n * 4, MemoryKind::HostPinned);
        let set_host = |v: f32| unsafe {
            // SAFETY: `host` is a live pinned buffer of `n` f32s, and the stream
            // is synchronised whenever this runs.
            std::slice::from_raw_parts_mut(host.base as *mut f32, n).fill(v)
        };
        let (staged, out) = (arena.device(n), arena.device_with(&*stream, &vec![0.0; n]));

        let graph = exec
            .capture(opts(), |ex| {
                ex.copy_h2d(view_mut(staged, f32_desc(&[n]), &ctx), hal_api::memory::Workspace {
                    ptr: host,
                    size: n * 4,
                    lifetime: PhantomData,
                })?;
                stream.copy_d2d(out, staged, n * 4)
            })
            .unwrap();
        assert_eq!(graph.node_count(), 2);
        assert_eq!(arena.read(&*stream, out, n), vec![0.0; n], "capturing ran nothing");

        graph.upload(&*stream).unwrap();
        for step in [3.0, 7.0] {
            set_host(step);
            replay(&exec, &*stream, &*graph);
            assert_eq!(arena.read(&*stream, out, n), vec![step; n]);
        }
    }

    /// Waits, queries and host callbacks are refused before they reach the
    /// driver, so the capture survives them.
    #[test]
    fn cuda_unrecordable_calls_leave_the_capture_intact() {
        let ctx = ctx_or_skip!();
        let stream = ctx.create_stream(StreamPriority::Normal).unwrap();
        let exec = Executor::new(Arc::clone(&ctx), Arc::clone(&stream));
        let mut arena = Arena::new(&ctx);
        let n = 64;
        let src = arena.device_with(&*stream, &vec![5.0; n]);
        let out = arena.device_with(&*stream, &vec![0.0; n]);

        let graph = exec
            .capture(opts(), |ex| {
                let violation = |r: Result<()>| {
                    assert!(matches!(r, Err(KernelError::CaptureViolation { .. })), "{r:?}");
                };
                violation(stream.synchronize());
                violation(stream.synchronize_timeout(std::time::Duration::from_millis(1)));
                violation(stream.is_complete().map(drop));
                violation(stream.enqueue_host_callback(Box::new(|| {})));
                violation(ex.pinned_scratch(64).map(drop));
                let ev = stream.record_event()?;
                violation(ev.synchronize());
                violation(ev.is_complete().map(drop));
                assert_eq!(stream.capture_status()?, CaptureStatus::Active);
                stream.copy_d2d(out, src, n * 4)
            })
            .unwrap();
        replay(&exec, &*stream, &*graph);
        assert_eq!(arena.read(&*stream, out, n), vec![5.0; n]);
    }

    #[test]
    fn cuda_begin_and_end_must_pair_and_do_not_nest() {
        let ctx = ctx_or_skip!();
        let stream = ctx.create_stream(StreamPriority::Normal).unwrap();
        let cap = ctx.graph_capture().unwrap();

        assert!(matches!(cap.end_capture(&*stream), Err(KernelError::InvalidArgument { .. })));
        assert!(matches!(cap.abort_capture(&*stream), Err(KernelError::InvalidArgument { .. })));
        cap.begin_capture(&*stream, opts()).unwrap();
        assert!(matches!(
            cap.begin_capture(&*stream, opts()),
            Err(KernelError::CaptureViolation { .. })
        ));
        cap.abort_capture(&*stream).unwrap();
        assert_eq!(stream.capture_status().unwrap(), CaptureStatus::Idle);
    }

    /// cuBLAS `gemm` records and replays bit-identically to an eager run, once
    /// the stream has issued one GEMM outside a capture (which creates its
    /// persistent handle and workspace). Before that, a capture refuses it.
    #[test]
    fn cuda_gemm_replay_matches_eager_after_warmup() {
        use half::bf16;
        let ctx = ctx_or_skip!();
        let stream = ctx.create_stream(StreamPriority::Normal).unwrap();
        let exec = Executor::new(Arc::clone(&ctx), Arc::clone(&stream));
        let mut arena = Arena::new(&ctx);
        let (m, n, k) = (8, 16, 64);
        let bf = |dims: &[usize]| TensorDesc { dtype: DType::Bf16, shape: shape(dims), layout: Layout::Contiguous };
        // bf16 buffers sized in f32 units (2 bf16 per f32) keep the arena helpers.
        let half_len = |len: usize| len.div_ceil(2);
        let fill = |arena: &mut Arena, ptr: DevicePtr, len: usize, seed: usize| {
            let words: Vec<f32> = (0..half_len(len))
                .map(|i| {
                    let lo = bf16::from_f32(sample(seed + 2 * i)).to_bits() as u32;
                    let hi = bf16::from_f32(sample(seed + 2 * i + 1)).to_bits() as u32;
                    f32::from_bits(lo | (hi << 16))
                })
                .collect();
            arena.write(&*stream, ptr, &words);
        };
        let (a, b, out) = (arena.device(half_len(m * k)), arena.device(half_len(n * k)), arena.device(half_len(m * n)));
        let launch = |ex: &Executor| {
            ex.gemm(
                view_mut(out, bf(&[m, n]), &ctx),
                view(a, bf(&[m, k]), &ctx),
                view(b, bf(&[n, k]), &ctx),
                no_workspace(),
            )
            .map(drop)
        };

        // No handle on this stream yet: the capture refuses, and survives.
        let r = exec.capture(opts(), |ex| launch(ex));
        assert!(matches!(r, Err(KernelError::CaptureViolation { .. })), "{:?}", r.err());

        launch(&exec).unwrap(); // warm-up
        let graph = exec.capture(opts(), |ex| launch(ex)).unwrap();
        for round in 0..2 {
            fill(&mut arena, a, m * k, 10_000 * (round + 1));
            fill(&mut arena, b, n * k, 20_000 * (round + 1));
            launch(&exec).unwrap();
            let eager = arena.read(&*stream, out, half_len(m * n));
            arena.write(&*stream, out, &vec![0.0; half_len(m * n)]);
            replay(&exec, &*stream, &*graph);
            let replayed = arena.read(&*stream, out, half_len(m * n));
            assert_bits_eq(&format!("gemm round {round}"), &replayed, &eager);
        }
    }

    /// Fork/join through events: a second stream joins the capture by waiting
    /// on an event recorded in it, and must be joined back before the end.
    #[test]
    fn cuda_fork_join_captures_both_streams_and_unjoined_fork_invalidates() {
        let ctx = ctx_or_skip!();
        let main = ctx.create_stream(StreamPriority::Normal).unwrap();
        let side = ctx.create_stream(StreamPriority::Normal).unwrap();
        let cap = ctx.graph_capture().unwrap();
        let exec = Executor::new(Arc::clone(&ctx), Arc::clone(&main));
        let mut arena = Arena::new(&ctx);
        let n = 128;
        let (a, b) = (arena.device_with(&*main, &vec![1.0; n]), arena.device_with(&*main, &vec![2.0; n]));
        let (oa, ob) = (arena.device_with(&*main, &vec![0.0; n]), arena.device_with(&*main, &vec![0.0; n]));

        // Joined: both copies land in one graph.
        cap.begin_capture(&*main, opts()).unwrap();
        let fork = main.record_event().unwrap();
        side.wait_event(&*fork).unwrap();
        assert_eq!(side.capture_status().unwrap(), CaptureStatus::Active);
        main.copy_d2d(oa, a, n * 4).unwrap();
        side.copy_d2d(ob, b, n * 4).unwrap();
        let join = side.record_event().unwrap();
        main.wait_event(&*join).unwrap();
        let graph = cap.end_capture(&*main).unwrap();
        assert_eq!(side.capture_status().unwrap(), CaptureStatus::Idle);
        replay(&exec, &*main, &*graph);
        assert_eq!(arena.read(&*main, oa, n), vec![1.0; n]);
        assert_eq!(arena.read(&*main, ob, n), vec![2.0; n]);

        // Not joined back: the driver refuses to end the capture.
        cap.begin_capture(&*main, opts()).unwrap();
        let fork = main.record_event().unwrap();
        side.wait_event(&*fork).unwrap();
        side.copy_d2d(ob, b, n * 4).unwrap();
        let r = cap.end_capture(&*main);
        assert!(matches!(r, Err(KernelError::CaptureInvalidated { .. })), "{:?}", r.err());
        assert_eq!(main.capture_status().unwrap(), CaptureStatus::Idle);
    }

    /// [`check_replay_matches_eager`] after one eager warm-up, so lazy module
    /// loading and kernel attribute setup happen outside the capture (§6).
    #[cfg(all(feature = "velos_kernels", feature = "flashinfer"))]
    fn warm_then_check(
        label: &str,
        arena: &mut Arena,
        exec: &Executor,
        stream: &dyn Stream,
        inputs: &[(DevicePtr, usize)],
        out: (DevicePtr, usize),
        launch: &dyn Fn(&Executor) -> Result<()>,
    ) {
        launch(exec).unwrap();
        stream.synchronize().unwrap();
        check_replay_matches_eager(label, arena, exec, stream, inputs, out, launch);
    }

    /// Every CUDA op group the capability table marks capturable (other than
    /// Matmul, above) replays bit-identically to an eager run.
    #[test]
    #[cfg(all(feature = "velos_kernels", feature = "flashinfer"))]
    fn cuda_op_groups_replay_matches_eager() {
        let ctx = ctx_or_skip!();
        let stream = ctx.create_stream(StreamPriority::Normal).unwrap();
        let exec = Executor::new(Arc::clone(&ctx), Arc::clone(&stream));
        let mut arena = Arena::new(&ctx);

        // Elementwise. An odd length exercises both the vector body and the
        // scalar tail, which are separate launches.
        let n = 4096 + 3;
        let d = f32_desc(&[n]);
        let (a, b, out) = (arena.device(n), arena.device(n), arena.device(n));
        warm_then_check("add", &mut arena, &exec, &*stream, &[(a, n), (b, n)], (out, n), &|ex| {
            ex.add(view_mut(out, d, &ctx), view(a, d, &ctx), view(b, d, &ctx)).map(drop)
        });
        warm_then_check("sigmoid_and_mul", &mut arena, &exec, &*stream, &[(a, n), (b, n)], (out, n), &|ex| {
            ex.sigmoid_and_mul(view_mut(out, d, &ctx), view(a, d, &ctx), view(b, d, &ctx)).map(drop)
        });
        let (rows, hidden) = (8, 256);
        let (gate_up, act) = (arena.device(rows * 2 * hidden), arena.device(rows * hidden));
        let inputs = [(gate_up, rows * 2 * hidden)];
        warm_then_check("silu_and_mul", &mut arena, &exec, &*stream, &inputs, (act, rows * hidden), &|ex| {
            ex.silu_and_mul(view_mut(act, f32_desc(&[rows, hidden]), &ctx), view(gate_up, f32_desc(&[rows, 2 * hidden]), &ctx))
                .map(drop)
        });

        // Norm.
        let (xd, wd) = (f32_desc(&[rows, hidden]), f32_desc(&[hidden]));
        let (x, w, normed) = (arena.device(rows * hidden), arena.device(hidden), arena.device(rows * hidden));
        let inputs = [(x, rows * hidden), (w, hidden)];
        warm_then_check("rms_norm", &mut arena, &exec, &*stream, &inputs, (normed, rows * hidden), &|ex| {
            ex.rms_norm(view_mut(normed, xd, &ctx), view(x, xd, &ctx), view(w, wd, &ctx), 1e-6).map(drop)
        });
        warm_then_check("gemma_rms_norm", &mut arena, &exec, &*stream, &inputs, (normed, rows * hidden), &|ex| {
            ex.gemma_rms_norm(view_mut(normed, xd, &ctx), view(x, xd, &ctx), view(w, wd, &ctx), 1e-6).map(drop)
        });

        // Transform: a transposed (strided) view repacked to contiguous.
        let (r, c) = (37, 64);
        let (src, packed) = (arena.device(r * c), arena.device(r * c));
        let mut strides = Strides { rank: 2, strides: [0; MAX_RANK] };
        strides.strides[..2].copy_from_slice(&[1, r as isize]);
        let src_desc = TensorDesc { dtype: DType::F32, shape: shape(&[c, r]), layout: Layout::Strided(strides) };
        warm_then_check("materialize", &mut arena, &exec, &*stream, &[(src, r * c)], (packed, r * c), &|ex| {
            ex.materialize(view_mut(packed, f32_desc(&[c, r]), &ctx), view(src, src_desc, &ctx)).map(drop)
        });
    }

    /// PIECEWISE on real capture: two segment graphs around an eager op match
    /// running everything eagerly, also when replayed on a stream other than
    /// the one they were captured on.
    #[test]
    #[cfg(all(feature = "velos_kernels", feature = "flashinfer"))]
    fn cuda_piecewise_segments_match_eager_on_any_stream() {
        let ctx = ctx_or_skip!();
        let stream = ctx.create_stream(StreamPriority::Normal).unwrap();
        let other = ctx.create_stream(StreamPriority::Normal).unwrap();
        let exec = Executor::new(Arc::clone(&ctx), Arc::clone(&stream));
        let exec_other = Executor::new(Arc::clone(&ctx), Arc::clone(&other));
        let mut arena = Arena::new(&ctx);
        let (rows, hidden) = (16, 512);
        let n = rows * hidden;
        let (d, wd) = (f32_desc(&[rows, hidden]), f32_desc(&[hidden]));
        let x = arena.device_with(&*stream, &values(n, 0));
        let y = arena.device_with(&*stream, &values(n, 100));
        let w = arena.device_with(&*stream, &values(hidden, 200));
        let (t, u, out) = (arena.device(n), arena.device(n), arena.device(n));

        // seg1: t = x + y | eager: u = sigmoid(t) * x | seg2: out = rms_norm(u, w)
        let seg1 = |ex: &Executor| ex.add(view_mut(t, d, &ctx), view(x, d, &ctx), view(y, d, &ctx)).map(drop);
        let middle = |ex: &Executor| {
            ex.sigmoid_and_mul(view_mut(u, d, &ctx), view(t, d, &ctx), view(x, d, &ctx)).map(drop)
        };
        let seg2 = |ex: &Executor| {
            ex.rms_norm(view_mut(out, d, &ctx), view(u, d, &ctx), view(w, wd, &ctx), 1e-6).map(drop)
        };
        let eager = |ex: &Executor| {
            seg1(ex)?;
            middle(ex)?;
            seg2(ex)
        };

        eager(&exec).unwrap(); // warm-up
        stream.synchronize().unwrap();
        let g1 = exec.capture(opts(), seg1).unwrap();
        let g2 = exec.capture(opts(), seg2).unwrap();

        for (step, (ex, s)) in [(&exec, &stream), (&exec_other, &other), (&exec, &stream)].into_iter().enumerate() {
            arena.write(&*stream, x, &values(n, 1000 * (step + 1)));
            eager(&exec).unwrap();
            let want = arena.read(&*stream, out, n);

            arena.write(&*stream, out, &vec![0.0; n]);
            // SAFETY: all recorded buffers live in `arena`.
            unsafe {
                ex.launch_graph(&*g1).unwrap();
                middle(ex).unwrap();
                ex.launch_graph(&*g2).unwrap();
            }
            s.synchronize().unwrap();
            let got = arena.read(&*stream, out, n);
            assert_bits_eq(&format!("step {step}"), &got, &want);
        }
    }
}
