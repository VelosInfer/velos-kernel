//! Graph capture and replay on the CUDA backend (`cuda` feature and a visible
//! GPU), plus the CPU backend's statement that it offers none.
//!
//! The CPU reference backend does not support graph mode: its operators run
//! inline and ignore the stream, so there is nothing to record.
//!
//! The captured content is stream copies (host-pinned -> device -> device). The
//! checks are the contract an engine relies on: recording defers the work, each
//! launch re-runs it against the current contents of its operands, and misuse is
//! reported as an error rather than corrupting the stream.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use hal_api::backend::{DeviceContext, KernelBackend};
use hal_api::error::{KernelError, Result};
use hal_api::memory::{Allocation, MemoryKind};
use hal_api::stream::{Stream, StreamPriority};
use hal_api::tensor::DevicePtr;

const LEN: usize = 16;

/// One context per device of every backend that offers graphs.
fn contexts() -> Vec<Arc<dyn DeviceContext>> {
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut all = Vec::new();
    #[cfg(feature = "cuda")]
    {
        let cuda = hal_api_cuda::CudaBackend;
        match cuda.devices() {
            Ok(devices) if !devices.is_empty() => {
                all.extend(devices.into_iter().map(|d| cuda.open(d).unwrap()));
            }
            _ => eprintln!("no CUDA device visible - skipping"),
        }
    }
    all
}

/// The flag and the accessor agree on the CPU backend: no graph support.
#[test]
fn cpu_backend_does_not_offer_graphs() {
    let cpu = hal_api_cpu::CpuBackend;
    let ctx = cpu.open(cpu.devices().unwrap()[0]).unwrap();
    assert!(!ctx.capabilities().features.graph_capture);
    assert!(ctx.graph_capture().is_none());
}

fn alloc(ctx: &Arc<dyn DeviceContext>, kind: MemoryKind) -> Allocation {
    ctx.allocator().allocate(LEN, 256, kind).unwrap()
}

fn at(a: &Allocation) -> DevicePtr {
    a.ptr
}

/// Writes `bytes` into host-pinned memory. Pinned memory is host-addressable on
/// every backend (`base` is the address).
fn write_pinned(pinned: &Allocation, bytes: [u8; LEN]) {
    // SAFETY: `pinned` is a live `LEN`-byte host allocation nothing is copying.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), pinned.ptr.base as *mut u8, LEN) }
}

fn read_pinned(pinned: &Allocation) -> [u8; LEN] {
    let mut out = [0u8; LEN];
    // SAFETY: as in `write_pinned`; the caller has synchronised the copy that fills it.
    unsafe { std::ptr::copy_nonoverlapping(pinned.ptr.base as *const u8, out.as_mut_ptr(), LEN) }
    out
}

/// Reads a device allocation back through a pinned bounce buffer on `side`, a
/// stream that is never capturing.
fn download(ctx: &Arc<dyn DeviceContext>, side: &dyn Stream, src: &Allocation) -> [u8; LEN] {
    let bounce = alloc(ctx, MemoryKind::HostPinned);
    side.copy_d2h(at(&bounce), at(src), LEN).unwrap();
    side.synchronize().unwrap();
    let out = read_pinned(&bounce);
    // SAFETY: the copy has completed and nothing else refers to `bounce`.
    unsafe { ctx.allocator().deallocate(bounce).unwrap() };
    out
}

fn upload(ctx: &Arc<dyn DeviceContext>, side: &dyn Stream, dst: &Allocation, bytes: [u8; LEN]) {
    let bounce = alloc(ctx, MemoryKind::HostPinned);
    write_pinned(&bounce, bytes);
    side.copy_h2d(at(dst), at(&bounce), LEN).unwrap();
    side.synchronize().unwrap();
    // SAFETY: the copy has completed and nothing else refers to `bounce`.
    unsafe { ctx.allocator().deallocate(bounce).unwrap() };
}

fn free(ctx: &Arc<dyn DeviceContext>, allocations: impl IntoIterator<Item = Allocation>) {
    for a in allocations {
        // SAFETY: every launch that referred to these has been synchronised.
        unsafe { ctx.allocator().deallocate(a).unwrap() };
    }
}

/// Recording defers the copies, and every `launch` re-runs them against the
/// *current* contents of their operands, including a host-pinned source that
/// changes between launches. That last part is how an engine feeds a captured
/// decode step its next batch.
#[test]
fn replay_rereads_its_inputs() -> Result<()> {
    for ctx in contexts() {
        let name = ctx.backend_name();
        assert!(ctx.capabilities().features.graph_capture, "[{name}] flag");
        let capture = ctx.graph_capture().expect("flag implies accessor");
        let cap = ctx.create_stream(StreamPriority::Normal)?;
        let side = ctx.create_stream(StreamPriority::Normal)?;
        let (pinned, mid, out) = (
            alloc(&ctx, MemoryKind::HostPinned),
            alloc(&ctx, MemoryKind::Device),
            alloc(&ctx, MemoryKind::Device),
        );
        upload(&ctx, &*side, &mid, [0; LEN]);
        upload(&ctx, &*side, &out, [0; LEN]);
        write_pinned(&pinned, [1; LEN]);

        capture.begin_capture(&*cap)?;
        cap.copy_h2d(at(&mid), at(&pinned), LEN)?;
        cap.copy_d2d(at(&out), at(&mid), LEN)?;
        let graph = capture.end_capture(&*cap)?;
        assert_eq!(graph.node_count(), 2, "[{name}] node count");
        assert_eq!(download(&ctx, &*side, &out), [0; LEN], "[{name}] capture defers the work");

        graph.launch(&*cap)?;
        cap.synchronize()?;
        assert_eq!(download(&ctx, &*side, &out), [1; LEN], "[{name}] first replay");

        write_pinned(&pinned, [9; LEN]);
        graph.launch(&*cap)?;
        cap.synchronize()?;
        assert_eq!(download(&ctx, &*side, &out), [9; LEN], "[{name}] second replay sees new input");

        // The same executable replays on a different stream of the device.
        upload(&ctx, &*side, &out, [0; LEN]);
        write_pinned(&pinned, [4; LEN]);
        graph.launch(&*side)?;
        side.synchronize()?;
        assert_eq!(download(&ctx, &*side, &out), [4; LEN], "[{name}] replay on another stream");

        drop(graph);
        free(&ctx, [pinned, mid, out]);
    }
    Ok(())
}

/// A graph can move between streams of its own partition, never between
/// two distinct Green Contexts (including two splits of equal width).
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device with Green Context support"]
fn green_graph_preserves_its_partition() -> Result<()> {
    let devices = contexts();
    assert!(!devices.is_empty(), "requires a GPU");
    for ctx in devices {
        let root = ctx.root_partition().expect("requires Green Contexts");
        let (one, _) = root.split_off(root.min_partition_units())?;
        let (other, _) = root.split_off(root.min_partition_units())?;
        let stream = one.create_stream(StreamPriority::Normal)?;
        let sibling = one.create_stream(StreamPriority::Normal)?;
        let foreign = other.create_stream(StreamPriority::Normal)?;
        let dst = alloc(&ctx, MemoryKind::Device);
        let capture = ctx.graph_capture().unwrap();
        capture.begin_capture(&*stream)?;
        stream.memset_d8(at(&dst), 7, LEN)?;
        let graph = capture.end_capture(&*stream)?;
        drop(stream);
        assert!(matches!(graph.launch(&*foreign), Err(KernelError::InvalidArgument { .. })));
        assert!(matches!(graph.launch(&**ctx.default_stream()), Err(KernelError::InvalidArgument { .. })));
        graph.launch(&*sibling)?;
        sibling.synchronize()?;
        assert_eq!(download(&ctx, &**ctx.default_stream(), &dst), [7; LEN]);
        drop(graph);
        free(&ctx, [dst]);
    }
    Ok(())
}

/// The state machine, and what must fail while a stream is capturing. After
/// every kind of failure the stream is usable again.
#[test]
fn misuse_is_an_error_and_leaves_the_stream_usable() -> Result<()> {
    for ctx in contexts() {
        let name = ctx.backend_name();
        let capture = ctx.graph_capture().unwrap();
        let s = ctx.create_stream(StreamPriority::Normal)?;

        assert!(
            matches!(
                capture.end_capture(&*s),
                Err(KernelError::InvalidArgument { op: "graph.end_capture", .. })
            ),
            "[{name}] end without begin"
        );
        capture.abort_capture(&*s)?; // a no-op when not capturing

        capture.begin_capture(&*s)?;
        assert!(
            matches!(
                capture.begin_capture(&*s),
                Err(KernelError::InvalidArgument { op: "graph.begin_capture", .. })
            ),
            "[{name}] begin twice"
        );

        // A one-shot callback cannot be replayed; it must not run and must not
        // be captured.
        let ran = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&ran);
        let rejected = s.enqueue_host_callback(Box::new(move || flag.store(true, Ordering::SeqCst)));
        assert!(
            matches!(
                rejected,
                Err(KernelError::InvalidArgument { op: "stream.enqueue_host_callback", .. })
            ),
            "[{name}] host callback while capturing"
        );
        // Synchronising a capturing stream is an error (on CUDA it also
        // invalidates the capture, which `abort_capture` must still clear).
        assert!(s.synchronize().is_err(), "[{name}] synchronize while capturing");
        capture.abort_capture(&*s)?;
        assert!(!ran.load(Ordering::SeqCst), "[{name}] callback must not have run");

        s.synchronize()?;
        assert!(s.is_complete()?, "[{name}] usable after abort");
        capture.begin_capture(&*s)?;
        let empty = capture.end_capture(&*s)?;
        assert_eq!(empty.node_count(), 0, "[{name}] empty graph");
        empty.launch(&*s)?;
        s.synchronize()?;
    }
    Ok(())
}
