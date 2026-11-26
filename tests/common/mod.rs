//! Shared harness for the graph-capture feasibility tests (`graph_ops_*.rs`).
//!
//! The question each test asks of one operator is: *can the engine record it
//! into a CUDA graph and replay it?* [`check_capturable`] answers it the same
//! way for every operator, so the results are comparable:
//!
//! 1. run the body eagerly (also the warm-up that triggers lazy init) and keep
//!    its outputs as the expected values;
//! 2. zero the outputs, then run the body again between `begin_capture` and
//!    `end_capture`. An operator that cannot be captured fails here, and the
//!    error names the stage;
//! 3. the outputs must still be zero, since recording must not execute;
//! 4. `launch` the graph twice and require the outputs to match the eager run
//!    bit for bit both times;
//! 5. optionally change the inputs, compute the new expected values eagerly,
//!    and require a third replay to produce them. That proves the graph reads
//!    its inputs when it runs instead of baking in their values.
//!
//! Each test file uses a subset of this module.
#![allow(dead_code)]

use std::cell::RefCell;
use std::marker::PhantomData;
use std::sync::Arc;

use hal_api::Executor;
use hal_api::backend::{DeviceContext, KernelBackend};
use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::memory::{Allocation, MemoryKind};
use hal_api::shape::{Layout, MAX_RANK, Shape};
use hal_api::stream::{Stream, StreamPriority};
use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};

/// One open CUDA device with a compute stream, a side stream for host I/O that
/// never captures, and an executor bound to the compute stream.
pub struct Dev {
    pub ctx: Arc<dyn DeviceContext>,
    pub stream: Arc<dyn Stream>,
    side: Arc<dyn Stream>,
    pub exec: Executor,
    live: RefCell<Vec<Allocation>>,
}

impl Dev {
    /// Opens CUDA device `index`, or `None` (with a note) when there is none.
    pub fn open(index: usize) -> Option<Dev> {
        let backend = hal_api_cuda::CudaBackend;
        let devices = backend.devices().ok()?;
        let Some(&id) = devices.get(index) else {
            eprintln!("no CUDA device {index} visible - skipping");
            return None;
        };
        let ctx = backend.open(id).unwrap();
        let stream = ctx.create_stream(StreamPriority::Normal).unwrap();
        let side = ctx.create_stream(StreamPriority::Normal).unwrap();
        let exec = Executor::new(ctx.clone(), stream.clone());
        Some(Dev { ctx, stream, side, exec, live: RefCell::new(Vec::new()) })
    }

    pub fn device(&self) -> hal_api::device::DeviceId {
        self.ctx.device()
    }

    fn alloc(&self, bytes: usize, kind: MemoryKind) -> DevicePtr {
        let a = self.ctx.allocator().allocate(bytes.max(1), 256, kind).unwrap();
        let ptr = a.ptr;
        self.live.borrow_mut().push(a);
        ptr
    }

    /// A zero-initialised device buffer.
    pub fn device_buf(&self, bytes: usize) -> DevicePtr {
        let p = self.alloc(bytes, MemoryKind::Device);
        self.write(p, &vec![0u8; bytes]);
        p
    }

    pub fn pinned_buf(&self, bytes: usize) -> DevicePtr {
        self.alloc(bytes, MemoryKind::HostPinned)
    }

    /// Copies `bytes` into device memory at `dst` through a pinned bounce on the
    /// side stream, and waits for it.
    pub fn write(&self, dst: DevicePtr, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let bounce = self.alloc(bytes.len(), MemoryKind::HostPinned);
        // SAFETY: `bounce` is a fresh pinned allocation of `bytes.len()` bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), bounce.base as *mut u8, bytes.len()) };
        self.side.copy_h2d(dst, bounce, bytes.len()).unwrap();
        self.side.synchronize().unwrap();
    }

    pub fn read(&self, src: DevicePtr, len: usize) -> Vec<u8> {
        let bounce = self.alloc(len, MemoryKind::HostPinned);
        self.side.copy_d2h(bounce, src, len).unwrap();
        self.side.synchronize().unwrap();
        // SAFETY: the copy completed and `bounce` holds `len` bytes.
        unsafe { std::slice::from_raw_parts(bounce.base as *const u8, len).to_vec() }
    }

    /// A device buffer holding `bytes`.
    pub fn upload(&self, bytes: &[u8]) -> DevicePtr {
        let p = self.alloc(bytes.len(), MemoryKind::Device);
        self.write(p, bytes);
        p
    }

    pub fn upload_f32(&self, v: &[f32]) -> DevicePtr {
        self.upload(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
    }

    pub fn upload_i32(&self, v: &[i32]) -> DevicePtr {
        self.upload(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
    }

    /// Bf16 operands built from f32 values (round to nearest even).
    pub fn upload_bf16(&self, v: &[f32]) -> DevicePtr {
        self.upload(&v.iter().flat_map(|&x| half::bf16::from_f32(x).to_le_bytes()).collect::<Vec<_>>())
    }

    pub fn desc(dtype: DType, dims: &[usize]) -> TensorDesc {
        let mut shape = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
        shape.dims[..dims.len()].copy_from_slice(dims);
        TensorDesc { dtype, shape, layout: Layout::Contiguous }
    }

    pub fn tref<'a>(&self, ptr: DevicePtr, dtype: DType, dims: &[usize]) -> TensorRef<'a> {
        TensorRef { ptr, desc: Self::desc(dtype, dims), device: self.device(), lifetime: PhantomData }
    }

    pub fn tmut<'a>(&self, ptr: DevicePtr, dtype: DType, dims: &[usize]) -> TensorMut<'a> {
        TensorMut { ptr, desc: Self::desc(dtype, dims), device: self.device(), lifetime: PhantomData }
    }
}

impl Drop for Dev {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        let _ = self.side.synchronize();
        for a in self.live.borrow_mut().drain(..) {
            // SAFETY: every allocation came from this allocator and both
            // streams have drained.
            let _ = unsafe { self.ctx.allocator().deallocate(a) };
        }
    }
}

/// A buffer the body writes: its address and byte length.
pub type Out = (DevicePtr, usize);

fn snapshot(dev: &Dev, outs: &[Out]) -> Vec<Vec<u8>> {
    outs.iter().map(|&(p, n)| dev.read(p, n)).collect()
}

fn zero(dev: &Dev, outs: &[Out]) {
    for &(p, n) in outs {
        dev.write(p, &vec![0u8; n]);
    }
}

/// Runs the five-step check described in the module docs. `Ok` carries the
/// graph's node count; `Err` names the stage that failed and why.
pub fn check_capturable(
    dev: &Dev,
    name: &str,
    outs: &[Out],
    body: &dyn Fn(&Executor) -> Result<()>,
    change_inputs: Option<&dyn Fn(&Dev)>,
) -> std::result::Result<usize, String> {
    let capture = dev.ctx.graph_capture().ok_or("backend offers no graph capture")?;
    let stream = &*dev.stream;
    let run_eager = || -> std::result::Result<(), String> {
        body(&dev.exec).map_err(|e| format!("eager run failed: {e}"))?;
        dev.exec.synchronize().map_err(|e| format!("eager sync failed: {e}"))
    };

    run_eager()?;
    let expected = snapshot(dev, outs);
    if expected.iter().all(|b| b.iter().all(|&x| x == 0)) {
        return Err("eager outputs are all zero, so the check would prove nothing".into());
    }
    zero(dev, outs);

    capture.begin_capture(stream).map_err(|e| format!("begin_capture: {e}"))?;
    if let Err(e) = body(&dev.exec) {
        let _ = capture.abort_capture(stream);
        return Err(format!("during capture: {e}"));
    }
    let graph = capture.end_capture(stream).map_err(|e| format!("end_capture: {e}"))?;
    let nodes = graph.node_count();

    if snapshot(dev, outs).iter().any(|b| b.iter().any(|&x| x != 0)) {
        return Err("capture executed work eagerly (outputs changed while recording)".into());
    }
    for round in 1..=2 {
        graph.launch(stream).map_err(|e| format!("launch #{round}: {e}"))?;
        stream.synchronize().map_err(|e| format!("sync after launch #{round}: {e}"))?;
        if snapshot(dev, outs) != expected {
            return Err(format!("replay #{round} differs from the eager result"));
        }
        zero(dev, outs);
    }

    if let Some(change) = change_inputs {
        change(dev);
        run_eager()?;
        let expected2 = snapshot(dev, outs);
        if expected2 == expected {
            return Err("changing the inputs did not change the eager result".into());
        }
        zero(dev, outs);
        graph.launch(stream).map_err(|e| format!("launch after input change: {e}"))?;
        stream.synchronize().map_err(|e| format!("sync after input change: {e}"))?;
        if snapshot(dev, outs) != expected2 {
            return Err("replay after an input change does not match the eager result for the new inputs".into());
        }
    }
    eprintln!("[graph-ops] {name}: OK ({nodes} nodes)");
    Ok(nodes)
}

/// Fails the test with the stage and reason, prefixed by the operator name.
pub fn expect_capturable(name: &str, r: std::result::Result<usize, String>) {
    if let Err(e) = r {
        eprintln!("[graph-ops] {name}: FAIL - {e}");
        panic!("{name} is not graph-capturable: {e}");
    }
}
