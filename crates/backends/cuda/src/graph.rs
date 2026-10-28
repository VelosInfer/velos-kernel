//! Stream capture into CUDA Graphs: the CUDA implementation of
//! [`GraphCapture`] / [`ExecutableGraph`].
//!
//! A thin layer over the driver's stream capture. `begin_capture` puts a stream
//! into capture mode (`cuStreamBeginCapture_v2`); everything enqueued on it —
//! and on any stream that joins the capture through an event wait — is recorded
//! into a graph instead of run. `end_capture` closes the capture and
//! instantiates the graph (`cuGraphInstantiateWithFlags`), keeping only the
//! executable form. Nothing here knows about operators: what gets recorded is
//! whatever the caller enqueued.
//!
//! The only checks are on the capture itself (`docs/design/graph-capture.md`
//! §4.5): no nesting, ending only a stream that is capturing, and the driver's
//! own verdict at end time — an invalidated capture or a forked stream that was
//! never joined back surfaces as
//! [`KernelError::CaptureInvalidated`] (see `error.rs`).

use std::any::Any;
use std::sync::Arc;

use cudarc::driver::{CudaContext, sys};
use hal_api::device::DeviceId;
use hal_api::error::{KernelError, Result};
use hal_api::stream::{
    CaptureMode, CaptureOptions, CaptureStatus, ExecutableGraph, GraphCapture, Stream,
};

use crate::BACKEND_NAME;
use crate::error::{check, map_driver};
use crate::stream::CudaStreamHandle;

/// Resolves `stream` to one of this backend's streams on `device`.
fn own_stream<'s>(
    op: &'static str,
    device: DeviceId,
    stream: &'s dyn Stream,
) -> Result<&'s CudaStreamHandle> {
    let cuda = stream
        .as_any()
        .downcast_ref::<CudaStreamHandle>()
        .ok_or(KernelError::ForeignHandle { op, backend: BACKEND_NAME })?;
    if cuda.device() != device {
        return Err(KernelError::DeviceMismatch { op, expected: device, actual: cuda.device() });
    }
    Ok(cuda)
}

fn driver_mode(mode: CaptureMode) -> sys::CUstreamCaptureMode {
    use sys::CUstreamCaptureMode::*;
    match mode {
        CaptureMode::ThreadLocal => CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        CaptureMode::Global => CU_STREAM_CAPTURE_MODE_GLOBAL,
        CaptureMode::Relaxed => CU_STREAM_CAPTURE_MODE_RELAXED,
        // A mode added to the interface after this backend: fall back to the
        // interface's default.
        _ => CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
    }
}

/// The context's [`GraphCapture`]. Stateless beyond the context it binds:
/// capture state lives on the stream, in the driver.
pub(crate) struct CudaGraphCapture {
    device: DeviceId,
    ctx: Arc<CudaContext>,
}

impl CudaGraphCapture {
    pub(crate) fn new(device: DeviceId, ctx: Arc<CudaContext>) -> Self {
        Self { device, ctx }
    }

    /// Resolves `stream`, binds the context, and reports the stream's capture
    /// state — the preamble every entry point shares.
    fn prepare<'s>(
        &self,
        op: &'static str,
        stream: &'s dyn Stream,
    ) -> Result<(&'s CudaStreamHandle, CaptureStatus)> {
        let cuda = own_stream(op, self.device, stream)?;
        self.ctx.bind_to_thread().map_err(|e| map_driver(op, e))?;
        let status = cuda.capture_status()?;
        Ok((cuda, status))
    }

    /// Closes the capture on `stream`, handing back the recorded graph (owned by
    /// the caller) or the driver's verdict on why there is none.
    fn close(op: &'static str, stream: &CudaStreamHandle) -> Result<sys::CUgraph> {
        let mut graph: sys::CUgraph = std::ptr::null_mut();
        let status = unsafe { sys::cuStreamEndCapture(stream.raw(), &mut graph) };
        if status != sys::CUresult::CUDA_SUCCESS {
            // An invalidated capture hands back no graph, but release one if the
            // driver did produce it.
            if !graph.is_null() {
                let _ = unsafe { sys::cuGraphDestroy(graph) };
            }
            check(op, status)?;
        }
        Ok(graph)
    }
}

/// Fails unless `stream` is capturing, the precondition of end and abort.
fn require_capturing(op: &'static str, status: CaptureStatus) -> Result<()> {
    if status == CaptureStatus::Idle {
        return Err(KernelError::InvalidArgument {
            op,
            detail: "the stream is not capturing".into(),
        });
    }
    Ok(())
}

impl GraphCapture for CudaGraphCapture {
    fn begin_capture(&self, stream: &dyn Stream, opts: CaptureOptions) -> Result<()> {
        const OP: &str = "begin_capture";
        let (cuda, status) = self.prepare(OP, stream)?;
        if status != CaptureStatus::Idle {
            return Err(KernelError::CaptureViolation {
                op: OP,
                reason: "the stream is already capturing; captures do not nest",
            });
        }
        check(OP, unsafe { sys::cuStreamBeginCapture_v2(cuda.raw(), driver_mode(opts.mode)) })
    }

    fn end_capture(&self, stream: &dyn Stream) -> Result<Box<dyn ExecutableGraph>> {
        const OP: &str = "end_capture";
        let (cuda, status) = self.prepare(OP, stream)?;
        require_capturing(OP, status)?;
        let graph = Self::close(OP, cuda)?;

        // The template graph is only needed until it is instantiated; release
        // it on every path out of here.
        struct Template(sys::CUgraph);
        impl Drop for Template {
            fn drop(&mut self) {
                let _ = unsafe { sys::cuGraphDestroy(self.0) };
            }
        }
        let template = Template(graph);

        let mut node_count: usize = 0;
        check(OP, unsafe {
            sys::cuGraphGetNodes(template.0, std::ptr::null_mut(), &mut node_count)
        })?;
        let mut exec: sys::CUgraphExec = std::ptr::null_mut();
        // No instantiate flags: uploading is `ExecutableGraph::upload`'s job
        // (`CUDA_GRAPH_INSTANTIATE_FLAG_UPLOAD` is only honoured by
        // `cuGraphInstantiateWithParams`), and nothing else here needs one.
        check(OP, unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, template.0, 0) })?;
        Ok(Box::new(CudaExecGraph {
            device: self.device,
            ctx: self.ctx.clone(),
            exec,
            node_count,
        }))
    }

    fn abort_capture(&self, stream: &dyn Stream) -> Result<()> {
        const OP: &str = "abort_capture";
        let (cuda, status) = self.prepare(OP, stream)?;
        require_capturing(OP, status)?;
        match Self::close(OP, cuda) {
            Ok(graph) => {
                let _ = unsafe { sys::cuGraphDestroy(graph) };
                Ok(())
            }
            // Discarding an invalidated capture is exactly what abort is for.
            Err(KernelError::CaptureInvalidated { .. }) => Ok(()),
            Err(e) => Err(e),
        }
    }
}

/// An instantiated graph (`CUgraphExec`).
pub(crate) struct CudaExecGraph {
    device: DeviceId,
    /// Keeps the context the graph was instantiated in alive until it is
    /// destroyed.
    ctx: Arc<CudaContext>,
    exec: sys::CUgraphExec,
    node_count: usize,
}

// SAFETY: a `CUgraphExec` is an opaque driver handle usable from any thread;
// the driver serialises launches of the same executable graph itself.
unsafe impl Send for CudaExecGraph {}
unsafe impl Sync for CudaExecGraph {}

impl Drop for CudaExecGraph {
    fn drop(&mut self) {
        // Safe while a launch is still in flight: the driver defers the release
        // until the graph's work completes.
        let _ = unsafe { sys::cuGraphExecDestroy(self.exec) };
    }
}

impl ExecutableGraph for CudaExecGraph {
    fn device(&self) -> DeviceId {
        self.device
    }

    unsafe fn launch(&self, stream: &dyn Stream) -> Result<()> {
        const OP: &str = "graph_launch";
        let cuda = own_stream(OP, self.device, stream)?;
        self.ctx.bind_to_thread().map_err(|e| map_driver(OP, e))?;
        check(OP, unsafe { sys::cuGraphLaunch(self.exec, cuda.raw()) })
    }

    fn upload(&self, stream: &dyn Stream) -> Result<()> {
        const OP: &str = "graph_upload";
        let cuda = own_stream(OP, self.device, stream)?;
        self.ctx.bind_to_thread().map_err(|e| map_driver(OP, e))?;
        check(OP, unsafe { sys::cuGraphUpload(self.exec, cuda.raw()) })
    }

    fn node_count(&self) -> usize {
        self.node_count
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
