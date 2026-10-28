//! Software graph capture: record a stream's work as closures, replay them in
//! order.
//!
//! The CPU counterpart of CUDA stream capture, with the same observable
//! semantics so the engine's graph path runs — and is tested — on a host with no
//! GPU. While a [`CpuStream`] is capturing, every op's launch (see
//! [`submit`](crate::stream::submit)) and every copy is appended to the stream's
//! recording as a node instead of run; [`CpuExecGraph::launch`] runs the nodes
//! in recording order. A node holds the raw addresses and parameters of its
//! launch, never a borrow, so a replay re-reads whatever those addresses hold
//! *now* — exactly what a CUDA kernel or memcpy node does.
//!
//! Only work on this backend's streams can be recorded: a graph is per stream,
//! so work on another backend is never pulled into it.

use std::any::Any;
use std::sync::Arc;

use hal_api::device::DeviceId;
use hal_api::error::{KernelError, Result};
use hal_api::stream::{CaptureOptions, ExecutableGraph, GraphCapture, Stream};

use crate::stream::{CpuStream, Node};
use crate::BACKEND_NAME;

/// The context's [`GraphCapture`]: stateless, all state lives on the stream.
pub(crate) struct CpuGraphCapture {
    device: DeviceId,
}

impl CpuGraphCapture {
    pub(crate) fn new(device: DeviceId) -> Self {
        Self { device }
    }
}

/// Resolves `stream` to a [`CpuStream`] on `device`, or says why it is not one.
fn own_stream<'s>(op: &'static str, device: DeviceId, stream: &'s dyn Stream) -> Result<&'s CpuStream> {
    let cpu = stream
        .as_any()
        .downcast_ref::<CpuStream>()
        .ok_or(KernelError::ForeignHandle { op, backend: BACKEND_NAME })?;
    if cpu.device() != device {
        return Err(KernelError::DeviceMismatch { op, expected: device, actual: cpu.device() });
    }
    Ok(cpu)
}

impl GraphCapture for CpuGraphCapture {
    fn begin_capture(&self, stream: &dyn Stream, _opts: CaptureOptions) -> Result<()> {
        // Every capture mode behaves the same here: nothing outside the
        // capturing stream is affected by a capture in the first place.
        own_stream("begin_capture", self.device, stream)?.begin_capture()
    }

    fn end_capture(&self, stream: &dyn Stream) -> Result<Box<dyn ExecutableGraph>> {
        const OP: &str = "end_capture";
        let nodes = own_stream(OP, self.device, stream)?.end_capture(OP)?;
        Ok(Box::new(CpuExecGraph { device: self.device, nodes: nodes.into() }))
    }

    fn abort_capture(&self, stream: &dyn Stream) -> Result<()> {
        const OP: &str = "abort_capture";
        own_stream(OP, self.device, stream)?.end_capture(OP).map(drop)
    }
}

/// A recorded sequence of nodes. Shared (`Arc`) so a replay on a capturing
/// stream can record the whole graph as one node without copying it.
pub(crate) struct CpuExecGraph {
    device: DeviceId,
    nodes: Arc<[Node]>,
}

impl ExecutableGraph for CpuExecGraph {
    fn device(&self) -> DeviceId {
        self.device
    }

    unsafe fn launch(&self, stream: &dyn Stream) -> Result<()> {
        let stream = own_stream("graph_launch", self.device, stream)?;
        let nodes = self.nodes.clone();
        // One submission for the whole graph: run now, or — on a capturing
        // stream — recorded as a single node, the analogue of a child graph.
        stream.submit(move || {
            for node in nodes.iter() {
                node();
            }
        });
        Ok(())
    }

    fn upload(&self, stream: &dyn Stream) -> Result<()> {
        // Nothing lives off-host, so there is nothing to upload.
        own_stream("graph_upload", self.device, stream).map(drop)
    }

    fn node_count(&self) -> usize {
        self.nodes.len()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
