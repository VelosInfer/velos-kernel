//! CUDA graph capture and replay, on top of the driver's stream-capture API.
//!
//! `begin_capture` switches one stream into capture mode
//! (`cuStreamBeginCapture`): from then on the driver records what is enqueued on
//! it into a graph instead of running it. `end_capture` closes the recording
//! (`cuStreamEndCapture`), instantiates it (`cuGraphInstantiateWithFlags`) and
//! returns the executable. `launch` is a single `cuGraphLaunch`.
//!
//! # Capture mode
//!
//! Capture runs in `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`. `GLOBAL` would make an
//! unrelated thread's `cuMemAlloc` fail while any thread captures, and the engine
//! drives one worker thread per device (tensor parallelism), so one rank
//! capturing must not break another rank allocating. `THREAD_LOCAL` only polices
//! the capturing thread, which is the one thing the engine controls.
//!
//! # Errors and invariants
//!
//! - Misuse that the driver would report as an opaque code is checked first and
//!   reported as [`KernelError::InvalidArgument`]: beginning twice, ending when
//!   not capturing.
//! - `abort_capture` on a stream that is not capturing is a no-op, so an error
//!   path can always call it.
//! - A host callback is rejected while capturing (`stream.rs`): it is one-shot,
//!   and a graph would run it on every replay.
//! - Launching a graph onto a stream that is itself capturing is allowed; the
//!   driver nests it as a child graph.
//!
//! The executable owns its `CUgraphExec` and releases it on drop. The driver
//! defers that release until any launch still in flight has finished. The
//! intermediate `CUgraph` is released as soon as it has been instantiated.
//!
//! Replay reuses the addresses recorded at capture time, so operands must stay
//! live and unmoved for as long as the executable is launched (see
//! [`GraphCapture`]).

use std::any::Any;
use std::sync::Arc;

use cudarc::driver::{CudaContext, DriverError, sys};
use hal_api::device::DeviceId;
use hal_api::error::{KernelError, Result};
use hal_api::stream::{ExecutableGraph, GraphCapture, Stream};

use crate::BACKEND_NAME;
use crate::error::{check, map_driver};
use crate::stream::CudaStreamHandle;

/// Recovers this backend's stream from the interface handle, checking that it
/// belongs to `device`.
fn cuda_stream<'a>(
    op: &'static str,
    device: DeviceId,
    stream: &'a dyn Stream,
) -> Result<&'a CudaStreamHandle> {
    let handle = stream
        .as_any()
        .downcast_ref::<CudaStreamHandle>()
        .ok_or(KernelError::ForeignHandle {
            op,
            backend: BACKEND_NAME,
        })?;
    if stream.device() != device {
        return Err(KernelError::DeviceMismatch {
            op,
            expected: device,
            actual: stream.device(),
        });
    }
    Ok(handle)
}

/// A `CUgraph` released on drop. Null (nothing was recorded or capture was
/// invalidated) is a no-op.
struct OwnedGraph(sys::CUgraph);

impl Drop for OwnedGraph {
    fn drop(&mut self) {
        if !self.0.is_null() {
            let _ = unsafe { sys::cuGraphDestroy(self.0) };
        }
    }
}

impl OwnedGraph {
    /// Top-level node count, for [`ExecutableGraph::node_count`].
    fn node_count(&self, op: &'static str) -> Result<usize> {
        let mut count: usize = 0;
        check(op, unsafe {
            sys::cuGraphGetNodes(self.0, std::ptr::null_mut(), &mut count)
        })?;
        Ok(count)
    }
}

/// Programmatic dependent launch for a captured graph.
///
/// A kernel that follows another on a stream normally starts when the first has
/// finished and flushed. A *programmatic* edge lets the second launch as soon as
/// the first's blocks have all exited (or called `griddepcontrol.launch_dependents`),
/// so its launch and ramp-up overlap the first's tail; the second then calls
/// `griddepcontrol.wait` (`pdl_wait()` in the kernels' sources) before reading what
/// the first wrote. That makes the edge safe only for kernels that wait, so
/// [`WAITING`] names those, and only edges *into* them from another kernel node are
/// converted. Enabled by default on SM90 and newer; `VELOS_PDL=0` disables
/// graph-edge conversion.
mod pdl {
    use std::collections::HashMap;
    use std::ffi::{CStr, c_char};

    use super::*;

    /// Substrings of the (mangled) names of kernels that wait before reading
    /// predecessor outputs. Keep this list in sync with the native kernels and
    /// the patched FlashInfer entry points.
    const WAITING: &[&str] = &[
        "AddVecKernel",
        "AddScalarKernel",
        "SigmoidMulVecKernel",
        "SigmoidMulScalarKernel",
        "SiluMulVecKernel",
        "SiluMulScalarKernel",
        "MaterializeVecKernel",
        "MaterializeKernel",
        "CastKernel",
        "EmbeddingGatherKernel",
        "QuantizeFp8Kernel",
        "ArgmaxKernel",
        "PagedKvAppendKernel",
        "permute_kernel",
        "permute_count_kernel",
        "permute_scan_kernel",
        "permute_fill_kernel",
        "permute_gather_small_kernel",
        "gather_kernel",
        "unpermute_kernel",
        "group_gemm_args_kernel",
        "group_gemm_args_compact_kernel",
        "l2_norm_kernel",
        "rms_norm_gated_kernel",
        "gdn_gating_kernel",
        "causal_conv1d_kernel",
        "causal_conv1d_dilated_kernel",
        "gemma_rms_norm_grouped_warp_kernel",
        "gemma_rms_norm_grouped_block_kernel",
        "scaled_silu_kernel",
        "hc_widen_kernel",
        "hc_mix_reduce_kernel",
        "hc_combine_kernel",
        "ple_gate_mul_warp_kernel",
        "ple_gate_mul_block_kernel",
        "embedding_fp8_kernel",
        "ple_ngram_hash_kernel",
        "rope_single_kernel",
        "qsa_compress_k_append_kernel",
        "qsa_indexer_select_kernel",
        "qsa_sparse_paged_attention_kernel",
        "gated_delta_decode_kernel",
        "gdn_chunk_prep_kernel",
        "gdn_scan_sm90_kernel",
        "topkGating",
        "moeSoftmax",
        "moeTopK",
        "BatchQKApplyRotaryPosIdsKernel",
        "BatchQKApplyRotaryPosIdsHeadParallelismKernel",
        "BatchPrefillWithPagedKVCacheKernel",
        // Length prefix avoids matching FA2's SinglePrefillWithKVCacheKernel.
        "24PrefillWithKVCacheKernel",
        "PersistentVariableLengthMergeStatesKernel",
        // FlashInfer's norm kernel executes `griddepcontrol.wait` itself, launched
        // programmatically or not.
        "RMSNormKernel",
    ];

    pub(super) fn enabled(op: &'static str, ctx: &CudaContext) -> Result<bool> {
        if std::env::var_os("VELOS_PDL").is_some_and(|v| v == "0") {
            return Ok(false);
        }
        // The native waits compile to no-ops before Hopper, so those devices
        // must retain ordinary completion dependencies.
        let major = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .map_err(|e| map_driver(op, e))?;
        Ok(major >= 9)
    }

    /// The kernel's name, or `None` for a node that is not a kernel node.
    fn kernel_name(node: sys::CUgraphNode) -> Option<String> {
        // SAFETY: plain out-parameters; a non-kernel node makes the call fail.
        unsafe {
            let mut p: sys::CUDA_KERNEL_NODE_PARAMS = std::mem::zeroed();
            if sys::cuGraphKernelNodeGetParams_v2(node, &mut p) != sys::CUresult::CUDA_SUCCESS {
                return None;
            }
            let mut name: *const c_char = std::ptr::null();
            let status = if !p.func.is_null() {
                sys::cuFuncGetName(&mut name, p.func)
            } else if !p.kern.is_null() {
                sys::cuKernelGetName(&mut name, p.kern)
            } else {
                return Some(String::new());
            };
            if status != sys::CUresult::CUDA_SUCCESS || name.is_null() {
                return Some(String::new());
            }
            Some(CStr::from_ptr(name).to_string_lossy().into_owned())
        }
    }

    /// Turns every ordinary kernel -> waiting-kernel edge of `graph` into a
    /// programmatic one. Returns `(edges, converted)`.
    pub(super) fn convert(op: &'static str, graph: sys::CUgraph) -> Result<(usize, usize)> {
        let mut n = 0usize;
        check(op, unsafe { sys::cuGraphGetEdges_v2(graph, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), &mut n) })?;
        if n == 0 {
            return Ok((0, 0));
        }
        let none = sys::CUgraphEdgeData_st { from_port: 0, to_port: 0, type_: 0, reserved: [0; 5] };
        let (mut from, mut to, mut data) = (vec![std::ptr::null_mut(); n], vec![std::ptr::null_mut(); n], vec![none; n]);
        check(op, unsafe { sys::cuGraphGetEdges_v2(graph, from.as_mut_ptr(), to.as_mut_ptr(), data.as_mut_ptr(), &mut n) })?;
        let mut names: HashMap<usize, Option<String>> = HashMap::new();
        let mut name_of = |node: sys::CUgraphNode| names.entry(node as usize).or_insert_with(|| kernel_name(node)).clone();
        let (mut f, mut t) = (Vec::new(), Vec::new());
        for i in 0..n {
            if data[i].type_ != 0 {
                continue;
            }
            let waits = name_of(to[i]).is_some_and(|s| WAITING.iter().any(|w| s.contains(w)));
            if waits && name_of(from[i]).is_some() {
                f.push(from[i]);
                t.push(to[i]);
            }
        }
        if f.is_empty() {
            return Ok((n, 0));
        }
        let old = vec![none; f.len()];
        let new = vec![
            sys::CUgraphEdgeData_st {
                from_port: sys::CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC as u8,
                to_port: 0,
                type_: sys::CUgraphDependencyType::CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC as u8,
                reserved: [0; 5],
            };
            f.len()
        ];
        check(op, unsafe { sys::cuGraphRemoveDependencies_v2(graph, f.as_ptr(), t.as_ptr(), old.as_ptr(), f.len()) })?;
        check(op, unsafe { sys::cuGraphAddDependencies_v2(graph, f.as_ptr(), t.as_ptr(), new.as_ptr(), f.len()) })?;
        Ok((n, f.len()))
    }
}

/// The context's graph-capture entry point.
pub(crate) struct CudaGraphCapture {
    device: DeviceId,
    ctx: Arc<CudaContext>,
}

impl CudaGraphCapture {
    pub(crate) fn new(device: DeviceId, ctx: Arc<CudaContext>) -> Self {
        Self { device, ctx }
    }
}

fn not_capturing(op: &'static str) -> KernelError {
    KernelError::InvalidArgument {
        op,
        detail: "stream is not capturing".into(),
    }
}

impl GraphCapture for CudaGraphCapture {
    fn begin_capture(&self, stream: &dyn Stream) -> Result<()> {
        const OP: &str = "graph.begin_capture";
        let s = cuda_stream(OP, self.device, stream)?;
        let _binding = s.enter_context()?;
        if s.is_capturing(OP)? {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: "stream is already capturing".into(),
            });
        }
        check(OP, unsafe {
            sys::cuStreamBeginCapture_v2(
                s.raw(),
                sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
        })
    }

    fn end_capture(&self, stream: &dyn Stream) -> Result<Box<dyn ExecutableGraph>> {
        const OP: &str = "graph.end_capture";
        let s = cuda_stream(OP, self.device, stream)?;
        let _binding = s.enter_context()?;
        if !s.is_capturing(OP)? {
            return Err(not_capturing(OP));
        }
        let mut raw: sys::CUgraph = std::ptr::null_mut();
        // A capture the driver invalidated (an illegal call was made on the
        // stream) also leaves capture mode here and reports the cause.
        check(OP, unsafe { sys::cuStreamEndCapture(s.raw(), &mut raw) })?;
        let graph = OwnedGraph(raw);
        if pdl::enabled(OP, &self.ctx)? {
            let (edges, converted) = pdl::convert(OP, graph.0)?;
            eprintln!("[velos] PDL: {converted} of {edges} graph edges are programmatic");
        }
        let node_count = graph.node_count(OP)?;
        let mut exec: sys::CUgraphExec = std::ptr::null_mut();
        check(OP, unsafe {
            sys::cuGraphInstantiateWithFlags(&mut exec, graph.0, 0)
        })?;
        Ok(Box::new(CudaExecutableGraph {
            device: self.device,
            ctx: self.ctx.clone(),
            green: s.green_owner(),
            exec,
            node_count,
        }))
    }

    fn abort_capture(&self, stream: &dyn Stream) -> Result<()> {
        const OP: &str = "graph.abort_capture";
        let s = cuda_stream(OP, self.device, stream)?;
        let _binding = s.enter_context()?;
        if !s.is_capturing(OP)? {
            return Ok(());
        }
        let mut raw: sys::CUgraph = std::ptr::null_mut();
        match unsafe { sys::cuStreamEndCapture(s.raw(), &mut raw) } {
            sys::CUresult::CUDA_SUCCESS => {}
            // The capture was already invalidated; ending it is what was wanted.
            sys::CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED => {}
            e => return Err(map_driver(OP, DriverError(e))),
        }
        drop(OwnedGraph(raw)); // discard what was recorded
        Ok(())
    }
}

/// An instantiated graph, launched with one `cuGraphLaunch`.
pub(crate) struct CudaExecutableGraph {
    device: DeviceId,
    ctx: Arc<CudaContext>,
    /// The recording's execution context stays alive through graph destruction.
    green: Option<Arc<crate::green::GreenCtx>>,
    exec: sys::CUgraphExec,
    node_count: usize,
}

// SAFETY: a `CUgraphExec` is an opaque driver handle valid from any thread.
// Concurrent `cuGraphLaunch` calls on it are safe: the driver orders each launch
// behind the previous launches of the same executable.
unsafe impl Send for CudaExecutableGraph {}
unsafe impl Sync for CudaExecutableGraph {}

impl Drop for CudaExecutableGraph {
    fn drop(&mut self) {
        // Nothing useful to do with a failure while tearing down. The driver
        // defers the release past any launch still running.
        let _binding = match &self.green {
            Some(green) => green.enter("graph.destroy").ok(),
            None => {
                let _ = self.ctx.bind_to_thread();
                None
            }
        };
        let _ = unsafe { sys::cuGraphExecDestroy(self.exec) };
    }
}

impl ExecutableGraph for CudaExecutableGraph {
    fn launch(&self, stream: &dyn Stream) -> Result<()> {
        const OP: &str = "graph.launch";
        let s = cuda_stream(OP, self.device, stream)?;
        // The launch stream orders a graph but does not retarget its nodes.
        let same = match (self.green.as_deref(), s.green()) {
            (Some(captured), Some(current)) => std::ptr::eq(captured, current),
            (None, None) => true,
            _ => false,
        };
        if !same {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: "capture and replay use different compute partitions".into(),
            });
        }
        let _binding = s.enter_context()?;
        check(OP, unsafe { sys::cuGraphLaunch(self.exec, s.raw()) })
    }

    fn node_count(&self) -> usize {
        self.node_count
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
