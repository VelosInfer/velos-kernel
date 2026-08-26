//! `CudaCtx`: the opened-device handle root (mirrors `backends/cpu/context.rs`).
//!
//! The primary context is created **here, in `open()`** — the deliberate,
//! explicit initialisation point the interface's `open()` shape asks for
//! (driver-API primary-context retain, no runtime lazy init).

use std::any::Any;
use std::sync::Arc;

use cudarc::driver::{CudaContext, result, sys};
use hal_api::backend::{DeviceContext, Kernels};
use hal_api::device::{Capabilities, DeviceId, DeviceProperties, FeatureSet};
use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::memory::DeviceAllocator;
use hal_api::shape::MAX_RANK;
use hal_api::stream::{GraphCapture, Stream, StreamPriority};

use crate::BACKEND_NAME;
use crate::alloc::CudaAllocator;
use crate::error::map_driver;
use crate::ops::CudaKernels;
use crate::stream::CudaStreamHandle;

/// Static facts for one device, queryable without an open context.
pub(crate) fn properties_for(device: DeviceId) -> Result<DeviceProperties> {
    const OP: &str = "device_properties";
    // Enumerating/attributing a device requires the driver initialised; cuInit
    // is idempotent. (This is a normal backend query, not `is_available`.)
    result::init().map_err(|e| map_driver(OP, e))?;
    let cu_dev = result::device::get(device.index as i32).map_err(|e| map_driver(OP, e))?;

    let attr = |a: sys::CUdevice_attribute| -> Result<i32> {
        // SAFETY: `cu_dev` is a valid device from `result::device::get`.
        unsafe { result::device::get_attribute(cu_dev, a) }.map_err(|e| map_driver(OP, e))
    };
    use sys::CUdevice_attribute::*;
    let cc_major = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
    let cc_minor = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
    let sm_count = attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32;
    let smem = attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)? as u32;

    let name = result::device::get_name(cu_dev).map_err(|e| map_driver(OP, e))?;
    // SAFETY: `cu_dev` is a valid device handle.
    let total_memory =
        unsafe { result::device::total_mem(cu_dev) }.map_err(|e| map_driver(OP, e))? as u64;

    Ok(DeviceProperties {
        id: device,
        name,
        vendor: "NVIDIA".into(),
        // Kernel-variant selector, e.g. "sm90" (see DeviceProperties::arch).
        arch: format!("sm{cc_major}{cc_minor}"),
        total_memory,
        compute_units: sm_count,
        simd_width: 32, // warp
        shared_memory_per_unit: smem,
        memory_bandwidth_gbps: None,
        peak_fp16_tflops: None,
        peer_devices: Vec::new(),
    })
}

/// Capability report: exactly what `ops/` implements today — and no more.
///
/// `op_groups` is **empty** on purpose: `rms_norm` is still an `Unsupported`
/// stub, and claiming `Norm` we cannot run would turn a start-up config error
/// into a mid-inference failure (`Capabilities` docs). It gains `OpGroup::Norm`
/// in the same change that lands the real kernel.
fn capabilities() -> Capabilities {
    Capabilities {
        storage_dtypes: vec![DType::F32, DType::F16, DType::Bf16],
        compute_dtypes: vec![DType::F32, DType::F16, DType::Bf16],
        quant_schemes: Vec::new(),
        max_rank: MAX_RANK as u8,
        strided_operands: false,
        broadcasting: false,
        op_groups: Vec::new(),
        features: FeatureSet {
            concurrent_streams: true,
            pinned_host_memory: true,
            // graph_capture / peer / unified / vmem land with the features
            // that use them.
            ..FeatureSet::default()
        },
        layout_requirements: Vec::new(),
    }
}

pub(crate) struct CudaCtx {
    device: DeviceId,
    // Kept alive for the context's lifetime; dropping the last clone releases
    // the primary context.
    #[allow(dead_code)]
    ctx: Arc<CudaContext>,
    props: DeviceProperties,
    caps: Capabilities,
    allocator: CudaAllocator,
    kernels: CudaKernels,
    default_stream: Arc<dyn Stream>,
}

impl CudaCtx {
    /// Wraps an already-created primary context (`open()` owns creation).
    pub(crate) fn new(device: DeviceId, ctx: Arc<CudaContext>) -> Result<Self> {
        let default_stream: Arc<dyn Stream> = Arc::new(CudaStreamHandle::new(
            device,
            StreamPriority::Normal,
            ctx.default_stream(),
        ));
        Ok(Self {
            device,
            props: properties_for(device)?,
            caps: capabilities(),
            allocator: CudaAllocator::new(device, ctx.clone()),
            kernels: CudaKernels::new(device),
            default_stream,
            ctx,
        })
    }
}

impl DeviceContext for CudaCtx {
    fn device(&self) -> DeviceId {
        self.device
    }
    fn backend_name(&self) -> &'static str {
        BACKEND_NAME
    }
    fn properties(&self) -> &DeviceProperties {
        &self.props
    }
    fn capabilities(&self) -> &Capabilities {
        &self.caps
    }
    fn allocator(&self) -> &dyn DeviceAllocator {
        &self.allocator
    }
    fn create_stream(&self, priority: StreamPriority) -> Result<Arc<dyn Stream>> {
        // TODO(priority): honour `priority` via cuStreamCreateWithPriority once
        // the stream-priority range is wired; plain streams for now.
        let stream = self.ctx.new_stream().map_err(|e| map_driver("create_stream", e))?;
        Ok(Arc::new(CudaStreamHandle::new(self.device, priority, stream)))
    }
    fn default_stream(&self) -> &Arc<dyn Stream> {
        &self.default_stream
    }
    fn graph_capture(&self) -> Option<&dyn GraphCapture> {
        None // FeatureSet::graph_capture is false until capture lands.
    }
    fn kernels(&self) -> &dyn Kernels {
        &self.kernels
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}
