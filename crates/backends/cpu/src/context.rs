//! `CpuContext`: the opened-device handle root.

use std::any::Any;
use std::sync::Arc;

use hal_api::backend::{DeviceContext, Kernels};
use hal_api::device::{Capabilities, DeviceId, DeviceProperties, FeatureSet, OpGroup};
use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::memory::{DeviceAllocator, VirtualMemory};
use hal_api::quant::{QuantGranularity, QuantScheme};
use hal_api::shape::{LayoutRequirement, MAX_RANK};
use hal_api::stream::{ComputePartition, GraphCapture, Stream, StreamPriority};

use crate::alloc::CpuAllocator;
use crate::ops::CpuKernels;
use crate::stream::CpuStream;
use crate::BACKEND_NAME;

pub(crate) fn properties_for(device: DeviceId) -> Result<DeviceProperties> {
    Ok(DeviceProperties {
        id: device,
        name: format!("CPU reference ({})", std::env::consts::ARCH),
        vendor: "velos".into(),
        arch: std::env::consts::ARCH.into(),
        // Unknown without platform probing; 0 means "not reported".
        total_memory: 0,
        compute_units: std::thread::available_parallelism().map_or(1, |n| n.get() as u32),
        simd_width: 1, // scalar reference: no vectorisation promises
        shared_memory_per_unit: 0,
        memory_bandwidth_gbps: None,
        peak_fp16_tflops: None,
        peer_devices: Vec::new(),
    })
}

/// Capability report: exactly what `ops/` implements today, nothing more.
/// Every group added under `ops/` must be added here in the same change.
/// `Norm`, `Matmul`, `Attention` and `Elementwise` are all scalar reference
/// implementations (see their `ops/*.rs` module docs) — correct, not fast,
/// usable on any host. `Collective` is deliberately absent: the CPU reference
/// is single-device, so `ops/collective.rs` returns `Unsupported`.
fn capabilities() -> Capabilities {
    Capabilities {
        // F8E4M3 is the packed storage of the `Matmul` group's FP8 operands.
        storage_dtypes: vec![DType::F32, DType::F16, DType::Bf16, DType::F8E4M3],
        compute_dtypes: vec![DType::F32, DType::F16, DType::Bf16],
        // The grouped GEMM decodes FP8 e4m3 with block scales; advertise that
        // scheme so an engine routing on it reaches this backend.
        quant_schemes: vec![QuantScheme::Fp8E4M3 {
            granularity: QuantGranularity::Block { rows: 1, cols: 128 },
        }],
        max_rank: MAX_RANK as u8,
        strided_operands: false,
        broadcasting: false,
        op_groups: vec![
            OpGroup::Norm,
            OpGroup::Matmul,
            OpGroup::Attention,
            OpGroup::Elementwise,
        ],
        features: FeatureSet::default(), // inline execution: no concurrency features
        layout_requirements: vec![
            (OpGroup::Norm, LayoutRequirement::Contiguous),
            (OpGroup::Matmul, LayoutRequirement::Contiguous),
            (OpGroup::Attention, LayoutRequirement::Contiguous),
            (OpGroup::Elementwise, LayoutRequirement::Contiguous),
        ],
    }
}

pub(crate) struct CpuContext {
    device: DeviceId,
    props: DeviceProperties,
    caps: Capabilities,
    allocator: CpuAllocator,
    kernels: CpuKernels,
    default_stream: Arc<dyn Stream>,
}

impl CpuContext {
    pub(crate) fn new(device: DeviceId) -> Result<Self> {
        Ok(Self {
            device,
            props: properties_for(device)?,
            caps: capabilities(),
            allocator: CpuAllocator::new(device),
            kernels: CpuKernels::new(device),
            default_stream: Arc::new(CpuStream::new(device, StreamPriority::Normal)),
        })
    }
}

impl DeviceContext for CpuContext {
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
        Ok(Arc::new(CpuStream::new(self.device, priority)))
    }
    fn default_stream(&self) -> &Arc<dyn Stream> {
        &self.default_stream
    }
    fn graph_capture(&self) -> Option<&dyn GraphCapture> {
        None
    }
    fn virtual_memory(&self) -> Option<&dyn VirtualMemory> {
        // Heap allocation only: there is no address reservation to hand out.
        None
    }
    fn root_partition(&self) -> Option<&dyn ComputePartition> {
        // Nothing to partition: this backend runs inline on the calling thread.
        None
    }
    fn kernels(&self) -> &dyn Kernels {
        &self.kernels
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}
