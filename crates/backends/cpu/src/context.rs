//! `CpuContext`: the opened-device handle root.

use std::any::Any;
use std::sync::Arc;

use hal_api::backend::{DeviceContext, Kernels};
use hal_api::device::{Capabilities, DeviceId, DeviceProperties, FeatureSet, OpGroup};
use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::memory::{DeviceAllocator, IpcMemory, VirtualMemory};
use hal_api::ops::collective::CommProvider;
use hal_api::quant::{QuantGranularity, QuantScheme, QuantSchemeSupport, ScaleLayout};
use hal_api::shape::{LayoutRequirement, MAX_RANK};
use hal_api::stream::{ComputePartition, GraphCapture, Stream, StreamPriority};

use crate::alloc::CpuAllocator;
use crate::graph::CpuGraphCapture;
use crate::ipc::CpuIpcMemory;
use crate::ops::{CpuCommProvider, CpuKernels};
use crate::stream::CpuStream;
use crate::vmem::CpuVirtualMemory;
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
/// `Norm`, `Matmul`, `Attention` and `Elementwise` are scalar reference
/// implementations (see their `ops/*.rs` module docs). `Collective` is a real
/// in-process implementation (`ops/collective.rs`): ranks are threads sharing a
/// `CommId`, so an engine's tensor-parallel path runs and reduces correctly on a
/// host with no GPU.
fn capabilities() -> Capabilities {
    Capabilities {
        // F8E4M3 is the packed storage of the `Matmul` group's FP8 operands.
        storage_dtypes: vec![DType::F32, DType::F16, DType::Bf16, DType::F8E4M3],
        compute_dtypes: vec![DType::F32, DType::F16, DType::Bf16],
        // The grouped/dense GEMM decodes FP8 e4m3 with block scales; advertise
        // the exact (scheme, scale layout) pairs it reads so an engine routing on
        // FP8 reaches this backend *and* produces scales in the placement it
        // validates. The CPU reference strict-mirrors the SM90 operand contract:
        // the per-token activation scale (`sfa`, rows == 1) is MN-major TMA-aligned
        // and the `128×128` weight scale (`sfb`) is row-major.
        quant_schemes: vec![
            QuantSchemeSupport {
                scheme: QuantScheme::Fp8E4M3 {
                    granularity: QuantGranularity::Block { rows: 1, cols: 128 },
                },
                scale_layout: ScaleLayout::MnMajorTmaAligned,
            },
            QuantSchemeSupport {
                scheme: QuantScheme::Fp8E4M3 {
                    granularity: QuantGranularity::Block { rows: 128, cols: 128 },
                },
                scale_layout: ScaleLayout::RowMajor,
            },
        ],
        max_rank: MAX_RANK as u8,
        // Coarse global default: most groups are contiguous-only. The `Transform`
        // group is the deliberate exception — it exists to *consume* strided
        // input — and advertises that through its `LayoutRequirement::Any`
        // below rather than by flipping this flag.
        strided_operands: false,
        broadcasting: false,
        op_groups: vec![
            OpGroup::Sampling,
            OpGroup::Norm,
            OpGroup::Matmul,
            OpGroup::Attention,
            OpGroup::Elementwise,
            OpGroup::Collective,
            OpGroup::Position,
            OpGroup::Transform,
            OpGroup::Quant,
            OpGroup::LinearAttention,
            OpGroup::Moe,
        ],
        // Inline execution: no concurrency features. `virtual_memory`,
        // `ipc_memory` and `graph_capture` are the ones this backend does
        // offer, all with nothing to probe: `vmem.rs` implements the contract
        // over the heap, so the engine's growable-KV path runs here unchanged;
        // `ipc.rs` shares Device memory between processes over POSIX shared
        // memory, so the weight-daemon protocol runs with a real owner and
        // worker process; and `graph.rs` records and replays a stream's work in
        // software, so the engine's graph path runs on a host with no GPU.
        features: FeatureSet {
            graph_capture: true,
            virtual_memory: true,
            ipc_memory: true,
            ..FeatureSet::default()
        },
        layout_requirements: vec![
            (OpGroup::Norm, LayoutRequirement::Contiguous),
            (OpGroup::Sampling, LayoutRequirement::Contiguous),
            (OpGroup::Matmul, LayoutRequirement::Contiguous),
            (OpGroup::Attention, LayoutRequirement::Contiguous),
            (OpGroup::Elementwise, LayoutRequirement::Contiguous),
            (OpGroup::Collective, LayoutRequirement::Contiguous),
            (OpGroup::Position, LayoutRequirement::Contiguous),
            // `materialize` is the one op that accepts a strided operand.
            (OpGroup::Transform, LayoutRequirement::Any),
            // The activation quantizer packs a contiguous src; a strided view is
            // `materialize`d first (same division of labour as every non-Transform group).
            (OpGroup::Quant, LayoutRequirement::Contiguous),
            (OpGroup::LinearAttention, LayoutRequirement::Contiguous),
            (OpGroup::Moe, LayoutRequirement::Contiguous),
        ],
    }
}

pub(crate) struct CpuContext {
    device: DeviceId,
    props: DeviceProperties,
    caps: Capabilities,
    allocator: CpuAllocator,
    kernels: CpuKernels,
    comm: CpuCommProvider,
    /// Always present: `vmem.rs` needs no hardware support to probe, so unlike
    /// CUDA there is no `Option`.
    vmem: CpuVirtualMemory,
    /// Always present, like `vmem`: `ipc.rs` needs no hardware support.
    ipc: CpuIpcMemory,
    /// Always present, like `vmem`: `graph.rs` is pure software.
    graph: CpuGraphCapture,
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
            comm: CpuCommProvider::new(device),
            vmem: CpuVirtualMemory::new(device),
            ipc: CpuIpcMemory::new(device),
            graph: CpuGraphCapture::new(device),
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
        // Always offered: `graph.rs` records a stream's work as closures and
        // replays them, so the engine's graph path is the same code here as on
        // CUDA.
        Some(&self.graph)
    }
    fn virtual_memory(&self) -> Option<&dyn VirtualMemory> {
        // Always offered: `vmem.rs` implements the contract over the heap, so
        // the engine's growable-KV path is the same code here as on CUDA.
        Some(&self.vmem)
    }
    fn ipc_memory(&self) -> Option<&dyn IpcMemory> {
        // Always offered: `ipc.rs` shares Device memory between processes via
        // POSIX shared memory.
        Some(&self.ipc)
    }
    fn root_partition(&self) -> Option<&dyn ComputePartition> {
        // Nothing to partition: this backend runs inline on the calling thread.
        None
    }
    fn kernels(&self) -> &dyn Kernels {
        &self.kernels
    }
    fn comm_provider(&self) -> Option<&dyn CommProvider> {
        // Real in-process collective: threads sharing a CommId reduce for real,
        // so the tensor-parallel path runs on a host with no GPU/NCCL. See
        // `ops/collective.rs`.
        Some(&self.comm)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}
