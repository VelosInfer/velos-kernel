//! `CudaCtx`: the opened-device handle root (mirrors `backends/cpu/context.rs`).
//!
//! The primary context is created **here, in `open()`** — the deliberate,
//! explicit initialisation point the interface's `open()` shape asks for
//! (driver-API primary-context retain, no runtime lazy init).

use std::any::Any;
use std::sync::Arc;

use cudarc::driver::{CudaContext, result, sys};
use hal_api::backend::{DeviceContext, Kernels};
use hal_api::device::{Capabilities, DeviceId, DeviceProperties, FeatureSet, OpGroup};
use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::memory::{DeviceAllocator, IpcMemory, VirtualMemory};
use hal_api::quant::{QuantGranularity, QuantScheme, QuantSchemeSupport, ScaleLayout};
use hal_api::shape::{LayoutRequirement, MAX_RANK};
use hal_api::stream::{ComputePartition, GraphCapture, Stream, StreamPriority};

use crate::BACKEND_NAME;
use crate::alloc::CudaAllocator;
use crate::error::map_driver;
use crate::graph::CudaGraphCapture;
use crate::green::{self, CudaRootPartition};
use crate::ipc::CudaIpcMemory;
use crate::ops::CudaKernels;
use crate::stream::{CudaStreamHandle, PriorityRange};
use crate::vmem::CudaVirtualMemory;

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
/// Each group appears **only under the feature that links its kernel in**, which
/// is exactly when the group stops being an `Unsupported` stub — claiming a
/// group we cannot run would turn a start-up config error into a mid-inference
/// failure (`Capabilities` docs):
///
/// - `Attention` under `flashinfer` (paged-prefill full-attention);
/// - `Norm` under `flashinfer` (RMSNorm / GemmaRMSNorm wrap FlashInfer's norm);
/// - `Elementwise`/`Transform`/`Quant`/`LinearAttention` under `velos_kernels` —
///   all of our hand-written CUDA kernels, linked from one archive rather than
///   FlashInfer's;
/// - `Matmul` under `deepgemm` (m-grouped FP8 GEMM);
/// - `Collective` under `nccl` (`all_reduce`), which is also the only build that
///   returns a [`CommProvider`](hal_api::ops::collective::CommProvider) from
///   [`comm_provider`](DeviceContext::comm_provider).
///
/// The per-launch dtype/head_dim/shape limits those kernels carry are
/// `UnsupportedConfig` matters, not group absence.
///
/// Under `deepgemm` the report also grows the FP8 e4m3 storage/compute dtype and
/// the `128×128` block-scale quant scheme the grouped GEMM consumes, and the
/// contiguous-layout requirements (Matmul K-major; norm/elementwise contiguous
/// rows) so the engine normalises operands up front rather than hitting a
/// per-launch rejection.
///
/// The two optional-feature flags are passed in rather than hard-coded: both
/// depend on what this particular device and driver support, probed in
/// [`CudaCtx::new`].
fn capabilities(virtual_memory: bool, compute_partitioning: bool, ipc_memory: bool) -> Capabilities {
    // `cfg!` keeps both arms compiled, so these stay plain conditional values.
    let mut op_groups = Vec::new();
    let mut layout_requirements = Vec::new();
    if cfg!(feature = "flashinfer") {
        op_groups.push(OpGroup::Attention);
        op_groups.push(OpGroup::Norm);
        op_groups.push(OpGroup::Sampling);
        layout_requirements.push((OpGroup::Sampling, LayoutRequirement::Contiguous));
        // FlashInfer's norm assumes contiguous rows.
        layout_requirements.push((OpGroup::Norm, LayoutRequirement::Contiguous));
        // FlashInfer's rope assumes contiguous [tokens, heads, head_dim].
        op_groups.push(OpGroup::Position);
        layout_requirements.push((OpGroup::Position, LayoutRequirement::Contiguous));
    }
    if cfg!(feature = "velos_kernels") {
        // Our own hand-written kernels (one archive, independent of flashinfer).
        // The elementwise path assumes contiguous rows.
        op_groups.push(OpGroup::Elementwise);
        layout_requirements.push((OpGroup::Elementwise, LayoutRequirement::Contiguous));
        // `materialize` (same archive) is the one op that *consumes* a strided
        // operand — the strided→contiguous repack — so it advertises `Any`.
        op_groups.push(OpGroup::Transform);
        layout_requirements.push((OpGroup::Transform, LayoutRequirement::Any));
        // The dynamic activation quantizer (same archive) packs a contiguous src
        // into FP8 e4m3 block-scale; a strided view is `materialize`d first.
        op_groups.push(OpGroup::Quant);
        layout_requirements.push((OpGroup::Quant, LayoutRequirement::Contiguous));
        // GDN prefill and decode share this archive and require contiguous data.
        op_groups.push(OpGroup::LinearAttention);
        layout_requirements.push((OpGroup::LinearAttention, LayoutRequirement::Contiguous));
    }
    if cfg!(all(feature = "velos_kernels", feature = "cutlass_moe")) {
        // The MoE top-k, permutation and unpermute (`csrc/vllm_topk_softmax.cu`,
        // `csrc/moe.cu`, the archive above) plus the CUTLASS grouped expert GEMM
        // (`libcutlass_moe.a`) read and write contiguous rows.
        op_groups.push(OpGroup::Moe);
        layout_requirements.push((OpGroup::Moe, LayoutRequirement::Contiguous));
    }
    if cfg!(feature = "cuda") {
        // The float `gemm` (cuBLAS) is available on any `cuda` build; the FP8
        // `quant_gemm`/`quant_grouped_gemm` need `deepgemm` and the 16-bit
        // `grouped_gemm` needs `cutlass_moe`, but those only add *schemes*
        // (below) or per-op `Unsupported` stubs, not a second op group.
        // K-major/contiguous operands either way — the engine copies to
        // contiguous where a caller's layout differs.
        op_groups.push(OpGroup::Matmul);
        layout_requirements.push((OpGroup::Matmul, LayoutRequirement::Contiguous));
    }
    if cfg!(feature = "nccl") {
        op_groups.push(OpGroup::Collective);
    }
    let mut storage_dtypes = vec![DType::F32, DType::F16, DType::Bf16];
    let mut compute_dtypes = vec![DType::F32, DType::F16, DType::Bf16];
    let mut quant_schemes = Vec::new();
    if cfg!(feature = "deepgemm") {
        storage_dtypes.push(DType::F8E4M3);
        compute_dtypes.push(DType::F8E4M3);
        // Advertise the exact (scheme, scale layout) pairs the SM90 FP8 kernel
        // reads: the per-token activation scale (`sfa`, rows == 1) MN-major
        // TMA-aligned (upstream `get_mn_major_tma_aligned_tensor`), the `128×128`
        // weight scale (`sfb`) row-major. The CPU reference mirrors both, so the
        // engine produces one layout that is correct on either backend.
        quant_schemes.push(QuantSchemeSupport {
            scheme: QuantScheme::Fp8E4M3 {
                granularity: QuantGranularity::Block { rows: 1, cols: 128 },
            },
            scale_layout: ScaleLayout::MnMajorTmaAligned,
        });
        quant_schemes.push(QuantSchemeSupport {
            scheme: QuantScheme::Fp8E4M3 {
                granularity: QuantGranularity::Block {
                    rows: 128,
                    cols: 128,
                },
            },
            scale_layout: ScaleLayout::RowMajor,
        });
    }

    Capabilities {
        storage_dtypes,
        compute_dtypes,
        quant_schemes,
        max_rank: MAX_RANK as u8,
        strided_operands: false,
        broadcasting: false,
        op_groups,
        features: FeatureSet {
            concurrent_streams: true,
            pinned_host_memory: true,
            virtual_memory,
            ipc_memory,
            compute_partitioning,
            // Stream capture has been in the driver since CUDA 10, so there is
            // nothing to probe; `graph.rs` implements it.
            graph_capture: true,
            // peer / unified land with the features that use them.
            ..FeatureSet::default()
        },
        layout_requirements,
    }
}

/// Whether the device can do virtual-memory management at all.
///
/// A device attribute, not a driver version: `cuMemCreate` exists everywhere
/// since CUDA 10.2 but fails on hardware that cannot back mappings this way.
fn supports_vmm(cu_device: sys::CUdevice) -> bool {
    // SAFETY: `cu_device` is a valid device handle.
    unsafe {
        result::device::get_attribute(
            cu_device,
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
        )
    }
    .is_ok_and(|v| v != 0)
}

/// Whether the driver is new enough for green contexts (CUDA 12.4).
///
/// Version-gated rather than attribute-gated because the entry points simply do
/// not exist in older drivers, and with `dynamic-loading` that surfaces as a
/// symbol lookup failure rather than a clean error.
fn supports_green_contexts() -> bool {
    let mut version: std::ffi::c_int = 0;
    // SAFETY: plain out-param query, valid once the driver is loaded.
    let queried = unsafe { sys::cuDriverGetVersion(&mut version) } == sys::CUresult::CUDA_SUCCESS;
    queried && version >= green::MIN_DRIVER_VERSION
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
    /// The device's stream-priority window, queried once so `create_stream` can
    /// map [`StreamPriority`] onto it.
    priorities: PriorityRange,
    /// `None` when the device does not support VMM, which is exactly when
    /// `FeatureSet::virtual_memory` is false.
    vmem: Option<CudaVirtualMemory>,
    /// Cross-process sharing of device allocations (CUDA legacy IPC).
    ipc: CudaIpcMemory,
    /// `None` when the driver predates green contexts.
    partitioning: Option<CudaRootPartition>,
    /// Always present: stream capture needs no probe.
    graph: CudaGraphCapture,
    /// Communicator bootstrap for collectives; present only under `nccl`.
    #[cfg(feature = "nccl")]
    comm_provider: crate::ffi::nccl::CudaCommProvider,
}

impl CudaCtx {
    /// Wraps an already-created primary context (`open()` owns creation).
    pub(crate) fn new(device: DeviceId, ctx: Arc<CudaContext>) -> Result<Self> {
        const OP: &str = "open";
        let props = properties_for(device)?;
        let cu_device = result::device::get(device.index as i32).map_err(|e| map_driver(OP, e))?;
        // Bind before any raw query below: they all act on the calling thread's
        // current context.
        ctx.bind_to_thread().map_err(|e| map_driver(OP, e))?;
        // Device-specific and never changes, so query it once here rather than
        // per `create_stream`.
        let priorities = PriorityRange::query(OP)?;
        // Created rather than taken from cudarc's `default_stream()`, so that
        // its flags and priority are ours and knowable — `DeviceContext` only
        // promises "a stream for callers with no concurrency needs".
        let default_stream =
            CudaStreamHandle::create(OP, device, StreamPriority::Normal, priorities, ctx.clone())?;

        // Optional features are probed once, here: a context that reports a
        // feature must also be able to hand out the object implementing it, so
        // the flag and the `Option` are derived from the same probe.
        let vmem = if supports_vmm(cu_device) {
            Some(CudaVirtualMemory::new(device, ctx.clone(), cu_device)?)
        } else {
            None
        };
        let partitioning = if supports_green_contexts() {
            Some(CudaRootPartition::new(
                device,
                ctx.clone(),
                cu_device,
                props.compute_units,
                priorities,
            )?)
        } else {
            None
        };

        // Read before `props` is moved into `Self`; native GDN grid sizing uses
        // the cached SM count.
        let compute_units = props.compute_units;
        let hopper_graph = props.arch == "sm90";

        Ok(Self {
            device,
            caps: capabilities(vmem.is_some(), partitioning.is_some(), true),
            props,
            allocator: CudaAllocator::new(device, ctx.clone()),
            kernels: CudaKernels::new(device, ctx.clone(), compute_units, hopper_graph),
            default_stream,
            priorities,
            vmem,
            ipc: CudaIpcMemory::new(device, ctx.clone()),
            partitioning,
            graph: CudaGraphCapture::new(device, ctx.clone()),
            #[cfg(feature = "nccl")]
            comm_provider: crate::ffi::nccl::CudaCommProvider::new(ctx.clone()),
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
        const OP: &str = "create_stream";
        self.ctx.bind_to_thread().map_err(|e| map_driver(OP, e))?;
        CudaStreamHandle::create(OP, self.device, priority, self.priorities, self.ctx.clone())
    }
    fn default_stream(&self) -> &Arc<dyn Stream> {
        &self.default_stream
    }
    fn graph_capture(&self) -> Option<&dyn GraphCapture> {
        Some(&self.graph)
    }
    fn virtual_memory(&self) -> Option<&dyn VirtualMemory> {
        self.vmem.as_ref().map(|v| v as &dyn VirtualMemory)
    }
    fn ipc_memory(&self) -> Option<&dyn IpcMemory> {
        Some(&self.ipc)
    }
    fn root_partition(&self) -> Option<&dyn ComputePartition> {
        self.partitioning
            .as_ref()
            .map(|p| p as &dyn ComputePartition)
    }
    fn kernels(&self) -> &dyn Kernels {
        &self.kernels
    }
    fn comm_provider(&self) -> Option<&dyn hal_api::ops::collective::CommProvider> {
        #[cfg(feature = "nccl")]
        {
            Some(&self.comm_provider)
        }
        #[cfg(not(feature = "nccl"))]
        {
            None
        }
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}
