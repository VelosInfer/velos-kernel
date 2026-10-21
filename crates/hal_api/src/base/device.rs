//! Device identity, static properties, and capability reporting.

use crate::dtype::DType;
use crate::quant::QuantSchemeSupport;
use crate::shape::LayoutRequirement;

/// Family of a compute device, i.e. which backend can drive it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum DeviceKind {
    /// Host CPU. Always present; the reference backend targets it.
    Cpu,
    /// NVIDIA GPU via CUDA.
    Cuda,
    /// AMD GPU via ROCm/HIP.
    Rocm,
    /// Apple GPU via Metal.
    Metal,
    /// Intel GPU via oneAPI/Level Zero.
    Xpu,
    /// Huawei Ascend NPU.
    Ascend,
    /// Out-of-tree device kind, so third-party backends need no change here.
    Other(u16),
}

/// Identifies one device within one backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DeviceId {
    /// Which family the device belongs to.
    pub kind: DeviceKind,
    /// Zero-based index within that family, in backend enumeration order.
    pub index: u32,
}

/// Static hardware facts, queried once and cached by the engine.
///
/// Everything here is descriptive. The engine uses it for planning — choosing
/// tensor-parallel groups, sizing KV blocks, estimating whether a shape is
/// compute- or bandwidth-bound — and must never use it to *guess* whether an
/// operation exists. That is what [`Capabilities`] is for.
#[derive(Debug, Clone)]
pub struct DeviceProperties {
    /// Identity of the described device.
    pub id: DeviceId,
    /// Human-readable model name, e.g. `"NVIDIA H100 80GB HBM3"`.
    pub name: String,
    /// Vendor name.
    pub vendor: String,
    /// Architecture string used to select kernel variants, e.g. `"sm90a"`.
    pub arch: String,
    /// Total device memory in bytes.
    pub total_memory: u64,
    /// Number of independently schedulable compute units (SMs, CUs, cores).
    pub compute_units: u32,
    /// Threads that execute in lockstep (warp/wavefront). `1` for scalar CPUs.
    pub simd_width: u32,
    /// Fast on-chip scratch per compute unit, in bytes.
    pub shared_memory_per_unit: u32,
    /// Theoretical memory bandwidth in GB/s, if the backend can determine it.
    pub memory_bandwidth_gbps: Option<f32>,
    /// Peak dense fp16 throughput in TFLOP/s, if known. Used for roofline
    /// estimates when deciding between fused and unfused paths.
    pub peak_fp16_tflops: Option<f32>,
    /// Peers this device can address directly, for tensor-parallel transfers.
    pub peer_devices: Vec<DeviceId>,
}

/// What a backend can actually do on a given device.
///
/// The engine queries this once at start-up and specialises its execution plan
/// accordingly. A backend must report exactly what it implements: claiming a
/// capability it lacks turns a start-up configuration error into a
/// mid-inference failure.
#[derive(Debug, Clone)]
pub struct Capabilities {
    /// Dtypes that can be stored and moved.
    pub storage_dtypes: Vec<DType>,
    /// Dtypes that arithmetic operations accept as input.
    pub compute_dtypes: Vec<DType>,
    /// Quantization formats the `Quant`/`Matmul` groups accept, each paired with
    /// the block-scale layout the backend requires for it. The engine reads the
    /// layout to *produce* scales the backend's quantized GEMM will read, rather
    /// than hardcoding the per-operand convention. See [`QuantSchemeSupport`].
    pub quant_schemes: Vec<QuantSchemeSupport>,
    /// Highest tensor rank accepted. Never greater than [`MAX_RANK`](crate::shape::MAX_RANK).
    pub max_rank: u8,
    /// Whether non-contiguous operands are accepted at all.
    pub strided_operands: bool,
    /// Whether binary operations broadcast, or require pre-expanded operands.
    pub broadcasting: bool,
    /// Which operation groups are implemented. Every entry point in a group
    /// that is absent from this list returns
    /// [`KernelError::Unsupported`](crate::KernelError::Unsupported).
    pub op_groups: Vec<OpGroup>,
    /// Optional execution features.
    pub features: FeatureSet,
    /// Per-operand layout demands the engine should satisfy up front.
    pub layout_requirements: Vec<(OpGroup, LayoutRequirement)>,
}

/// A cohesive family of operations.
///
/// Each variant will correspond one-to-one with a trait under `crate::ops`
/// once the groups are declared; this enum is the shared vocabulary that
/// capability reporting and error messages use in the meantime.
///
/// Reporting is group-granular rather than per-operation on purpose: a backend
/// that implements half of a group is not usable in practice, and a
/// per-operation matrix would be large enough that nobody keeps it truthful.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum OpGroup {
    /// Byte-level copies, fills, and host/device/peer transfers. Mandatory.
    Transfer,
    /// Layout materialisation, dtype casts, concat/split, gather/scatter.
    /// Mandatory.
    Transform,
    /// Element-wise arithmetic, activations, and the small set of fusions worth
    /// having (residual add, gated linear unit). Mandatory.
    Elementwise,
    /// Reductions, softmax, sort and top-k. Mandatory.
    Reduce,
    /// Dense GEMM: plain, batched, and grouped, with output-stage fusion.
    /// Mandatory.
    Matmul,
    /// RMSNorm and LayerNorm, including their fused residual-add forms.
    Norm,
    /// Rotary embeddings and other positional transforms.
    Position,
    /// Fused attention over both contiguous and paged KV caches, plus the cache
    /// write and block-movement operations that share its layout.
    Attention,
    /// Gated delta-rule linear attention (Gated DeltaNet): a recurrent
    /// state-space alternative to softmax attention, carrying a per-head `V×K`
    /// state that each token folds into with a gated delta update. See
    /// [`GatedDeltaOps`](crate::ops::gated_delta::GatedDeltaOps).
    LinearAttention,
    /// Logit post-processing and token sampling.
    Sampling,
    /// Quantize, dequantize, and quantized GEMM.
    Quant,
    /// Mixture-of-experts routing and expert dispatch.
    Moe,
    /// Collective communication across a tensor-parallel group.
    Collective,
}

/// Optional execution features a device context may offer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FeatureSet {
    /// Multiple streams execute concurrently, rather than being serialised.
    pub concurrent_streams: bool,
    /// Command sequences can be captured and replayed; see
    /// [`GraphCapture`](crate::stream::GraphCapture).
    pub graph_capture: bool,
    /// Page-locked host memory is available for overlapped transfers.
    pub pinned_host_memory: bool,
    /// Host and device share an address space, so copies can be elided.
    pub unified_memory: bool,
    /// Device memory can be reserved virtually and backed on demand, which the
    /// engine uses to grow the KV cache without reallocating. See
    /// [`VirtualMemory`](crate::memory::VirtualMemory).
    pub virtual_memory: bool,
    /// Device allocations can be exported to and mapped by other processes, so
    /// a long-lived owner (a weight daemon) can keep memory resident across
    /// worker restarts. See [`IpcMemory`](crate::memory::IpcMemory).
    pub ipc_memory: bool,
    /// Compute units can be split into partitions that do not interfere, which
    /// the engine uses to co-locate prefill and decode. See
    /// [`ComputePartition`](crate::stream::ComputePartition).
    pub compute_partitioning: bool,
    /// Peer-to-peer device transfers without staging through the host.
    pub peer_access: bool,
    /// Deterministic results for a fixed shape and batch composition. Required
    /// for the engine's bitwise-reproducibility mode.
    pub deterministic: bool,
}
