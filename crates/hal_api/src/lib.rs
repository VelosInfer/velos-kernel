//! Hardware-agnostic kernel abstraction for the Velos inference engine.
//!
//! This crate declares *only* an interface. It contains no kernels, no vendor
//! bindings, and no policy. Backends (`hal_api_cpu`, `hal_api_cuda`,
//! ...) implement these traits; the engine consumes them and never names a
//! vendor API.
//!
//! # Layering
//!
//! ```text
//!            engine: batching, scheduling, KV-cache policy, model graph
//!  -------------------------------------------------------------------  <- this crate
//!            backends: CPU reference, CUDA, ROCm, Metal, NPU, ...
//! ```
//!
//! Above the line lives everything the engine must be free to change without
//! touching hardware code: request batching, admission control, cache eviction,
//! sampling policy, model definitions. Below it lives everything that has to be
//! rewritten per vendor. The interface is the smallest surface that lets those
//! two evolve independently.
//!
//! # Source layout
//!
//! Shared vocabulary types live grouped under `src/base/` and are re-exported
//! at the crate root (`hal_api::tensor`, ...), so the grouping is purely a
//! source-tree concern:
//!
//! ```text
//! src/backend.rs  } traits a device backend must implement
//! src/stream.rs   }
//! src/memory.rs   }
//! src/ops/        }
//! src/base/       shared vocabulary types + provided utilities
//!                 (device, dtype, shape, tensor, quant, error, variant,
//!                 element, trace)
//! src/registry.rs } the caller's side, `backend`'s counterpart: backend
//! src/executor/   } discovery + per-stream launch. Backends never reference
//!                   these two.
//! ```
//!
//! # Where to start
//!
//! - [`registry`] and [`executor`] — the caller's side, and where a session
//!   starts: [`Registry`] (which backends exist) then [`Executor`] (how
//!   operations are issued). Callers only: backends implement the other modules'
//!   traits and never reference these two.
//! - [`backend`] — the handle chain the engine holds once a backend is picked,
//!   and the traits a vendor implements.
//! - [`tensor`] — how memory is described to a kernel.
//! - [`stream`] — the asynchrony contract, which governs every operation.
//! - [`device`] — capability reporting, i.e. how the engine learns what a
//!   backend can do before it tries.
//! - [`variant`] — the backend-facing counterpart of the caller-facing
//!   [`executor`]/[`registry`] layer: an optional utility for registering and
//!   dispatching same-operation implementation variants. Variant selection is a
//!   launch-time lookup on a cheap key struct; there is no start-up planning
//!   step.
//! - [`element`] — typed element access for host-computing backends: one
//!   generic kernel per op instead of one per dtype.
//! - [`trace`] — optional launch tracing: op name, operand shapes and the
//!   selected variant, printed without any change at the call sites.
//!
//! The operation groups themselves are catalogued in
//! `docs/design/kernel-api.md` and land incrementally as traits under `ops`.
//! The executor design is covered in `docs/design/exec-layer.md`.

mod base;
pub mod backend;
pub mod executor;
pub mod memory;
pub mod ops;
pub mod registry;
pub mod stream;

pub use crate::base::{device, dtype, element, error, quant, shape, tensor, trace, variant};

pub use crate::backend::{BackendPlugin, DeviceContext, KernelBackend, Kernels};
pub use crate::device::{Capabilities, DeviceId, DeviceKind, DeviceProperties, FeatureSet, OpGroup};
pub use crate::dtype::{AccumDType, DType, DTypeClass};
pub use crate::element::Element;
pub use crate::error::{KernelError, Result};
pub use crate::executor::{DryRun, Executor, HookGate, PinnedScratch, PreHook, PreparedAttn};
pub use crate::memory::{
    Allocation, DeviceAllocator, ImportedMemory, IpcMemHandle, IpcMemory, IpcScope, MemoryInfo,
    MemoryKind, PhysicalBlock, VirtualMemory, VirtualRange, Workspace,
};
pub use crate::ops::attention::{
    AttentionOps, AttentionPrepared, KvLayout, PagedGraphMode, PagedPrefillData, PagedPrefillLimits, PagedPrefillShape,
    PagedAttnWorkspace, PagedAttnWorkspaceSizes, PagedRagged, QsaCompressKArgs, QsaIndexerSelectArgs,
    QsaSparseAttentionArgs, ShapeFingerprint,
};
pub use crate::ops::gated_delta::{
    PAD_STATE_SLOT,
    CausalConv1dOpts, GatedDeltaDecodeData, GatedDeltaOps, GatedDeltaPrefillData, GatedDeltaPrefillOpts,
    GatedDeltaRagged, GatedDeltaShape, GatedDeltaState, PleNgramHashData, PleNgramState,
};
pub use crate::ops::collective::{CollectiveOps, CommId, CommProvider, Communicator, ReduceOp};
pub use crate::ops::elementwise::ElementwiseOps;
pub use crate::ops::matmul::{GroupedForm, MatmulOps};
pub use crate::ops::norm::{GateActivation, NormOps};
pub use crate::ops::quant::QuantOps;
pub use crate::ops::transform::{PagedKvAppend, TransformOps};
pub use crate::quant::{
    PackFormat, QuantGranularity, QuantScheme, QuantSchemeSupport, QuantizedTensorMut,
    QuantizedTensorRef, ScaleLayout,
};
pub use crate::registry::Registry;
pub use crate::shape::{DimRange, Layout, LayoutRequirement, Shape, Strides, MAX_RANK};
pub use crate::stream::{
    ComputePartition, Event, ExecutableGraph, GraphCapture, LaunchCtx, LaunchInfo, Stream,
    StreamPriority,
};
pub use crate::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};
pub use crate::variant::{Variant, VariantSet};
