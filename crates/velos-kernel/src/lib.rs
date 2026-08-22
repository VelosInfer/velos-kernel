//! Hardware-agnostic kernel abstraction for the Velos inference engine.
//!
//! This crate declares *only* an interface. It contains no kernels, no vendor
//! bindings, and no policy. Backends (`velos-kernel-cpu`, `velos-kernel-cuda`,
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
//! # Where to start
//!
//! - [`backend`] — discovery and the handle chain the engine holds.
//! - [`tensor`] — how memory is described to a kernel.
//! - [`stream`] — the asynchrony contract, which governs every operation.
//! - [`device`] — capability reporting, i.e. how the engine learns what a
//!   backend can do before it tries.
//!
//! The operation groups themselves are catalogued in
//! `docs/design/kernel-api.md` and land incrementally as traits under `ops`.

pub mod backend;
pub mod device;
pub mod dtype;
pub mod error;
pub mod memory;
pub mod quant;
pub mod shape;
pub mod stream;
pub mod tensor;

pub use crate::backend::{BackendPlugin, BackendRegistry, DeviceContext, KernelBackend, Kernels};
pub use crate::device::{Capabilities, DeviceId, DeviceKind, DeviceProperties, FeatureSet, OpGroup};
pub use crate::dtype::{AccumDType, DType, DTypeClass};
pub use crate::error::{KernelError, Result};
pub use crate::memory::{Allocation, DeviceAllocator, MemoryInfo, MemoryKind, Workspace};
pub use crate::quant::{
    PackFormat, QuantGranularity, QuantScheme, QuantizedTensorMut, QuantizedTensorRef,
};
pub use crate::shape::{DimRange, Layout, LayoutRequirement, Shape, Strides, MAX_RANK};
pub use crate::stream::{Event, ExecutableGraph, GraphCapture, LaunchCtx, Stream, StreamPriority};
pub use crate::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};
