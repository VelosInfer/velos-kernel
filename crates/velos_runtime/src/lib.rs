//! Runtime interface contracts, independent of tensor and operator semantics.
//!
//! Concrete handles erase backend types; [`backend`] declares the implementation
//! obligations. This crate supplies handle forwarding, value types, shared binding
//! preflight validation, static graph-memory layout planning and recording lifecycle
//! transitions, pool coordination metadata, recording dependency and address checks,
//! **not** a driver, submission queue, event pool, or recording engine.
//! Backend implementations must satisfy the documented contracts until those
//! shared mechanisms are implemented. No operation silently succeeds as a stub.
//!
//! See `docs/design/runtime-api.md` for implementation responsibilities, examples,
//! and the relationship to the existing `hal_api` interfaces.
//!
//! # Recording and cross-stream output consumption
//!
//! The following type-checked example needs a real backend. Its supplied kernel
//! must accept exactly two buffer pointers and access only the declared ranges.
//! The caller excludes concurrent pool/External accesses and keeps storage mapped.
//!
//! ```no_run
//! use velos_runtime::{BufferSlice, Event, ExternalBinding, Function, GraphExec,
//!     GraphPool, Result, Stream};
//! use velos_runtime::module::{KernelArg, KernelArgs, LaunchCfg};
//!
//! // All initialization and library warmup happen before this function.
//! unsafe fn record_graph(
//!     stream: &Stream, pool: &GraphPool, function: &Function,
//!     cfg: LaunchCfg, input: ExternalBinding,
//! ) -> Result<(GraphExec, BufferSlice)> {
//!     let mut recording = stream.begin_record(pool)?;
//!     let output = recording.alloc(4096, 256)?;
//!     recording.declare_external(input.clone())?;
//!     let args = KernelArgs::new(vec![
//!         KernelArg::Buffer(input.buffer), KernelArg::Buffer(output.clone()),
//!     ]);
//!     unsafe { stream.launch(function, cfg, &args)?; }
//!     let graph = recording.end()?;
//!     Ok((graph.instantiate()?, output))
//! }
//!
//! // destination is a mapped, independent 4096-byte buffer in this context.
//! // producer must be the pool's fixed launch stream; consumer is another stream.
//! unsafe fn replay_and_copy(
//!     graph: &GraphExec, producer: &Stream, consumer: &Stream,
//!     input: ExternalBinding, output: &BufferSlice, destination: &BufferSlice,
//! ) -> Result<Event> {
//!     let produced = unsafe { graph.launch(producer, &[input])? };
//!     consumer.wait(&produced)?; // Wait until the output exists.
//!     unsafe { consumer.copy(destination, output)?; }
//!     let consumed = consumer.record()?;
//!     producer.wait(&consumed)?; // Protect output from the next pool launch.
//!     Ok(consumed)
//! }
//! ```

macro_rules! shared_handle {
    ($name:ident, $interface:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone)]
        pub struct $name(pub(crate) std::sync::Arc<dyn crate::backend::$interface>);

        impl $name {
            /// Wraps an implementation of the backend's unsafe contract.
            ///
            /// Intended for backend factories; cloning retains the same object
            /// and identity. Wrapping again must not mint another identity.
            pub fn from_backend(
                implementation: std::sync::Arc<dyn crate::backend::$interface>,
            ) -> Self {
                Self(implementation)
            }

            /// Implementation-facing type erasure for resolving native resources.
            ///
            /// Validate ContextId before downcasting. A matching Rust type never
            /// proves that two resources belong to the same open instance.
            pub fn backend_object(&self) -> &dyn std::any::Any {
                self.0.as_any()
            }
        }

        impl std::fmt::Debug for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_struct(stringify!($name)).finish_non_exhaustive()
            }
        }
    };
}

pub mod backend;
pub mod device;
pub mod error;
pub mod event;
pub mod graph;
pub mod identity;
pub mod interop;
pub mod memory;
pub mod module;
pub mod stream;

pub use device::{Capabilities, Device, DeviceProperties, Platform};
pub use error::{Error, ErrorKind, Result, SubmissionProgress};
pub use event::{Event, TimedEvent};
pub use graph::{ExternalBinding, Graph, GraphExec, GraphPool, GraphRecording};
pub use memory::{BufferSlice, Region};
pub use module::{Function, KernelArgs, Module};
pub use stream::Stream;
