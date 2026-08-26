//! The execution binding layer: context-free call sites over the stateless
//! kernel interface.
//!
//! Everything else in this crate is deliberately stateless: every operation
//! receives its stream and workspace explicitly. That is the right property
//! for the *interface* — backends stay free of hidden shared state, and the
//! conformance suite can drive them without setting up ambient context. But
//! it is noise at the engine's *call sites*: a decode layer issues hundreds
//! of launches whose stream and workspace never change within one forward
//! pass.
//!
//! [`Executor`] is where that state lives instead. It is a transient borrow —
//! built on the stack by a worker at the start of a forward pass, dropped at
//! the end — binding the ambient facts (kernels, stream, workspace) once, so
//! steady-state code reads `exec.rms_norm(out, x, w, eps)` instead of
//! threading a [`LaunchCtx`](crate::stream::LaunchCtx) through every call.
//!
//! This module is engine-facing glue with zero compute, zero vendor code and
//! zero policy. The boundary inside the crate is directional: backends
//! implement the traits declared *outside* this module and never reference
//! anything in it; only the engine (and example/test callers) use it.
//!
//! The rules, in exchange:
//!
//! - **No globals, no thread-locals.** An executor is built from explicit
//!   parts, per worker, per forward pass. A "current stream" ambient would
//!   reintroduce exactly the hidden state the kernel interface rejects.
//! - **One device per executor.** The stream and the workspace must belong to
//!   the same device; violations surface as
//!   [`KernelError::DeviceMismatch`](crate::KernelError::DeviceMismatch)
//!   from the underlying operations.
//! - **No model semantics.** Methods mirror the operation surface one-to-one
//!   (`matmul`, not `qkv_proj`). Naming a launch after its role in a model is
//!   engine policy and stays in the engine.
//!
//! # Method growth rule
//!
//! When an operation group lands on [`Kernels`](crate::backend::Kernels),
//! [`Executor`] gains one method per operation: same name, same operand list,
//! minus the `LaunchCtx` parameter. Bodies are pure forwarding; no logic
//! lives here — in particular no variant selection, which is a launch-time
//! lookup on a cheap key struct inside the backend (see
//! [`variant`](crate::variant)). Wide-signature operations (more than ~5
//! operands: attention, sampling) take a single args struct whose optional
//! part is a `#[non_exhaustive]` + `Default` opts field (see
//! `docs/design/exec-layer.md` §3.6).

mod executor;

pub use executor::Executor;
