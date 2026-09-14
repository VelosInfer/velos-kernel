//! **The front end of the interface: the caller's side.** Everything in this
//! module is for whoever *uses* the kernel interface — the engine, the
//! conformance suite, benchmarks, examples — never for its implementor.
//! Backends implement the traits declared outside this module and must not
//! reference anything inside it. That direction is the whole point of the
//! folder, and the reason it is named as `backend`'s counterpart: seeing
//! `crate::frontend::` in backend code is a layering violation on sight.
//!
//! Two pieces of concrete machinery live here, with zero compute, zero vendor
//! code and zero policy between them:
//!
//! - [`Registry`] — **start-up**: which backends exist on this host, and which
//!   one to open. Plugins register into it; it hands back a
//!   [`KernelBackend`](crate::backend::KernelBackend).
//! - [`Executor`] — **steady state**: context-free call sites over the
//!   otherwise stateless operation surface, and the place where each launch is
//!   reported to [`trace`](crate::trace) if anything is listening.
//!
//! # Why [`Executor`] exists
//!
//! Everything else in this crate is deliberately stateless: every operation
//! receives its stream and workspace explicitly. That is the right property
//! for the *interface* — backends stay free of hidden shared state, and the
//! conformance suite can drive them without setting up ambient context. But
//! it is noise at the engine's *call sites*: a decode layer issues hundreds
//! of launches whose stream and workspace never change within one forward
//! pass.
//!
//! [`Executor`] is where that state lives instead. It is a per-stream binding —
//! built by a worker after it creates a stream and held for the stream's
//! lifetime (≈ the process) — holding the ambient facts (context, stream, its
//! own scratch) once, so steady-state code reads `exec.rms_norm(out, x, w, eps)`
//! instead of threading a [`LaunchCtx`](crate::stream::LaunchCtx) through every
//! call. One executor per stream; multiple streams (compute, KV offload) get
//! one each.
//!
//! The rules, in exchange:
//!
//! - **No globals, no thread-locals.** An executor is built from explicit
//!   parts, per worker, per stream. A "current stream" ambient would
//!   reintroduce exactly the hidden state the kernel interface rejects. The
//!   per-stream single owner is not ambient state — it is explicitly
//!   constructed and passed — and it makes the executor's internal mutable
//!   scratch lock-free (`&mut self`, no locking).
//!   ([`Registry`] is the one deliberate singleton, and it holds no device
//!   state — only the list of registered plugins. The [`trace`](crate::trace)
//!   sink is process-wide too, but observes launches without being able to
//!   change them; see its docs.)
//! - **One device per executor.** The stream and the context must belong to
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
//! minus the `LaunchCtx` parameter. Bodies are forwarding plus the
//! [`trace`](crate::trace) report every method owes — its operand list is the
//! only per-operation part of tracing. No other logic lives here, in particular
//! no variant selection, which is a launch-time
//! lookup on a cheap key struct inside the backend (see
//! [`variant`](crate::variant)). Wide-signature operations (more than ~5
//! operands: attention, sampling) take a single args struct whose optional
//! part is a `#[non_exhaustive]` + `Default` opts field (see
//! `docs/design/exec-layer.md` §3.6).

mod executor;
mod registry;

pub use executor::{Executor, PreparedPrefill};
pub use registry::Registry;
