//! **Caller's side, steady state:** context-free call sites over the otherwise
//! stateless operation surface, and the place where each launch is reported to
//! [`trace`] if anything is listening. Together with
//! [`Registry`](crate::registry::Registry) — the start-up half, "which backends
//! exist" — this is the caller-facing layer of the crate: everything here is for
//! whoever *uses* the kernel interface (the engine, the conformance suite,
//! benchmarks, examples), never for its implementor. Backends implement the
//! traits declared in the other modules and must not reference this one; seeing
//! `crate::executor::` in backend code is a layering violation on sight.
//!
//! # Why [`Executor`] exists
//!
//! Everything else in this crate is deliberately stateless: every operation
//! receives its stream and workspace explicitly. That is the right property for
//! the *interface* — backends stay free of hidden shared state, and the
//! conformance suite can drive them without setting up ambient context. But it
//! is noise at the engine's *call sites*: a decode layer issues hundreds of
//! launches whose stream and workspace never change within one forward pass.
//!
//! [`Executor`] is where that state lives instead. It is a per-stream binding —
//! built by a worker after it creates a stream and held for the stream's
//! lifetime (≈ the process) — holding the ambient facts (context, stream, its
//! own scratch) once, so steady-state code reads `exec.rms_norm(out, x, w, eps)`
//! instead of threading a [`LaunchCtx`] through every
//! call. One executor per stream; multiple streams (compute, KV offload) get one
//! each.
//!
//! The rules, in exchange:
//!
//! - **No globals, no thread-locals.** An executor is built from explicit parts,
//!   per worker, per stream. A "current stream" ambient would reintroduce
//!   exactly the hidden state the kernel interface rejects. The per-stream single
//!   owner is not ambient state — it is explicitly constructed and passed — and
//!   it makes the executor's internal mutable scratch lock-free (`&mut self`, no
//!   locking). ([`Registry`](crate::registry::Registry) is the one deliberate
//!   singleton, and it holds no device state — only the list of registered
//!   plugins. The [`trace`] sink is process-wide too, but observes
//!   launches without being able to change them; see its docs.)
//! - **One device per executor.** The stream and the context must belong to the
//!   same device; violations surface as
//!   [`KernelError::DeviceMismatch`](crate::KernelError::DeviceMismatch) from the
//!   underlying operations.
//! - **No model semantics.** Methods mirror the operation surface one-to-one
//!   (`matmul`, not `qkv_proj`). Naming a launch after its role in a model is
//!   engine policy and stays in the engine.
//!
//! # Method growth rule
//!
//! When an operation group lands on [`Kernels`],
//! [`Executor`] gains one method per operation: same name, same operand list,
//! minus the `LaunchCtx` parameter. Bodies are forwarding plus the
//! [`trace`] report every method owes — its operand list is the
//! only per-operation part of tracing. No other logic lives here, in particular
//! no variant selection, which is a launch-time lookup on a cheap key struct
//! inside the backend (see [`variant`](crate::variant)). Wide-signature
//! operations (more than ~5 operands: attention, sampling) take a single args
//! struct whose optional part is a `#[non_exhaustive]` + `Default` opts field
//! (see `docs/design/exec-layer.md` §3.6).
//!
//! # Source layout
//!
//! The struct, its constructor, and the three private helpers every launch
//! shares (`kernels`, `launch_ctx`, `traced`) live here. The forwarding methods
//! themselves are split by operation group into sibling modules
//! (`norm_wrapper`, `attention_wrapper`, …), one `impl Executor` block each —
//! named with a `_wrapper` suffix so a file is never confused with its
//! same-named backend-contract counterpart under `ops/` (`ops/norm.rs` defines
//! the trait, `executor/norm_wrapper.rs` forwards to it). A new group adds a
//! module here and one line of `mod`; nothing in this file changes. Child
//! modules reach the private helpers because Rust visibility extends to
//! descendant modules.

mod attention_wrapper;
mod matmul_wrapper;
mod norm_wrapper;

pub use attention_wrapper::PreparedAttn;

use std::sync::Arc;

use crate::backend::{DeviceContext, Kernels};
use crate::device::DeviceId;
use crate::error::Result;
use crate::memory::Workspace;
use crate::stream::{LaunchCtx, LaunchInfo, Stream};
use crate::tensor::DevicePtr;
use crate::trace::{self, OpCall, Operand};

/// A per-stream execution context: everything a launch needs besides its
/// operands, bound once and held for the stream's lifetime.
///
/// Built by a worker after it creates a stream and held until the process winds
/// down (one per stream — a compute stream and a KV-offload stream get one
/// each). Steady-state engine code calls operations on it without ever
/// mentioning streams, workspaces, or plan handles. See the
/// [module docs](crate::executor) and `docs/design/exec-layer.md` §3.4 for the
/// lifetime model and the no-globals / no-TLS red line it preserves.
///
/// This struct gains one forwarding method per operation as groups land on
/// [`Kernels`]; see the module documentation for the growth rule. The methods
/// are defined across the per-group submodules of this module.
pub struct Executor {
    /// Device context this executor drives; source of its kernels and allocator.
    ctx: Arc<dyn DeviceContext>,
    /// Stream every method enqueues on. Must belong to `ctx`'s device.
    stream: Arc<dyn Stream>,
    /// Per-launch scratch lent to each launch. Zero-sized until an operation's
    /// `*_workspace_size` query asks for more; every group that has landed so
    /// far needs none.
    launch_scratch: Workspace<'static>,
}

impl Executor {
    /// Binds an executor to `stream` on `ctx`. Cheap; do it once per stream.
    ///
    /// `stream` must belong to `ctx`'s device — a mismatch surfaces as
    /// [`KernelError::DeviceMismatch`](crate::KernelError::DeviceMismatch) from
    /// the underlying operations, not here.
    pub fn new(ctx: Arc<dyn DeviceContext>, stream: Arc<dyn Stream>) -> Self {
        Self {
            ctx,
            stream,
            launch_scratch: Workspace {
                ptr: DevicePtr {
                    base: 0,
                    byte_offset: 0,
                },
                size: 0,
                lifetime: core::marker::PhantomData,
            },
        }
    }

    /// Operation surface of the bound device.
    fn kernels(&self) -> &dyn Kernels {
        self.ctx.kernels()
    }

    /// The per-launch context forwarded to every underlying operation.
    fn launch_ctx(&self) -> LaunchCtx<'_> {
        LaunchCtx {
            stream: &*self.stream,
            workspace: self.launch_scratch,
        }
    }

    /// Runs `launch` and, when a trace hook is installed, reports the call to it.
    ///
    /// Every forwarding method funnels through here, so the only per-operation
    /// code each one carries is its operand list and the launch closure. The
    /// hook handshake — skip the payload entirely when nothing is listening, and
    /// read the chosen variant back out of the returned [`LaunchInfo`] — lives in
    /// this one place rather than being re-spelled per method.
    fn traced(
        &self,
        op: &'static str,
        device: DeviceId,
        operands: &[Operand],
        launch: impl FnOnce() -> Result<LaunchInfo>,
    ) -> Result<LaunchInfo> {
        let Some(hook) = trace::active() else {
            return launch();
        };
        // The backend name is stable; the variant is only known once the launch
        // returns, so the line is emitted after the call, not before.
        let backend = self.kernels().backend_name();
        let launched = launch();
        hook.on_launch(&OpCall {
            op,
            backend,
            device,
            operands,
            variant: launched.as_ref().ok().and_then(|info| info.variant),
        });
        launched
    }
}
