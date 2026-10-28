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
//!   (`gemm`, not `qkv_proj`). Naming a launch after its role in a model is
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
//! The struct, its constructor, and the private helpers every op shares
//! (`kernels`, `launch_ctx`, `dispatch`, and its launch shorthand `intercept`)
//! live here. The forwarding methods
//! themselves are split by operation group into sibling modules
//! (`norm_wrapper`, `attention_wrapper`, …), one `impl Executor` block each —
//! named with a `_wrapper` suffix so a file is never confused with its
//! same-named backend-contract counterpart under `ops/` (`ops/norm.rs` defines
//! the trait, `executor/norm_wrapper.rs` forwards to it). A new group adds a
//! module here and one line of `mod`; nothing in this file changes. Child
//! modules reach the private helpers because Rust visibility extends to
//! descendant modules.

mod attention_wrapper;
mod collective_wrapper;
mod elementwise_wrapper;
mod gated_delta_wrapper;
mod matmul_wrapper;
mod moe_wrapper;
mod norm_wrapper;
mod sampling_wrapper;
mod position_wrapper;
mod quant_wrapper;
mod transform_wrapper;

pub use attention_wrapper::PreparedAttn;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use core::marker::PhantomData;

use crate::backend::{DeviceContext, Kernels};
use crate::error::Result;
use crate::memory::{Allocation, MemoryKind, Workspace};
use crate::stream::{LaunchCtx, LaunchInfo, Stream};
use crate::stream::{CaptureOptions, CaptureStatus, ExecutableGraph};
use crate::tensor::{DevicePtr, TensorMut};
use crate::trace::{self, OpCall, OpTrace, Operand};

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
    /// `*_workspace_size` query asks for more.
    launch_scratch: Workspace<'static>,
    /// 前向拦截 (pre) hooks, consulted before each op. Any *enabled* one that
    /// returns `false` skips the op, handing back its dry-run stand-in — this is
    /// how sizing mode (a built-in [`DryRun`]) is expressed, with no bespoke
    /// branch in [`dispatch`](Executor::dispatch).
    pre: Vec<Gated<dyn PreHook>>,
    /// 后项统计 (post) hooks, notified after each submitted op — launches and
    /// prepares alike. Launch tracing lands here too (auto-registered from the
    /// environment by [`bound`](Executor::bound)); more are added with
    /// [`add_post_hook`](Executor::add_post_hook). Each hook carries a runtime
    /// [`HookGate`], so it can be muted and re-armed without being removed.
    post: Vec<Gated<dyn OpTrace>>,
    /// Runtime switch for the built-in sizing (dry-run) pre hook, flipped by
    /// [`set_sizing`](Executor::set_sizing). A clone of the gate held in `pre`, so
    /// toggling it toggles the hook `dispatch` consults: off on a real executor,
    /// on under [`sizing`](Executor::sizing).
    sizing: HookGate,
}

impl Executor {
    /// Binds an executor to `stream` on `ctx`. Cheap; do it once per stream.
    ///
    /// `stream` must belong to `ctx`'s device — a mismatch surfaces as
    /// [`KernelError::DeviceMismatch`](crate::KernelError::DeviceMismatch) from
    /// the underlying operations, not here.
    pub fn new(ctx: Arc<dyn DeviceContext>, stream: Arc<dyn Stream>) -> Self {
        Self::bound(ctx, stream, false)
    }

    /// A dry-run executor for memory sizing: every op is skipped (no compute, no
    /// prepare), but `*_workspace_size` queries still forward to the backend. Run
    /// a forward on it against a counting allocator to measure peak memory,
    /// without a per-op no-op backend.
    ///
    /// Sizing is just this executor's [`sizing`](Executor::set_sizing) switch
    /// started on; [`new`](Executor::new) is the same executor started off. Flip
    /// it with [`set_sizing`](Executor::set_sizing) to drive the dry run and the
    /// real run from **one** executor, letting the caller control each pass (pair
    /// the on state with a counting allocator, the off state with a real arena).
    pub fn sizing(ctx: Arc<dyn DeviceContext>, stream: Arc<dyn Stream>) -> Self {
        Self::bound(ctx, stream, true)
    }

    /// Switches sizing (dry-run) mode on or off at runtime. In sizing mode the
    /// built-in [`DryRun`] pre hook vetoes every op before it runs — no compute,
    /// no prepare, no `stage_*` H2D copy — while `*_workspace_size` queries and
    /// arena allocations still happen, so a forward can be walked to measure peak
    /// device memory. Flip it off and the same forward runs for real.
    ///
    /// Cheap (one relaxed atomic store) and takes `&self`, so a caller can flip
    /// between a sizing pass and a real pass without rebuilding the executor or
    /// its hooks. Vetoed ops never reach the post-hook chain, so a tracer sees
    /// only the real pass.
    pub fn set_sizing(&self, on: bool) {
        self.sizing.set_enabled(on);
    }

    /// Whether sizing (dry-run) mode is currently on.
    pub fn is_sizing(&self) -> bool {
        self.sizing.is_enabled()
    }

    /// An executor bound to `stream` (same device) that shares this one's hooks:
    /// its pre hooks, the sizing switch among them, and its post hooks, gates
    /// included. Work forked onto a second stream is therefore vetoed in a sizing
    /// pass, and traced, exactly like this executor's own. Pair it with
    /// [`wait_for`](Executor::wait_for) to order the two streams.
    pub fn fork(&self, stream: Arc<dyn Stream>) -> Self {
        Self {
            ctx: Arc::clone(&self.ctx),
            stream,
            launch_scratch: self.launch_scratch,
            pre: self.pre.clone(),
            post: self.post.clone(),
            sizing: self.sizing.clone(),
        }
    }

    /// Orders this executor's stream after everything `other`'s stream has
    /// enqueued so far: an event recorded on `other`'s stream, waited on by this
    /// one. Nothing waits on the host, and a CUDA-graph capture follows the
    /// dependency into the other stream.
    pub fn wait_for(&self, other: &Executor) -> Result<()> {
        let event = other.stream.record_event()?;
        self.stream.wait_event(&*event)
    }

    fn bound(ctx: Arc<dyn DeviceContext>, stream: Arc<dyn Stream>, dry_run: bool) -> Self {
        let mut exec = Self {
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
            pre: Vec::new(),
            post: Vec::new(),
            sizing: HookGate::on(), // replaced just below with the DryRun gate
        };
        // Sizing mode is a built-in pre hook that vetoes every op, kept gated so
        // it can be flipped at runtime (`set_sizing`) rather than baked in at
        // construction — no dedicated field or branch in `dispatch`. Its gate
        // starts matching `dry_run`.
        exec.sizing = exec.add_pre_hook(Arc::new(DryRun));
        exec.sizing.set_enabled(dry_run);
        // Zero-config tracing: `VELOS_KERNEL_TRACE=1` installs the default sink
        // as an ordinary post hook. Set the env before building the executor.
        if trace::env_enabled() {
            exec.add_post_hook(Arc::new(trace::PrintTrace::new()));
        }
        exec
    }

    /// Registers a 前向拦截 (pre) hook and returns its runtime [`HookGate`].
    ///
    /// From the next op on, each enabled pre hook is consulted before the work;
    /// any that returns `false` skips the op (its dry-run stand-in is returned).
    /// Keep the returned gate to mute/re-arm the hook at runtime without
    /// removing it.
    pub fn add_pre_hook(&mut self, hook: Arc<dyn PreHook>) -> HookGate {
        let gate = HookGate::on();
        self.pre.push(Gated { gate: gate.clone(), hook });
        gate
    }

    /// Registers a 后项统计 (post) hook and returns its runtime [`HookGate`].
    ///
    /// From the next op on, each enabled post hook observes every launch and
    /// every `prepare` this executor issues, in registration order. Keep the
    /// returned gate to mute/re-arm the hook at runtime without removing it.
    pub fn add_post_hook(&mut self, hook: Arc<dyn OpTrace>) -> HookGate {
        let gate = HookGate::on();
        self.post.push(Gated { gate: gate.clone(), hook });
        gate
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

    /// The **hook funnel** every op passes through: the 前向 (pre) and 后项
    /// (post) hook chains live here, once, instead of being re-spelled per op.
    /// An op-issuing method's only per-operation code is its operand list and
    /// the work closure. No concern is special-cased — sizing/dry-run is a pre
    /// hook, tracing is a post hook, both go through the same two loops.
    ///
    /// Rule: every method that issues an op MUST go through `dispatch` (launches
    /// via the [`intercept`](Executor::intercept) shorthand; the two-phase
    /// `prepare_paged_prefill` calls this directly, since it hands back a handle
    /// rather than a [`LaunchInfo`]).
    ///
    /// - `skip` produces the caller's stand-in when a pre hook vetoes the op.
    /// - `run` does the work and is the only thing called when nothing observes.
    /// - `variant` pulls the chosen implementation out of a successful result
    ///   for the report; it is consulted only when a post hook is enabled.
    fn dispatch<T>(
        &self,
        op: &'static str,
        operands: &[Operand],
        skip: impl FnOnce() -> T,
        run: impl FnOnce() -> Result<T>,
        variant: impl FnOnce(&T) -> Option<&'static str>,
    ) -> Result<T> {
        // 前向: an enabled pre hook may veto the op, handing back the stand-in
        // (this is how sizing/dry-run skips the work — no bespoke branch). A muted
        // gate is skipped, same as the post chain, so `set_sizing(false)` lets the
        // op run.
        for g in &self.pre {
            if g.gate.is_enabled() && !g.hook.proceed(op, operands) {
                return Ok(skip());
            }
        }
        let result = run();
        // 后项: describe the op once, only if some post hook is enabled — a
        // muted or empty chain builds no `OpCall` and keeps the launch cost nil.
        if self.post.iter().any(|g| g.gate.is_enabled()) {
            let call = OpCall {
                op,
                backend: self.kernels().backend_name(),
                device: self.ctx.device(),
                operands,
                variant: result.as_ref().ok().and_then(variant),
                // Asked only when someone is listening, so an untraced launch
                // never pays for the capture-state query.
                captured: self.is_capturing(),
            };
            for g in &self.post {
                if g.gate.is_enabled() {
                    g.hook.on_launch(&call);
                }
            }
        }
        result
    }

    /// Shorthand over [`dispatch`](Executor::dispatch) for the common case: a
    /// launch, whose dry-run stand-in is an empty [`LaunchInfo`] and whose
    /// reported variant is the one the backend recorded in its result.
    fn intercept(
        &self,
        op: &'static str,
        operands: &[Operand],
        launch: impl FnOnce() -> Result<LaunchInfo>,
    ) -> Result<LaunchInfo> {
        self.dispatch(op, operands, LaunchInfo::default, launch, |info| {
            info.variant
        })
    }

    /// Sibling of [`intercept`](Executor::intercept) for two-phase ops that hand
    /// back a product besides the [`LaunchInfo`] — e.g. `prepare_paged_prefill`
    /// returning its `(handle, LaunchInfo)`. The variant is always read off the
    /// `LaunchInfo` (the tuple's second element), so both shorthands report
    /// identically; only the dry-run stand-in for the extra product `T` is
    /// caller-supplied, since it is op-specific.
    fn intercept_prepared<T>(
        &self,
        op: &'static str,
        operands: &[Operand],
        skip: impl FnOnce() -> (T, LaunchInfo),
        run: impl FnOnce() -> Result<(T, LaunchInfo)>,
    ) -> Result<(T, LaunchInfo)> {
        self.dispatch(op, operands, skip, run, |(_, info)| info.variant)
    }

    /// Copies a host-pinned staging buffer into a device region, as a
    /// **dry-run-aware** step of a forward — the honest primitive for seeding
    /// device-resident batch metadata (the paged-attention `indptr` / block-table
    /// arrays and page table
    /// ([`PagedRagged`](crate::ops::attention::PagedRagged)), position ids built
    /// on the fly).
    ///
    /// Such metadata must reach the device before the launches that dereference
    /// it, yet must **not** be copied during a sizing dry run, where the counting
    /// arena hands out placeholder pointers backed by no memory. Routing the copy
    /// through the same [`dispatch`](Executor::dispatch) funnel as every op gives
    /// both for free: the built-in [`DryRun`] pre hook vetoes it — the caller
    /// still allocated `dst`, so sizing counts it; only the copy is skipped —
    /// while a real run enqueues it and it shows up in a trace like any launch.
    ///
    /// Enqueue-only, mirroring [`Stream::copy_h2d`](crate::stream::Stream::copy_h2d)
    /// one-to-one: no allocation, no staging, **no synchronize**. The whole of
    /// `src` (`src.size` bytes) is copied, so `dst` must be a device region of at
    /// least that size. The copy is ordered on this executor's stream ahead of the
    /// launches that read `dst`, so those see the data; keeping the host-pinned
    /// `src` alive until the stream has drained is the **caller's** job — the temp
    /// buffer / lifetime policy stays out of here (see
    /// [`pinned_scratch`](Executor::pinned_scratch)).
    pub fn copy_h2d(&self, dst: TensorMut<'_>, src: Workspace<'_>) -> Result<()> {
        let operands = [Operand { name: "dst", desc: dst.desc }];
        self.intercept("copy_h2d", &operands, || {
            self.stream.copy_h2d(dst.ptr, src.ptr, src.size)?;
            Ok(LaunchInfo::default())
        })
        .map(|_| ())
    }

    /// Fills the host-pinned buffer `pin` through `fill`, then copies all of it
    /// into `dst` — [`copy_h2d`](Executor::copy_h2d) preceded by the host write
    /// that feeds it, as one **dry-run-aware** step.
    ///
    /// In sizing mode `pin` is counted but has no host memory behind it, so
    /// neither `fill` nor the copy runs; callers need no sizing branch of their
    /// own. A real run hands `fill` the `pin.size` pinned bytes to write, then
    /// enqueues the copy (no synchronize; keep `pin` alive until the stream
    /// drains, as for `copy_h2d`).
    ///
    /// `pin` must be host-addressable pinned memory (see
    /// [`pinned_scratch`](Executor::pinned_scratch)) and `dst` a device region of
    /// at least `pin.size` bytes.
    pub fn stage_h2d(
        &self,
        dst: TensorMut<'_>,
        pin: Workspace<'_>,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        let operands = [Operand { name: "dst", desc: dst.desc }];
        self.intercept("stage_h2d", &operands, || {
            // SAFETY: the contract above makes `pin` a live, host-addressable
            // region of `pin.size` bytes that nothing else is using.
            let host = unsafe { std::slice::from_raw_parts_mut(pin.ptr.base as *mut u8, pin.size) };
            fill(host)?;
            self.stream.copy_h2d(dst.ptr, pin.ptr, pin.size)?;
            Ok(LaunchInfo::default())
        })
        .map(|_| ())
    }

    /// Copies `bytes` from the device region `src` into the host-pinned buffer
    /// `dst` — the read-back twin of [`copy_h2d`](Executor::copy_h2d):
    /// dry-run-aware (vetoed in sizing mode, where `src` is a placeholder) and
    /// enqueue-only. The host may read `dst` only after
    /// [`synchronize`](Executor::synchronize).
    pub fn copy_d2h(&self, dst: Workspace<'_>, src: DevicePtr, bytes: usize) -> Result<()> {
        if bytes > dst.size {
            return Err(crate::error::KernelError::InvalidArgument {
                op: "copy_d2h",
                detail: format!("copying {bytes} bytes into a {}-byte host buffer", dst.size),
            });
        }
        self.intercept("copy_d2h", &[], || {
            self.stream.copy_d2h(dst.ptr, src, bytes)?;
            Ok(LaunchInfo::default())
        })
        .map(|_| ())
    }

    /// Copies `bytes` from device region `src` to device region `dst` on this
    /// executor's stream — dry-run-aware like [`copy_h2d`](Executor::copy_h2d).
    /// Used for row gathers/scatters a kernel would otherwise fuse (e.g. MoE
    /// token permutation). The two ranges must not overlap.
    pub fn copy_d2d(&self, dst: DevicePtr, src: DevicePtr, bytes: usize) -> Result<()> {
        self.intercept("copy_d2d", &[], || {
            self.stream.copy_d2d(dst, src, bytes)?;
            Ok(LaunchInfo::default())
        })
        .map(|_| ())
    }

    /// Runs `read` over the host-pinned bytes `pin`, which a
    /// [`copy_d2h`](Executor::copy_d2h) has filled and a
    /// [`synchronize`](Executor::synchronize) has completed. In sizing mode
    /// `pin` is counted but holds nothing, so `read` is skipped and the result
    /// is `None`; callers need no sizing branch of their own.
    pub fn read_pinned<R>(&self, pin: Workspace<'_>, read: impl FnOnce(&[u8]) -> Result<R>) -> Result<Option<R>> {
        if self.is_sizing() {
            return Ok(None);
        }
        // SAFETY: the contract above makes `pin` a live, host-addressable region of
        // `pin.size` bytes that no copy is still writing.
        read(unsafe { std::slice::from_raw_parts(pin.ptr.base as *const u8, pin.size) }).map(Some)
    }

    /// Blocks until every op enqueued on this executor's stream has finished.
    /// A no-op in sizing mode, where nothing was enqueued.
    pub fn synchronize(&self) -> Result<()> {
        if self.is_sizing() {
            return Ok(());
        }
        self.stream.synchronize()
    }

    /// Allocates a page-locked **host** scratch buffer of `bytes` (at least one),
    /// for prepare-time staging slots that must be host-addressable.
    ///
    /// The paged-attention `host_int`
    /// ([`PagedAttnWorkspace`](crate::ops::attention::PagedAttnWorkspace)) is the
    /// one such slot today: the scheduler writes the work-assignment arrays into
    /// it on the host before copying them to the device int buffer. Device-arena
    /// memory is not host-addressable on a real accelerator, so these buffers
    /// cannot come from the engine's frame — they come from here.
    ///
    /// Returned as an RAII guard that frees on drop; keep it alive across the
    /// prepare that stages through it (`host_int` is unused once the launch
    /// runs, so dropping it after prepare is fine). This is a plain host
    /// allocation, outside any device arena, so it does not affect a sizing dry
    /// run's measured device high-water mark.
    ///
    /// Rejected with
    /// [`KernelError::CaptureViolation`](crate::KernelError::CaptureViolation) while this executor's
    /// stream is capturing: a page-locked allocation is not recordable, and the
    /// guard's free-on-drop would leave a captured copy reading freed memory.
    pub fn pinned_scratch(&self, bytes: usize) -> Result<PinnedScratch> {
        if self.is_capturing() {
            return Err(crate::KernelError::CaptureViolation {
                op: "pinned_scratch",
                reason: "allocating page-locked memory cannot be recorded",
            });
        }
        let alloc = self
            .ctx
            .allocator()
            .allocate(bytes.max(1), 64, MemoryKind::HostPinned)?;
        Ok(PinnedScratch { ctx: self.ctx.clone(), alloc })
    }
}

// ── graph capture ───────────────────────────────────────────────────────────

impl Executor {
    /// Records everything `f` enqueues through this executor into a graph.
    ///
    /// A convenience over the bound context's
    /// [`GraphCapture`](crate::stream::GraphCapture) that pairs the calls for
    /// the caller: it begins capturing this executor's stream, runs `f`, and
    /// ends the capture — or, if `f` fails (or panics), aborts it and returns
    /// `f`'s error, never the abort's. Which work goes into a graph, and at which
    /// sizes, is entirely the caller's decision: launches inside `f` are
    /// forwarded exactly as outside it, and nothing here looks at which
    /// operations they are.
    ///
    /// Errors:
    /// - [`KernelError::CaptureViolation`](crate::KernelError::CaptureViolation) in sizing (dry-run) mode, where every
    ///   op is skipped and the graph would be empty;
    /// - [`KernelError::Unsupported`](crate::KernelError::Unsupported) when the context offers no capture (see
    ///   [`FeatureSet::graph_capture`](crate::device::FeatureSet::graph_capture));
    /// - whatever `begin_capture`, `f`, or `end_capture` reports.
    pub fn capture<F>(&self, opts: CaptureOptions, f: F) -> Result<Box<dyn ExecutableGraph>>
    where
        F: FnOnce(&Executor) -> Result<()>,
    {
        const OP: &str = "capture";
        if self.is_sizing() {
            return Err(crate::KernelError::CaptureViolation {
                op: OP,
                reason: "sizing (dry-run) mode skips every op, so the graph would be empty",
            });
        }
        let capture = self.ctx.graph_capture().ok_or(crate::KernelError::Unsupported {
            op: OP,
            backend: self.kernels().backend_name(),
        })?;
        capture.begin_capture(&*self.stream, opts)?;
        // Disarmed once the capture has been ended or aborted below; still armed
        // only if `f` unwinds, in which case it aborts on the way out.
        let mut guard = AbortOnDrop { capture, stream: &*self.stream, armed: true };
        let recorded = f(self);
        guard.armed = false;
        match recorded {
            Ok(()) => capture.end_capture(&*self.stream),
            Err(e) => {
                // First error wins: the caller wants to know why recording
                // failed, not that cleaning up after it also did.
                let _ = capture.abort_capture(&*self.stream);
                Err(e)
            }
        }
    }

    /// Replays `graph` on this executor's stream.
    ///
    /// Goes through the same hook funnel as a launch, reported as one
    /// `graph_launch` with no operands (the recorded ops were reported when they
    /// were captured), and is skipped in sizing mode like any other launch.
    ///
    /// # Safety
    ///
    /// Same as [`ExecutableGraph::launch`]: every address the graph recorded
    /// must still be alive and hold valid input for this replay.
    pub unsafe fn launch_graph(&self, graph: &dyn ExecutableGraph) -> Result<()> {
        self.intercept("graph_launch", &[], || {
            // SAFETY: forwarded verbatim from this method's own contract.
            unsafe { graph.launch(&*self.stream)? };
            Ok(LaunchInfo::default())
        })
        .map(|_| ())
    }

    /// Whether this executor's stream is being captured. A failing status query
    /// counts as "not capturing": it only drives guards and trace marks, and
    /// the real launch path reports the same failure on its own.
    fn is_capturing(&self) -> bool {
        self.stream
            .capture_status()
            .is_ok_and(|s| s != CaptureStatus::Idle)
    }
}

/// Aborts an open capture if [`Executor::capture`]'s closure unwinds, so a
/// panicking caller does not leave the stream stuck in capture mode.
struct AbortOnDrop<'a> {
    capture: &'a dyn crate::stream::GraphCapture,
    stream: &'a dyn Stream,
    armed: bool,
}

impl Drop for AbortOnDrop<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.capture.abort_capture(self.stream);
        }
    }
}

/// A page-locked (host-addressable) scratch allocation that frees itself on drop.
///
/// Produced by [`Executor::pinned_scratch`] for prepare-time staging slots that
/// the device arena cannot back — see that method. Hold it for as long as the
/// buffer is read; [`workspace`](PinnedScratch::workspace) hands out a
/// [`Workspace`] borrowed for the guard's lifetime, so the borrow checker keeps
/// the guard alive while that workspace is in use.
pub struct PinnedScratch {
    /// Context whose allocator produced — and will release — `alloc`.
    ctx: Arc<dyn DeviceContext>,
    /// The live page-locked allocation.
    alloc: Allocation,
}

impl PinnedScratch {
    /// A [`Workspace`] over the whole buffer, borrowed for the guard's lifetime.
    pub fn workspace(&self) -> Workspace<'_> {
        Workspace { ptr: self.alloc.ptr, size: self.alloc.size, lifetime: PhantomData }
    }
}

impl Drop for PinnedScratch {
    fn drop(&mut self) {
        // SAFETY: `alloc` came from this context's allocator and is released
        // exactly once (on drop). Its only use is as a prepare-time staging
        // buffer, which has synchronized before the guard is dropped, so no
        // enqueued work still refers to it. Best-effort: a failing free here
        // can only leak, and `drop` cannot surface an error.
        let _ = unsafe { self.ctx.allocator().deallocate(self.alloc) };
    }
}

/// A cheap, cloneable runtime on/off switch for a registered hook.
///
/// [`Executor::add_pre_hook`] / [`Executor::add_post_hook`] hand one back when
/// you register a hook: keep it to mute (`disable`) or re-arm (`enable`) that
/// hook at any time, from any thread, without unregistering it. A muted hook is
/// simply skipped by [`dispatch`](Executor::dispatch) — it runs no logic and
/// costs one relaxed atomic load.
#[derive(Clone)]
pub struct HookGate(Arc<AtomicBool>);

impl HookGate {
    /// A gate that starts enabled.
    fn on() -> Self {
        Self(Arc::new(AtomicBool::new(true)))
    }

    /// Arms the hook: it runs again from the next op on.
    pub fn enable(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    /// Mutes the hook: it is skipped from the next op on.
    pub fn disable(&self) {
        self.0.store(false, Ordering::Relaxed);
    }

    /// Sets the hook on or off.
    pub fn set_enabled(&self, on: bool) {
        self.0.store(on, Ordering::Relaxed);
    }

    /// Whether the hook currently runs.
    pub fn is_enabled(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

/// A registered hook paired with its runtime [`HookGate`].
struct Gated<H: ?Sized> {
    gate: HookGate,
    hook: Arc<H>,
}

impl<H: ?Sized> Clone for Gated<H> {
    fn clone(&self) -> Self {
        Self { gate: self.gate.clone(), hook: Arc::clone(&self.hook) }
    }
}

/// A 前向拦截 (pre) hook: consulted before an op runs, and able to skip it.
///
/// Attached with [`Executor::add_pre_hook`]. Returning `false` from an enabled
/// pre hook skips the op — the caller gets the op's dry-run stand-in instead of
/// a real launch. Sizing mode is exactly this (see [`DryRun`]). Runs
/// synchronously on the issuing thread, so it must be cheap.
pub trait PreHook: Send + Sync {
    /// Return `false` to skip this op, `true` to let it (and the remaining pre
    /// hooks) proceed.
    fn proceed(&self, op: &'static str, operands: &[Operand]) -> bool;
}

/// The built-in [`PreHook`] behind [`Executor::sizing`]: vetoes every op, so a
/// forward can be walked for memory sizing without executing anything.
/// `*_workspace_size` queries do not go through `dispatch`, so they still run.
pub struct DryRun;

impl PreHook for DryRun {
    fn proceed(&self, _op: &'static str, _operands: &[Operand]) -> bool {
        false
    }
}
