//! Launch tracing: printing every operation's name, operand shapes and chosen
//! variant, without touching a single call site.
//!
//! The equivalent of hooking PyTorch's dispatcher, and the reason it sits in
//! `base/` rather than beside either the caller-facing executor or the backend
//! contract: both sides feed it.
//!
//! - [`Executor`](crate::executor::Executor) describes the launch it forwards —
//!   op name, backend, device, operand dtypes and extents. That is everything
//!   knowable *above* the interface seam.
//! - The operation's own
//!   [`LaunchInfo`](crate::stream::LaunchInfo) return value carries what only
//!   the backend knows, starting with the variant that ran. The executor folds
//!   it into the same line, so one launch stays one line.
//! - [`OpTrace`] is where that line goes: one process-wide slot, installed with
//!   [`set`], or left alone and driven by `VELOS_KERNEL_TRACE=1`.
//!
//! ```text
//! [velos-kernel      0] rms_norm cpu:0 out=F32[4,8] input=F32[4,8] weight=F32[8] variant=neon_f32x4
//! ```
//!
//! # Why the sink is a global
//!
//! The no-globals rule on the [`Executor`](crate::executor::Executor) is about
//! state that changes *what a launch does* — an ambient "current stream" would
//! make a call
//! site's meaning depend on invisible context. An [`OpTrace`] observes arguments
//! the caller already passed and cannot alter them, so making it a global is
//! what buys the property that rule is not about: no signature and no call site
//! has to mention it. Note what is deliberately *not* global: the per-launch
//! facts themselves travel as data, in and out of the operation.
//!
//! # Cost
//!
//! With no hook installed, one relaxed atomic load per launch in the executor.
//! The [`OpCall`] payload is built only inside the `if let Some(..)`; nothing is
//! allocated on the launch path either way.
//!
//! # What it does not see
//!
//! - **Launches that bypass the executor** — a conformance suite or benchmark
//!   calling [`Kernels`](crate::backend::Kernels) directly. Those still get a
//!   `LaunchInfo` back; they just have to do their own reporting.
//! - **Completion.** Per the [asynchrony contract](crate::stream) a line is
//!   written once the launch is *submitted* — after the backend chose its
//!   variant, which is what makes the variant name available at all, but
//!   generally long before the device has run anything. Where a device fault
//!   surfaces at a later `synchronize`, the last line printed is not
//!   necessarily the offending op.
//! - **Values.** Only descriptors are read; no operand memory is touched.

use core::fmt;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, PoisonError, RwLock};

use crate::device::DeviceId;
use crate::shape::Layout;
use crate::tensor::TensorDesc;

/// Environment variable that installs [`PrintTrace`] on first launch. Any value
/// other than `0` or the empty string enables it.
pub const TRACE_ENV: &str = "VELOS_KERNEL_TRACE";

/// One operand of a traced launch.
#[derive(Debug, Clone, Copy)]
pub struct Operand {
    /// Parameter name from the operation signature: `"out"`, `"input"`, ...
    pub name: &'static str,
    /// Dtype, extents and layout, exactly as the caller described them.
    pub desc: TensorDesc,
}

/// One submitted launch.
#[derive(Debug, Clone, Copy)]
pub struct OpCall<'a> {
    /// Operation name, matching the [`Kernels`](crate::backend::Kernels) method.
    pub op: &'static str,
    /// Backend the launch went to.
    pub backend: &'static str,
    /// Device the executor is bound to.
    pub device: DeviceId,
    /// Tensor operands in signature order. Scalar arguments (`eps`, alpha, ...)
    /// are deliberately not carried: they say nothing about the plan's shape.
    pub operands: &'a [Operand],
    /// Implementation the backend selected, straight from the launch's
    /// [`LaunchInfo`](crate::stream::LaunchInfo). `None` when the backend has a
    /// single implementation, when it declines to report, or when the launch
    /// failed before dispatch.
    pub variant: Option<&'static str>,
}

/// `rms_norm cpu:0 out=F32[4,8] input=F32[4,8] weight=F32[8] variant=neon_f32x4`
impl fmt::Display for OpCall<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}:{}", self.op, self.backend, self.device.index)?;
        for operand in self.operands {
            write!(f, " {}={}", operand.name, Described(&operand.desc))?;
        }
        if let Some(variant) = self.variant {
            write!(f, " variant={variant}")?;
        }
        Ok(())
    }
}

/// `F32[4,8]`, plus a stride suffix when the operand is not contiguous.
struct Described<'a>(&'a TensorDesc);

impl fmt::Display for Described<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // `Debug` for the dtype on purpose: a new `DType` variant then needs no
        // edit here.
        write!(f, "{:?}[", self.0.dtype)?;
        for (i, dim) in self.0.shape.dims[..self.0.shape.rank as usize]
            .iter()
            .enumerate()
        {
            if i > 0 {
                f.write_str(",")?;
            }
            write!(f, "{dim}")?;
        }
        f.write_str("]")?;
        if let Layout::Strided(s) = self.0.layout {
            write!(f, "{:?}", &s.strides[..s.rank as usize])?;
        }
        Ok(())
    }
}

/// An observer of submitted launches.
///
/// Implementations run on the launching thread, synchronously, in the middle of
/// the launch path, so they must be cheap and must not touch the stream or the
/// operands' memory — the work has been submitted, not completed.
pub trait OpTrace: Send + Sync {
    /// Called once per launch forwarded by
    /// [`Executor`](crate::executor::Executor).
    fn on_launch(&self, call: &OpCall<'_>);
}

/// Fast gate, so the disabled path never takes the lock.
static ENABLED: AtomicBool = AtomicBool::new(false);
static HOOK: RwLock<Option<Arc<dyn OpTrace>>> = RwLock::new(None);
/// Guards the one-shot [`TRACE_ENV`] lookup. An explicit [`set`] marks it done,
/// so an installed hook is never overwritten by the environment.
static BOOTSTRAPPED: OnceLock<()> = OnceLock::new();

/// Installs `hook`, replacing any previous one, for the rest of the process
/// unless [`clear`]ed. Takes effect on the next launch.
pub fn set(hook: Arc<dyn OpTrace>) {
    let _ = BOOTSTRAPPED.set(());
    *HOOK.write().unwrap_or_else(PoisonError::into_inner) = Some(hook);
    ENABLED.store(true, Ordering::Release);
}

/// Removes the installed hook. Launches stop being traced.
pub fn clear() {
    let _ = BOOTSTRAPPED.set(());
    ENABLED.store(false, Ordering::Release);
    *HOOK.write().unwrap_or_else(PoisonError::into_inner) = None;
}

/// Whether a hook is installed.
pub fn is_enabled() -> bool {
    BOOTSTRAPPED.get_or_init(install_from_env);
    ENABLED.load(Ordering::Acquire)
}

/// The installed hook, if any. The executor calls this once per launch and
/// builds its [`OpCall`] only when it returns `Some`.
#[inline]
pub fn active() -> Option<Arc<dyn OpTrace>> {
    if !is_enabled() {
        return None;
    }
    HOOK.read().unwrap_or_else(PoisonError::into_inner).clone()
}

/// One-shot [`TRACE_ENV`] lookup, so tracing needs no code at all to turn on.
fn install_from_env() {
    let enable = std::env::var_os(TRACE_ENV)
        .is_some_and(|v| !matches!(v.to_str(), None | Some("") | Some("0")));
    if enable {
        *HOOK.write().unwrap_or_else(PoisonError::into_inner) = Some(Arc::new(PrintTrace::new()));
        ENABLED.store(true, Ordering::Release);
    }
}

// ── the default sink ────────────────────────────────────────────────────────

/// The default hook: one line per launch on stderr, numbered in submission
/// order.
///
/// ```text
/// [velos-kernel      0] rms_norm cpu:0 out=F32[4,8] input=F32[4,8] weight=F32[8] variant=scalar_f32
/// ```
#[derive(Debug, Default)]
pub struct PrintTrace {
    seq: AtomicU64,
}

impl PrintTrace {
    /// A hook whose numbering starts at zero.
    pub fn new() -> Self {
        Self::default()
    }
}

impl OpTrace for PrintTrace {
    fn on_launch(&self, call: &OpCall<'_>) {
        let seq = self.seq.fetch_add(1, Ordering::Relaxed);
        eprintln!("[velos-kernel {seq:>6}] {call}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::device::DeviceKind;
    use crate::dtype::DType;
    use crate::shape::{Shape, Strides, MAX_RANK};

    fn shape(dims: &[usize]) -> Shape {
        let mut s = Shape {
            rank: dims.len() as u8,
            dims: [0; MAX_RANK],
        };
        s.dims[..dims.len()].copy_from_slice(dims);
        s
    }

    fn desc(dims: &[usize], layout: Layout) -> TensorDesc {
        TensorDesc {
            dtype: DType::F32,
            shape: shape(dims),
            layout,
        }
    }

    fn call<'a>(operands: &'a [Operand], variant: Option<&'static str>) -> OpCall<'a> {
        OpCall {
            op: "rms_norm",
            backend: "cpu",
            device: DeviceId {
                kind: DeviceKind::Cpu,
                index: 0,
            },
            operands,
            variant,
        }
    }

    #[test]
    fn rendered_line_carries_op_name_dtypes_extents_and_variant() {
        let operands = [
            Operand {
                name: "out",
                desc: desc(&[4, 8], Layout::Contiguous),
            },
            Operand {
                name: "input",
                desc: desc(&[4, 8], Layout::Contiguous),
            },
            Operand {
                name: "weight",
                desc: desc(&[8], Layout::Contiguous),
            },
        ];
        assert_eq!(
            call(&operands, Some("scalar_f32")).to_string(),
            "rms_norm cpu:0 out=F32[4,8] input=F32[4,8] weight=F32[8] variant=scalar_f32"
        );
        // Hand-rolled dispatch reports nothing; the rest of the line stands.
        assert_eq!(
            call(&operands[2..], None).to_string(),
            "rms_norm cpu:0 weight=F32[8]"
        );
    }

    #[test]
    fn strided_operands_render_their_strides() {
        let mut strides = Strides {
            rank: 2,
            strides: [0; MAX_RANK],
        };
        strides.strides[..2].copy_from_slice(&[16, 1]);
        let operands = [Operand {
            name: "input",
            desc: desc(&[4, 8], Layout::Strided(strides)),
        }];
        assert_eq!(
            call(&operands, None).to_string(),
            "rms_norm cpu:0 input=F32[4,8][16, 1]"
        );
    }

    /// Records what it is given, so the slot can be checked without a backend.
    /// The end-to-end path over a real backend, variant name included, is
    /// covered by `crates/backends/cpu/tests/trace_hook.rs`.
    #[derive(Default)]
    struct Recorder(std::sync::Mutex<Vec<String>>);

    impl OpTrace for Recorder {
        fn on_launch(&self, call: &OpCall<'_>) {
            self.0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(call.to_string());
        }
    }

    /// One test: the hook slot is process-wide, so `set`/`clear` cannot be
    /// exercised from two tests at once.
    #[test]
    fn set_then_clear_turns_the_hook_on_and_off() {
        let recorder = Arc::new(Recorder::default());
        let operands = [Operand {
            name: "out",
            desc: desc(&[2], Layout::Contiguous),
        }];

        set(recorder.clone());
        assert!(is_enabled());
        active().unwrap().on_launch(&call(&operands, Some("scalar_f32")));

        clear();
        assert!(!is_enabled());
        assert!(active().is_none());

        assert_eq!(
            *recorder.0.lock().unwrap(),
            ["rms_norm cpu:0 out=F32[2] variant=scalar_f32".to_owned()]
        );
    }
}
