//! Operator implementations, one file per operation group.
//!
//! [`CpuKernels`] is the aggregation point: it implements
//! [`Kernels`](hal_api::backend::Kernels) plus one group trait per file
//! in this folder. Adding a group means adding a file here, an `impl` block
//! on `CpuKernels`, and the matching entry in the capability report
//! (`context.rs`), all in the same change.
//!
//! Ops with multiple same-semantics implementations register them in a
//! [`VariantSet`](hal_api::variant::VariantSet) (shared machinery from
//! the interface crate) and dispatch through it; `norm.rs` is the worked
//! example. `matmul.rs` and `attention.rs` are single scalar references.
//!
//! Every entry point validates eagerly and then hands its kernel call to
//! [`submit`](crate::stream::submit), which runs it inline or — while the
//! stream is capturing — records it for replay. The recorded closure must own
//! what it touches, so views are [`detach`]ed and raw host pointers are wrapped
//! in [`Raw`] first.

mod attention;
mod collective;
mod elementwise;
mod gated_delta;
mod fp8;
mod matmul;
mod moe;
mod norm;
mod sampling;
mod position;
mod quant;
mod transform;

pub(crate) use collective::CpuCommProvider;

use hal_api::backend::Kernels;
use hal_api::device::DeviceId;
use hal_api::error::{KernelError, Result};
use hal_api::shape::Layout;
use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};

use crate::BACKEND_NAME;

pub(crate) struct CpuKernels {
    device: DeviceId,
}

impl CpuKernels {
    pub(crate) fn new(device: DeviceId) -> Self {
        Self { device }
    }
}

impl Kernels for CpuKernels {
    fn backend_name(&self) -> &'static str {
        BACKEND_NAME
    }
}

// ── shared operand validation, used by every group in this folder ──────────

/// One operand as the validators see it: descriptor + location.
pub(crate) struct Operand<'t> {
    pub(crate) desc: &'t TensorDesc,
    pub(crate) device: DeviceId,
}

/// Contract checks every entry point runs before touching memory
/// (`kernel-api.md` §3.4: argument errors are reported synchronously):
/// right device, contiguous layout, and all operands sharing one dtype
/// (the first operand sets the expectation). Whether that dtype is
/// *supported* is not decided here — the op's variant table answers that
/// with `UnsupportedConfig` when no candidate accepts the key.
pub(crate) fn check_operands(
    op: &'static str,
    expected_device: DeviceId,
    operands: &[Operand<'_>],
) -> Result<()> {
    for o in operands {
        if o.device != expected_device {
            return Err(KernelError::DeviceMismatch {
                op,
                expected: expected_device,
                actual: o.device,
            });
        }
        if o.desc.dtype != operands[0].desc.dtype {
            return Err(KernelError::DTypeMismatch {
                op,
                expected: operands[0].desc.dtype,
                actual: o.desc.dtype,
            });
        }
        if o.desc.layout != Layout::Contiguous {
            return Err(KernelError::UnsupportedConfig {
                op,
                detail: "cpu reference backend only accepts contiguous operands".into(),
            });
        }
    }
    Ok(())
}

/// Resolves a device pointer to a host address. Valid only because this
/// backend stores virtual addresses in `DevicePtr::base`. Byte-typed;
/// kernels cast to their element type after dtype dispatch.
pub(crate) fn host_ptr(ptr: DevicePtr) -> *mut u8 {
    (ptr.base + ptr.byte_offset as u64) as *mut u8
}

// ── recording support, used by every entry point that submits work ──────────

/// Raw launch arguments — host pointers, or structs of them — carried into a
/// recorded launch.
///
/// A recorded launch may run again later, from whichever thread replays the
/// graph, so its closure must be `Send + Sync + 'static`; raw pointers are
/// none of those. The addresses themselves are just numbers here (this
/// backend's "device" memory is the host heap), and keeping them valid for
/// every replay is the caller's obligation under
/// [`ExecutableGraph::launch`](hal_api::stream::ExecutableGraph::launch).
pub(crate) struct Raw<T>(pub(crate) T);

impl<T> Raw<T> {
    /// The wrapped arguments. Read through this method rather than `.0` inside
    /// a closure: a field access would let the closure capture the bare,
    /// non-`Send` field instead of the wrapper.
    pub(crate) fn get(&self) -> &T {
        &self.0
    }
}

// SAFETY: see the type docs — the wrapped addresses are only dereferenced by
// the launch they were recorded for, under the replay contract above.
unsafe impl<T> Send for Raw<T> {}
// SAFETY: as above; a recorded launch is only ever run, never shared mutably.
unsafe impl<T> Sync for Raw<T> {}

/// `t` with its borrow cut loose, so a recorded launch can own it. The view
/// still names the same memory; that the memory outlives every replay is the
/// replay contract's job, not the borrow checker's.
pub(crate) fn detach(t: TensorRef<'_>) -> TensorRef<'static> {
    TensorRef { ptr: t.ptr, desc: t.desc, device: t.device, lifetime: core::marker::PhantomData }
}

/// [`detach`] for a writable view.
pub(crate) fn detach_mut(t: &TensorMut<'_>) -> TensorMut<'static> {
    TensorMut { ptr: t.ptr, desc: t.desc, device: t.device, lifetime: core::marker::PhantomData }
}
