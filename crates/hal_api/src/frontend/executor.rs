//! The transient per-forward-pass binding and its forwarding methods.

use crate::backend::Kernels;
use crate::error::Result;
use crate::memory::Workspace;
use crate::stream::{LaunchCtx, LaunchInfo, Stream};
use crate::tensor::{TensorMut, TensorRef};
use crate::trace::{self, OpCall, Operand};

/// A transient binding of everything a launch needs besides its operands.
///
/// Plain borrowed data, built on the stack, `Copy`-cheap to construct, valid
/// for one forward pass (or any narrower scope). Steady-state engine code
/// holds one of these and calls operations without mentioning streams or
/// workspaces.
///
/// This struct gains one forwarding method per operation as groups land on
/// [`Kernels`]; see the module documentation for the growth rule.
pub struct Executor<'a> {
    /// Operation surface of the device this executor drives.
    pub kernels: &'a dyn Kernels,
    /// Stream every method enqueues on.
    pub stream: &'a dyn Stream,
    /// Scratch region lent to each launch. The engine sizes it at start-up
    /// from the workspace requirements of the operations it will issue; every
    /// group that has landed so far needs none.
    pub workspace: Workspace<'a>,
}

impl<'a> Executor<'a> {
    /// The per-launch context forwarded to every underlying operation.
    pub fn launch_ctx(&self) -> LaunchCtx<'a> {
        LaunchCtx {
            stream: self.stream,
            workspace: self.workspace,
        }
    }

    // ── Norm group ──────────────────────────────────────────────────────

    /// Forwards to [`NormOps::rms_norm`](crate::ops::norm::NormOps::rms_norm)
    /// on the bound stream and workspace.
    pub fn rms_norm(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        weight: TensorRef<'_>,
        eps: f32,
    ) -> Result<LaunchInfo> {
        let Some(hook) = trace::active() else {
            return self
                .kernels
                .rms_norm(out, input, weight, eps, &self.launch_ctx());
        };
        // Descriptors are copied out before the operands move into the launch,
        // and the line is emitted after it: what the backend reports about the
        // launch is only known once the call returns.
        let operands = [
            Operand { name: "out", desc: out.desc },
            Operand { name: "input", desc: input.desc },
            Operand { name: "weight", desc: weight.desc },
        ];
        let (backend, device) = (self.kernels.backend_name(), out.device);
        let launched = self
            .kernels
            .rms_norm(out, input, weight, eps, &self.launch_ctx());
        hook.on_launch(&OpCall {
            op: "rms_norm",
            backend,
            device,
            operands: &operands,
            variant: launched.as_ref().ok().and_then(|info| info.variant),
        });
        launched
    }
}
