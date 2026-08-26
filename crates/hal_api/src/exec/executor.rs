//! The transient per-forward-pass binding and its forwarding methods.

use crate::backend::Kernels;
use crate::error::Result;
use crate::memory::Workspace;
use crate::stream::{LaunchCtx, Stream};
use crate::tensor::{TensorMut, TensorRef};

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
    ) -> Result<()> {
        self.kernels
            .rms_norm(out, input, weight, eps, &self.launch_ctx())
    }
}
