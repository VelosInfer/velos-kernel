//! `Collective` group: reductions across a tensor-parallel group.
//!
//! Only `all_reduce` has landed — the collective a TP forward pass needs after
//! each row-parallel projection (attention output and the MoE/MLP down
//! projection), summing the partial results every rank computed into the full
//! tensor every rank then holds.
//!
//! # Communicator ownership
//!
//! Unlike every other group, a collective needs shared state: a communicator
//! binding the ranks together. velos-kernel owns that lifecycle rather than
//! borrowing a framework's — the engine bootstraps it once per TP group through
//! [`CommProvider`], obtained from
//! [`DeviceContext::comm_provider`](crate::backend::DeviceContext::comm_provider),
//! and threads the resulting [`Communicator`] handle into each launch. The
//! bootstrap mirrors the underlying library's (NCCL): rank 0 mints a
//! [`CommId`], shares it out-of-band, and every rank calls
//! [`CommProvider::create_communicator`] with its own rank and that shared id.

use core::any::Any;
use std::sync::Arc;

use crate::error::Result;
use crate::stream::{LaunchCtx, LaunchInfo};
use crate::tensor::{TensorMut, TensorRef};

/// Reduction combiner applied element-wise across the ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceOp {
    /// Element-wise sum — the tensor-parallel all-reduce.
    Sum,
    /// Element-wise product.
    Prod,
    /// Element-wise maximum.
    Max,
    /// Element-wise minimum.
    Min,
}

/// Opaque handle identifying one communicator to every rank that joins it.
///
/// Sized to the backend collective library's unique-id (NCCL's `ncclUniqueId`
/// is 128 bytes); an all-zero id is never valid. Rank 0 obtains one from
/// [`CommProvider::new_comm_id`] and the engine distributes the raw bytes to the
/// other ranks over its own control channel.
#[derive(Clone, Copy)]
pub struct CommId(pub [u8; 128]);

impl Default for CommId {
    fn default() -> Self {
        CommId([0u8; 128])
    }
}

/// A live communicator: one rank's membership in a tensor-parallel group.
///
/// Created by [`CommProvider::create_communicator`] and held for the group's
/// lifetime (≈ the process). Passed by reference into every
/// [`CollectiveOps`] launch; the backend downcasts it via [`Communicator::as_any`]
/// to recover its native handle.
pub trait Communicator: Send + Sync {
    /// This rank's index within the group, in `[0, world_size)`.
    fn rank(&self) -> i32;

    /// Number of ranks in the group.
    fn world_size(&self) -> i32;

    /// Escape hatch for backend-specific downcasting.
    fn as_any(&self) -> &dyn Any;
}

/// Mints and joins communicators for a device context.
///
/// Returned by [`DeviceContext::comm_provider`](crate::backend::DeviceContext::comm_provider)
/// only when the backend reports
/// [`OpGroup::Collective`](crate::device::OpGroup::Collective); absent
/// otherwise. Kept off [`DeviceContext`](crate::backend::DeviceContext)'s main
/// surface (like virtual memory and compute partitioning) so a context that
/// cannot do collectives says so by returning `None`, not by failing a call.
pub trait CommProvider: Send + Sync {
    /// Mints a fresh group id. Exactly one rank (conventionally rank 0) calls
    /// this; the engine distributes the bytes to the rest out-of-band.
    fn new_comm_id(&self) -> Result<CommId>;

    /// Joins this context's device to the group as `rank` of `world_size`,
    /// using the shared `id`. Every rank calls this; the call rendezvouses and
    /// only returns once all `world_size` ranks have joined.
    fn create_communicator(
        &self,
        world_size: i32,
        rank: i32,
        id: &CommId,
    ) -> Result<Arc<dyn Communicator>>;
}

/// Collective operations across a tensor-parallel group.
///
/// Backends that do not implement the group still implement these methods and
/// return [`KernelError::Unsupported`](crate::KernelError::Unsupported); engines
/// rule that out at start-up by checking
/// [`Capabilities::op_groups`](crate::device::Capabilities::op_groups) for
/// [`OpGroup::Collective`](crate::device::OpGroup::Collective).
pub trait CollectiveOps {
    /// Reduces `input` element-wise across every rank of `comm` with `op` and
    /// writes the identical result into `out` on every rank.
    ///
    /// # Operands
    ///
    /// - `input`: this rank's contribution, floating dtype;
    /// - `out`: same shape and dtype as `input`. May alias `input` exactly for
    ///   an in-place reduction; partial overlap is undefined behaviour.
    ///
    /// Every rank must call with the same shape, dtype and `op`; the collective
    /// deadlocks otherwise, exactly as the underlying library specifies.
    ///
    /// # Semantics
    ///
    /// Enqueues on `lc.stream` and returns; the reduction completes
    /// asynchronously and is observed through stream synchronisation. Shape /
    /// dtype / device validation errors are reported eagerly. Needs no
    /// workspace.
    fn all_reduce(
        &self,
        comm: &dyn Communicator,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        op: ReduceOp,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;
}
