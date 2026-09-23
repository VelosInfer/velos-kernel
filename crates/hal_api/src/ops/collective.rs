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

/// One operation queued inside a [`CollectiveBatch`].
///
/// A batch records *intent*: nothing launches until the whole batch is handed to
/// [`CollectiveOps::submit_group`], which brackets every call in one group so the
/// backend library (NCCL: `ncclGroupStart` / `ncclGroupEnd`) fuses them into a
/// single submission and — the part that matters for correctness — schedules a
/// paired [`Send`](Self::Send) / [`Recv`](Self::Recv) *together* instead of
/// letting each block waiting for the other.
pub enum GroupCall<'a> {
    /// An [`all_reduce`](CollectiveOps::all_reduce) across the whole group.
    AllReduce {
        /// Reduced result, identical on every rank. May alias `input` exactly.
        out: TensorMut<'a>,
        /// This rank's contribution.
        input: TensorRef<'a>,
        /// Reduction combiner.
        op: ReduceOp,
    },
    /// Point-to-point send of `buf` to rank `peer` (in `[0, world_size)`).
    ///
    /// Well-defined only inside a group that also posts the matching
    /// [`Recv`](Self::Recv) on `peer`; a lone send blocks waiting for its
    /// partner, which is the deadlock grouping exists to prevent.
    Send {
        /// Bytes to send.
        buf: TensorRef<'a>,
        /// Destination rank.
        peer: i32,
    },
    /// Point-to-point receive of `buf` from rank `peer`, filled by `peer`'s
    /// matching [`Send`](Self::Send).
    Recv {
        /// Destination buffer.
        buf: TensorMut<'a>,
        /// Source rank.
        peer: i32,
    },
}

/// A set of collectives to submit together as one group.
///
/// Built with [`all_reduce`](Self::all_reduce), [`send`](Self::send) and
/// [`recv`](Self::recv), then handed to
/// [`Executor::submit_group`](crate::Executor::submit_group) (or straight to
/// [`CollectiveOps::submit_group`]). The whole batch enqueues at once, which is
/// why the single-op [`all_reduce`](CollectiveOps::all_reduce) is just this at
/// size one: a `submit_group` of a batch holding one [`GroupCall::AllReduce`].
///
/// # Cross-rank contract
///
/// As with any collective, every rank must submit a group whose calls agree in
/// kind, order, shape and dtype, and every [`Send`](GroupCall::Send) must have
/// its mirror [`Recv`](GroupCall::Recv) posted by the peer in the same group;
/// the group deadlocks otherwise, exactly as the underlying library specifies.
#[derive(Default)]
pub struct CollectiveBatch<'a> {
    calls: Vec<GroupCall<'a>>,
}

impl<'a> CollectiveBatch<'a> {
    /// An empty batch.
    pub fn new() -> Self {
        Self { calls: Vec::new() }
    }

    /// Queues an all-reduce of `input` into `out` with `op`.
    pub fn all_reduce(
        &mut self,
        out: TensorMut<'a>,
        input: TensorRef<'a>,
        op: ReduceOp,
    ) -> &mut Self {
        self.calls.push(GroupCall::AllReduce { out, input, op });
        self
    }

    /// Queues a send of `buf` to rank `peer`.
    pub fn send(&mut self, buf: TensorRef<'a>, peer: i32) -> &mut Self {
        self.calls.push(GroupCall::Send { buf, peer });
        self
    }

    /// Queues a receive of `buf` from rank `peer`.
    pub fn recv(&mut self, buf: TensorMut<'a>, peer: i32) -> &mut Self {
        self.calls.push(GroupCall::Recv { buf, peer });
        self
    }

    /// The queued calls, in submission order.
    pub fn calls(&self) -> &[GroupCall<'a>] {
        &self.calls
    }

    /// Whether the batch holds no calls — submitting it is then a no-op.
    pub fn is_empty(&self) -> bool {
        self.calls.is_empty()
    }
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

    /// Submits `batch` as one group: every queued call is bracketed together so
    /// the backend library fuses them into a single enqueue and schedules paired
    /// sends/receives concurrently.
    ///
    /// This is the general form of [`all_reduce`](Self::all_reduce) (that method
    /// is the size-one case) and the only way to express point-to-point
    /// [`Send`](GroupCall::Send) / [`Recv`](GroupCall::Recv) safely, since an
    /// ungrouped send blocks on its matching receive.
    ///
    /// # Semantics
    ///
    /// Argument validation across *every* call is eager — a bad call is reported
    /// before any of the group is opened, so a launch never leaves the library in
    /// a half-open group. On success the whole group is enqueued on `lc.stream`
    /// and completes asynchronously. An empty batch is a no-op. Every rank must
    /// submit a matching group (see [`CollectiveBatch`]); a mismatch deadlocks.
    fn submit_group(
        &self,
        comm: &dyn Communicator,
        batch: &CollectiveBatch<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;
}
