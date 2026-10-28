//! `Collective` group: a real **in-process** implementation on the CPU backend.
//!
//! Same effect as the GPU/NCCL path, without a GPU: ranks are OS threads in one
//! process, each with its own [`DeviceContext`](hal_api::backend::DeviceContext),
//! joined into a group by a shared [`CommId`]. An `all_reduce` genuinely reduces
//! every rank's contribution and leaves the full result on every rank.
//!
//! # How ranks meet
//!
//! Rank 0 mints a [`CommId`] with [`CpuCommProvider::new_comm_id`] (a unique,
//! non-zero id) and shares it out-of-band; every rank calls
//! [`CommProvider::create_communicator`] with the same id, which looks the group
//! up in a process-global registry (keyed by the id, held by [`Weak`] so it
//! drops when the last rank leaves) and rendezvouses on a [`Barrier`] so the call
//! returns only once all `world_size` ranks have joined — mirroring NCCL.
//!
//! # How a collective runs (race-free)
//!
//! An `all_reduce` widens each rank's input into a group-owned f32 slot it alone
//! writes, waits on the shared barrier, then reduces across *all* slots into its
//! own output, and waits again before the slots can be reused. `submit_group`
//! runs a fused batch of all-reduces the same way, or a `send`/`recv` group via
//! per-`(src, dst)` mailboxes: every rank writes its sends, one barrier, then
//! reads its receives. Because writes and reads are separated by the barrier and
//! every rank owns what it writes, there is no data race — no rank ever touches
//! another rank's caller buffers. (Fusing an all-reduce with point-to-point in
//! one group is the one NCCL shape this backend declines.)

use core::any::Any;
use core::cell::UnsafeCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier, Mutex, OnceLock, Weak};

use hal_api::device::DeviceId;
use hal_api::dtype::DType;
use hal_api::element::{bf16, f16, Element};
use hal_api::error::{KernelError, Result};
use hal_api::ops::collective::{
    CollectiveBatch, CollectiveOps, CommId, CommProvider, Communicator, GroupCall, ReduceOp,
};
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::{TensorMut, TensorRef};

use super::{check_operands, host_ptr, CpuKernels, Operand};
use crate::stream::reject_in_capture;

const OP_AR: &str = "all_reduce";

/// Shared state binding the ranks of one communicator together.
///
/// `slots[r]` (all-reduce) and `mailbox[src*ws + dst]` (send/recv) are each
/// written by exactly one rank before a `round` barrier and read after it; the
/// barriers separate the write and read phases and keep successive collectives
/// from overlapping, so the `UnsafeCell` access is data-race-free.
struct Group {
    join: Barrier,
    round: Barrier,
    slots: Vec<UnsafeCell<Vec<f32>>>,
    mailbox: Vec<UnsafeCell<Vec<f32>>>,
}

// SAFETY: every access to `slots` / `mailbox` is bracketed by `Group::round`
// (or the join barrier), which establishes the happens-before ordering that
// makes the otherwise-!Sync `UnsafeCell` sound to share; see the module docs.
unsafe impl Sync for Group {}

impl Group {
    fn new(world_size: usize) -> Self {
        Self {
            join: Barrier::new(world_size),
            round: Barrier::new(world_size),
            slots: (0..world_size).map(|_| UnsafeCell::new(Vec::new())).collect(),
            mailbox: (0..world_size * world_size).map(|_| UnsafeCell::new(Vec::new())).collect(),
        }
    }

    fn world_size(&self) -> usize {
        self.slots.len()
    }
}

/// Process-global registry of live groups, keyed by [`CommId`] bytes.
fn registry() -> &'static Mutex<HashMap<[u8; 128], Weak<Group>>> {
    static GROUPS: OnceLock<Mutex<HashMap<[u8; 128], Weak<Group>>>> = OnceLock::new();
    GROUPS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Mints group ids and joins this context's rank to a group.
pub(crate) struct CpuCommProvider;

impl CpuCommProvider {
    pub(crate) fn new(_device: DeviceId) -> Self {
        Self
    }
}

impl CommProvider for CpuCommProvider {
    fn new_comm_id(&self) -> Result<CommId> {
        // Unique (so distinct groups never collide) and non-zero (never valid).
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut id = CommId::default();
        id.0[..8].copy_from_slice(&n.to_le_bytes());
        id.0[8] = 0xA5; // marker so the id is non-zero even at n == 0
        Ok(id)
    }

    fn create_communicator(
        &self,
        world_size: i32,
        rank: i32,
        id: &CommId,
    ) -> Result<Arc<dyn Communicator>> {
        let ws = world_size.max(1) as usize;
        let group = {
            let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
            reg.retain(|_, w| w.strong_count() > 0); // drop dead groups
            match reg.get(&id.0).and_then(Weak::upgrade) {
                Some(g) => g,
                None => {
                    let g = Arc::new(Group::new(ws));
                    reg.insert(id.0, Arc::downgrade(&g));
                    g
                }
            }
        };
        // Rendezvous: every rank holds the Arc before anyone proceeds, so the
        // group cannot be dropped and re-created underneath a late joiner.
        group.join.wait();
        Ok(Arc::new(CpuCommunicator { rank, world_size, group }))
    }
}

/// One rank's membership in a group.
struct CpuCommunicator {
    rank: i32,
    world_size: i32,
    group: Arc<Group>,
}

impl Communicator for CpuCommunicator {
    fn rank(&self) -> i32 {
        self.rank
    }
    fn world_size(&self) -> i32 {
        self.world_size
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}
// COLLECTIVE_OPS_PLACEHOLDER
/// Why a collective is refused while capturing: it rendezvouses every rank on
/// a barrier, so a replay on one rank would block unless every rank replayed in
/// lockstep — a contract this backend does not offer.
const NOT_RECORDABLE: &str =
    "a collective rendezvouses all ranks and cannot be replayed on one rank alone";

impl CollectiveOps for CpuKernels {
    fn all_reduce(
        &self,
        comm: &dyn Communicator,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        op: ReduceOp,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        reject_in_capture(lc, OP_AR, NOT_RECORDABLE)?;
        let cc = comm_of(comm)?;
        all_reduce_into(self.device, &cc.group, cc.rank as usize, &out, &input, op)?;
        Ok(LaunchInfo::with_variant("cpu-collective"))
    }

    fn submit_group(
        &self,
        comm: &dyn Communicator,
        batch: &CollectiveBatch<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        reject_in_capture(lc, "submit_group", NOT_RECORDABLE)?;
        let cc = comm_of(comm)?;
        if batch.is_empty() {
            return Ok(LaunchInfo::with_variant("cpu-collective"));
        }
        let group = &cc.group;
        let rank = cc.rank as usize;
        let ws = group.world_size();

        let has_ar = batch.calls().iter().any(|c| matches!(c, GroupCall::AllReduce { .. }));
        let has_p2p = batch
            .calls()
            .iter()
            .any(|c| matches!(c, GroupCall::Send { .. } | GroupCall::Recv { .. }));
        // Fusing an all-reduce with point-to-point in one group is a NCCL
        // feature this backend does not emulate; reject before any barrier so
        // the ranks (which submit matching groups) bail together.
        if has_ar && has_p2p {
            return Err(KernelError::Unsupported {
                op: "submit_group",
                backend: crate::BACKEND_NAME,
            });
        }

        if has_ar {
            // A fused batch of all-reduces: each is the same two-barrier dance,
            // run in submission order (every rank agrees on the order).
            for call in batch.calls() {
                if let GroupCall::AllReduce { out, input, op } = call {
                    all_reduce_into(self.device, group, rank, out, input, *op)?;
                }
            }
        } else {
            // A point-to-point group (a ring, a shift, …): every rank posts all
            // its sends into shared mailboxes, one barrier, then reads all its
            // receives — the pairing NCCL's group brackets make deadlock-free.
            for call in batch.calls() {
                if let GroupCall::Send { buf, peer } = call {
                    p2p_send(self.device, group, ws, rank, *peer as usize, buf)?;
                }
            }
            group.round.wait();
            for call in batch.calls() {
                if let GroupCall::Recv { buf, peer } = call {
                    p2p_recv(self.device, group, ws, *peer as usize, rank, buf)?;
                }
            }
            group.round.wait();
        }
        Ok(LaunchInfo::with_variant("cpu-collective"))
    }
}

/// Recovers this backend's communicator, or reports a foreign handle.
fn comm_of(comm: &dyn Communicator) -> Result<&CpuCommunicator> {
    comm.as_any()
        .downcast_ref::<CpuCommunicator>()
        .ok_or(KernelError::ForeignHandle {
            op: OP_AR,
            backend: crate::BACKEND_NAME,
        })
}

/// The real all-reduce: widen `input` into this rank's slot, barrier, reduce
/// across every rank's slot into `out`, barrier. `out` may alias `input`.
fn all_reduce_into(
    device: DeviceId,
    group: &Group,
    rank: usize,
    out: &TensorMut<'_>,
    input: &TensorRef<'_>,
    op: ReduceOp,
) -> Result<()> {
    check_operands(
        OP_AR,
        device,
        &[
            Operand { desc: &out.desc, device: out.device },
            Operand { desc: &input.desc, device: input.device },
        ],
    )?;
    if out.desc.shape != input.desc.shape {
        return Err(KernelError::ShapeMismatch {
            op: OP_AR,
            expected: format!("{:?}", &input.desc.shape.dims[..input.desc.shape.rank as usize]),
            actual: format!("{:?}", &out.desc.shape.dims[..out.desc.shape.rank as usize]),
        });
    }
    let ndims = out.desc.shape.rank as usize;
    let numel: usize = out.desc.shape.dims[..ndims].iter().product();
    let dt = out.desc.dtype;

    // Phase 1: widen this rank's input into its own slot (no other rank touches
    // slots[rank] here); unsupported dtypes bail before the barrier, and every
    // rank agrees on dtype, so none is left waiting.
    // SAFETY: exclusive write to `slots[rank]`, read only after the barrier.
    let src = host_ptr(input.ptr);
    unsafe {
        let slot = &mut *group.slots[rank].get();
        slot.clear();
        match dt {
            DType::F32 => load_slot::<f32>(slot, src, numel),
            DType::F16 => load_slot::<f16>(slot, src, numel),
            DType::Bf16 => load_slot::<bf16>(slot, src, numel),
            other => {
                return Err(KernelError::UnsupportedConfig {
                    op: OP_AR,
                    detail: format!("collective supports F32/F16/Bf16, got {other:?}"),
                })
            }
        }
    }
    group.round.wait();

    // Phase 2: reduce across every rank's slot into this rank's output.
    // SAFETY: all writes are visible past the barrier; each rank writes only
    // its own `out`, and reads the shared read-only slots.
    let dst = host_ptr(out.ptr);
    unsafe {
        match dt {
            DType::F32 => reduce_store::<f32>(dst, group, numel, op),
            DType::F16 => reduce_store::<f16>(dst, group, numel, op),
            DType::Bf16 => reduce_store::<bf16>(dst, group, numel, op),
            _ => unreachable!("dtype validated in phase 1"),
        }
    }
    group.round.wait();
    Ok(())
}

/// Widens `numel` elements of type `E` at `src` into `slot` (f32).
///
/// # Safety
/// `src` must point at `numel` readable `E`s.
unsafe fn load_slot<E: Element>(slot: &mut Vec<f32>, src: *const u8, numel: usize) {
    unsafe {
        let p = src as *const E;
        slot.reserve(numel);
        for i in 0..numel {
            slot.push((*p.add(i)).to_f32());
        }
    }
}

/// Reduces every rank's slot element-wise with `op` and stores as `E` at `dst`.
///
/// # Safety
/// `dst` must point at `numel` writable `E`s; called only after the phase
/// barrier, so every slot holds this collective's `numel` values.
unsafe fn reduce_store<E: Element>(dst: *mut u8, group: &Group, numel: usize, op: ReduceOp) {
    unsafe {
        let d = dst as *mut E;
        for i in 0..numel {
            let mut acc = reduce_init(op);
            for slot in &group.slots {
                let vals: &Vec<f32> = &*slot.get();
                acc = reduce_combine(op, acc, vals[i]);
            }
            *d.add(i) = E::from_f32(acc);
        }
    }
}

fn reduce_init(op: ReduceOp) -> f32 {
    match op {
        ReduceOp::Sum => 0.0,
        ReduceOp::Prod => 1.0,
        ReduceOp::Max => f32::NEG_INFINITY,
        ReduceOp::Min => f32::INFINITY,
    }
}

fn reduce_combine(op: ReduceOp, a: f32, b: f32) -> f32 {
    match op {
        ReduceOp::Sum => a + b,
        ReduceOp::Prod => a * b,
        ReduceOp::Max => a.max(b),
        ReduceOp::Min => a.min(b),
    }
}

/// Number of elements a validated operand describes.
fn numel_of(shape: &hal_api::shape::Shape) -> usize {
    shape.dims[..shape.rank as usize].iter().product()
}

/// Point-to-point send: widen `buf` into the `src -> dst` mailbox (written only
/// by the sender, read after the barrier by the receiver).
fn p2p_send(
    device: DeviceId,
    group: &Group,
    ws: usize,
    src: usize,
    dst: usize,
    buf: &TensorRef<'_>,
) -> Result<()> {
    check_operands("submit_group", device, &[Operand { desc: &buf.desc, device: buf.device }])?;
    let numel = numel_of(&buf.desc.shape);
    let ptr = host_ptr(buf.ptr);
    // SAFETY: exclusive write to this sender's mailbox, read only after barrier.
    unsafe {
        let m = &mut *group.mailbox[src * ws + dst].get();
        m.clear();
        match buf.desc.dtype {
            DType::F32 => load_slot::<f32>(m, ptr, numel),
            DType::F16 => load_slot::<f16>(m, ptr, numel),
            DType::Bf16 => load_slot::<bf16>(m, ptr, numel),
            other => {
                return Err(KernelError::UnsupportedConfig {
                    op: "submit_group",
                    detail: format!("send supports F32/F16/Bf16, got {other:?}"),
                })
            }
        }
    }
    Ok(())
}

/// Point-to-point receive: narrow the `src -> dst` mailbox into `buf`.
fn p2p_recv(
    device: DeviceId,
    group: &Group,
    ws: usize,
    src: usize,
    dst: usize,
    buf: &TensorMut<'_>,
) -> Result<()> {
    check_operands("submit_group", device, &[Operand { desc: &buf.desc, device: buf.device }])?;
    let numel = numel_of(&buf.desc.shape);
    let ptr = host_ptr(buf.ptr);
    // SAFETY: post-barrier read of the sender's mailbox into this rank's buffer.
    unsafe {
        let m = &*group.mailbox[src * ws + dst].get();
        match buf.desc.dtype {
            DType::F32 => store_from::<f32>(ptr, m, numel),
            DType::F16 => store_from::<f16>(ptr, m, numel),
            DType::Bf16 => store_from::<bf16>(ptr, m, numel),
            other => {
                return Err(KernelError::UnsupportedConfig {
                    op: "submit_group",
                    detail: format!("recv supports F32/F16/Bf16, got {other:?}"),
                })
            }
        }
    }
    Ok(())
}

/// Narrows `numel` f32 values into `E`s at `dst`.
///
/// # Safety
/// `dst` must point at `numel` writable `E`s and `vals` hold at least `numel`.
unsafe fn store_from<E: Element>(dst: *mut u8, vals: &[f32], numel: usize) {
    unsafe {
        let d = dst as *mut E;
        for i in 0..numel {
            *d.add(i) = E::from_f32(vals[i]);
        }
    }
}
