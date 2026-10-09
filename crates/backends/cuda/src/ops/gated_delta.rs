//! `LinearAttention` group: CUDA launch sites for the gated delta rule.
//!
//! # Where the kernels come from
//!
//! The preferred SM90 path is FlashInfer's Python/CuTe-DSL GDN implementation
//! (`crate::flashinfer_gdn`).  Shapes it cannot accept fall back to the
//! hand-written CUDA kernels in `csrc/gated_delta.cu`, compiled into
//! `libvelos_kernels.a`: decode is a recurrent update, one CTA per `(batch row,
//! state head)`; prefill is a ragged scan, one CTA per `(sequence, state head)`
//! walking that sequence's tokens.
//!
//! The FlashInfer bridge is optional and the native kernels remain available as
//! a deterministic fallback.  Without either feature they are
//! [`Unsupported`] stubs, and `context.rs` correspondingly drops
//! [`OpGroup::LinearAttention`] from its capability report.
//!
//! The plan had prefill binding FlashInfer's SM90 chunked scan over FFI. That
//! turned out not to be available: FlashInfer ships its GDN kernels as CuTe-DSL
//! *Python* (JIT-compiled from ~15k lines of `cutlass.cute`), not as includable
//! C++ templates, so there was nothing to `#include`. Hence the hand-written
//! scan, which advances a sequence one token at a time and so has only `hv` state
//! heads' worth of batch parallelism on a single long prompt. [`v_blocks_for`]
//! recovers a further factor by splitting the independent `v` axis across blocks
//! — worth 5x on that case, from 0.2% to 1.0% of the device's bandwidth.
//! Parallelising over token blocks as well needs a chunked scan (the WY form),
//! which is a second algorithm rather than a tuning of this one.
//!
//! [`Unsupported`]: KernelError::Unsupported
//! [`OpGroup::LinearAttention`]: hal_api::device::OpGroup::LinearAttention

use hal_api::error::{KernelError, Result};
use hal_api::ops::gated_delta::{
    GatedDeltaDecodeData, GatedDeltaOps, GatedDeltaPrefillData, GatedDeltaPrefillOpts,
    GatedDeltaRagged, GatedDeltaShape, GatedDeltaState,
};
use hal_api::stream::{LaunchCtx, LaunchInfo};

use super::CudaKernels;
// The shared validation is compiled only with the kernels that use it.
#[cfg(any(feature = "native-kernels", feature = "flashinfer-gdn"))]
use super::{Operand, check_operands};

// Only the `Unsupported` stubs name the backend; with the kernels linked in, both
// entry points end in a real launch instead.
#[cfg(not(any(feature = "native-kernels", feature = "flashinfer-gdn")))]
use crate::BACKEND_NAME;

#[cfg(any(feature = "native-kernels", feature = "flashinfer-gdn"))]
use hal_api::dtype::DType;
#[cfg(any(feature = "native-kernels", feature = "flashinfer-gdn"))]
use hal_api::tensor::TensorDesc;

// ── argument validation ────────────────────────────────────────────────────
//
// The shape and slot checks below mirror `backends/cpu/src/ops/gated_delta.rs`
// check for check, down to the wording of the errors, so a caller sees one
// contract whichever backend answers; `check_operands` (device, layout, dtype
// agreement) is shared with the other groups in `ops/mod.rs`. All of it runs
// before anything is enqueued, so an argument error is synchronous rather than a
// device fault later (`kernel-api.md` §3.4). The kernels themselves check almost
// nothing, which is why `csrc/gated_delta.cu` has just two negative sentinels — a
// dtype it cannot instantiate and a head too wide for its register slices.
// Everything else is unreachable from here.

/// Exact-shape check against a small expected extent list.
#[cfg(any(feature = "native-kernels", feature = "flashinfer-gdn"))]
fn expect_shape(op: &'static str, name: &str, desc: &TensorDesc, want: &[usize]) -> Result<()> {
    let got = &desc.shape.dims[..desc.shape.rank as usize];
    if got != want {
        return Err(KernelError::ShapeMismatch {
            op,
            expected: format!("{name} {want:?}"),
            actual: format!("{got:?}"),
        });
    }
    Ok(())
}

/// Validates the head grouping (each count nonzero and dividing `HV`) and
/// returns `HV` for the shared shape checks. The kernel divides by these, so an
/// undivided count is a divide-by-zero on device, not merely a wrong answer.
#[cfg(any(feature = "native-kernels", feature = "flashinfer-gdn"))]
fn check_head_grouping(op: &'static str, shape: &GatedDeltaShape) -> Result<usize> {
    let hv = shape.num_state_heads() as usize;
    for (name, n) in [
        ("num_q_heads", shape.num_q_heads),
        ("num_k_heads", shape.num_k_heads),
        ("num_v_heads", shape.num_v_heads),
    ] {
        if n == 0 || hv % n as usize != 0 {
            return Err(KernelError::InvalidArgument {
                op,
                detail: format!("{name}={n} must be nonzero and divide HV={hv}"),
            });
        }
    }
    Ok(hv)
}

/// Bounds-checks the per-row slot indices against the pool.
#[cfg(any(feature = "native-kernels", feature = "flashinfer-gdn"))]
fn check_slots(op: &'static str, slots: &[i32], pool_size: usize) -> Result<()> {
    for &slot in slots {
        if slot < 0 || slot as usize >= pool_size {
            return Err(KernelError::InvalidArgument {
                op,
                detail: format!("state slot {slot} out of range for pool_size={pool_size}"),
            });
        }
    }
    Ok(())
}

/// Rejects a batch that names the same pool slot twice.
///
/// One CTA owns one `(row, head)` slab and read-modify-writes it in place, so two
/// rows sharing a slot would put two CTAs on the same state with no ordering
/// between them — a race that corrupts the pool rather than failing. The CPU
/// reference, which walks rows one at a time, would instead return an
/// order-dependent answer, so neither backend is really *right* about such a
/// batch; it is outside the entry point's meaning, which is one token per
/// sequence per step. Reporting it is the only option that does not depend on
/// which backend answered.
///
/// Callers must have run [`check_slots`] first: this indexes the pool with the
/// slot, so it assumes the bounds are already established.
#[cfg(any(feature = "native-kernels", feature = "flashinfer-gdn"))]
fn check_distinct_slots(op: &'static str, slots: &[i32], pool_size: usize) -> Result<()> {
    let mut seen = vec![false; pool_size];
    for &slot in slots {
        if std::mem::replace(&mut seen[slot as usize], true) {
            return Err(KernelError::InvalidArgument {
                op,
                detail: format!("state slot {slot} is used by more than one batch row"),
            });
        }
    }
    Ok(())
}

/// Validates the ragged token layout: `ns + 1` boundaries, 0-based, ending at
/// `total_tokens`, and non-decreasing.
///
/// Ordered ahead of the state-index checks, as the CPU backend orders it: the
/// kernel indexes token rows with these, so a malformed ragged layout is both the
/// more useful thing to report and the one whose mistake would be an
/// out-of-bounds read rather than a wrong answer. A `cu_seqlens` that did not end
/// at `total_tokens` would walk off the end of `q`/`k`/`v`/`out`.
///
/// Checked against the host copy, which is why the trait carries both: the kernel
/// dereferences the device one, so the two must agree.
#[cfg(any(feature = "native-kernels", feature = "flashinfer-gdn"))]
fn check_cu_seqlens(
    op: &'static str,
    ragged: &GatedDeltaRagged<'_>,
    total_tokens: usize,
    num_sequences: usize,
) -> Result<()> {
    if ragged.cu_seqlens_host.len() != num_sequences + 1 {
        return Err(KernelError::InvalidArgument {
            op,
            detail: format!(
                "cu_seqlens_host len {} != num_sequences + 1 = {}",
                ragged.cu_seqlens_host.len(),
                num_sequences + 1
            ),
        });
    }
    // Safe to index: the length check above guarantees at least one entry.
    if ragged.cu_seqlens_host[0] != 0
        || *ragged.cu_seqlens_host.last().unwrap() as usize != total_tokens
    {
        return Err(KernelError::InvalidArgument {
            op,
            detail: "cu_seqlens must start at 0 and end at total_tokens".into(),
        });
    }
    for w in ragged.cu_seqlens_host.windows(2) {
        if w[1] < w[0] || w[1] as usize > total_tokens {
            return Err(KernelError::InvalidArgument {
                op,
                detail: "cu_seqlens must be non-decreasing and within total_tokens".into(),
            });
        }
    }
    Ok(())
}

// ── grid sizing ────────────────────────────────────────────────────────────

/// CTAs to aim for, as a multiple of the device's SM count. Four is where the
/// measured curve flattens: below it a starved launch stays starved, above it the
/// split starts reaching batches that were already filling the device and costs
/// them more in redundant traffic than it returns in parallelism.
#[cfg(feature = "native-kernels")]
const TARGET_BLOCKS_PER_SM: u32 = 4;

/// Fewest `v` rows a block may be left owning.
#[cfg(feature = "native-kernels")]
const MIN_ROWS_PER_BLOCK: u32 = 16;

/// How many slices of `v` to carve the grid into.
///
/// The kernels have two parallel axes: the batch (rows or sequences, times state
/// heads) and `v`. The `v` axis is free *in arithmetic* — row `v` of the state
/// only ever reads row `v`, so a block owning a slice computes exactly what it
/// would have computed owning the whole thing — but it is not free in traffic:
/// every block re-reads the `q` and `k` rows for the tokens it covers, so slicing
/// multiplies that.
///
/// That trade is worth taking only when the batch axis cannot fill the device,
/// which is precisely a prefill of one long prompt or a decode of one row: `hv`
/// CTAs, against 78 SMs. Once the grid is already wide, slicing adds the
/// redundant traffic for nothing. Measured on H20 at `HV = 32, K = V = 128`, with
/// the split forced on everywhere: a single decode row goes 9.9% -> 21.6% of peak
/// while a 256-row batch falls 70.2% -> 48.0%. Sizing by target rather than
/// fixing a constant is what gets both ends of that — as tuned, the starved cases
/// gain their 5x and the saturated ones stay within a percent of their unsplit
/// best.
#[cfg(feature = "native-kernels")]
fn v_blocks_for(v_dim: u32, base_ctas: u32, compute_units: u32) -> u32 {
    if v_dim == 0 || base_ctas == 0 {
        return 1;
    }
    let widest = v_dim.div_ceil(MIN_ROWS_PER_BLOCK).max(1);
    let target = compute_units.saturating_mul(TARGET_BLOCKS_PER_SM);
    if base_ctas >= target {
        return 1;
    }
    target.div_ceil(base_ctas).clamp(1, widest)
}

/// Bytes of a prefill block's `[rows, K]` state slice that the split aims to keep
/// resident in L1.
///
/// Not an architectural constant, but where a measured trade turns over; see
/// [`prefill_v_blocks_for`]. At `K = 128` and f32 state it is 48 rows.
#[cfg(feature = "native-kernels")]
const PREFILL_SLAB_BUDGET_BYTES: u32 = 24 * 1024;

/// Tokens a block must own before splitting `v` for residency can pay.
///
/// The split's saving is that tokens 2..t read the slice from L1 instead of L2;
/// its cost is that every block re-reads the `q`/`k` rows for all `t` tokens. So
/// the saving grows like `t - 1` while the cost grows like `t`, and below a few
/// tokens the cost wins outright — measured, one token per sequence is 4% slower
/// at 2 blocks and 11% slower at 3.
#[cfg(feature = "native-kernels")]
const PREFILL_RESIDENCY_MIN_TOKENS: u32 = 4;

/// How many slices of `v` a *prefill* launch should take.
///
/// [`v_blocks_for`] sizes the split by parallelism alone, which is the whole
/// story for decode — a decode block touches its slab once and never again, so
/// nothing about the slice's size can buy it anything. A prefill block is the
/// opposite: it re-reads its own `[V, K]` slice once per token of its sequence,
/// and that read is the dominant traffic of the kernel. Whether it is an L1 hit
/// is decided by how much L1 the SM's resident blocks collectively want, so the
/// slice's *size* is the prefill split's second, and larger, reason to exist.
///
/// Measured on H20 at `HV = 32, K = V = 128`, tokens fixed at 4096 and the split
/// forced to 1/2/3/4:
///
/// | split | slice | L1 hit | 64 x 64 tok | 512 x 8 tok | 4096 x 1 tok |
/// |-------|-------|--------|-------------|-------------|--------------|
/// | 1     | 64 KiB| 56.7%  | 4.27 ms     | 4.18 ms     | 5.80 ms      |
/// | 2     | 32 KiB| 93.4%  | 3.80 ms     | 3.92 ms     | 6.05 ms      |
/// | 3     | 21 KiB| --     | 3.68 ms     | 3.92 ms     | 6.43 ms      |
/// | 4     | 16 KiB| --     | 4.17 ms     | --          | --           |
///
/// Five blocks — the register limit, not the warp limit — times the unsplit
/// 64 KiB slice is 320 KiB against a 256 KiB L1, which is exactly the 57% hit
/// rate above; halving the slice fixes the thrash and the launch falls 11%. The
/// turn at 16 KiB is the redundant `q`/`k` rows the fourth block re-reads
/// outrunning the misses it removes, which is what [`PREFILL_SLAB_BUDGET_BYTES`]
/// is set just above. The `t = 1` column is the same trade with no re-reads to
/// save: it is why the residency split is held back until a block has
/// [`PREFILL_RESIDENCY_MIN_TOKENS`] tokens to amortise the split over, and why
/// the split there falls back to parallelism alone.
#[cfg(feature = "native-kernels")]
fn prefill_v_blocks_for(
    k_dim: u32,
    v_dim: u32,
    tokens_per_seq: u32,
    base_ctas: u32,
    compute_units: u32,
) -> u32 {
    let parallel = v_blocks_for(v_dim, base_ctas, compute_units);
    if v_dim == 0 || tokens_per_seq < PREFILL_RESIDENCY_MIN_TOKENS {
        return parallel;
    }
    // The state is f32 whatever the operand dtype is, so the slice is always
    // `rows * k_dim * 4` bytes.
    const STATE_ELEM: u32 = 4;
    let rows_cap = (PREFILL_SLAB_BUDGET_BYTES / (k_dim.max(1) * STATE_ELEM))
        .max(MIN_ROWS_PER_BLOCK);
    let widest = v_dim.div_ceil(MIN_ROWS_PER_BLOCK).max(1);
    parallel.max(v_dim.div_ceil(rows_cap)).clamp(1, widest)
}

impl GatedDeltaOps for CudaKernels {
    fn gated_delta_prefill(
        &self,
        shape: &GatedDeltaShape,
        ragged: &GatedDeltaRagged<'_>,
        data: &GatedDeltaPrefillData<'_>,
        state: GatedDeltaState<'_>,
        opts: &GatedDeltaPrefillOpts,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "gated_delta_prefill";
        #[cfg(any(feature = "native-kernels", feature = "flashinfer-gdn"))]
        {
            // q/k/v/out share one floating dtype; the gates and the pool are f32.
            check_operands(
                OP,
                self.device,
                &[
                    Operand { desc: &data.q.desc, device: data.q.device },
                    Operand { desc: &data.k.desc, device: data.k.device },
                    Operand { desc: &data.v.desc, device: data.v.device },
                    Operand { desc: &data.out.desc, device: data.out.device },
                ],
            )?;
            check_operands(
                OP,
                self.device,
                &[
                    Operand { desc: &data.g.desc, device: data.g.device },
                    Operand { desc: &data.beta.desc, device: data.beta.device },
                    Operand { desc: &state.pool.desc, device: state.pool.device },
                ],
            )?;
            if data.g.desc.dtype != DType::F32 {
                return Err(KernelError::DTypeMismatch {
                    op: OP,
                    expected: DType::F32,
                    actual: data.g.desc.dtype,
                });
            }

            let hv = check_head_grouping(OP, shape)?;
            let (kd, vd) = (shape.head_k_dim as usize, shape.head_v_dim as usize);
            let (nq, nk, nv) = (
                shape.num_q_heads as usize,
                shape.num_k_heads as usize,
                shape.num_v_heads as usize,
            );
            let t = ragged.total_tokens as usize;
            let ns = ragged.num_sequences as usize;
            let ps = state.pool_size as usize;

            expect_shape(OP, "q", &data.q.desc, &[t, nq, kd])?;
            expect_shape(OP, "k", &data.k.desc, &[t, nk, kd])?;
            expect_shape(OP, "v", &data.v.desc, &[t, nv, vd])?;
            expect_shape(OP, "g", &data.g.desc, &[t, hv])?;
            expect_shape(OP, "beta", &data.beta.desc, &[t, hv])?;
            expect_shape(OP, "out", &data.out.desc, &[t, hv, vd])?;
            expect_shape(OP, "state pool", &state.pool.desc, &[ps, hv, vd, kd])?;

            check_cu_seqlens(OP, ragged, t, ns)?;

            if state.state_indices_host.len() != ns {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: format!(
                        "state_indices_host len {} != num_sequences {ns}",
                        state.state_indices_host.len()
                    ),
                });
            }
            check_slots(OP, state.state_indices_host, ps)?;
            check_distinct_slots(OP, state.state_indices_host, ps)?;

            // An empty batch has no tokens to average, and integer division is
            // deliberate otherwise: a ragged batch of unequal sequences has one
            // tokens-per-sequence only as an average, and the split it sizes is a
            // heuristic either way.
            let tokens_per_seq = t.checked_div(ns).unwrap_or(0) as u32;
            #[cfg(feature = "flashinfer-gdn")]
            {
                if let Some(info) = crate::flashinfer_gdn::try_prefill(
                    OP, self.arch_major, self.device, shape, ragged, data, &state, opts, lc,
                )? {
                    return Ok(info);
                }
            }

            #[cfg(feature = "native-kernels")]
            {
                let vblocks = prefill_v_blocks_for(
                    kd as u32,
                    vd as u32,
                    tokens_per_seq,
                    (ns as u32) * (hv as u32),
                    self.compute_units,
                );

            let args = crate::kernels::PrefillArgs {
                q: data.q.ptr,
                k: data.k.ptr,
                v: data.v.ptr,
                g: data.g.ptr,
                beta: data.beta.ptr,
                out: data.out.ptr,
                pool: state.pool.ptr,
                cu_seqlens: ragged.cu_seqlens,
                state_indices: state.state_indices,
                num_sequences: ns as u32,
                hv: hv as u32,
                num_q_heads: nq as u32,
                num_k_heads: nk as u32,
                num_v_heads: nv as u32,
                k_dim: kd as u32,
                v_dim: vd as u32,
                vblocks,
                use_initial_state: opts.use_initial_state,
                dtype: data.q.desc.dtype,
            };
            let stream = crate::stream::raw_stream(OP, lc)?;
            let variant = crate::kernels::gated_delta_prefill(OP, &args, stream)?;
            Ok(LaunchInfo::with_variant(variant))
            }
            #[cfg(not(feature = "native-kernels"))]
            {
                let _ = (tokens_per_seq, lc);
                Err(KernelError::Unsupported {
                    op: OP,
                    backend: crate::BACKEND_NAME,
                })
            }
        }
        #[cfg(not(any(feature = "native-kernels", feature = "flashinfer-gdn")))]
        {
            let _ = (shape, ragged, data, state, opts, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }

    fn gated_delta_decode(
        &self,
        shape: &GatedDeltaShape,
        data: &GatedDeltaDecodeData<'_>,
        state: GatedDeltaState<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "gated_delta_decode";
        #[cfg(any(feature = "native-kernels", feature = "flashinfer-gdn"))]
        {
            // q/k/v/out share one floating dtype; the gates and the pool are f32.
            check_operands(
                OP,
                self.device,
                &[
                    Operand { desc: &data.q.desc, device: data.q.device },
                    Operand { desc: &data.k.desc, device: data.k.device },
                    Operand { desc: &data.v.desc, device: data.v.device },
                    Operand { desc: &data.out.desc, device: data.out.device },
                ],
            )?;
            check_operands(
                OP,
                self.device,
                &[
                    Operand { desc: &data.a.desc, device: data.a.device },
                    Operand { desc: &data.b.desc, device: data.b.device },
                    Operand { desc: &data.a_log.desc, device: data.a_log.device },
                    Operand { desc: &data.dt_bias.desc, device: data.dt_bias.device },
                    Operand { desc: &state.pool.desc, device: state.pool.device },
                ],
            )?;
            if data.a.desc.dtype != DType::F32 {
                return Err(KernelError::DTypeMismatch {
                    op: OP,
                    expected: DType::F32,
                    actual: data.a.desc.dtype,
                });
            }

            let hv = check_head_grouping(OP, shape)?;
            let (kd, vd) = (shape.head_k_dim as usize, shape.head_v_dim as usize);
            let (nq, nk, nv) = (
                shape.num_q_heads as usize,
                shape.num_k_heads as usize,
                shape.num_v_heads as usize,
            );
            let batch = data.q.desc.shape.dims[0];
            let ps = state.pool_size as usize;

            expect_shape(OP, "q", &data.q.desc, &[batch, nq, kd])?;
            expect_shape(OP, "k", &data.k.desc, &[batch, nk, kd])?;
            expect_shape(OP, "v", &data.v.desc, &[batch, nv, vd])?;
            expect_shape(OP, "out", &data.out.desc, &[batch, hv, vd])?;
            expect_shape(OP, "a", &data.a.desc, &[batch, hv])?;
            expect_shape(OP, "b", &data.b.desc, &[batch, hv])?;
            expect_shape(OP, "a_log", &data.a_log.desc, &[hv])?;
            expect_shape(OP, "dt_bias", &data.dt_bias.desc, &[hv])?;
            expect_shape(OP, "state pool", &state.pool.desc, &[ps, hv, vd, kd])?;

            // Checked against the host copy because it is the one we can read
            // eagerly; the kernel indexes the device copy, and the contract
            // requires the two to mirror ([`GatedDeltaState`]).
            if state.state_indices_host.len() != batch {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: format!(
                        "state_indices_host len {} != batch {batch}",
                        state.state_indices_host.len()
                    ),
                });
            }
            check_slots(OP, state.state_indices_host, ps)?;
            check_distinct_slots(OP, state.state_indices_host, ps)?;

            // A valid empty decode leaves the pool untouched. CUDA rejects a
            // zero-sized grid, so finish after validation without a launch.
            if batch == 0 {
                crate::stream::raw_stream(OP, lc)?;
                return Ok(LaunchInfo::default());
            }

            #[cfg(feature = "flashinfer-gdn")]
            {
                if let Some(info) = crate::flashinfer_gdn::try_decode(
                    OP, self.arch_major, self.device, shape, data, &state, lc,
                )? {
                    return Ok(info);
                }
            }

            #[cfg(feature = "native-kernels")]
            {
            let vblocks =
                v_blocks_for(vd as u32, (batch as u32) * (hv as u32), self.compute_units);

            let args = crate::kernels::DecodeArgs {
                q: data.q.ptr,
                k: data.k.ptr,
                v: data.v.ptr,
                out: data.out.ptr,
                a: data.a.ptr,
                b: data.b.ptr,
                a_log: data.a_log.ptr,
                dt_bias: data.dt_bias.ptr,
                pool: state.pool.ptr,
                state_indices: state.state_indices,
                batch: batch as u32,
                hv: hv as u32,
                num_q_heads: nq as u32,
                num_k_heads: nk as u32,
                num_v_heads: nv as u32,
                k_dim: kd as u32,
                v_dim: vd as u32,
                vblocks,
                dtype: data.q.desc.dtype,
            };
            let stream = crate::stream::raw_stream(OP, lc)?;
            let variant = crate::kernels::gated_delta_decode(OP, &args, stream)?;
            Ok(LaunchInfo::with_variant(variant))
            }
            #[cfg(not(feature = "native-kernels"))]
            {
                let _ = (batch, lc);
                Err(KernelError::Unsupported {
                    op: OP,
                    backend: crate::BACKEND_NAME,
                })
            }
        }
        #[cfg(not(any(feature = "native-kernels", feature = "flashinfer-gdn")))]
        {
            let _ = (shape, data, state, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }
}

#[cfg(all(test, feature = "native-kernels"))]
mod tests {
    use super::{prefill_v_blocks_for, v_blocks_for};

    /// The policy exists for the two ends of the table, so both are pinned: split
    /// when the batch axis cannot fill the device, leave it alone when it can.
    #[test]
    fn v_blocks_splits_only_a_starved_grid() {
        const SMS: u32 = 78;

        // One prefill sequence, or one decode row: `hv` CTAs against 78 SMs.
        assert!(v_blocks_for(128, 32, SMS) > 1, "a starved grid must be split");

        // A wide batch already fills the device. Splitting it would only multiply
        // the `q`/`k` rows every block re-reads.
        assert_eq!(v_blocks_for(128, SMS * 32 * 4, SMS), 1);

        // The row floor wins over the target: an 8-row head cannot be cut into
        // sixteen-row blocks, so it is left whole however starved the grid is.
        assert_eq!(v_blocks_for(8, 1, SMS), 1);

        // Degenerate extents must not divide by zero or index past the head.
        assert_eq!(v_blocks_for(0, 32, SMS), 1);
        assert_eq!(v_blocks_for(128, 0, SMS), 1);

        // Whatever it picks has to tile the head without exceeding it.
        for vd in [16u32, 24, 32, 100, 128, 129, 256] {
            let blocks = v_blocks_for(vd, 1, SMS);
            assert!(blocks >= 1 && blocks <= vd.div_ceil(16), "vd={vd} blocks={blocks}");
        }
    }

    /// Pins the two ends of the residency trade: the wide-but-long prefill that
    /// wants its slice cut down to fit L1, and the one-token-per-sequence shape
    /// that must not be cut at all, since it has no slice re-read to save.
    #[test]
    fn prefill_splits_for_residency_only_over_a_token_loop() {
        const SMS: u32 = 78;
        // 64 sequences x 32 heads already fills the device, so parallelism alone
        // would ask for one block; the 64 KiB slice is what asks for three.
        let wide = (64u32) * 32;
        assert_eq!(prefill_v_blocks_for(128, 128, 64, wide, SMS), 3);
        assert_eq!(prefill_v_blocks_for(128, 128, 16, wide, SMS), 3);

        // One token per sequence: nothing to keep resident, no split.
        assert_eq!(prefill_v_blocks_for(128, 128, 1, 4096 * 32, SMS), 1);
        assert_eq!(prefill_v_blocks_for(128, 128, 2, 4096 * 32, SMS), 1);

        // A narrow head already fits the budget, so it is left alone.
        assert_eq!(prefill_v_blocks_for(64, 64, 64, wide, SMS), 1);

        // A starved grid still gets its parallelism, and nothing exceeds the head.
        assert!(prefill_v_blocks_for(128, 128, 64, 32, SMS) > 1);
        for (kd, vd) in [(64u32, 64u32), (128, 128), (128, 256), (256, 128)] {
            for t in [0u32, 1, 4, 64, 4096] {
                let blocks = prefill_v_blocks_for(kd, vd, t, 1, SMS);
                assert!(blocks >= 1 && blocks <= vd.div_ceil(16), "kd={kd} vd={vd} t={t}");
            }
        }
    }
}
