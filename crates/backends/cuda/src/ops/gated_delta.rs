//! `LinearAttention` group: CUDA launch sites for the gated delta rule.
//!
//! # Where the kernels come from
//!
//! The hand-written CUDA kernels in `csrc/gated_delta.cu` (decode),
//! `csrc/gated_delta_chunk.cu` and `csrc/gated_delta_scan_sm90.cu` (prefill) and
//! `csrc/gdn_aux.cu` (the causal conv and the gate computation) are compiled
//! offline into `libvelos_kernels.a` and linked under `velos_kernels`. The Rust
//! launch sites call their C ABI directly, with no Python, DSL, or runtime JIT.
//!
//! Decode advances one token per batch row and splits the independent state
//! heads and `v` rows across CTAs ([`v_blocks_for`]). Prefill is the chunk-parallel
//! (WY) form: a per-chunk precompute over all (chunk, head) pairs, then a scan over
//! chunks that carries the state in registers. It covers bf16 with 128-wide keys
//! and values, any sequence length down to one token, and needs a workspace of
//! [`gated_delta_prefill_workspace_size`](GatedDeltaOps::gated_delta_prefill_workspace_size)
//! bytes from the caller.
//!
//! Without `velos_kernels` these entry points are [`Unsupported`] stubs, and
//! `context.rs` drops [`OpGroup::LinearAttention`] from its capability report.
//!
//! [`Unsupported`]: KernelError::Unsupported
//! [`OpGroup::LinearAttention`]: hal_api::device::OpGroup::LinearAttention

use hal_api::error::{KernelError, Result};
use hal_api::ops::gated_delta::{
    CausalConv1dData, CausalConv1dOpts, CausalConv1dState, GatedDeltaDecodeData, GatedDeltaOps,
    GatedDeltaPrefillData, GatedDeltaPrefillOpts, GatedDeltaRagged, GatedDeltaShape,
    GatedDeltaState, GdnGatingData, PleNgramHashData, PleNgramState,
};
#[cfg(feature = "velos_kernels")]
use hal_api::ops::gated_delta::{CausalConv1dOut, PAD_STATE_SLOT};
use hal_api::stream::{LaunchCtx, LaunchInfo};

use super::CudaKernels;
// The shared validation is compiled only with the kernels that use it.
#[cfg(feature = "velos_kernels")]
use super::{Operand, check_operands, check_operands_rows};

// Only the `Unsupported` stubs name the backend; with the kernels linked in, both
// entry points end in a real launch instead.
#[cfg(not(feature = "velos_kernels"))]
use crate::BACKEND_NAME;

use hal_api::dtype::DType;
#[cfg(feature = "velos_kernels")]
use hal_api::tensor::{TensorDesc, TensorMut};

// ── argument validation ────────────────────────────────────────────────────
//
// The shape and slot checks below mirror `backends/cpu/src/ops/gated_delta.rs`
// check for check, down to the wording of the errors, so a caller sees one
// contract whichever backend answers; `check_operands` (device, layout, dtype
// agreement) is shared with the other groups in `ops/mod.rs`. All of it runs
// before anything is enqueued, so an argument error is synchronous rather than a
// device fault later (`kernel-api.md` §3.4). The kernels themselves check almost
// nothing, which is why `csrc/gated_delta.cu` and `csrc/gdn_aux.cu` have just two
// negative sentinels each — a dtype they cannot instantiate, and a head (scan) or
// conv width (aux) too wide for their register slices. Everything else is
// unreachable from here.

/// Exact-shape check against a small expected extent list.
#[cfg(feature = "velos_kernels")]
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
#[cfg(feature = "velos_kernels")]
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

/// Bounds-checks the per-row slot indices against the pool. With `padding`, a
/// slot of [`PAD_STATE_SLOT`] is also accepted: that row holds no state.
#[cfg(feature = "velos_kernels")]
fn check_slots(op: &'static str, slots: &[i32], pool_size: usize, padding: bool) -> Result<()> {
    for &slot in slots {
        if padding && slot == PAD_STATE_SLOT {
            continue;
        }
        if slot < 0 || slot as usize >= pool_size {
            return Err(KernelError::InvalidArgument {
                op,
                detail: format!("state slot {slot} out of range for pool_size={pool_size}"),
            });
        }
    }
    Ok(())
}

/// The sequence length a launch is sized for: the caller's bound when given, else
/// the batch's longest. A bound below the longest would drop tokens, so it is an
/// error rather than a clamp.
#[cfg(feature = "velos_kernels")]
fn launch_bound(op: &'static str, cu_seqlens_host: &[i32], bound: Option<u32>) -> Result<u32> {
    let longest = cu_seqlens_host.windows(2).map(|w| (w[1] - w[0]) as u32).max().unwrap_or(0);
    match bound {
        Some(b) if b < longest => Err(KernelError::InvalidArgument {
            op,
            detail: format!("max_seq_len_bound {b} is below the longest sequence ({longest} tokens)"),
        }),
        Some(b) => Ok(b),
        None => Ok(longest),
    }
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
#[cfg(feature = "velos_kernels")]
fn check_distinct_slots(op: &'static str, slots: &[i32], pool_size: usize) -> Result<()> {
    let mut seen = vec![false; pool_size];
    for &slot in slots {
        if slot == PAD_STATE_SLOT {
            continue; // holds no state, so shares nothing
        }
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
#[cfg(feature = "velos_kernels")]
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
#[cfg(feature = "velos_kernels")]
const TARGET_BLOCKS_PER_SM: u32 = 4;

/// Fewest `v` rows a block may be left owning.
#[cfg(feature = "velos_kernels")]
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
/// which is precisely a decode of one row: `hv` CTAs, against 78 SMs. Once the grid is already wide, slicing adds the
/// redundant traffic for nothing. Measured on H20 at `HV = 32, K = V = 128`, with
/// the split forced on everywhere: a single decode row goes 9.9% -> 21.6% of peak
/// while a 256-row batch falls 70.2% -> 48.0%. Sizing by target rather than
/// fixing a constant is what gets both ends of that — as tuned, the starved cases
/// gain their 5x and the saturated ones stay within a percent of their unsplit
/// best.
#[cfg(feature = "velos_kernels")]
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
        #[cfg(feature = "velos_kernels")]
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
            check_slots(OP, state.state_indices_host, ps, true)?;
            check_distinct_slots(OP, state.state_indices_host, ps)?;

            let max_seq_len = launch_bound(OP, ragged.cu_seqlens_host, opts.max_seq_len_bound)?;
            if !crate::kernels::chunked_supported(data.q.desc.dtype, kd as u32, vd as u32) {
                return Err(KernelError::UnsupportedConfig {
                    op: OP,
                    detail: format!(
                        "GDN prefill runs bf16 with 128-wide keys and values, got {:?} with head_k_dim {kd}, head_v_dim {vd}",
                        data.q.desc.dtype
                    ),
                });
            }
            // The intermediates of the two stages live in the caller's workspace.
            let want = crate::kernels::chunked_workspace_bytes(
                data.q.desc.dtype,
                kd as u32,
                vd as u32,
                hv as u32,
                t as u32,
            );
            if lc.workspace.size < want {
                return Err(KernelError::WorkspaceTooSmall {
                    op: OP,
                    required: want,
                    provided: lc.workspace.size,
                });
            }
            let scratch =
                (lc.workspace.ptr.base + lc.workspace.ptr.byte_offset as u64, lc.workspace.size);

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
                use_initial_state: opts.use_initial_state,
                dtype: data.q.desc.dtype,
                max_seq_len,
                total_tokens: t as u32,
                scratch,
            };
            let stream = crate::stream::raw_stream(OP, lc)?;
            let variant = crate::kernels::gated_delta_prefill(OP, &args, stream)?;
            Ok(LaunchInfo::with_variant(variant))
        }
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (shape, ragged, data, state, opts, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }

    fn gated_delta_prefill_workspace_size(
        &self,
        shape: &GatedDeltaShape,
        dtype: DType,
        total_tokens: usize,
    ) -> usize {
        #[cfg(feature = "velos_kernels")]
        {
            let hv = shape.num_state_heads();
            return crate::kernels::chunked_workspace_bytes(
                dtype,
                shape.head_k_dim,
                shape.head_v_dim,
                hv,
                total_tokens as u32,
            );
        }
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (shape, dtype, total_tokens);
            0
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
        #[cfg(feature = "velos_kernels")]
        {
            // q/k/v/out share one floating dtype; the raw gates `a`/`b` are f32
            // or that same dtype; `A_log`/`dt_bias` and the pool are f32.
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
            // `a` / `b` may be row-strided windows (columns of a fused `b|a` projection).
            check_operands_rows(
                OP,
                self.device,
                &[
                    Operand { desc: &data.a.desc, device: data.a.device },
                    Operand { desc: &data.b.desc, device: data.b.device },
                ],
            )?;
            check_operands(
                OP,
                self.device,
                &[
                    Operand { desc: &data.a_log.desc, device: data.a_log.device },
                    Operand { desc: &data.dt_bias.desc, device: data.dt_bias.device },
                    Operand { desc: &state.pool.desc, device: state.pool.device },
                ],
            )?;
            if data.a_log.desc.dtype != DType::F32 {
                return Err(KernelError::DTypeMismatch {
                    op: OP,
                    expected: DType::F32,
                    actual: data.a_log.desc.dtype,
                });
            }
            let gates_f32 = data.a.desc.dtype == DType::F32;
            if !gates_f32 && data.a.desc.dtype != data.q.desc.dtype {
                return Err(KernelError::DTypeMismatch {
                    op: OP,
                    expected: data.q.desc.dtype,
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
            check_slots(OP, state.state_indices_host, ps, true)?;
            check_distinct_slots(OP, state.state_indices_host, ps)?;

            // A valid empty decode leaves the pool untouched. CUDA rejects a
            // zero-sized grid, so finish after validation without a launch.
            if batch == 0 {
                crate::stream::raw_stream(OP, lc)?;
                return Ok(LaunchInfo::default());
            }

            let compute_units = lc.stream.as_any().downcast_ref::<crate::stream::CudaStreamHandle>()
                .and_then(crate::stream::CudaStreamHandle::green)
                .map_or(self.compute_units, |green| green.units);
            let vblocks = v_blocks_for(vd as u32, (batch as u32) * (hv as u32), compute_units);

            let args = crate::kernels::DecodeArgs {
                q: data.q.ptr,
                k: data.k.ptr,
                v: data.v.ptr,
                out: data.out.ptr,
                a: data.a.ptr,
                b: data.b.ptr,
                a_stride: data.a.desc.row_stride().unwrap_or(hv),
                b_stride: data.b.desc.row_stride().unwrap_or(hv),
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
                gates_f32,
            };
            let stream = crate::stream::raw_stream(OP, lc)?;
            let variant = crate::kernels::gated_delta_decode(OP, &args, stream)?;
            Ok(LaunchInfo::with_variant(variant))
        }
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (shape, data, state, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }

    fn causal_conv1d(
        &self,
        ragged: &GatedDeltaRagged<'_>,
        data: &CausalConv1dData<'_>,
        state: CausalConv1dState<'_>,
        opts: &CausalConv1dOpts,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "causal_conv1d";
        #[cfg(feature = "velos_kernels")]
        {
            // `x` may be a row-strided window; the rest is contiguous, in `x`'s dtype.
            check_operands_rows(
                OP,
                self.device,
                &[
                    Operand { desc: &data.x.desc, device: data.x.device },
                    Operand { desc: &data.weight.desc, device: data.weight.device },
                ],
            )?;
            let outs = data.out.parts();
            let mut packed: Vec<Operand<'_>> = vec![
                Operand { desc: &data.weight.desc, device: data.weight.device },
                Operand { desc: &state.pool.desc, device: state.pool.device },
            ];
            packed.extend(outs.iter().map(|(_, o)| Operand { desc: &o.desc, device: o.device }));
            check_operands(OP, self.device, &packed)?;
            if data.weight.desc.shape.rank != 2 {
                return Err(KernelError::ShapeMismatch {
                    op: OP,
                    expected: "weight [C, W]".into(),
                    actual: format!("rank {}", data.weight.desc.shape.rank),
                });
            }
            let (c, wd) = (data.weight.desc.shape.dims[0], data.weight.desc.shape.dims[1]);
            if wd == 0 {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: "conv width W must be at least 1".into(),
                });
            }
            if wd > crate::kernels::MAX_CONV_WIDTH {
                return Err(KernelError::UnsupportedConfig {
                    op: OP,
                    detail: format!(
                        "conv width {wd} exceeds the kernel's limit of {}",
                        crate::kernels::MAX_CONV_WIDTH
                    ),
                });
            }
            if opts.dilation == 0 {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: "conv dilation must be at least 1".into(),
                });
            }
            let state_len = (wd - 1).checked_mul(opts.dilation).ok_or_else(|| {
                KernelError::InvalidArgument {
                    op: OP,
                    detail: format!("(width - 1) * dilation overflows for width={wd}, dilation={}", opts.dilation),
                }
            })?;
            if opts.dilation > 1 && state_len > crate::kernels::MAX_DILATED_STATE_LEN {
                return Err(KernelError::UnsupportedConfig {
                    op: OP,
                    detail: format!(
                        "dilated conv state_len {state_len} exceeds the kernel's limit of {}",
                        crate::kernels::MAX_DILATED_STATE_LEN
                    ),
                });
            }
            let t = ragged.total_tokens as usize;
            let ns = ragged.num_sequences as usize;
            let ps = state.pool_size as usize;
            expect_shape(OP, "x", &data.x.desc, &[t, c])?;
            expect_shape(OP, "conv state pool", &state.pool.desc, &[ps, c, state_len])?;
            // The three destinations (a packed output is one part of all `c` channels).
            let (q, k, v, c_q, c_k) = match &data.out {
                CausalConv1dOut::Packed(out) => {
                    expect_shape(OP, "out", &out.desc, &[t, c])?;
                    (out.ptr, out.ptr, out.ptr, c, 0)
                }
                CausalConv1dOut::Split { q, k, v } => {
                    let width = |name: &str, o: &TensorMut<'_>| -> Result<usize> {
                        if o.desc.shape.rank != 2 || o.desc.shape.dims[0] != t {
                            return Err(KernelError::ShapeMismatch {
                                op: OP,
                                expected: format!("{name} [{t}, width]"),
                                actual: format!("{:?}", &o.desc.shape.dims[..o.desc.shape.rank as usize]),
                            });
                        }
                        Ok(o.desc.shape.dims[1])
                    };
                    let (wq, wk, wv) = (width("out_q", q)?, width("out_k", k)?, width("out_v", v)?);
                    if wq + wk + wv != c {
                        return Err(KernelError::ShapeMismatch {
                            op: OP,
                            expected: format!("out_q + out_k + out_v widths summing to {c}"),
                            actual: format!("{wq} + {wk} + {wv}"),
                        });
                    }
                    (q.ptr, k.ptr, v.ptr, wq, wk)
                }
            };
            if t > 0
                && [q, k, v].iter().any(|o| o.base == data.x.ptr.base && o.byte_offset == data.x.ptr.byte_offset)
            {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: "out must not alias x".into(),
                });
            }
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
            check_slots(OP, state.state_indices_host, ps, true)?;
            check_distinct_slots(OP, state.state_indices_host, ps)?;

            if ns == 0 || c == 0 {
                crate::stream::raw_stream(OP, lc)?;
                return Ok(LaunchInfo::default());
            }

            let args = crate::kernels::ConvArgs {
                x: data.x.ptr,
                x_stride: data.x.desc.row_stride().unwrap_or(c),
                weight: data.weight.ptr,
                out_q: q,
                out_k: k,
                out_v: v,
                c_q,
                c_k,
                pool: state.pool.ptr,
                cu_seqlens: ragged.cu_seqlens,
                state_indices: state.state_indices,
                num_sequences: ns,
                max_seq_len: launch_bound(OP, ragged.cu_seqlens_host, opts.max_seq_len_bound)? as usize,
                channels: c,
                width: wd,
                dilation: opts.dilation,
                use_initial_state: opts.use_initial_state,
                silu: opts.silu,
                dtype: data.x.desc.dtype,
            };
            let stream = crate::stream::raw_stream(OP, lc)?;
            let variant = crate::kernels::causal_conv1d(OP, &args, stream)?;
            Ok(LaunchInfo::with_variant(variant))
        }
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (ragged, data, state, opts, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }

    fn gdn_gating(&self, data: &GdnGatingData<'_>, lc: &LaunchCtx<'_>) -> Result<LaunchInfo> {
        const OP: &str = "gdn_gating";
        #[cfg(feature = "velos_kernels")]
        {
            // a/b share the storage dtype and may be row-strided; the parameters and
            // outputs are f32.
            check_operands_rows(
                OP,
                self.device,
                &[
                    Operand { desc: &data.a.desc, device: data.a.device },
                    Operand { desc: &data.b.desc, device: data.b.device },
                ],
            )?;
            check_operands(
                OP,
                self.device,
                &[
                    Operand { desc: &data.a_log.desc, device: data.a_log.device },
                    Operand { desc: &data.dt_bias.desc, device: data.dt_bias.device },
                    Operand { desc: &data.g.desc, device: data.g.device },
                    Operand { desc: &data.beta.desc, device: data.beta.device },
                ],
            )?;
            if data.a_log.desc.dtype != DType::F32 {
                return Err(KernelError::DTypeMismatch {
                    op: OP,
                    expected: DType::F32,
                    actual: data.a_log.desc.dtype,
                });
            }
            if data.a.desc.shape.rank != 2 {
                return Err(KernelError::ShapeMismatch {
                    op: OP,
                    expected: "a [T, HV]".into(),
                    actual: format!("rank {}", data.a.desc.shape.rank),
                });
            }
            let (rows, hv) = (data.a.desc.shape.dims[0], data.a.desc.shape.dims[1]);
            expect_shape(OP, "b", &data.b.desc, &[rows, hv])?;
            expect_shape(OP, "a_log", &data.a_log.desc, &[hv])?;
            expect_shape(OP, "dt_bias", &data.dt_bias.desc, &[hv])?;
            expect_shape(OP, "g", &data.g.desc, &[rows, hv])?;
            expect_shape(OP, "beta", &data.beta.desc, &[rows, hv])?;

            let args = crate::kernels::GatingArgs {
                a: data.a.ptr,
                b: data.b.ptr,
                a_stride: data.a.desc.row_stride().unwrap_or(hv),
                b_stride: data.b.desc.row_stride().unwrap_or(hv),
                a_log: data.a_log.ptr,
                dt_bias: data.dt_bias.ptr,
                g: data.g.ptr,
                beta: data.beta.ptr,
                rows,
                hv,
                dtype: data.a.desc.dtype,
            };
            let stream = crate::stream::raw_stream(OP, lc)?;
            let variant = crate::kernels::gdn_gating(OP, &args, stream)?;
            Ok(LaunchInfo::with_variant(variant))
        }
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (data, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }

    fn ple_ngram_hash(
        &self,
        ragged: &GatedDeltaRagged<'_>,
        data: &PleNgramHashData<'_>,
        state: PleNgramState<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "ple_ngram_hash";
        #[cfg(feature = "velos_kernels")]
        {
            use hal_api::shape::Layout;
            for (name, dev, desc) in [
                ("token_ids", data.token_ids.device, &data.token_ids.desc),
                ("layer_multipliers", data.layer_multipliers.device, &data.layer_multipliers.desc),
                ("head_vocab_sizes", data.head_vocab_sizes.device, &data.head_vocab_sizes.desc),
                ("head_offsets", data.head_offsets.device, &data.head_offsets.desc),
                ("out_ids", data.out_ids.device, &data.out_ids.desc),
                ("pool", state.pool.device, &state.pool.desc),
            ] {
                if dev != self.device {
                    return Err(KernelError::DeviceMismatch { op: OP, expected: self.device, actual: dev });
                }
                if desc.layout != Layout::Contiguous {
                    return Err(KernelError::UnsupportedConfig {
                        op: OP,
                        detail: format!("{name} must be contiguous"),
                    });
                }
            }
            for (got, want) in [
                (data.token_ids.desc.dtype, DType::I32),
                (data.layer_multipliers.desc.dtype, DType::I64),
                (data.head_vocab_sizes.desc.dtype, DType::I64),
                (data.head_offsets.desc.dtype, DType::I64),
                (data.out_ids.desc.dtype, DType::I32),
                (state.pool.desc.dtype, DType::I32),
            ] {
                if got != want {
                    return Err(KernelError::DTypeMismatch {
                        op: OP,
                        expected: want,
                        actual: got,
                    });
                }
            }
            if data.ngram_size < 2 || data.heads_per_ngram == 0 {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: format!(
                        "ngram_size ({}) must be >= 2 and heads_per_ngram ({}) must be >= 1",
                        data.ngram_size, data.heads_per_ngram
                    ),
                });
            }
            if data.ngram_size > crate::ffi::velos_kernels::MAX_NGRAM_SIZE {
                return Err(KernelError::UnsupportedConfig {
                    op: OP,
                    detail: format!(
                        "ngram_size {} exceeds kernel limit {}",
                        data.ngram_size,
                        crate::ffi::velos_kernels::MAX_NGRAM_SIZE
                    ),
                });
            }
            let ctx_len = data.ngram_size - 1;
            let ngram_heads = ctx_len.checked_mul(data.heads_per_ngram).ok_or_else(|| {
                KernelError::InvalidArgument {
                    op: OP,
                    detail: "ngram_heads overflow".into(),
                }
            })?;
            let t = ragged.total_tokens as usize;
            let ns = ragged.num_sequences as usize;
            let ps = state.pool_size as usize;
            expect_shape(OP, "token_ids", &data.token_ids.desc, &[t])?;
            expect_shape(OP, "layer_multipliers", &data.layer_multipliers.desc, &[data.ngram_size])?;
            expect_shape(OP, "head_vocab_sizes", &data.head_vocab_sizes.desc, &[ngram_heads])?;
            expect_shape(OP, "head_offsets", &data.head_offsets.desc, &[ngram_heads])?;
            expect_shape(OP, "out_ids", &data.out_ids.desc, &[t, ngram_heads])?;
            expect_shape(OP, "ple ngram pool", &state.pool.desc, &[ps, ctx_len])?;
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
            check_slots(OP, state.state_indices_host, ps, true)?;
            check_distinct_slots(OP, state.state_indices_host, ps)?;
            if ns == 0 {
                crate::stream::raw_stream(OP, lc)?;
                return Ok(LaunchInfo::default());
            }
            let stream = crate::stream::raw_stream(OP, lc)?;
            crate::ffi::velos_kernels::ple_ngram_hash(
                OP,
                &crate::ffi::velos_kernels::PleNgramHashArgs {
                    token_ids: data.token_ids.ptr,
                    layer_multipliers: data.layer_multipliers.ptr,
                    head_vocab_sizes: data.head_vocab_sizes.ptr,
                    head_offsets: data.head_offsets.ptr,
                    out_ids: data.out_ids.ptr,
                    pool: state.pool.ptr,
                    cu_seqlens: ragged.cu_seqlens,
                    state_indices: state.state_indices,
                    num_sequences: ns,
                    eos_token_id: data.eos_token_id,
                    ngram_size: data.ngram_size,
                    heads_per_ngram: data.heads_per_ngram,
                },
                stream,
            )?;
            Ok(LaunchInfo::with_variant("velos_ple_ngram_hash"))
        }
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (ragged, data, state, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }
}

#[cfg(all(test, feature = "velos_kernels"))]
mod tests {
    use super::v_blocks_for;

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
}
