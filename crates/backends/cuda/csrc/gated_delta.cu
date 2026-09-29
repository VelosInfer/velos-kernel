// Hand-written CUDA kernels for the gated delta rule (`LinearAttention`), the
// linear-attention layer of the 30 non-full-attention blocks of the target
// Qwen3.5-MoE model.
//
// This file is the counterpart of `flashinfer_ffi.cu`: it is compiled offline by
// `scripts/build_cuda_kernels.sh` and linked as a static library behind the
// `native-kernels` feature. It is deliberately *not* the FlashInfer wrapper —
// FlashInfer ships its GDN kernels as CuTe-DSL Python (JIT, ~15k lines), not as
// includable C++ templates, so the op is implemented here directly rather than
// bound. Keeping it a separate translation unit and artifact also keeps the
// `flashinfer` feature's header requirements (the FlashInfer submodule) out of
// this one: everything below needs only the CUDA toolkit.
//
// # The recurrence (one token, one state head)
//
//   S <- alpha * S            gated decay of the running [V, K] state
//   u <- v - S.k              prediction error against the decayed state
//   S <- S + beta * (u (x) k) rank-1 delta write
//   o <- S.q                  readout
//
// See `hal_api::ops::gated_delta` for the full contract; the CPU backend
// (`backends/cpu/src/ops/gated_delta.rs`) is the exact scalar oracle this
// reproduces.
//
// # Layout: one warp per `v` row, the `k` axis split across its lanes
//
// The state slab is `[V, K]` with `K` innermost, and every token reads and
// rewrites its head's whole slab — 128 KiB of traffic per token per head at
// `K = V = 128`, which is all but a few percent of the op's cost. So the one
// thing that decides whether these kernels are fast is how that slab is
// traversed, and the arrangement below is chosen entirely for it.
//
// Giving a *thread* a whole `v` row is the obvious mapping, and it is what the
// first version of this file did: each thread walks its own row with `k` in a
// register loop, which needs no cross-thread reduction at all. It is also
// ~18x off peak, because consecutive lanes then sit a whole row (512 B) apart,
// so every 128 B cache line a warp touches yields 4 useful bytes. The traffic is
// ideal and the *transactions* are 32x too many.
//
// So the axes are crossed instead: a **warp owns one `v` row** and its 32 lanes
// split the `k` axis, which makes each lane's access land on the lane next to
// it. That reintroduces the reductions the per-thread mapping avoided, and they
// are cheap — a butterfly, five shuffles, twice per row — while the coalescing
// they buy is worth an order of magnitude.
//
// That fix is also why widening the accesses further does not pay, which is worth
// recording so it is not tried again. A `float4` walk over the same rows — four
// elements per lane per instruction, with the loads and stores moved through
// aligned vectors — was written, measured and dropped: decode went 70.0% -> 70.7%
// of peak and prefill did not move at all. Once the lanes are consecutive, each
// warp access is already one 128 B transaction, so a vector only cuts the
// instruction count, and this kernel is waiting on the memory system, not on
// issue. For the same reason partial-unrolling the row loop (to overlap
// independent rows) cost decode three to six percent and gained prefill nothing.
//
// Two further consequences of that layout:
//
//   * A warp reads the same `k` and `q` row for every `v` row it owns, so they
//     are loaded once per token into registers rather than once per row.
//   * The readout needs `S.q`, which a naive reading computes in a second pass
//     over the state. It does not have to be: expanding the update,
//     `o = (alpha*S + beta*u (x) k).q = alpha*(S.q) + beta*u*(k.q)`, and `k.q`
//     is a per-(token, head) scalar that does not depend on the row at all. One
//     pass over the state therefore yields both dot products, and the state is
//     read exactly once and written exactly once.
//
// # Head width
//
// The per-lane register slices are sized at compile time so the unrolled loops
// carry no dead iterations, which bounds a head at `kMaxPerLane * 32 = 256`
// elements. That covers every GDN configuration in use (64 and 128 are the
// common widths); a wider head is reported as `UnsupportedConfig` by the Rust
// wrapper rather than silently mis-computed.
//
// # C ABI status convention
//
// Every entry point returns a `cudaError_t` as `int`, as the FlashInfer wrapper
// does: `0` for success, a negative sentinel for an argument the Rust side
// cannot express as a driver error, and any positive value a genuine driver
// error. The sentinels are for conditions the wrapper's own checks cannot reach
// — it validates operands and shapes before calling in.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "common.cuh"

namespace {

/// Warps per CTA, and so the number of `v` rows a block advances at once.
constexpr int kWarps = 8;

/// The `v` axis is a *grid* dimension, not only a loop inside the block: row `v`
/// of the state only ever reads row `v`, so slicing it across blocks multiplies a
/// launch's parallelism without changing a single number it computes. How many
/// slices to take — and when that is worth the extra `q`/`k` rows each block
/// re-reads — is the Rust wrapper's call (`v_blocks_for` in `ops/gated_delta.rs`);
/// it arrives as `vblocks`, and a kernel here only needs to know which slice it
/// is and how wide that slice turned out.

/// Per-lane `k` elements kept in registers. The kernel is templated on this so
/// the unrolled loops are exactly as long as the head needs.
constexpr int kMaxPerLane = 8;

/// Widest head these kernels run, `kMaxPerLane` lanes' worth.
constexpr int kMaxHeadDim = kLanes * kMaxPerLane;

/// Forms the decode gates from the raw projections:
/// `alpha = exp(-exp(A_log) * softplus(a + dt_bias))`, `beta = sigmoid(b)`.
///
/// `softplus` uses the overflow-safe `max(x,0) + ln(1 + e^-|x|)` form, and the
/// transcendental calls are the accurate (not `__`-prefixed fast) ones, so this
/// tracks the CPU oracle's `ln_1p`/`exp` to within a few ULP. Decode gets the
/// raw projections rather than precomputed gates precisely so this fusion can
/// happen here; prefill, whose gates are precomputed, has no equivalent.
__device__ __forceinline__ void decode_gates(float a, float b, float a_log, float dt_bias,
                                             float* alpha, float* beta) {
  const float x = a + dt_bias;
  const float softplus = fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
  *alpha = expf(-expf(a_log) * softplus);
  *beta = 1.0f / (1.0f + expf(-b));
}

/// Loads `len` elements of `src` into `dst[0..per_lane)`, strided across the
/// warp's lanes: element `kk` lands in lane `kk % kLanes`, slot `kk / kLanes`.
///
/// Inactive slots are zeroed rather than left undefined, so the reductions that
/// consume them can run unconditionally over the whole unrolled width.
template <int PER_LANE, typename E>
__device__ __forceinline__ void load_lane_strided(const E* __restrict__ src, int len, int lane,
                                                  float* dst) {
#pragma unroll
  for (int e = 0; e < PER_LANE; ++e) {
    const int kk = lane + e * kLanes;
    dst[e] = (kk < len) ? Conv<E>::to(src[kk]) : 0.0f;
  }
}

/// Advances one token per batch row, one batch row x state head per CTA.
///
/// Grid is flattened: `blockIdx.x == j * hv + h`, so the batch and head axes do
/// not have to fit `gridDim.y`/`.z` (a long generation batch can exceed their
/// 65535 limit, and decode batches are the one axis here that grows with load).
template <typename E, int PER_LANE>
__global__ void gated_delta_decode_kernel(const E* __restrict__ q, const E* __restrict__ k,
                                          const E* __restrict__ v, E* __restrict__ out,
                                          const float* __restrict__ a, const float* __restrict__ b,
                                          const float* __restrict__ a_log,
                                          const float* __restrict__ dt_bias,
                                          float* __restrict__ pool,
                                          const int* __restrict__ state_indices, int hv, int nq,
                                          int nk, int nv, int kd, int vd, int vblocks) {
  const int lane = threadIdx.x % kLanes;
  const int warp = threadIdx.x / kLanes;

  // Grid is (batch row, state head, v block), flattened. The block index is what
  // keeps a batch of one row from launching only `hv` CTAs.
  const int per_row = hv * vblocks;
  const int j = blockIdx.x / per_row;   // batch row
  const int h = (blockIdx.x % per_row) / vblocks;  // state head
  const int vb = blockIdx.x % vblocks;  // which slice of `v` this block owns
  // Slice width follows from the block count the wrapper chose; a `vd` that does
  // not divide evenly leaves the last block short rather than dropping rows.
  const int rows_per_block = (vd + vblocks - 1) / vblocks;
  const int r0 = vb * rows_per_block;
  const int r1 = (r0 + rows_per_block < vd) ? r0 + rows_per_block : vd;

  // Head grouping (GQA / GVA): a smaller head count is shared across a
  // contiguous group of state heads, so head `h` reads source head
  // `h / (hv / num_x_heads)`. All counts divide `hv` — validated host-side.
  const int qh = h / (hv / nq);
  const int kh = h / (hv / nk);
  const int vh = h / (hv / nv);

  float alpha, beta;
  decode_gates(a[j * hv + h], b[j * hv + h], a_log[h], dt_bias[h], &alpha, &beta);

  // Hoisted out of the row loop: this warp reads the same k and q row for every
  // v row it owns.
  float kreg[PER_LANE], qreg[PER_LANE];
  load_lane_strided<PER_LANE>(k + (j * nk + kh) * kd, kd, lane, kreg);
  load_lane_strided<PER_LANE>(q + (j * nq + qh) * kd, kd, lane, qreg);

  // k.q is a per-(token, head) scalar, independent of the row, so it is formed
  // once for the whole head rather than once per row.
  float kq = 0.0f;
#pragma unroll
  for (int e = 0; e < PER_LANE; ++e) {
    kq += kreg[e] * qreg[e];
  }
  kq = warp_sum(kq);

  const int slot = state_indices[j];
  // 64-bit element offset: the pool is [pool_size, hv, vd, kd], and the slab
  // index of a large pool times hv*vd*kd overflows 32 bits well before the
  // device runs out of memory.
  float* const slab = pool + ((int64_t)slot * hv + h) * vd * kd;
  const E* const vrow = v + (j * nv + vh) * vd;
  E* const orow = out + (j * hv + h) * vd;

  for (int vi = r0 + warp; vi < r1; vi += kWarps) {
    float* const srow = slab + vi * kd;

    // One pass forms both dot products against the decayed state: `S.k` for the
    // prediction error, and `S.q` for the readout. The rank-1 write is a
    // function of these same values, so nothing is re-read.
    float sreg[PER_LANE], sk = 0.0f, sq = 0.0f;
#pragma unroll
    for (int e = 0; e < PER_LANE; ++e) {
      const int kk = lane + e * kLanes;
      const float s = (kk < kd) ? srow[kk] * alpha : 0.0f;
      sreg[e] = s;
      sk += s * kreg[e];
      sq += s * qreg[e];
    }
    sk = warp_sum(sk);
    sq = warp_sum(sq);

    // o = (alpha*S + beta*u (x) k).q = alpha*(S.q) + beta*u*(k.q). `sq` already
    // carries the alpha, so it enters unscaled.
    const float u = Conv<E>::to(vrow[vi]) - sk;
    const float bu = beta * u;
    const float o = sq + bu * kq;

#pragma unroll
    for (int e = 0; e < PER_LANE; ++e) {
      const int kk = lane + e * kLanes;
      if (kk < kd) {
        srow[kk] = sreg[e] + bu * kreg[e];
      }
    }
    // Every lane holds the same `o`; one of them stores it.
    if (lane == 0) {
      orow[vi] = Conv<E>::from(o);
    }
  }
}

/// Scans whole (ragged) sequences, one sequence x state head per CTA.
///
/// Grid is flattened the same way as decode — `blockIdx.x == seq * hv + h` — for
/// the same reason: a prefill batch is bounded by its token budget, so the
/// sequence count is the axis most likely to strain `gridDim.y`.
///
/// **The token loop is the parallel axis this kernel gives up.** The recurrence
/// is sequential in `t` by definition, so a CTA walks its sequence's rows one at
/// a time; what is parallel is the batch (sequence x head) and, within a CTA, the
/// `v` rows. That fills the machine for a batched prefill and deliberately does
/// not for a single long prompt — one sequence yields only `hv` CTAs. The fix
/// there is a chunked scan that parallelises over token blocks, which is a
/// different algorithm rather than a tuning of this one.
///
/// Unlike decode there is no shared memory and so no per-token barrier: the `q`
/// and `k` rows live in registers, private to each warp, and the only cross-warp
/// value is the pool slab, which the row loop already touches through global
/// memory.
template <typename E, int PER_LANE>
__global__ void gated_delta_prefill_kernel(const E* __restrict__ q, const E* __restrict__ k,
                                           const E* __restrict__ v,
                                           const float* __restrict__ g,
                                           const float* __restrict__ beta, E* __restrict__ out,
                                           float* __restrict__ pool,
                                           const int* __restrict__ cu_seqlens,
                                           const int* __restrict__ state_indices, int hv, int nq,
                                           int nk, int nv, int kd, int vd, int vblocks,
                                           int use_initial_state) {
  const int lane = threadIdx.x % kLanes;
  const int warp = threadIdx.x / kLanes;

  const int per_seq = hv * vblocks;
  const int seq = blockIdx.x / per_seq;
  const int h = (blockIdx.x % per_seq) / vblocks;
  const int vb = blockIdx.x % vblocks;
  const int rows_per_block = (vd + vblocks - 1) / vblocks;
  const int r0 = vb * rows_per_block;
  const int r1 = (r0 + rows_per_block < vd) ? r0 + rows_per_block : vd;

  const int t0 = cu_seqlens[seq];
  const int t1 = cu_seqlens[seq + 1];

  const int qh = h / (hv / nq);
  const int kh = h / (hv / nk);
  const int vh = h / (hv / nv);

  const int slot = state_indices[seq];
  float* const slab = pool + ((int64_t)slot * hv + h) * vd * kd;

  // A fresh scan starts from zero; `use_initial_state` continues one that a
  // previous launch left in this slot. The barrier is what makes these writes
  // visible to every warp — warps zero disjoint elements but read every one.
  if (!use_initial_state) {
    // Only this block's slice: the other blocks zero their own.
    for (int i = threadIdx.x; i < (r1 - r0) * kd; i += blockDim.x) {
      slab[r0 * kd + i] = 0.0f;
    }
  }
  __syncthreads();

  for (int t = t0; t < t1; ++t) {
    // The gates arrive precomputed, so unlike decode there is no gate arithmetic
    // here at all — that fusion belongs to the runtime that produced them.
    const float alpha = g[t * hv + h];
    const float bta = beta[t * hv + h];

    float kreg[PER_LANE], qreg[PER_LANE];
    load_lane_strided<PER_LANE>(k + (t * nk + kh) * kd, kd, lane, kreg);
    load_lane_strided<PER_LANE>(q + (t * nq + qh) * kd, kd, lane, qreg);

    float kq = 0.0f;
#pragma unroll
    for (int e = 0; e < PER_LANE; ++e) {
      kq += kreg[e] * qreg[e];
    }
    kq = warp_sum(kq);

    const E* const vrow = v + (t * nv + vh) * vd;
    E* const orow = out + (t * hv + h) * vd;

    for (int vi = r0 + warp; vi < r1; vi += kWarps) {
      float* const srow = slab + vi * kd;

      float sreg[PER_LANE], sk = 0.0f, sq = 0.0f;
#pragma unroll
      for (int e = 0; e < PER_LANE; ++e) {
        const int kk = lane + e * kLanes;
        const float s = (kk < kd) ? srow[kk] * alpha : 0.0f;
        sreg[e] = s;
        sk += s * kreg[e];
        sq += s * qreg[e];
      }
      sk = warp_sum(sk);
      sq = warp_sum(sq);

      const float u = Conv<E>::to(vrow[vi]) - sk;
      const float bu = bta * u;
      const float o = sq + bu * kq;

#pragma unroll
      for (int e = 0; e < PER_LANE; ++e) {
        const int kk = lane + e * kLanes;
        if (kk < kd) {
          srow[kk] = sreg[e] + bu * kreg[e];
        }
      }
      if (lane == 0) {
        orow[vi] = Conv<E>::from(o);
      }
    }
  }
}

/// A head width outside `1..=kMaxHeadDim`, which the register slices cannot
/// cover. The Rust wrapper reports it as `UnsupportedConfig`.
constexpr int kErrHeadDim = -2;

/// Threads per CTA: one lane per `k` element slot, `kWarps` rows in flight.
constexpr int kThreads = kWarps * kLanes;

/// Picks the per-lane width that covers `kd` and calls `launch` with it as a
/// compile-time value.
///
/// Done by dispatch rather than by sizing the loops for the widest head, so the
/// unrolled loops carry no iterations that a narrow head cannot use — at `K =
/// 128` that is half of them.
template <typename F>
int with_per_lane(int kd, F&& launch) {
  if (kd < 1 || kd > kMaxHeadDim) {
    return kErrHeadDim;
  }
  if (kd <= kLanes) {
    return launch(std::integral_constant<int, 1>{});
  }
  if (kd <= 2 * kLanes) {
    return launch(std::integral_constant<int, 2>{});
  }
  if (kd <= 4 * kLanes) {
    return launch(std::integral_constant<int, 4>{});
  }
  return launch(std::integral_constant<int, 8>{});
}

}  // namespace

/// Decode entry point. All pointer, shape and head-grouping validation lives in
/// the Rust wrapper (`crates/backends/cuda/src/ops/gated_delta.rs`), which also
/// mirrors this function's argument order; it reaches here only once every
/// operand has been checked against the pool and the head grouping.
extern "C" int velos_gated_delta_decode(const void* q, const void* k, const void* v, void* out,
                                        const float* a, const float* b, const float* a_log,
                                        const float* dt_bias, float* pool,
                                        const int* state_indices, int batch, int hv, int nq, int nk,
                                        int nv, int kd, int vd, int dtype, int vblocks,
                                        void* stream) {
  cudaStream_t const s = (cudaStream_t)stream;
  const dim3 grid((unsigned)((int64_t)batch * hv * vblocks));

  return with_per_lane(kd, [&](auto per_lane) {
    constexpr int P = decltype(per_lane)::value;
    switch (dtype) {
      case kDtypeF32:
        gated_delta_decode_kernel<float, P><<<grid, kThreads, 0, s>>>(
            (const float*)q, (const float*)k, (const float*)v, (float*)out, a, b, a_log, dt_bias,
            pool, state_indices, hv, nq, nk, nv, kd, vd, vblocks);
        break;
      case kDtypeF16:
        gated_delta_decode_kernel<__half, P><<<grid, kThreads, 0, s>>>(
            (const __half*)q, (const __half*)k, (const __half*)v, (__half*)out, a, b, a_log,
            dt_bias, pool, state_indices, hv, nq, nk, nv, kd, vd, vblocks);
        break;
      case kDtypeBf16:
        gated_delta_decode_kernel<__nv_bfloat16, P><<<grid, kThreads, 0, s>>>(
            (const __nv_bfloat16*)q, (const __nv_bfloat16*)k, (const __nv_bfloat16*)v,
            (__nv_bfloat16*)out, a, b, a_log, dt_bias, pool, state_indices, hv, nq, nk, nv, kd, vd,
            vblocks);
        break;
      default:
        return kErrUnknownDtype;
    }
    // Launch is asynchronous: this reports configuration errors (bad grid, grid
    // too large, invalid argument) at once, and any error the launch itself
    // raised. A failure inside the kernel surfaces at the next synchronisation.
    return (int)cudaGetLastError();
  });
}

/// Prefill entry point. As with decode, all validation lives in the Rust
/// wrapper, which mirrors this argument order; the ragged bounds are checked
/// there against the host copy of `cu_seqlens`, because the kernel indexes rows
/// with them.
///
/// `use_initial_state` is `int`, not `bool`: it crosses a C ABI, where `bool`
/// has no agreed size.
extern "C" int velos_gated_delta_prefill(
    const void* q, const void* k, const void* v, const float* g, const float* beta, void* out,
    float* pool, const int* cu_seqlens, const int* state_indices, int num_sequences, int hv, int nq,
    int nk, int nv, int kd, int vd, int use_initial_state, int dtype, int vblocks, void* stream) {
  cudaStream_t const s = (cudaStream_t)stream;
  const dim3 grid((unsigned)((int64_t)num_sequences * hv * vblocks));

  return with_per_lane(kd, [&](auto per_lane) {
    constexpr int P = decltype(per_lane)::value;
    switch (dtype) {
      case kDtypeF32:
        gated_delta_prefill_kernel<float, P><<<grid, kThreads, 0, s>>>(
            (const float*)q, (const float*)k, (const float*)v, g, beta, (float*)out, pool,
            cu_seqlens, state_indices, hv, nq, nk, nv, kd, vd, vblocks, use_initial_state);
        break;
      case kDtypeF16:
        gated_delta_prefill_kernel<__half, P><<<grid, kThreads, 0, s>>>(
            (const __half*)q, (const __half*)k, (const __half*)v, g, beta, (__half*)out, pool,
            cu_seqlens, state_indices, hv, nq, nk, nv, kd, vd, vblocks, use_initial_state);
        break;
      case kDtypeBf16:
        gated_delta_prefill_kernel<__nv_bfloat16, P><<<grid, kThreads, 0, s>>>(
            (const __nv_bfloat16*)q, (const __nv_bfloat16*)k, (const __nv_bfloat16*)v, g, beta,
            (__nv_bfloat16*)out, pool, cu_seqlens, state_indices, hv, nq, nk, nv, kd, vd, vblocks,
            use_initial_state);
        break;
      default:
        return kErrUnknownDtype;
    }
    return (int)cudaGetLastError();
  });
}
