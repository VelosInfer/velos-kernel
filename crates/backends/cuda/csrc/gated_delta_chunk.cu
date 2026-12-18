// Chunk-parallel gated delta rule prefill (bf16, key and value width 128).
//
// The serial kernel in `gated_delta.cu` walks a sequence token by token and
// rewrites the whole [V, K] state at every step, on CUDA cores. This file splits
// a sequence into chunks of `kC` tokens and turns the work inside a chunk into
// matrix products on tensor cores.
//
// With cumulative decay g_i = prod_{j<=i} alpha_j inside a chunk and S0 the
// state entering it, the recurrence of `gated_delta.cu` unrolls to
//
//   M  = tril_strict( (g_i / g_j) * beta_j * K K^T )       [C, C]
//   U~ = (I + M)^-1 V            W = (I + M)^-1 diag(g) K  [C, V], [C, K]
//   A  = tril( (g_i / g_j) * beta_j * Q K^T )              [C, C]
//   U  = U~ - W S0^T                                       [C, V]
//   O  = diag(g) Q S0^T + A U                              [C, V]
//   S  = g_C S0 + U^T diag(beta_j g_C / g_j) K             [V, K]
//
// Only the last three lines depend on the carried state. So the work is two
// kernels:
//
//   * `gdn_chunk_prep_kernel` computes U~, W, A and the log-decay prefix sums for
//     every (chunk, head) at once, since none of it waits on a previous chunk, and
//     writes them to a scratch buffer;
//   * the scan (`gated_delta_scan_sm90.cu`) then walks each (sequence, head, slice
//     of 64 value rows) chunk by chunk with the f32 state in registers, doing only
//     the state-dependent products on WGMMA.
//
// Operands of the matrix products are rounded to bf16 (q, k and the bf16 copies of
// the state, W, A and U); every accumulation and the carried state stay in f32.
// Both kernels target sm_90a.
// Gates arrive as alpha (not log alpha), exactly as the serial kernel takes them.

#include <cuda_runtime.h>
#include <mma.h>

#include <cstddef>
#include <cstdint>

#include "common.cuh"

using namespace nvcuda;

/// The state-dependent half, in `gated_delta_scan_sm90.cu`.
extern "C" int velos_gdn_scan_sm90(const void* q, const void* k, const float* beta, void* out,
                                   float* pool, const void* w_scr, const float* u_scr,
                                   const void* a_scr, const float* cum_scr, const int* cu_seqlens,
                                   const int* state_indices, int num_sequences, int hv, int nq,
                                   int nk, int use_initial_state, void* stream);

namespace {

using bf16 = __nv_bfloat16;

constexpr int kC = 64;       // tokens per chunk
constexpr int kK = 128;      // key width (the only one supported)
constexpr int kV = 128;      // value width (the only one supported)
constexpr int kVS = 64;      // value rows per scan CTA
constexpr int kThreads = 256;
constexpr int kWarpCount = kThreads / 32;

// Row strides, padded so tile loads from shared memory do not bank-conflict.
constexpr int kLdK = kK + 8;   // bf16 [*, K]
constexpr int kLdV = kVS + 8;  // bf16 [*, VS] and [*, C]
constexpr int kLdS = kK + 4;   // f32 state [VS, K]
constexpr int kLdM = kC + 4;   // f32 [C, C] and [C, VS]

constexpr int kErrChunkUnsupported = -3;

/// Bytes of scratch per (token, head) row: W (bf16 x K), U~ (f32 x V), A (bf16 x C)
/// and the log-decay prefix sum (f32). Each section is padded to 256 bytes.
constexpr size_t round_up_256(size_t n) { return (n + 255) & ~size_t(255); }
struct ScratchLayout {
  size_t w_off, u_off, a_off, cum_off, total;
};
constexpr ScratchLayout scratch_layout(size_t rows) {
  ScratchLayout l{};
  l.w_off = 0;
  l.u_off = l.w_off + round_up_256(rows * kK * sizeof(bf16));
  l.a_off = l.u_off + round_up_256(rows * kV * sizeof(float));
  l.cum_off = l.a_off + round_up_256(rows * kC * sizeof(bf16));
  l.total = l.cum_off + round_up_256(rows * sizeof(float));
  return l;
}

using FragA = wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major>;
using FragAc = wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::col_major>;
using FragB = wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major>;
using FragBc = wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major>;
using FragC = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;

/// A 16 x (16 N) strip of A B^T: tiles (ti, tj0) .. (ti, tj0 + N - 1). The A
/// fragment is loaded once per step and reused by all N tiles.
template <int N>
__device__ __forceinline__ void strip_abt(const bf16* a, const bf16* b, int ld, int depth, int ti,
                                          int tj0, float* out, int ld_out) {
  FragC acc[N];
#pragma unroll
  for (int n = 0; n < N; ++n) wmma::fill_fragment(acc[n], 0.0f);
  for (int kk = 0; kk < depth; kk += 16) {
    FragA fa;
    wmma::load_matrix_sync(fa, a + ti * 16 * ld + kk, ld);
#pragma unroll
    for (int n = 0; n < N; ++n) {
      FragBc fb;
      wmma::load_matrix_sync(fb, b + (tj0 + n) * 16 * ld + kk, ld);
      wmma::mma_sync(acc[n], fa, fb, acc[n]);
    }
  }
#pragma unroll
  for (int n = 0; n < N; ++n) {
    wmma::store_matrix_sync(out + ti * 16 * ld_out + (tj0 + n) * 16, acc[n], ld_out,
                            wmma::mem_row_major);
  }
}

__device__ __forceinline__ uint4 load_vec(const bf16* p) { return *reinterpret_cast<const uint4*>(p); }

constexpr size_t kPrepOffKs = 0;                                    // bf16 [C][kLdK]
constexpr size_t kPrepOffQs = kPrepOffKs + kC * kLdK * 2;           // bf16 [C][kLdK]
constexpr size_t kPrepOffMf = kPrepOffQs + kC * kLdK * 2;           // f32  [C][kLdM]
constexpr size_t kPrepOffQf = kPrepOffMf + kC * kLdM * 4;           // f32  [C][kLdM]
constexpr size_t kPrepOffAb = kPrepOffQf + kC * kLdM * 4;           // bf16 [C][kLdV]
constexpr size_t kPrepOffCum = kPrepOffAb + kC * kLdV * 2;          // f32  [C]
constexpr size_t kPrepOffBet = kPrepOffCum + kC * 4;                // f32  [C]
constexpr size_t kPrepOffDecay = kPrepOffBet + kC * 4;              // f32  [C]
constexpr size_t kPrepOffVs = kPrepOffDecay + kC * 4;               // bf16 [C][kLdK]
constexpr size_t kPrepSmemBytes = kPrepOffVs + kC * kLdK * 2;
static_assert(kV == kK, "V uses the same staging stride as K");

/// Per (chunk, head): everything in a chunk that does not depend on the carried
/// state. Grid (chunks of the longest sequence, heads, sequences); a block whose
/// chunk lies past its sequence's end exits.
__global__ void __launch_bounds__(kThreads, 2)
gdn_chunk_prep_kernel(const bf16* __restrict__ q, const bf16* __restrict__ k,
                      const bf16* __restrict__ v, const float* __restrict__ g,
                      const float* __restrict__ beta, bf16* __restrict__ w_out,
                      float* __restrict__ u_out, bf16* __restrict__ a_out,
                      float* __restrict__ cum_out, const int* __restrict__ cu_seqlens, int hv,
                      int nq, int nk, int nv) {
  pdl_wait();
  extern __shared__ __align__(128) unsigned char smem[];
  bf16* const Ks = reinterpret_cast<bf16*>(smem + kPrepOffKs);
  bf16* const Qs = reinterpret_cast<bf16*>(smem + kPrepOffQs);
  bf16* const Vs = reinterpret_cast<bf16*>(smem + kPrepOffVs);
  float* const Mf = reinterpret_cast<float*>(smem + kPrepOffMf);
  float* const Qf = reinterpret_cast<float*>(smem + kPrepOffQf);
  bf16* const Ab = reinterpret_cast<bf16*>(smem + kPrepOffAb);
  float* const cum = reinterpret_cast<float*>(smem + kPrepOffCum);
  float* const bet = reinterpret_cast<float*>(smem + kPrepOffBet);
  float* const decay = reinterpret_cast<float*>(smem + kPrepOffDecay);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h = blockIdx.y;
  const int seq = blockIdx.z;
  const int t0 = cu_seqlens[seq];
  const int t1 = cu_seqlens[seq + 1];
  const int c0 = t0 + blockIdx.x * kC;
  if (c0 >= t1) return;
  const int n = (t1 - c0 < kC) ? (t1 - c0) : kC;
  // Keep each head's rows together within a chunk, including the final
  // partial chunk. The next chunk still starts at (c0 + n) * hv.
  const size_t head_row = (size_t)c0 * hv + static_cast<size_t>(h) * n;
  const int qh = h / (hv / nq);
  const int kh = h / (hv / nk);
  const int vh = h / (hv / nv);

  // Stage V alongside K and Q so the solve below reads its 64 rows from
  // shared memory instead of issuing a strided global load for each row.
  for (int i = tid; i < kC * (kK / 8); i += kThreads) {
    const int r = i / (kK / 8), c8 = i % (kK / 8);
    uint4 kv = make_uint4(0, 0, 0, 0), qv = kv, vv = kv;
    if (r < n) {
      vv = load_vec(v + ((size_t)(c0 + r) * nv + vh) * kV + c8 * 8);
      kv = load_vec(k + ((size_t)(c0 + r) * nk + kh) * kK + c8 * 8);
      qv = load_vec(q + ((size_t)(c0 + r) * nq + qh) * kK + c8 * 8);
    }
    *reinterpret_cast<uint4*>(Vs + r * kLdK + c8 * 8) = vv;
    *reinterpret_cast<uint4*>(Ks + r * kLdK + c8 * 8) = kv;
    *reinterpret_cast<uint4*>(Qs + r * kLdK + c8 * 8) = qv;
  }
  if (warp == 0) {
    // Inclusive prefix sum of log(alpha) over the chunk: lane holds token `lane`
    // and `lane + 32`. Padding tokens carry alpha = 1, beta = 0.
    const int i0 = lane, i1 = lane + 32;
    const float a0 = (i0 < n) ? g[(size_t)(c0 + i0) * hv + h] : 1.0f;
    const float a1 = (i1 < n) ? g[(size_t)(c0 + i1) * hv + h] : 1.0f;
    bet[i0] = (i0 < n) ? beta[(size_t)(c0 + i0) * hv + h] : 0.0f;
    bet[i1] = (i1 < n) ? beta[(size_t)(c0 + i1) * hv + h] : 0.0f;
    float s0 = logf(fmaxf(a0, 1e-30f)), s1 = logf(fmaxf(a1, 1e-30f));
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const float x0 = __shfl_up_sync(0xffffffffu, s0, off);
      const float x1 = __shfl_up_sync(0xffffffffu, s1, off);
      if (lane >= off) {
        s0 += x0;
        s1 += x1;
      }
    }
    s1 += __shfl_sync(0xffffffffu, s0, 31);
    // Each token shares this scale across all key channels.
    decay[i0] = expf(s0);
    decay[i1] = expf(s1);
    cum[i0] = s0;
    cum[i1] = s1;
    if (i0 < n) cum_out[head_row + i0] = s0;
    if (i1 < n) cum_out[head_row + i1] = s1;
  }
  __syncthreads();

  // K K^T -> Mf and Q K^T -> Qf, as one pool of 16x16 tile jobs over the warps.
  if (warp < 4) {
    strip_abt<4>(Ks, Ks, kLdK, kK, warp, 0, Mf, kLdM);
  } else {
    strip_abt<4>(Qs, Ks, kLdK, kK, warp - 4, 0, Qf, kLdM);
  }
  __syncthreads();

  // M: strict lower triangle, decayed and scaled by beta_j. A: lower triangle
  // including the diagonal, the same weights on Q K^T, as bf16.
  for (int i = tid; i < kC * kC; i += kThreads) {
    const int r = i >> 6, c = i & 63;
    const float d = expf(cum[r] - cum[c]) * bet[c];
    Mf[r * kLdM + c] = (c < r) ? d * Mf[r * kLdM + c] : 0.0f;
    Ab[r * kLdV + c] = __float2bfloat16((c <= r) ? d * Qf[r * kLdM + c] : 0.0f);
  }
  __syncthreads();
  for (int i = tid; i < n * (kC / 8); i += kThreads) {
    const int r = i >> 3, c8 = i & 7;
    *reinterpret_cast<uint4*>(a_out + (head_row + r) * kC + c8 * 8) =
        *reinterpret_cast<const uint4*>(Ab + r * kLdV + c8 * 8);
  }

  // (I + M)^-1 applied to [ V | diag(g) K ] by forward substitution. A thread owns
  // one column and keeps all 64 entries in registers, so rows need no barriers;
  // the M row it reads is the same for every thread, which shared memory broadcasts.
  const bool is_u = tid < kV;
  const int col = is_u ? tid : tid - kV;
  float x[kC];
  if (is_u) {
#pragma unroll
    for (int i = 0; i < kC; ++i) x[i] = __bfloat162float(Vs[i * kLdK + col]);
  } else {
#pragma unroll
    for (int i = 0; i < kC; ++i) x[i] = decay[i] * __bfloat162float(Ks[i * kLdK + col]);
  }
#pragma unroll
  for (int i = 0; i < kC; ++i) {
    const float* mrow = Mf + i * kLdM;
    float a0 = x[i], a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int j = 0; j + 4 <= i; j += 4) {
      const float4 m = *reinterpret_cast<const float4*>(mrow + j);
      a0 -= m.x * x[j];
      a1 -= m.y * x[j + 1];
      a2 -= m.z * x[j + 2];
      a3 -= m.w * x[j + 3];
    }
#pragma unroll
    for (int j = (i / 4) * 4; j < i; ++j) a0 -= mrow[j] * x[j];
    x[i] = (a0 + a1) + (a2 + a3);
  }
#pragma unroll
  for (int i = 0; i < kC; ++i) {
    if (i < n) {
      const size_t row = head_row + i;
      if (is_u) {
        u_out[row * kV + col] = x[i];
      } else {
        w_out[row * kK + col] = __float2bfloat16(x[i]);
      }
    }
  }
}

}  // namespace

/// Scratch bytes `velos_gated_delta_prefill_chunked` needs for `total_tokens` rows
/// of `hv` heads.
extern "C" size_t velos_gated_delta_chunk_scratch_bytes(int64_t total_tokens, int hv) {
  return scratch_layout((size_t)total_tokens * (size_t)hv).total;
}

/// Chunk-parallel prefill. Same arguments as `velos_gated_delta_prefill` minus
/// `vblocks` (the slice width is fixed), plus the launch's `total_tokens` and
/// longest sequence and a device `scratch` buffer. Returns `kErrChunkUnsupported`
/// before launching anything for a configuration it does not cover (bf16, 128-wide
/// keys and values, 16-byte aligned q/k/v/out/scratch, a large enough scratch), so
/// the caller can run the serial kernel instead.
extern "C" int velos_gated_delta_prefill_chunked(
    const void* q, const void* k, const void* v, const float* g, const float* beta, void* out,
    float* pool, const int* cu_seqlens, const int* state_indices, int num_sequences,
    int total_tokens, int max_seq_len, int hv, int nq, int nk, int nv, int kd, int vd,
    int use_initial_state, int dtype, void* scratch, size_t scratch_bytes, void* stream) {
  if (dtype != kDtypeBf16 || kd != kK || vd != kV) return kErrChunkUnsupported;
  const ScratchLayout lay = scratch_layout((size_t)total_tokens * (size_t)hv);
  if (scratch_bytes < lay.total) return kErrChunkUnsupported;
  const void* const aligned[] = {q, k, v, out};
  for (const void* p : aligned) {
    if (reinterpret_cast<uintptr_t>(p) % 16 != 0) return kErrChunkUnsupported;
  }
  // An empty batch needs no scratch, and its pointer may be anything.
  if (lay.total > 0 && reinterpret_cast<uintptr_t>(scratch) % 16 != 0) return kErrChunkUnsupported;
  if (num_sequences <= 0) return 0;
  static PerDeviceSmem prep_smem;
  const cudaError_t attr_prep = prep_smem.ensure(gdn_chunk_prep_kernel, (int)kPrepSmemBytes);
  if (attr_prep != cudaSuccess) return (int)attr_prep;

  unsigned char* const base = static_cast<unsigned char*>(scratch);
  bf16* const w_scr = reinterpret_cast<bf16*>(base + lay.w_off);
  float* const u_scr = reinterpret_cast<float*>(base + lay.u_off);
  bf16* const a_scr = reinterpret_cast<bf16*>(base + lay.a_off);
  float* const cum_scr = reinterpret_cast<float*>(base + lay.cum_off);
  const cudaStream_t s = static_cast<cudaStream_t>(stream);

  if (max_seq_len > 0) {
    const dim3 prep_grid((unsigned)((max_seq_len + kC - 1) / kC), (unsigned)hv,
                         (unsigned)num_sequences);
    gdn_chunk_prep_kernel<<<prep_grid, kThreads, kPrepSmemBytes, s>>>(
        (const bf16*)q, (const bf16*)k, (const bf16*)v, g, beta, w_scr, u_scr, a_scr, cum_scr,
        cu_seqlens, hv, nq, nk, nv);
  }
  const int scan = velos_gdn_scan_sm90(q, k, beta, out, pool, w_scr, u_scr, a_scr, cum_scr,
                                       cu_seqlens, state_indices, num_sequences, hv, nq, nk,
                                       use_initial_state, stream);
  if (scan != 0) return scan;
  return (int)cudaGetLastError();
}
