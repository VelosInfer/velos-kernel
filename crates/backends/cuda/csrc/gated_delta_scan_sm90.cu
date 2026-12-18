// SM90 (WGMMA) scan stage of the chunk-parallel gated delta rule (the math is in
// `gated_delta_chunk.cu`; this is the state-dependent half). One CTA is one
// warpgroup owning 64 value rows of one (sequence, head) state, held in registers
// for the whole sequence. Per 64-token chunk it does
//   P = W S^T,  O0 = Q S^T,  U = U~ - P,  O = g O0 + A U,  S = g_C S + Uw^T K
// in the transposed orientation (value rows are the MMA's M), so the state and U
// are register A operands and only W, Q, A, K come from shared memory. The next
// chunk's operands are fetched with `cp.async` into the other stage while the
// current chunk computes. Requires sm_90a.
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

#include "common.cuh"

#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/numeric_types.h>

namespace gdn_sm90 {

using namespace cute;
using bf16 = cutlass::bfloat16_t;

constexpr int kC = 64;
constexpr int kK = 128;
constexpr int kV = 128;
constexpr int kVS = 64;
constexpr int kThreads = 128;
constexpr int kLdU = kVS + 4;  // f32 U~ staging row stride (tokens x value rows)
constexpr int kLdO = kVS + 8;  // bf16 output staging row stride

template <typename Layout>
CUTE_DEVICE auto acc_to_a_regs(Layout acc_layout) {
  auto l = logical_divide(get<0, 2>(acc_layout), Tile<_2>{});
  return make_layout(make_layout(get<0, 0>(acc_layout), get<0, 1>(acc_layout), get<0, 0>(l)),
                     get<1>(acc_layout), coalesce(make_layout(get<0, 1>(l), get<2>(acc_layout))));
}

// G1: R^T[64 v x 128] = S(bf16 regs) . [W;Q]^T, K = 128.
using Mma1 = decltype(make_tiled_mma(
    GMMA::rs_op_selector<bf16, bf16, float, Shape<_64, _128, _128>, GMMA::Major::K, GMMA::Major::K>(),
    Layout<Shape<_1, _1, _1>>{}));
// G2: O^T[64 v x 64 tok] += U^T(bf16 regs) . A^T, K = 64 (tokens j).
using Mma2 = decltype(make_tiled_mma(
    GMMA::rs_op_selector<bf16, bf16, float, Shape<_64, _64, _64>, GMMA::Major::K, GMMA::Major::K>(),
    Layout<Shape<_1, _1, _1>>{}));
// G3: S[64 v x 128 k] += Uw^T(bf16 regs) . K, K = 64 (tokens), B is [tok][k] (MN-major).
using Mma3 = decltype(make_tiled_mma(
    GMMA::rs_op_selector<bf16, bf16, float, Shape<_64, _128, _64>, GMMA::Major::K, GMMA::Major::MN>(),
    Layout<Shape<_1, _1, _1>>{}));

using SmemLayoutBq = decltype(tile_to_shape(GMMA::Layout_K_SW128_Atom<bf16>{}, Shape<_128, _128>{}));
using SmemLayoutA = decltype(tile_to_shape(GMMA::Layout_K_SW128_Atom<bf16>{}, Shape<_64, _64>{}));
using SmemLayoutK = decltype(tile_to_shape(GMMA::Layout_MN_SW128_Atom<bf16>{}, Shape<_128, _64>{}));

// One stage of operands (a chunk's W+Q, K, A, U~ and raw gates); two stages
// alternate so the next chunk's loads run during the current chunk's math.
constexpr size_t kOffBq = 0;
constexpr size_t kOffK = kOffBq + 128 * 128 * 2;
constexpr size_t kOffA = kOffK + 128 * 64 * 2;
constexpr size_t kOffU = kOffA + 64 * 64 * 2;
constexpr size_t kOffRawCum = kOffU + kC * kLdU * 4;
constexpr size_t kOffRawBeta = kOffRawCum + kC * 4;
constexpr size_t kStageBytes = (kOffRawBeta + kC * 4 + 1023) / 1024 * 1024;
constexpr size_t kOffO = 2 * kStageBytes;
constexpr size_t kOffGam = kOffO + kC * kLdO * 2;
constexpr size_t kOffUwf = kOffGam + kC * 4;
constexpr size_t kSmemBytes = kOffUwf + kC * 4;

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, int src_bytes) {
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async4(void* smem, const void* gmem, int src_bytes) {
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(s), "l"(gmem), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }

__global__ void __launch_bounds__(kThreads, 1)
gdn_scan_sm90_kernel(const bf16* __restrict__ q, const bf16* __restrict__ k,
                     const float* __restrict__ beta, bf16* __restrict__ out,
                     float* __restrict__ pool, const bf16* __restrict__ w_scr,
                     const float* __restrict__ u_scr, const bf16* __restrict__ a_scr,
                     const float* __restrict__ cum_scr, const int* __restrict__ cu_seqlens,
                     const int* __restrict__ state_indices, int hv, int nq, int nk,
                     int use_initial_state) {
  pdl_wait();
  extern __shared__ char smem_raw[];
  char* const smem = reinterpret_cast<char*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  bf16* const sO = reinterpret_cast<bf16*>(smem + kOffO);
  float* const gam = reinterpret_cast<float*>(smem + kOffGam);
  float* const uwf = reinterpret_cast<float*>(smem + kOffUwf);

  const int tid = threadIdx.x;
  constexpr int vblocks = kV / kVS;
  const int vb = blockIdx.x % vblocks;
  const int h = (blockIdx.x / vblocks) % hv;
  const int seq = blockIdx.x / (vblocks * hv);
  const int t0 = cu_seqlens[seq];
  const int t1 = cu_seqlens[seq + 1];
  const int qh = h / (hv / nq);
  const int kh = h / (hv / nk);
  // A negative slot is a padding sequence: it scans from zeros and keeps nothing.
  const int slot = state_indices[seq];
  const bool has_state = slot >= 0;
  float* const slab =
      has_state ? pool + ((size_t)slot * hv + h) * kV * kK + (size_t)vb * kVS * kK : nullptr;

  Mma1 mma1;
  Mma2 mma2;
  Mma3 mma3;
  auto thr1 = mma1.get_thread_slice(tid);
  auto thr2 = mma2.get_thread_slice(tid);
  auto thr3 = mma3.get_thread_slice(tid);
  Tensor cR = make_identity_tensor(Shape<_64, _128>{});
  Tensor tRc = thr1.partition_C(cR);
  Tensor tSrS = partition_fragment_C(mma3, Shape<_64, _128>{});
  auto accL64 = partition_fragment_C(mma2, Shape<_64, _64>{}).layout();
  CUTE_UNROLL
  for (int i = 0; i < size(tSrS); ++i) {
    const auto rc = tRc(i);
    tSrS(i) = (use_initial_state && has_state) ? slab[get<0>(rc) * kK + get<1>(rc)] : 0.0f;
  }

  // Specialize the steady-state copy for full chunks. Only the prologue and
  // the final partial chunk need per-row predicates and zero padding.
  auto issue_stage = [&](int c, int n, int buf, auto full) {
    // Same compact head-major order as the prep kernel. Use the actual
    // number of rows in the final chunk so adjacent sequences never overlap.
    const size_t head_row = (size_t)c * hv + static_cast<size_t>(h) * n;
    char* const st = smem + buf * kStageBytes;
    Tensor sBq = make_tensor(make_smem_ptr(reinterpret_cast<bf16*>(st + kOffBq)), SmemLayoutBq{});
    Tensor sK = make_tensor(make_smem_ptr(reinterpret_cast<bf16*>(st + kOffK)), SmemLayoutK{});
    Tensor sA = make_tensor(make_smem_ptr(reinterpret_cast<bf16*>(st + kOffA)), SmemLayoutA{});
    float* const sU = reinterpret_cast<float*>(st + kOffU);
    for (int i = tid; i < 128 * 16; i += kThreads) {
      const int r = i >> 4, c8 = i & 15;
      const bool is_w = r < kC;
      const int tok = is_w ? r : r - kC;
      const bool ok = decltype(full)::value || tok < n;
      const bf16* src = is_w ? (const bf16*)(w_scr + (head_row + tok) * kK + c8 * 8)
                             : (const bf16*)(q + ((size_t)(c + tok) * nq + qh) * kK + c8 * 8);
      cp_async16(&sBq(r, c8 * 8), ok ? (const void*)src : (const void*)q, ok ? 16 : 0);
    }
    for (int i = tid; i < kC * 16; i += kThreads) {
      const int tok = i >> 4, c8 = i & 15;
      const bool ok = decltype(full)::value || tok < n;
      cp_async16(&sK(c8 * 8, tok),
                 ok ? (const void*)(k + ((size_t)(c + tok) * nk + kh) * kK + c8 * 8) : (const void*)k,
                 ok ? 16 : 0);
    }
    for (int i = tid; i < kC * 8; i += kThreads) {
      const int tok = i >> 3, c8 = i & 7;
      const bool ok = decltype(full)::value || tok < n;
      cp_async16(&sA(tok, c8 * 8),
                 ok ? (const void*)(a_scr + (head_row + tok) * kC + c8 * 8) : (const void*)a_scr,
                 ok ? 16 : 0);
    }
    for (int i = tid; i < kC * 16; i += kThreads) {
      const int tok = i >> 4, c4 = i & 15;
      const bool ok = decltype(full)::value || tok < n;
      cp_async16(sU + tok * kLdU + c4 * 4,
                 ok ? (const void*)(u_scr + (head_row + tok) * kV + vb * kVS + c4 * 4)
                    : (const void*)u_scr,
                 ok ? 16 : 0);
    }
    if (tid < kC) {
      const bool ok = decltype(full)::value || tid < n;
      cp_async4(reinterpret_cast<float*>(st + kOffRawCum) + tid,
                ok ? (const void*)(cum_scr + head_row + tid) : (const void*)cum_scr, ok ? 4 : 0);
      cp_async4(reinterpret_cast<float*>(st + kOffRawBeta) + tid,
                ok ? (const void*)(beta + (size_t)(c + tid) * hv + h) : (const void*)beta, ok ? 4 : 0);
    }
  };

  if (t1 > t0) issue_stage(t0, (t1 - t0 < kC) ? (t1 - t0) : kC, 0, std::false_type{});
  cp_async_commit();
  int buf = 0;

  for (int c0 = t0; c0 < t1; c0 += kC) {
    const int n = (t1 - c0 < kC) ? (t1 - c0) : kC;
    char* const st = smem + buf * kStageBytes;
    Tensor sBq = make_tensor(make_smem_ptr(reinterpret_cast<bf16*>(st + kOffBq)), SmemLayoutBq{});
    Tensor sK = make_tensor(make_smem_ptr(reinterpret_cast<bf16*>(st + kOffK)), SmemLayoutK{});
    Tensor sA = make_tensor(make_smem_ptr(reinterpret_cast<bf16*>(st + kOffA)), SmemLayoutA{});
    const float* const sU = reinterpret_cast<const float*>(st + kOffU);

    cp_async_wait_all();
    cutlass::arch::fence_view_async_shared();
    __syncthreads();
    if (t1 - c0 >= 2 * kC) issue_stage(c0 + kC, kC, buf ^ 1, std::true_type{});
    else if (t1 - c0 > kC) issue_stage(c0 + kC, t1 - c0 - kC, buf ^ 1, std::false_type{});
    cp_async_commit();

    // G1: R^T = S . [W;Q]^T
    Tensor tSrS_bf = make_tensor_like<bf16>(tSrS);
    CUTE_UNROLL
    for (int i = 0; i < size(tSrS); ++i) tSrS_bf(i) = bf16(tSrS(i));
    Tensor tArS = make_tensor(tSrS_bf.data(), acc_to_a_regs(tSrS.layout()));
    Tensor tRrR = partition_fragment_C(mma1, Shape<_64, _128>{});
    Tensor tBrBq = thr1.partition_fragment_B(sBq);
    warpgroup_fence_operand(tRrR);
    warpgroup_arrive();
    mma1.accumulate_ = GMMA::ScaleOut::Zero;
    CUTE_UNROLL
    for (int kb = 0; kb < size<2>(tArS); ++kb) {
      cute::gemm(mma1, tArS(_, _, kb), tBrBq(_, _, kb), tRrR);
      mma1.accumulate_ = GMMA::ScaleOut::One;
    }
    warpgroup_commit_batch();
    // Decay factors are independent of G1. Compute them while WGMMA runs.
    if (tid < kC) {
      const float* const rcum = reinterpret_cast<const float*>(st + kOffRawCum);
      const float* const rbet = reinterpret_cast<const float*>(st + kOffRawBeta);
      const float last = rcum[n - 1];
      const float cv = (tid < n) ? rcum[tid] : last;
      gam[tid] = expf(cv);
      uwf[tid] = ((tid < n) ? rbet[tid] : 0.0f) * expf(last - cv);
    }
    __syncthreads();
    warpgroup_wait<0>();
    warpgroup_fence_operand(tRrR);

    // U^T = U~^T - P^T (registers 0..31); O0^T scaled by g (registers 32..63).
    Tensor tUb = make_tensor<bf16>(accL64);
    Tensor tUw = make_tensor<bf16>(accL64);
    CUTE_UNROLL
    for (int i = 0; i < 32; ++i) {
      const auto rc = tRc(i);
      const int v = get<0>(rc), tok = get<1>(rc);
      const float u = sU[tok * kLdU + v] - tRrR(i);
      tUb(i) = bf16(u);
      tUw(i) = bf16(u * uwf[tok]);
      tRrR(i + 32) *= gam[tok];
    }
    Tensor tUbA = make_tensor(tUb.data(), acc_to_a_regs(accL64));
    Tensor tUwA = make_tensor(tUw.data(), acc_to_a_regs(accL64));
    const float gamma_last = gam[kC - 1];
    CUTE_UNROLL
    for (int i = 0; i < size(tSrS); ++i) tSrS(i) *= gamma_last;

    // G2 updates O and G3 updates S. Commit them separately so the output
    // conversion and stores can overlap the independent state update.
    Tensor tOrO = make_tensor(tRrR.data() + 32, accL64);
    Tensor tBrA = thr2.partition_fragment_B(sA);
    Tensor tBrK = thr3.partition_fragment_B(sK);
    warpgroup_fence_operand(tOrO);
    warpgroup_fence_operand(tSrS);
    warpgroup_arrive();
    mma2.accumulate_ = GMMA::ScaleOut::One;
    mma3.accumulate_ = GMMA::ScaleOut::One;
    CUTE_UNROLL
    for (int kb = 0; kb < size<2>(tUbA); ++kb) {
      cute::gemm(mma2, tUbA(_, _, kb), tBrA(_, _, kb), tOrO);
    }
    warpgroup_commit_batch();
    CUTE_UNROLL
    for (int kb = 0; kb < size<2>(tUwA); ++kb) {
      cute::gemm(mma3, tUwA(_, _, kb), tBrK(_, _, kb), tSrS);
    }
    warpgroup_commit_batch();
    warpgroup_wait<1>();  // Only G3 may still be in flight.
    warpgroup_fence_operand(tOrO);

    CUTE_UNROLL
    for (int i = 0; i < 32; ++i) {
      const auto rc = tRc(i);
      sO[get<1>(rc) * kLdO + get<0>(rc)] = bf16(tOrO(i));
    }
    __syncthreads();
    for (int i = tid; i < n * 8; i += kThreads) {
      const int tok = i >> 3, c8 = i & 7;
      *reinterpret_cast<uint4*>(out + ((size_t)(c0 + tok) * hv + h) * kV + vb * kVS + c8 * 8) =
          *reinterpret_cast<const uint4*>(sO + tok * kLdO + c8 * 8);
    }
    warpgroup_wait<0>();
    warpgroup_fence_operand(tSrS);
    // The next iteration synchronizes the CTA before reusing sO.
    buf ^= 1;
  }

  CUTE_UNROLL
  for (int i = 0; i < size(tSrS); ++i) {
    const auto rc = tRc(i);
    if (has_state) slab[get<0>(rc) * kK + get<1>(rc)] = tSrS(i);
  }
}

}  // namespace gdn_sm90

extern "C" int velos_gdn_scan_sm90(const void* q, const void* k, const float* beta, void* out, float* pool,
                             const void* w_scr, const float* u_scr, const void* a_scr,
                             const float* cum_scr, const int* cu_seqlens, const int* state_indices,
                             int num_sequences, int hv, int nq, int nk, int use_initial_state,
                             void* stream) {
  using namespace gdn_sm90;
  using bf16 = cutlass::bfloat16_t;
  const size_t smem = kSmemBytes + 1024;
  static PerDeviceSmem scan_smem;
  const cudaError_t attr = scan_smem.ensure(gdn_sm90::gdn_scan_sm90_kernel, (int)smem);
  if (attr != cudaSuccess) return (int)attr;
  const dim3 grid((unsigned)((int64_t)num_sequences * hv * (kV / kVS)));
  gdn_sm90::gdn_scan_sm90_kernel<<<grid, kThreads, smem, (cudaStream_t)stream>>>(
      (const bf16*)q, (const bf16*)k, beta, (bf16*)out, pool, (const bf16*)w_scr, u_scr,
      (const bf16*)a_scr, cum_scr, cu_seqlens, state_indices, hv, nq, nk, use_initial_state);
  return (int)cudaGetLastError();
}
