// Mixture-of-experts routing kernels (`hal_api::ops::moe`): the slot
// permutation with its activation gather, and the unpermute. In what they
// compute they follow vLLM's (v0.27.1) `moe_permute` / `deepgemm_moe_permute`
// and `moe_unpermute` plus its shared-expert add; the router top-k is vLLM's
// own kernel (`vllm_topk_softmax.cu`) and the 16-bit expert GEMM its CUTLASS
// grouped GEMM (`cutlass_moe.cu`). Nothing here reads routing data back to the
// host, and the launch sequence depends only on the batch shape.
//
// Plain C ABI like the other velos kernels: byte-typed pointers, a dtype code
// (common.cuh: 0 = f32, 1 = f16, 2 = bf16), a `cudaError_t`-as-int return, and
// two negative sentinels for what the Rust side has not already ruled out:
// `kErrUnknownDtype` (-1) and `kErrUnsupported` (-2, an expert count or top-k
// past what the kernels hold). Every index read from device memory (expert
// ids, offsets, rows) is range-checked where it is used, so a bad routing table
// cannot address memory outside the operands.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "common.cuh"

namespace {

constexpr unsigned kFull = 0xffffffffu;
constexpr int kErrUnsupported = -2;
/// Top-k bound of the unpermute's per-token row table.
constexpr int kMaxTopk = kLanes;
/// Shared memory a kernel here may use without the per-function opt-in.
constexpr int kSmemLimit = 48 * 1024;

/// Exclusive prefix sum of `v` across the block (`blockDim.x` a multiple of 32,
/// at most 1024), `part` 32 ints of shared scratch. The block total is left in
/// `part[warps - 1]`. Every thread must call it: it synchronizes the block.
__device__ __forceinline__ int block_exclusive_scan(int v, int* part) {
  const int lane = threadIdx.x % kLanes, w = threadIdx.x / kLanes;
  const int warps = blockDim.x / kLanes;
  int incl = v;
#pragma unroll
  for (int off = 1; off < kLanes; off <<= 1) {
    const int x = __shfl_up_sync(kFull, incl, off);
    if (lane >= off) incl += x;
  }
  if (lane == kLanes - 1) part[w] = incl;
  __syncthreads();
  if (w == 0) {
    int x = lane < warps ? part[lane] : 0;
#pragma unroll
    for (int off = 1; off < kLanes; off <<= 1) {
      const int y = __shfl_up_sync(kFull, x, off);
      if (lane >= off) x += y;
    }
    if (lane < warps) part[lane] = x;
  }
  __syncthreads();
  return incl - v + (w > 0 ? part[w - 1] : 0);
}

/// Calls `f` with a null pointer of the storage type `dtype` names, or reports
/// `kErrUnknownDtype`.
template <typename F>
int by_dtype(int dtype, F&& f) {
  switch (dtype) {
    case kDtypeF32:
      return f(static_cast<float*>(nullptr));
    case kDtypeF16:
      return f(static_cast<__half*>(nullptr));
    case kDtypeBf16:
      return f(static_cast<__nv_bfloat16*>(nullptr));
    default:
      return kErrUnknownDtype;
  }
}

// ── slot permutation ────────────────────────────────────────────────────────

constexpr int kMaxWarps = 32;

// The expert slot `s` goes to, or -1 when it is dropped: an id outside
// `[0, experts)` or a token whose `mask` entry (may be null) is negative.
__device__ __forceinline__ int routed_expert(const int* __restrict__ ids, const int* __restrict__ mask,
                                             int s, int k, int experts) {
  const int e = ids[s];
  return e >= 0 && e < experts && (mask == nullptr || mask[s / k] >= 0) ? e : -1;
}

// A stable counting sort in one block. Warp `w` owns a contiguous segment of the
// slots and counts them per expert into `cur[w][e]`; the counts become cursors
// (the expert's segment start plus the counts of the warps before `w`), and each
// warp then walks its segment in order, ranking same-expert lanes with
// `__match_any_sync` so the rows of one expert keep slot order. Segment starts
// are the exclusive scan of the counts rounded up to `align` (vLLM's
// `moe_align_block_size` padding). All `rows` rows start as padding (`-1`) and
// the slots claim theirs; out-of-range ids get slot row -1.
__global__ void permute_kernel(const int* __restrict__ ids, const int* __restrict__ mask, int* __restrict__ offsets,
                               int* __restrict__ row_tokens, int* __restrict__ row_experts,
                               int* __restrict__ slot_rows, int slots, int k, int experts,
                               int align, int rows) {
  pdl_wait();
  extern __shared__ int smem[];
  const int warps = blockDim.x / kLanes;
  int* cur = smem;                     // [warps][experts]
  int* base = cur + warps * experts;   // [experts]: totals, then segment starts
  int* part = base + experts;          // [kMaxWarps] scan scratch
  const int tid = threadIdx.x, lane = tid % kLanes, w = tid / kLanes;
  for (int i = tid; i < warps * experts; i += blockDim.x) cur[i] = 0;
  for (int r = tid; r < rows; r += blockDim.x) {
    row_tokens[r] = -1;
    if (row_experts) row_experts[r] = -1;
  }
  __syncthreads();
  const int seg = (slots + warps - 1) / warps;
  const int lo = min(w * seg, slots), hi = min(lo + seg, slots);
  for (int s = lo + lane; s < hi; s += kLanes) {
    const int e = routed_expert(ids, mask, s, k, experts);
    if (e >= 0) atomicAdd(&cur[w * experts + e], 1);
  }
  __syncthreads();
  for (int e = tid; e < experts; e += blockDim.x) {
    int run = 0;
    for (int i = 0; i < warps; ++i) {
      const int c = cur[i * experts + e];
      cur[i * experts + e] = run;
      run += c;
    }
    base[e] = run;
  }
  __syncthreads();
  // Exclusive scan of the aligned per-expert totals: each thread sums a
  // contiguous run of experts, the runs are scanned across the block, then
  // spread back.
  const int per = (experts + blockDim.x - 1) / blockDim.x;
  const int e0 = min(tid * per, experts), e1 = min(e0 + per, experts);
  auto padded = [align](int c) { return (c + align - 1) / align * align; };
  int sum = 0;
  for (int e = e0; e < e1; ++e) sum += padded(base[e]);
  int at = block_exclusive_scan(sum, part);
  for (int e = e0; e < e1; ++e) {
    const int c = padded(base[e]);
    base[e] = offsets[e] = at;
    at += c;
  }
  if (tid == blockDim.x - 1) offsets[experts] = at;
  __syncthreads();
  for (int i = tid; i < warps * experts; i += blockDim.x) cur[i] += base[i % experts];
  __syncthreads();
  const unsigned below = (1u << lane) - 1u;
  for (int s0 = lo; s0 < hi; s0 += kLanes) {
    const int s = s0 + lane;
    const int e = s < hi ? routed_expert(ids, mask, s, k, experts) : -1;
    const bool ok = e >= 0;
    const unsigned peers = __match_any_sync(kFull, ok ? e : -1);
    if (ok) {
      const int row = cur[w * experts + e] + __popc(peers & below);
      row_tokens[row] = s / k;
      if (row_experts) row_experts[row] = e;
      slot_rows[s] = row;
    } else if (s < hi) {
      slot_rows[s] = -1;
    }
    __syncwarp();
    // The highest lane of each group advances its expert's cursor.
    if (ok && (peers >> lane) == 1u) cur[w * experts + e] += __popc(peers);
    __syncwarp();
  }
}

/// Warps for the permutation block: about 64 slots each, as many as the
/// per-warp cursors leave room for (0 when even one warp's do not fit).
int permute_warps(int slots, int experts) {
  const int fit = (kSmemLimit / static_cast<int>(sizeof(int)) - experts - kMaxWarps) / experts;
  if (fit < 1) return 0;
  return max(1, min(min(fit, kMaxWarps), (slots + 63) / 64));
}

// ── multi-block permutation ─────────────────────────────────────────────────
//
// The one-block sort above leaves all but one SM idle, and its dependent global
// loads make a 6000-token batch take ~120 us. From `kPermuteMinSlots` slots on
// (where three launches start to pay off) the same stable sort runs as three
// launches over `blocks` contiguous slot chunks: count (per-chunk expert
// histograms into the workspace), scan (per-expert prefix over chunks, then the
// aligned scan over experts), fill (each chunk ranks its slots from its cursors,
// as one block of the kernel above would). Same output, ~16 us at 8192 tokens.

constexpr int kPermuteMinSlots = 2048;
constexpr int kPermuteChunk = 512;      // slots per block
constexpr int kPermuteMaxBlocks = 128;
constexpr int kPermuteThreads = 256;
constexpr int kPermuteMaxExperts = 1024;

int permute_blocks(int slots, int experts) {
  if (slots < kPermuteMinSlots || experts > kPermuteMaxExperts) return 0;
  return min((slots + kPermuteChunk - 1) / kPermuteChunk, kPermuteMaxBlocks);
}

__global__ void permute_count_kernel(const int* __restrict__ ids, const int* __restrict__ mask,
                                     int* __restrict__ hist, int* __restrict__ row_tokens,
                                     int* __restrict__ row_experts, int slots, int k, int experts,
                                     int rows, int chunk) {
  pdl_wait();
  extern __shared__ int mine[];  // [experts]
  const int tid = threadIdx.x;
  for (int e = tid; e < experts; e += blockDim.x) mine[e] = 0;
  for (int r = blockIdx.x * blockDim.x + tid; r < rows; r += gridDim.x * blockDim.x) {
    row_tokens[r] = -1;
    if (row_experts) row_experts[r] = -1;
  }
  __syncthreads();
  const int lo = min(blockIdx.x * chunk, slots), hi = min(lo + chunk, slots);
  for (int s = lo + tid; s < hi; s += blockDim.x) {
    const int e = routed_expert(ids, mask, s, k, experts);
    if (e >= 0) atomicAdd(&mine[e], 1);
  }
  __syncthreads();
  for (int e = tid; e < experts; e += blockDim.x) hist[blockIdx.x * experts + e] = mine[e];
}

// One block. `hist[b][e]` becomes the row where chunk `b`'s first slot of expert
// `e` goes.
__global__ void permute_scan_kernel(int* __restrict__ hist, int* __restrict__ offsets, int blocks,
                                    int experts, int align) {
  pdl_wait();
  extern __shared__ int smem[];
  int* base = smem;             // [experts]: totals, then segment starts
  int* part = base + experts;   // [kLanes] scan scratch
  const int tid = threadIdx.x;
  for (int e = tid; e < experts; e += blockDim.x) {
    int sum = 0;
#pragma unroll 8
    for (int b = 0; b < blocks; ++b) sum += hist[b * experts + e];
    base[e] = sum;
  }
  __syncthreads();
  const int per = (experts + blockDim.x - 1) / blockDim.x;
  const int e0 = min(tid * per, experts), e1 = min(e0 + per, experts);
  auto padded = [align](int c) { return (c + align - 1) / align * align; };
  int sum = 0;
  for (int e = e0; e < e1; ++e) sum += padded(base[e]);
  int at = block_exclusive_scan(sum, part);
  for (int e = e0; e < e1; ++e) {
    const int c = padded(base[e]);
    base[e] = offsets[e] = at;
    at += c;
  }
  if (tid == blockDim.x - 1) offsets[experts] = at;
  __syncthreads();
  for (int e = tid; e < experts; e += blockDim.x) {
    int run = base[e];
#pragma unroll 8
    for (int b = 0; b < blocks; ++b) {
      const int c = hist[b * experts + e];
      hist[b * experts + e] = run;
      run += c;
    }
  }
}

__global__ void permute_fill_kernel(const int* __restrict__ ids, const int* __restrict__ mask,
                                    const int* __restrict__ cursors,
                                    int* __restrict__ row_tokens, int* __restrict__ row_experts,
                                    int* __restrict__ slot_rows, int slots, int k, int experts,
                                    int chunk) {
  pdl_wait();
  extern __shared__ int cur[];  // [warps][experts]
  const int warps = blockDim.x / kLanes;
  const int tid = threadIdx.x, lane = tid % kLanes, w = tid / kLanes;
  for (int i = tid; i < warps * experts; i += blockDim.x) cur[i] = 0;
  __syncthreads();
  const int lo = min(blockIdx.x * chunk, slots), hi = min(lo + chunk, slots);
  const int seg = (hi - lo + warps - 1) / warps;
  const int wlo = min(lo + w * seg, hi), whi = min(wlo + seg, hi);
  for (int s = wlo + lane; s < whi; s += kLanes) {
    const int e = routed_expert(ids, mask, s, k, experts);
    if (e >= 0) atomicAdd(&cur[w * experts + e], 1);
  }
  __syncthreads();
  for (int e = tid; e < experts; e += blockDim.x) {
    int run = cursors[blockIdx.x * experts + e];
    for (int i = 0; i < warps; ++i) {
      const int c = cur[i * experts + e];
      cur[i * experts + e] = run;
      run += c;
    }
  }
  __syncthreads();
  const unsigned below = (1u << lane) - 1u;
  for (int s0 = wlo; s0 < whi; s0 += kLanes) {
    const int s = s0 + lane;
    const int e = s < whi ? routed_expert(ids, mask, s, k, experts) : -1;
    const bool ok = e >= 0;
    const unsigned peers = __match_any_sync(kFull, ok ? e : -1);
    if (ok) {
      const int row = cur[w * experts + e] + __popc(peers & below);
      row_tokens[row] = s / k;
      if (row_experts) row_experts[row] = e;
      slot_rows[s] = row;
    } else if (s < whi) {
      slot_rows[s] = -1;
    }
    __syncwarp();
    if (ok && (peers >> lane) == 1u) cur[w * experts + e] += __popc(peers);
    __syncwarp();
  }
}

/// Workspace bytes of the multi-block permutation (0 on the one-block path).
size_t permute_workspace_bytes(int slots, int experts) {
  return static_cast<size_t>(permute_blocks(slots, experts)) * experts * sizeof(int);
}
// ── fused small permutation + gather ────────────────────────────────────────
//
// A decode batch has a few dozen slots. The one-block sort above walks them in a
// chain of dependent global-memory phases (about 5 us for 8 slots on an H20) and
// the gather is a second launch behind it, which on the critical path of every
// MoE layer costs more than the arithmetic it does. Up to `kFusedMaxSlots` slots
// one block does both: ids and counts live in shared memory, a slot's row is its
// expert's first row plus the number of earlier slots of that expert (the same
// stable order as above, so the result is identical), and the gather copies from
// the rows just assigned without leaving the block. Tight layout only
// (`align == 1`, no padding between experts) and 16-byte rows. The limit is
// where one block's gather stops beating the multi-block one it replaces: about
// 3 us against 5.4 us for 8 rows (one token), level at 4 tokens' 32 rows, behind
// from 64 rows on.

constexpr int kFusedMaxSlots = 32;
constexpr int kFusedMaxRows = 32;
constexpr int kFusedMaxExperts = 1024;
constexpr int kFusedThreads = 256;

__global__ void __launch_bounds__(kFusedThreads)
    permute_gather_small_kernel(const int* __restrict__ ids, const int* __restrict__ mask,
                                int* __restrict__ offsets,
                                int* __restrict__ row_tokens, int* __restrict__ row_experts,
                                int* __restrict__ slot_rows, const uint4* __restrict__ x,
                                uint4* __restrict__ out, int slots, int k, int experts, int rows,
                                int tokens, int width) {
  pdl_wait();
  extern __shared__ int smem[];
  int* cnt = smem;                      // [experts]: counts, then each expert's first row
  int* part = cnt + experts;            // [kMaxWarps] scan scratch
  int* sid = part + kMaxWarps;          // [slots]: the slot's expert, -1 when dropped
  int* rtok = sid + kFusedMaxSlots;     // [rows]: the row's token, -1 for padding
  const int tid = threadIdx.x;
  for (int e = tid; e < experts; e += blockDim.x) cnt[e] = 0;
  for (int r = tid; r < rows; r += blockDim.x) {
    rtok[r] = -1;
    row_tokens[r] = -1;
    if (row_experts) row_experts[r] = -1;
  }
  for (int s = tid; s < slots; s += blockDim.x) {
    sid[s] = routed_expert(ids, mask, s, k, experts);
  }
  __syncthreads();
  for (int s = tid; s < slots; s += blockDim.x) {
    if (sid[s] >= 0) atomicAdd(&cnt[sid[s]], 1);
  }
  __syncthreads();
  // First row of each expert: the exclusive scan of the counts, each thread
  // owning a run of experts (as in `permute_kernel`).
  const int per = (experts + blockDim.x - 1) / blockDim.x;
  const int e0 = min(tid * per, experts), e1 = min(e0 + per, experts);
  int sum = 0;
  for (int e = e0; e < e1; ++e) sum += cnt[e];
  int at = block_exclusive_scan(sum, part);
  for (int e = e0; e < e1; ++e) {
    const int c = cnt[e];
    cnt[e] = offsets[e] = at;
    at += c;
  }
  if (tid == blockDim.x - 1) offsets[experts] = at;
  __syncthreads();
  for (int s = tid; s < slots; s += blockDim.x) {
    const int e = sid[s];
    int row = -1;
    if (e >= 0) {
      int before = 0;
      for (int j = 0; j < s; ++j) before += sid[j] == e;
      row = cnt[e] + before;
      rtok[row] = s / k;
      row_tokens[row] = s / k;
      if (row_experts) row_experts[row] = e;
    }
    slot_rows[s] = row;
  }
  __syncthreads();
  // One column of 16-byte chunks per thread, walking the rows: the loads of eight
  // rows are issued before their stores, so their latencies overlap.
  for (int c = tid; c < width; c += blockDim.x) {
#pragma unroll 8
    for (int r = 0; r < rows; ++r) {
      const int t = rtok[r];
      out[static_cast<size_t>(r) * width + c] =
          t >= 0 && t < tokens ? x[static_cast<size_t>(t) * width + c] : make_uint4(0, 0, 0, 0);
    }
  }
}

// ── activation gather ───────────────────────────────────────────────────────

constexpr int kGatherWarps = 8;  // rows per block

// `out[r] = x[row_tokens[r]]`, a zero row where the token is out of range: one
// warp per row, `V`-wide chunks (16 bytes when the rows allow it).
template <typename V>
__global__ void gather_kernel(const V* __restrict__ x, const int* __restrict__ row_tokens,
                              V* __restrict__ out, int rows, int tokens, int width) {
  pdl_wait();
  const int r = blockIdx.x * kGatherWarps + threadIdx.x / kLanes;
  const int lane = threadIdx.x % kLanes;
  if (r >= rows) return;
  const int t = row_tokens[r];
  V* dst = out + static_cast<size_t>(r) * width;
  if (t >= 0 && t < tokens) {
    const V* src = x + static_cast<size_t>(t) * width;
    for (int c = lane; c < width; c += kLanes) dst[c] = src[c];
  } else {
    for (int c = lane; c < width; c += kLanes) dst[c] = V{};
  }
}

// ── unpermute ───────────────────────────────────────────────────────────────

// 128 threads and eight resident blocks per SM: the kernel is bound by how many
// 16-byte row loads are in flight, and a small block with a register cap keeps
// the most of them there. Measured on H20 at 6000 tokens, top-8, hidden 2048
// (197 MB of expert rows read): 237 us with 256 threads and 91 registers, 75 us
// with this.
constexpr int kUnpermuteThreads = 128;
/// Batches up to this many tokens take the decode variant (`kSmall`).
constexpr int kUnpermuteSmallTokens = 64;

template <typename T, int N>
struct alignas(16) Vec {
  T v[N];
};

/// Rounds an f32 through the storage type, as a PyTorch op on `T` tensors does.
template <typename T>
__device__ __forceinline__ float round_to(float v) {
  return Conv<T>::to(Conv<T>::from(v));
}

/// One output value: the routed sum rounded to `T`, then vLLM's shared-expert
/// roundings (`round(g · shared)` with a gate, then `round(routed + shared)`).
template <typename T>
__device__ __forceinline__ T finish(float routed, const T* shared, size_t at, bool gated, float g) {
  if (!shared) return Conv<T>::from(routed);
  float s = Conv<T>::to(shared[at]);
  if (gated) s = round_to<T>(g * s);
  return Conv<T>::from(round_to<T>(routed) + s);
}

/// `finish` for a shared-expert value that is already loaded.
template <typename T>
__device__ __forceinline__ T finish_loaded(float routed, bool has_shared, T shared, bool gated, float g) {
  if (!has_shared) return Conv<T>::from(routed);
  float s = Conv<T>::to(shared);
  if (gated) s = round_to<T>(g * s);
  return Conv<T>::from(round_to<T>(routed) + s);
}

// One block per token: `r = Σⱼ w[j]·y[row[j]]` over `hidden`, fused
// multiply-adds in f32 over `j` in order (vLLM's `finalizeMoeRoutingKernel`),
// then `finish`. `vec` (16-byte aligned rows, `hidden` a multiple of the vector)
// moves 16 bytes per thread per row.
//
// `kSmall` is the decode variant, launched with a second grid dimension that
// splits `hidden` over blocks so each thread owns one vector: the shared-expert
// and residual vectors, which do not depend on the routing, are loaded before
// the expert rows, and the register cap that keeps many row loads in flight at
// prefill sizes is relaxed. Same arithmetic, same roundings.
template <typename T, bool kSmall>
__global__ void __launch_bounds__(kUnpermuteThreads, kSmall ? 2 : 8)
unpermute_kernel(const T* __restrict__ y, const float* __restrict__ w,
                                 const int* __restrict__ slot_rows, const T* __restrict__ shared,
                                 const T* __restrict__ gate, const T* __restrict__ residual,
                                 T* __restrict__ out, int k, int hidden, int rows, int vec) {
  pdl_wait();
  constexpr int N = 16 / sizeof(T);
  __shared__ int row[kMaxTopk];
  __shared__ float wt[kMaxTopk];
  __shared__ float g;
  const int t = blockIdx.x;
  // Entries past `k`, and dropped slots, get row -1 and weight 0, so the loops
  // below can run over whole batches of rows without a per-row bound.
  if (threadIdx.x < kMaxTopk) {
    const bool in = threadIdx.x < k;
    const int r = in ? slot_rows[static_cast<size_t>(t) * k + threadIdx.x] : -1;
    const bool ok = r >= 0 && r < rows;
    row[threadIdx.x] = ok ? r : -1;
    wt[threadIdx.x] = ok ? w[static_cast<size_t>(t) * k + threadIdx.x] : 0.f;
  }
  // vLLM's `sigmoid(gate)` on a `T` tensor: evaluated in f32, stored as `T`.
  if (threadIdx.x == 0) g = gate ? round_to<T>(1.f / (1.f + expf(-Conv<T>::to(gate[t])))) : 1.f;
  __syncthreads();
  const size_t base = static_cast<size_t>(t) * hidden;
  const bool gated = gate != nullptr;
  if (vec) {
    constexpr int kBatch = 8;  // expert rows in flight per thread
    for (int c = blockIdx.y * blockDim.x + threadIdx.x; c < hidden / N; c += gridDim.y * blockDim.x) {
      Vec<T, N> sh{}, res{};
      if constexpr (kSmall) {
        if (shared) sh = *reinterpret_cast<const Vec<T, N>*>(shared + base + c * N);
        if (residual) res = *reinterpret_cast<const Vec<T, N>*>(residual + base + c * N);
      }
      float acc[N];
#pragma unroll
      for (int i = 0; i < N; ++i) acc[i] = 0.f;
      // Rows are loaded `kBatch` at a time before any is summed, so their
      // latencies overlap; the sum still runs over `j` in order. A dropped or
      // missing slot loads nothing, is summed as zero with weight zero, and so
      // leaves the accumulator as it was.
      for (int j0 = 0; j0 < k; j0 += kBatch) {
        Vec<T, N> x[kBatch];
#pragma unroll
        for (int j = 0; j < kBatch; ++j) {
          x[j] = Vec<T, N>{};
          if (row[j0 + j] >= 0) {  // uniform across the block
            x[j] = *reinterpret_cast<const Vec<T, N>*>(y + static_cast<size_t>(row[j0 + j]) * hidden + c * N);
          }
        }
#pragma unroll
        for (int j = 0; j < kBatch; ++j) {
#pragma unroll
          for (int i = 0; i < N; ++i) acc[i] = fmaf(wt[j0 + j], Conv<T>::to(x[j].v[i]), acc[i]);
        }
      }
      Vec<T, N> o;
#pragma unroll
      for (int i = 0; i < N; ++i) {
        if constexpr (kSmall) {
          o.v[i] = finish_loaded<T>(acc[i], shared != nullptr, sh.v[i], gated, g);
        } else {
          o.v[i] = finish<T>(acc[i], shared, base + c * N + i, gated, g);
        }
      }
      if (residual) {
        Vec<T, N> r = res;
        if constexpr (!kSmall) r = *reinterpret_cast<const Vec<T, N>*>(residual + base + c * N);
#pragma unroll
        for (int i = 0; i < N; ++i) o.v[i] = Conv<T>::from(Conv<T>::to(r.v[i]) + Conv<T>::to(o.v[i]));
      }
      *reinterpret_cast<Vec<T, N>*>(out + base + c * N) = o;
    }
  } else {
    for (int h = threadIdx.x; h < hidden; h += blockDim.x) {
      float acc = 0.f;
      for (int j = 0; j < k; ++j) {
        if (row[j] >= 0) acc = fmaf(wt[j], Conv<T>::to(y[static_cast<size_t>(row[j]) * hidden + h]), acc);
      }
      T v = finish<T>(acc, shared, base + h, gated, g);
      if (residual) v = Conv<T>::from(Conv<T>::to(residual[base + h]) + Conv<T>::to(v));
      out[base + h] = v;
    }
  }
}

}  // namespace

// ── C ABI ───────────────────────────────────────────────────────────────────
//
// The Rust wrappers (`src/ffi/velos_kernels.rs`) have validated every operand
// against the `hal_api::ops::moe` contract; what is left to check here is what
// only the kernels know: their size limits.

// `row_experts` and `token_mask` may be null; a negative `token_mask[t]` drops
// all of token `t`'s slots. `rows` (>= the layout's capacity) bounds every row
// index the sort can produce. `workspace` holds at least
// `velos_moe_permute_workspace_size` bytes.
extern "C" size_t velos_moe_permute_workspace_size(int tokens, int k, int experts) {
  return permute_workspace_bytes(tokens * k, experts);
}

extern "C" int velos_moe_permute(const int* ids, const int* token_mask, int* offsets, int* row_tokens,
                                 int* row_experts,
                                 int* slot_rows, int tokens, int k, int experts, int align, int rows,
                                 void* workspace, size_t workspace_bytes, void* stream) {
  const int slots = tokens * k;
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (experts < 1 || align < 1) return kErrUnsupported;
  if (const int blocks = permute_blocks(slots, experts)) {
    if (workspace_bytes < permute_workspace_bytes(slots, experts)) return kErrUnsupported;
    int* hist = static_cast<int*>(workspace);
    const int chunk = (slots + blocks - 1) / blocks;
    const size_t mine = static_cast<size_t>(experts) * sizeof(int);
    permute_count_kernel<<<blocks, kPermuteThreads, mine, s>>>(
        ids, token_mask, hist, row_tokens, row_experts, slots, k, experts, rows, chunk);
    permute_scan_kernel<<<1, kPermuteThreads, mine + kLanes * sizeof(int), s>>>(hist, offsets, blocks,
                                                                                experts, align);
    permute_fill_kernel<<<blocks, kPermuteThreads, (kPermuteThreads / kLanes) * mine, s>>>(
        ids, token_mask, hist, row_tokens, row_experts, slot_rows, slots, k, experts, chunk);
    return static_cast<int>(cudaGetLastError());
  }
  const int warps = permute_warps(slots, experts);
  if (warps == 0) return kErrUnsupported;
  const size_t smem = (static_cast<size_t>(warps) * experts + experts + kMaxWarps) * sizeof(int);
  // Runs even for an empty batch: the offsets are still written (all zero).
  permute_kernel<<<1, warps * kLanes, smem, s>>>(ids, token_mask, offsets, row_tokens, row_experts,
                                                 slot_rows, slots, k, experts, align, rows);
  return static_cast<int>(cudaGetLastError());
}

// `vec` selects 16-byte chunks (16-byte aligned bases, `row_bytes` a multiple of
// 16), decided by the caller.
extern "C" int velos_moe_gather(const void* x, const int* row_tokens, void* out, int rows, int tokens,
                                size_t row_bytes, int vec, void* stream) {
  if (rows == 0 || row_bytes == 0) return 0;
  const unsigned blocks = static_cast<unsigned>((rows + kGatherWarps - 1) / kGatherWarps);
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (vec) {
    gather_kernel<uint4><<<blocks, kGatherWarps * kLanes, 0, s>>>(
        static_cast<const uint4*>(x), row_tokens, static_cast<uint4*>(out), rows, tokens,
        static_cast<int>(row_bytes / sizeof(uint4)));
  } else {
    gather_kernel<unsigned char><<<blocks, kGatherWarps * kLanes, 0, s>>>(
        static_cast<const unsigned char*>(x), row_tokens, static_cast<unsigned char*>(out), rows, tokens,
        static_cast<int>(row_bytes));
  }
  return static_cast<int>(cudaGetLastError());
}

// The permutation and the gather of a small batch in one launch (see
// `permute_gather_small_kernel`): the same outputs as `velos_moe_permute` with
// `align == 1` followed by `velos_moe_gather`. `x` and `out` are 16-byte aligned
// and `row_bytes` a multiple of 16, decided by the caller; `row_experts` may be
// null. `kErrUnsupported` past the sizes the block holds.
extern "C" int velos_moe_permute_gather_small(const int* ids, const int* token_mask, int* offsets,
                                              int* row_tokens, int* row_experts, int* slot_rows, const void* x,
                                              void* out, int tokens, int k, int experts, int rows,
                                              size_t row_bytes, void* stream) {
  const int slots = tokens * k;
  if (slots < 1 || slots > kFusedMaxSlots || experts < 1 || experts > kFusedMaxExperts ||
      rows < slots || rows > kFusedMaxRows || row_bytes == 0 || row_bytes % sizeof(uint4) != 0) {
    return kErrUnsupported;
  }
  const size_t smem = (static_cast<size_t>(experts) + kMaxWarps + kFusedMaxSlots + kFusedMaxRows) * sizeof(int);
  permute_gather_small_kernel<<<1, kFusedThreads, smem, static_cast<cudaStream_t>(stream)>>>(
      ids, token_mask, offsets, row_tokens, row_experts, slot_rows, static_cast<const uint4*>(x),
      static_cast<uint4*>(out), slots, k, experts, rows, tokens,
      static_cast<int>(row_bytes / sizeof(uint4)));
  return static_cast<int>(cudaGetLastError());
}

// `shared` / `gate` / `residual` may be null. `vec` selects the 16-byte path (aligned rows,
// `hidden` a multiple of 16 bytes), decided by the caller.
extern "C" int velos_moe_unpermute(const void* expert_out, const float* weights, const int* slot_rows,
                                   const void* shared, const void* gate, const void* residual, void* out,
                                   int tokens, int k,
                                   int hidden, int rows, int vec, int dtype, void* stream) {
  if (k < 1 || k > kMaxTopk) return kErrUnsupported;
  if (tokens == 0 || hidden == 0) return 0;
  return by_dtype(dtype, [&](auto* tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    const auto s = static_cast<cudaStream_t>(stream);
    if (vec && tokens <= kUnpermuteSmallTokens) {
      // Decode-sized batch: one vector per thread, `hidden` split over blocks.
      constexpr int N = 16 / sizeof(T);
      const unsigned splits = static_cast<unsigned>((hidden / N + kUnpermuteThreads - 1) / kUnpermuteThreads);
      unpermute_kernel<T, true><<<dim3(static_cast<unsigned>(tokens), splits), kUnpermuteThreads, 0, s>>>(
          static_cast<const T*>(expert_out), weights, slot_rows, static_cast<const T*>(shared),
          static_cast<const T*>(gate), static_cast<const T*>(residual), static_cast<T*>(out), k, hidden,
          rows, vec);
    } else {
      unpermute_kernel<T, false><<<static_cast<unsigned>(tokens), kUnpermuteThreads, 0, s>>>(
          static_cast<const T*>(expert_out), weights, slot_rows, static_cast<const T*>(shared),
          static_cast<const T*>(gate), static_cast<const T*>(residual), static_cast<T*>(out), k, hidden,
          rows, vec);
    }
    return static_cast<int>(cudaGetLastError());
  });
}
