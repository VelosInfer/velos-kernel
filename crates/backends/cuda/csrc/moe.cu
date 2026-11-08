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

// A stable counting sort in one block. Warp `w` owns a contiguous segment of the
// slots and counts them per expert into `cur[w][e]`; the counts become cursors
// (the expert's segment start plus the counts of the warps before `w`), and each
// warp then walks its segment in order, ranking same-expert lanes with
// `__match_any_sync` so the rows of one expert keep slot order. Segment starts
// are the exclusive scan of the counts rounded up to `align` (vLLM's
// `moe_align_block_size` padding). All `rows` rows start as padding (`-1`) and
// the slots claim theirs; out-of-range ids get slot row -1.
__global__ void permute_kernel(const int* __restrict__ ids, int* __restrict__ offsets,
                               int* __restrict__ row_tokens, int* __restrict__ row_experts,
                               int* __restrict__ slot_rows, int slots, int k, int experts,
                               int align, int rows) {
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
    const int e = ids[s];
    if (e >= 0 && e < experts) atomicAdd(&cur[w * experts + e], 1);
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
    const int e = s < hi ? ids[s] : -1;
    const bool ok = e >= 0 && e < experts;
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
// ── activation gather ───────────────────────────────────────────────────────

constexpr int kGatherWarps = 8;  // rows per block

// `out[r] = x[row_tokens[r]]`, a zero row where the token is out of range: one
// warp per row, `V`-wide chunks (16 bytes when the rows allow it).
template <typename V>
__global__ void gather_kernel(const V* __restrict__ x, const int* __restrict__ row_tokens,
                              V* __restrict__ out, int rows, int tokens, int width) {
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

constexpr int kUnpermuteThreads = 256;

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

// One block per token: `r = Σⱼ w[j]·y[row[j]]` over `hidden`, fused
// multiply-adds in f32 over `j` in order (vLLM's `finalizeMoeRoutingKernel`),
// then `finish`. `vec` (16-byte aligned rows, `hidden` a multiple of the vector)
// moves 16 bytes per thread per row.
template <typename T>
__global__ void unpermute_kernel(const T* __restrict__ y, const float* __restrict__ w,
                                 const int* __restrict__ slot_rows, const T* __restrict__ shared,
                                 const T* __restrict__ gate, T* __restrict__ out, int k, int hidden,
                                 int rows, int vec) {
  constexpr int N = 16 / sizeof(T);
  __shared__ int row[kMaxTopk];
  __shared__ float wt[kMaxTopk];
  __shared__ float g;
  const int t = blockIdx.x;
  if (threadIdx.x < k) {
    const int r = slot_rows[static_cast<size_t>(t) * k + threadIdx.x];
    row[threadIdx.x] = r >= 0 && r < rows ? r : -1;
    wt[threadIdx.x] = w[static_cast<size_t>(t) * k + threadIdx.x];
  }
  // vLLM's `sigmoid(gate)` on a `T` tensor: evaluated in f32, stored as `T`.
  if (threadIdx.x == 0) g = gate ? round_to<T>(1.f / (1.f + expf(-Conv<T>::to(gate[t])))) : 1.f;
  __syncthreads();
  const size_t base = static_cast<size_t>(t) * hidden;
  const bool gated = gate != nullptr;
  if (vec) {
    constexpr int kBatch = 8;  // expert rows in flight per thread
    for (int c = threadIdx.x; c < hidden / N; c += blockDim.x) {
      float acc[N];
#pragma unroll
      for (int i = 0; i < N; ++i) acc[i] = 0.f;
      // Rows are loaded `kBatch` at a time before any is summed, so their
      // latencies overlap; the sum still runs over `j` in order.
      for (int j0 = 0; j0 < k; j0 += kBatch) {
        Vec<T, N> x[kBatch];
#pragma unroll
        for (int j = 0; j < kBatch; ++j) {
          if (j0 + j < k && row[j0 + j] >= 0) {  // dropped slots are uniform across the block
            x[j] = *reinterpret_cast<const Vec<T, N>*>(y + static_cast<size_t>(row[j0 + j]) * hidden + c * N);
          }
        }
#pragma unroll
        for (int j = 0; j < kBatch; ++j) {
          if (j0 + j < k && row[j0 + j] >= 0) {
#pragma unroll
            for (int i = 0; i < N; ++i) acc[i] = fmaf(wt[j0 + j], Conv<T>::to(x[j].v[i]), acc[i]);
          }
        }
      }
      Vec<T, N> o;
#pragma unroll
      for (int i = 0; i < N; ++i) o.v[i] = finish<T>(acc[i], shared, base + c * N + i, gated, g);
      *reinterpret_cast<Vec<T, N>*>(out + base + c * N) = o;
    }
  } else {
    for (int h = threadIdx.x; h < hidden; h += blockDim.x) {
      float acc = 0.f;
      for (int j = 0; j < k; ++j) {
        if (row[j] >= 0) acc = fmaf(wt[j], Conv<T>::to(y[static_cast<size_t>(row[j]) * hidden + h]), acc);
      }
      out[base + h] = finish<T>(acc, shared, base + h, gated, g);
    }
  }
}

}  // namespace

// ── C ABI ───────────────────────────────────────────────────────────────────
//
// The Rust wrappers (`src/ffi/velos_kernels.rs`) have validated every operand
// against the `hal_api::ops::moe` contract; what is left to check here is what
// only the kernels know: their size limits.

// `row_experts` may be null. `rows` (>= the layout's capacity) bounds every row
// index the sort can produce.
extern "C" int velos_moe_permute(const int* ids, int* offsets, int* row_tokens, int* row_experts,
                                 int* slot_rows, int tokens, int k, int experts, int align, int rows,
                                 void* stream) {
  const int slots = tokens * k;
  const int warps = permute_warps(slots, experts);
  if (experts < 1 || align < 1 || warps == 0) return kErrUnsupported;
  const size_t smem = (static_cast<size_t>(warps) * experts + experts + kMaxWarps) * sizeof(int);
  // Runs even for an empty batch: the offsets are still written (all zero).
  permute_kernel<<<1, warps * kLanes, smem, static_cast<cudaStream_t>(stream)>>>(
      ids, offsets, row_tokens, row_experts, slot_rows, slots, k, experts, align, rows);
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

// `shared` / `gate` may be null. `vec` selects the 16-byte path (aligned rows,
// `hidden` a multiple of 16 bytes), decided by the caller.
extern "C" int velos_moe_unpermute(const void* expert_out, const float* weights, const int* slot_rows,
                                   const void* shared, const void* gate, void* out, int tokens, int k,
                                   int hidden, int rows, int vec, int dtype, void* stream) {
  if (k < 1 || k > kMaxTopk) return kErrUnsupported;
  if (tokens == 0 || hidden == 0) return 0;
  return by_dtype(dtype, [&](auto* tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    unpermute_kernel<T><<<static_cast<unsigned>(tokens), kUnpermuteThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const T*>(expert_out), weights, slot_rows, static_cast<const T*>(shared),
        static_cast<const T*>(gate), static_cast<T*>(out), k, hidden, rows, vec);
    return static_cast<int>(cudaGetLastError());
  });
}
