// Velos hand-written CUDA kernels — the ops we implement ourselves rather than
// wrap from a vendored library (FlashInfer, DeepGEMM, NCCL). Kept in its own
// translation unit and its own archive (libvelos_kernels.a, built offline by
// scripts/build_velos_kernels.sh) so it carries NONE of FlashInfer's include
// tree: a plain nvcc compile against just the CUDA headers, seconds not minutes,
// and independent of the `flashinfer` feature.
//
// Plain C ABI so the Rust HAL drives it exactly like the other FFI shims. The
// dtype selector matches the Rust side: 0 = f32, 1 = f16, 2 = bf16. Everything
// accumulates in f32 and rounds to the storage dtype only at the final store
// (kernel-api.md §4.2), so the output is bit-comparable to the CPU reference
// within bf16 tolerance.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {

// Waits until the kernel this one follows through a programmatic dependency (a
// graph edge of that type) has completed and its writes are visible; does nothing
// when the kernel is launched the ordinary way. The first statement of every kernel
// here that reads what an earlier kernel wrote.
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  // Let dependents launch their independent prologues while this grid waits.
  asm volatile("griddepcontrol.launch_dependents;");
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

// Element <-> f32, one overload set per storage type, so the kernels below
// compute in f32 regardless of dtype.
__device__ __forceinline__ float to_f32(float x) { return x; }
__device__ __forceinline__ float to_f32(__half x) { return __half2float(x); }
__device__ __forceinline__ float to_f32(nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ void from_f32(float v, float* o) { *o = v; }
__device__ __forceinline__ void from_f32(float v, __half* o) { *o = __float2half(v); }
__device__ __forceinline__ void from_f32(float v, nv_bfloat16* o) { *o = __float2bfloat16(v); }

// 16-byte vector of N elements: one 128-bit coalesced access per thread when the
// base is 16-byte aligned (the device allocator hands out aligned memory).
template <typename T, int N>
struct alignas(16) Vec {
  T data[N];
};

template <typename T, int N>
__global__ void AddVecKernel(const Vec<T, N>* __restrict__ a, const Vec<T, N>* __restrict__ b,
                             Vec<T, N>* __restrict__ out, size_t nvec) {
  pdl_wait();
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < nvec;
       i += size_t(gridDim.x) * blockDim.x) {
    Vec<T, N> va = a[i], vb = b[i], vo;
#pragma unroll
    for (int j = 0; j < N; ++j) from_f32(to_f32(va.data[j]) + to_f32(vb.data[j]), &vo.data[j]);
    out[i] = vo;
  }
}

template <typename T>
__global__ void AddScalarKernel(const T* __restrict__ a, const T* __restrict__ b,
                                T* __restrict__ out, size_t off, size_t n) {
  pdl_wait();
  for (size_t i = off + blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += size_t(gridDim.x) * blockDim.x) {
    from_f32(to_f32(a[i]) + to_f32(b[i]), &out[i]);
  }
}

template <typename T>
cudaError_t launch_add(const T* a, const T* b, T* out, size_t n, cudaStream_t stream) {
  constexpr int N = 16 / sizeof(T);  // 4 (f32) or 8 (f16/bf16) per 128-bit word
  const size_t nvec = n / N;         // whole 16-byte groups
  constexpr int kBlock = 256;
  if (nvec > 0) {
    size_t grid = (nvec + kBlock - 1) / kBlock;
    if (grid > 65535) grid = 65535;  // grid-stride loop covers the overflow
    AddVecKernel<T, N><<<static_cast<unsigned>(grid), kBlock, 0, stream>>>(
        reinterpret_cast<const Vec<T, N>*>(a), reinterpret_cast<const Vec<T, N>*>(b),
        reinterpret_cast<Vec<T, N>*>(out), nvec);
  }
  if (n - nvec * N > 0) {  // scalar tail for the ragged end
    AddScalarKernel<T><<<1, kBlock, 0, stream>>>(a, b, out, nvec * N, n);
  }
  return cudaGetLastError();
}

// sigmoid(gate) * x, one 128-bit coalesced access per operand per thread. Both
// operands widen to f32; sigmoid and the product are formed in f32 and rounded
// to the storage dtype only at the store (kernel-api.md §4.2).
template <typename T, int N>
__global__ void SigmoidMulVecKernel(const Vec<T, N>* __restrict__ gate,
                                    const Vec<T, N>* __restrict__ x,
                                    Vec<T, N>* __restrict__ out, size_t nvec) {
  pdl_wait();
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < nvec;
       i += size_t(gridDim.x) * blockDim.x) {
    Vec<T, N> vg = gate[i], vx = x[i], vo;
#pragma unroll
    for (int j = 0; j < N; ++j) {
      float g = to_f32(vg.data[j]);
      float sig = 1.0f / (1.0f + __expf(-g));
      from_f32(sig * to_f32(vx.data[j]), &vo.data[j]);
    }
    out[i] = vo;
  }
}

template <typename T>
__global__ void SigmoidMulScalarKernel(const T* __restrict__ gate, const T* __restrict__ x,
                                       T* __restrict__ out, size_t off, size_t n) {
  pdl_wait();
  for (size_t i = off + blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += size_t(gridDim.x) * blockDim.x) {
    float g = to_f32(gate[i]);
    float sig = 1.0f / (1.0f + __expf(-g));
    from_f32(sig * to_f32(x[i]), &out[i]);
  }
}

template <typename T>
cudaError_t launch_sigmoid_mul(const T* gate, const T* x, T* out, size_t n, cudaStream_t stream) {
  constexpr int N = 16 / sizeof(T);  // 4 (f32) or 8 (f16/bf16) per 128-bit word
  const size_t nvec = n / N;         // whole 16-byte groups
  constexpr int kBlock = 256;
  if (nvec > 0) {
    size_t grid = (nvec + kBlock - 1) / kBlock;
    if (grid > 65535) grid = 65535;  // grid-stride loop covers the overflow
    SigmoidMulVecKernel<T, N><<<static_cast<unsigned>(grid), kBlock, 0, stream>>>(
        reinterpret_cast<const Vec<T, N>*>(gate), reinterpret_cast<const Vec<T, N>*>(x),
        reinterpret_cast<Vec<T, N>*>(out), nvec);
  }
  if (n - nvec * N > 0) {  // scalar tail for the ragged end
    SigmoidMulScalarKernel<T><<<1, kBlock, 0, stream>>>(gate, x, out, nvec * N, n);
  }
  return cudaGetLastError();
}

// SwiGLU over a merged gate/up row: out[r, j] = silu(x[r, j]) * x[r, d + j].
// One thread per output element (grid-stride); widened to f32, rounded at the
// store. When `d` is a whole number of 128-bit groups each thread handles one
// group of N outputs, so both halves are read coalesced.
template <typename T, int N>
__global__ void SiluMulVecKernel(const T* __restrict__ x, T* __restrict__ out, size_t rows,
                                 size_t d) {
  pdl_wait();
  const size_t dvec = d / N, nvec = rows * dvec;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < nvec;
       i += size_t(gridDim.x) * blockDim.x) {
    const size_t r = i / dvec, j = (i % dvec) * N;
    Vec<T, N> vg = *reinterpret_cast<const Vec<T, N>*>(x + r * 2 * d + j);
    Vec<T, N> vu = *reinterpret_cast<const Vec<T, N>*>(x + r * 2 * d + d + j);
    Vec<T, N> vo;
#pragma unroll
    for (int k = 0; k < N; ++k) {
      float g = to_f32(vg.data[k]);
      from_f32(g / (1.0f + __expf(-g)) * to_f32(vu.data[k]), &vo.data[k]);
    }
    *reinterpret_cast<Vec<T, N>*>(out + r * d + j) = vo;
  }
}

template <typename T>
__global__ void SiluMulScalarKernel(const T* __restrict__ x, T* __restrict__ out, size_t rows,
                                    size_t d) {
  pdl_wait();
  const size_t n = rows * d;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += size_t(gridDim.x) * blockDim.x) {
    const size_t r = i / d, j = i % d;
    float g = to_f32(x[r * 2 * d + j]);
    from_f32(g / (1.0f + __expf(-g)) * to_f32(x[r * 2 * d + d + j]), &out[i]);
  }
}

template <typename T>
cudaError_t launch_silu_mul(const T* x, T* out, size_t rows, size_t d, cudaStream_t stream) {
  constexpr int N = 16 / sizeof(T);
  constexpr int kBlock = 256;
  const bool aligned = d % N == 0 && reinterpret_cast<uintptr_t>(x) % 16 == 0 &&
                       reinterpret_cast<uintptr_t>(out) % 16 == 0;
  const size_t work = aligned ? rows * (d / N) : rows * d;
  if (work == 0) return cudaSuccess;
  size_t grid = (work + kBlock - 1) / kBlock;
  if (grid > 65535) grid = 65535;  // grid-stride loop covers the overflow
  if (aligned) {
    SiluMulVecKernel<T, N><<<static_cast<unsigned>(grid), kBlock, 0, stream>>>(x, out, rows, d);
  } else {
    SiluMulScalarKernel<T><<<static_cast<unsigned>(grid), kBlock, 0, stream>>>(x, out, rows, d);
  }
  return cudaGetLastError();
}

// Strided -> contiguous repack (the numerical twin of the CPU reference
// `materialize`). One thread per *output* element: decode the linear output
// index into a multi-index over `dims` (row-major, innermost fastest), then
// gather `src[Σ idx[d]·strides[d]]`. A pure element move — no f32 widening — so
// the dtype only fixes the element width. `MAX_RANK` mirrors the Rust side (8).
constexpr int kMaxRank = 8;
struct MaterializeParams {
  int rank;
  int64_t dims[kMaxRank];
  int64_t strides[kMaxRank];  // element strides of `src`, one per axis
};

template <typename T>
__global__ void MaterializeKernel(const T* __restrict__ src, T* __restrict__ out,
                                  MaterializeParams p, size_t n) {
  pdl_wait();
  for (size_t o = blockIdx.x * blockDim.x + threadIdx.x; o < n;
       o += size_t(gridDim.x) * blockDim.x) {
    size_t rem = o;
    int64_t off = 0;
    for (int d = p.rank - 1; d >= 0; --d) {  // innermost axis first
      int64_t dim = p.dims[d];
      off += static_cast<int64_t>(rem % static_cast<size_t>(dim)) * p.strides[d];
      rem /= static_cast<size_t>(dim);
    }
    out[o] = src[off];
  }
}

// Vector path of the repack for the case every real caller is in: the innermost
// axis is contiguous in `src`, its extent is a whole number of 16-byte vectors, and
// every other stride and both base addresses keep 16-byte alignment. A thread then
// moves one 16-byte vector, so the multi-index of the row it belongs to is decoded
// once per vector rather than once per element, and a warp reads and writes
// consecutive vectors of a row.
template <typename T>
__global__ void MaterializeVecKernel(const T* __restrict__ src, T* __restrict__ out,
                                     MaterializeParams p, unsigned inner_vecs, unsigned vec,
                                     size_t total_vecs) {
  pdl_wait();
  const unsigned inner = inner_vecs * vec;
  for (size_t vi = blockIdx.x * size_t(blockDim.x) + threadIdx.x; vi < total_vecs;
       vi += size_t(gridDim.x) * blockDim.x) {
    const size_t row = vi / inner_vecs;
    const unsigned col = static_cast<unsigned>(vi - row * inner_vecs) * vec;
    size_t rem = row;
    int64_t off = col;
    for (int d = p.rank - 2; d >= 0; --d) {  // axes outside the contiguous one
      const size_t dim = static_cast<size_t>(p.dims[d]);
      const size_t next = rem / dim;
      off += static_cast<int64_t>(rem - next * dim) * p.strides[d];
      rem = next;
    }
    *reinterpret_cast<uint4*>(out + row * inner + col) = *reinterpret_cast<const uint4*>(src + off);
  }
}

template <typename T>
cudaError_t launch_materialize(const T* src, T* out, const MaterializeParams& p, size_t n,
                               cudaStream_t stream) {
  if (n == 0) return cudaSuccess;  // empty tensor: nothing to move
  constexpr int kBlock = 256;
  constexpr int kVec = 16 / sizeof(T);
  bool vectorised = p.rank >= 1 && p.strides[p.rank - 1] == 1 && p.dims[p.rank - 1] % kVec == 0 &&
                    reinterpret_cast<uintptr_t>(src) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(out) % 16 == 0 &&
                    p.dims[p.rank - 1] / kVec <= 0xffffffffll;
  for (int d = 0; d + 1 < p.rank && vectorised; ++d) vectorised = p.strides[d] % kVec == 0;
  if (vectorised) {
    const unsigned inner_vecs = static_cast<unsigned>(p.dims[p.rank - 1] / kVec);
    const size_t total_vecs = n / kVec;
    size_t grid = (total_vecs + kBlock - 1) / kBlock;
    if (grid > (1u << 20)) grid = 1u << 20;  // grid-stride loop covers the overflow
    MaterializeVecKernel<T><<<static_cast<unsigned>(grid), kBlock, 0, stream>>>(
        src, out, p, inner_vecs, kVec, total_vecs);
    return cudaGetLastError();
  }
  size_t grid = (n + kBlock - 1) / kBlock;
  if (grid > 65535) grid = 65535;  // grid-stride loop covers the overflow
  MaterializeKernel<T><<<static_cast<unsigned>(grid), kBlock, 0, stream>>>(src, out, p, n);
  return cudaGetLastError();
}

// Elementwise dtype conversion `out[i] = cast(src[i])` through f32: widening is
// exact, narrowing rounds to nearest even (the `from_f32` conversions).
template <typename S, typename D>
__global__ void CastKernel(const S* __restrict__ src, D* __restrict__ out, size_t n) {
  pdl_wait();
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += size_t(gridDim.x) * blockDim.x) {
    from_f32(to_f32(src[i]), &out[i]);
  }
}

template <typename S, typename D>
cudaError_t launch_cast(const void* src, void* out, size_t n, cudaStream_t stream) {
  if (n == 0) return cudaSuccess;
  constexpr int kBlock = 256;
  size_t grid = (n + kBlock - 1) / kBlock;
  if (grid > 65535) grid = 65535;  // grid-stride loop covers the overflow
  CastKernel<S, D><<<static_cast<unsigned>(grid), kBlock, 0, stream>>>(
      static_cast<const S*>(src), static_cast<D*>(out), n);
  return cudaGetLastError();
}

// Embedding row gather: `out[t, :] = table[ids[t] - vocab_start, :]`, and zeros
// for a token whose id falls outside this table's slice `[vocab_start,
// vocab_start + rows)` (a tensor-parallel rank owns only a slice of the
// vocabulary; the engine sums the ranks' outputs afterwards). The ids are read on
// the device, so one launch recorded in a CUDA graph serves every step. Moves
// bytes only, so any element type works; `Vec` is the widest unit the row
// length and both addresses are aligned to.
template <typename Vec>
__global__ void EmbeddingGatherKernel(const Vec* __restrict__ table, const int32_t* __restrict__ ids,
                                      Vec* __restrict__ out, int64_t rows, int64_t row_vecs,
                                      int64_t vocab_start) {
  pdl_wait();
  const int64_t t = blockIdx.x;
  const int64_t id = static_cast<int64_t>(ids[t]) - vocab_start;
  const bool valid = id >= 0 && id < rows;
  const Vec* src = table + (valid ? id : 0) * row_vecs;
  Vec* dst = out + t * row_vecs;
  for (int64_t i = threadIdx.x; i < row_vecs; i += blockDim.x) {
    dst[i] = valid ? src[i] : Vec();
  }
}

template <typename Vec>
cudaError_t launch_embedding_gather(const void* table, const int32_t* ids, void* out, int64_t rows,
                                    int64_t row_bytes, int64_t tokens, int64_t vocab_start,
                                    cudaStream_t stream) {
  const int64_t row_vecs = row_bytes / static_cast<int64_t>(sizeof(Vec));
  int block = 32;
  while (block < 256 && block < row_vecs) block *= 2;
  EmbeddingGatherKernel<Vec><<<static_cast<unsigned>(tokens), block, 0, stream>>>(
      static_cast<const Vec*>(table), ids, static_cast<Vec*>(out), rows, row_vecs, vocab_start);
  return cudaGetLastError();
}

// Paged KV append: token `t`'s key and value rows go to `(page, slot) =
// slots[t]` of the two caches. The slots are read on the device, so one launch
// recorded in a CUDA graph serves every step. Block `(t, 0)` copies the key row
// and `(t, 1)` the value row. Strides are in `Vec` units; the launcher picks the
// widest `Vec` that the row length, every base address and every stride allow.
template <typename Vec>
__global__ void PagedKvAppendKernel(const Vec* __restrict__ k, const Vec* __restrict__ v,
                                    const int32_t* __restrict__ slots, Vec* k_cache, Vec* v_cache,
                                    int64_t row_vecs, int64_t k_page, int64_t k_slot,
                                    int64_t v_page, int64_t v_slot) {
  pdl_wait();
  const int64_t t = blockIdx.x;
  const bool is_v = blockIdx.y == 1;
  const int64_t page = slots[2 * t];
  const int64_t slot = slots[2 * t + 1];
  const Vec* src = (is_v ? v : k) + t * row_vecs;
  Vec* dst = (is_v ? v_cache : k_cache) + page * (is_v ? v_page : k_page) +
             slot * (is_v ? v_slot : k_slot);
  for (int64_t i = threadIdx.x; i < row_vecs; i += blockDim.x) dst[i] = src[i];
}

template <typename Vec>
cudaError_t launch_paged_kv_append(const void* k, const void* v, const int32_t* slots,
                                   void* k_cache, void* v_cache, int64_t tokens,
                                   int64_t row_bytes, const int64_t* k_strides_bytes,
                                   const int64_t* v_strides_bytes, cudaStream_t stream) {
  constexpr int64_t kVec = sizeof(Vec);
  const int64_t row_vecs = row_bytes / kVec;
  int block = 32;
  while (block < 256 && block < row_vecs) block *= 2;
  dim3 grid(static_cast<unsigned>(tokens), 2);
  PagedKvAppendKernel<Vec><<<grid, block, 0, stream>>>(
      static_cast<const Vec*>(k), static_cast<const Vec*>(v), slots, static_cast<Vec*>(k_cache),
      static_cast<Vec*>(v_cache), row_vecs, k_strides_bytes[0] / kVec, k_strides_bytes[1] / kVec,
      v_strides_bytes[0] / kVec, v_strides_bytes[1] / kVec);
  return cudaGetLastError();
}

// Dynamic activation quantizer: FP8 e4m3 block-scale pack (the numerical twin of
// the CPU reference `quantize`). One thread per `rows × cols` block-tile of the
// `[m, k]` row-major `src`: reduce the tile's max-abs, write `scale = amax / 448`
// (1.0 for an all-zero tile), then encode every element as
// `e4m3(src / scale)` — round-to-nearest-even, saturating to ±448 via
// `__NV_SATFINITE` (e4m3 has no infinity), matching the CPU encoder bit-for-bit.
// `packed` is always dense `[m, k]`; only the *scale* placement depends on
// `scale_layout` (0 = row-major `scales[br·kblocks + bc]`, the layout the CPU
// `quant_gemm` reads; 1 = MN-major TMA-aligned `scales[bc·aligned_nblocks + br]`
// with `aligned_nblocks = align(⌈m/rows⌉, 4)`, the DeepGEMM SM90 `sfa` layout —
// its pad rows are zeroed by the launcher before this runs).
template <typename T>
__global__ void QuantizeFp8Kernel(const T* __restrict__ src, __nv_fp8_storage_t* __restrict__ packed,
                                  float* __restrict__ scales, int m, int k, int rows, int cols,
                                  int kblocks, int scale_layout, int aligned_nblocks, size_t ntiles) {
  pdl_wait();
  for (size_t tile = blockIdx.x * blockDim.x + threadIdx.x; tile < ntiles;
       tile += size_t(gridDim.x) * blockDim.x) {
    int br = static_cast<int>(tile / static_cast<size_t>(kblocks));
    int bc = static_cast<int>(tile % static_cast<size_t>(kblocks));
    int r0 = br * rows;
    int r1 = min(r0 + rows, m);
    int c0 = bc * cols;
    int c1 = min(c0 + cols, k);

    float amax = 0.0f;
    for (int r = r0; r < r1; ++r) {
      for (int c = c0; c < c1; ++c) {
        float v = fabsf(to_f32(src[static_cast<size_t>(r) * k + c]));
        if (v > amax) amax = v;
      }
    }
    float scale = (amax == 0.0f) ? 1.0f : amax / 448.0f;
    size_t sidx = (scale_layout == 1)
                      ? static_cast<size_t>(bc) * aligned_nblocks + br
                      : static_cast<size_t>(br) * kblocks + bc;
    scales[sidx] = scale;
    for (int r = r0; r < r1; ++r) {
      for (int c = c0; c < c1; ++c) {
        float v = to_f32(src[static_cast<size_t>(r) * k + c]);
        packed[static_cast<size_t>(r) * k + c] =
            __nv_cvt_float_to_fp8(v / scale, __NV_SATFINITE, __NV_E4M3);
      }
    }
  }
}

template <typename T>
cudaError_t launch_quantize_fp8(const T* src, __nv_fp8_storage_t* packed, float* scales, int m,
                                int k, int rows, int cols, int scale_layout, cudaStream_t stream) {
  const int kblocks = (k + cols - 1) / cols;
  const int nblocks = (m + rows - 1) / rows;
  const int aligned_nblocks = ((nblocks + 3) / 4) * 4;  // 16-byte TMA granule / f32
  const size_t ntiles = static_cast<size_t>(nblocks) * kblocks;
  if (ntiles == 0) return cudaSuccess;  // empty tensor: nothing to pack
  // MN-major carries alignment padding the tile loop never visits; zero the
  // whole scale buffer first so those entries are defined (the row-major layout
  // has no pad, and its every entry is written by the kernel).
  if (scale_layout == 1) {
    const size_t num_scales = static_cast<size_t>(kblocks) * aligned_nblocks;
    cudaError_t err = cudaMemsetAsync(scales, 0, num_scales * sizeof(float), stream);
    if (err != cudaSuccess) return err;
  }
  constexpr int kBlock = 256;
  size_t grid = (ntiles + kBlock - 1) / kBlock;
  if (grid > 65535) grid = 65535;  // grid-stride loop covers the overflow
  QuantizeFp8Kernel<T><<<static_cast<unsigned>(grid), kBlock, 0, stream>>>(
      src, packed, scales, m, k, rows, cols, kblocks, scale_layout, aligned_nblocks, ntiles);
  return cudaGetLastError();
}

// ── row argmax ──────────────────────────────────────────────────────────────
//
// Greedy token choice. One block per sample scans its `[vocab]` row once (16-byte
// loads when the row allows) and keeps, per thread, the largest value with the
// lowest index among equals; the block then reduces those pairs the same way, so
// the result is the lowest index of the row's maximum. Values compare in f32, NaN
// never wins, and nothing above `-inf` leaves index 0.

constexpr int kArgmaxThreads = 1024;
constexpr int kArgmaxNone = 0x7fffffff;  // "no element above -inf yet"

__device__ __forceinline__ bool arg_better(float v, int i, float bv, int bi) {
  return v > bv || (v == bv && i < bi);
}

template <typename T, int N>
__global__ void __launch_bounds__(kArgmaxThreads)
    ArgmaxKernel(const T* __restrict__ x, const int32_t* __restrict__ row_index,
                 int32_t* __restrict__ out, uint8_t* __restrict__ valid, int rows, int vocab) {
  pdl_wait();
  __shared__ float warp_v[kArgmaxThreads / 32];
  __shared__ int warp_i[kArgmaxThreads / 32];
  const int sample = blockIdx.x;
  const int row = row_index ? row_index[sample] : sample;
  if (row < 0 || row >= rows) {  // outside the matrix: read nothing
    if (threadIdx.x == 0) {
      out[sample] = 0;
      valid[sample] = 0;
    }
    return;
  }
  const T* p = x + static_cast<size_t>(row) * vocab;
  float bv = -INFINITY;
  int bi = kArgmaxNone;
  if constexpr (N > 1) {
    const Vec<T, N>* pv = reinterpret_cast<const Vec<T, N>*>(p);
#pragma unroll 4
    for (int c = threadIdx.x; c < vocab / N; c += blockDim.x) {
      const Vec<T, N> v = pv[c];
#pragma unroll
      for (int j = 0; j < N; ++j) {
        const float f = to_f32(v.data[j]);
        if (f > bv) bv = f, bi = c * N + j;
      }
    }
  } else {
    for (int c = threadIdx.x; c < vocab; c += blockDim.x) {
      const float f = to_f32(p[c]);
      if (f > bv) bv = f, bi = c;
    }
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, bv, off);
    const int oi = __shfl_down_sync(0xffffffffu, bi, off);
    if (arg_better(ov, oi, bv, bi)) bv = ov, bi = oi;
  }
  if (lane == 0) warp_v[warp] = bv, warp_i[warp] = bi;
  __syncthreads();
  if (warp == 0) {
    const int warps = blockDim.x >> 5;
    bv = lane < warps ? warp_v[lane] : -INFINITY;
    bi = lane < warps ? warp_i[lane] : kArgmaxNone;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, bv, off);
      const int oi = __shfl_down_sync(0xffffffffu, bi, off);
      if (arg_better(ov, oi, bv, bi)) bv = ov, bi = oi;
    }
    if (lane == 0) {
      out[sample] = bi == kArgmaxNone ? 0 : bi;
      valid[sample] = isfinite(bv) ? 1 : 0;
    }
  }
}

template <typename T>
cudaError_t launch_argmax(const T* x, const int32_t* row_index, int32_t* out, uint8_t* valid,
                          int rows, int vocab, int samples, cudaStream_t stream) {
  constexpr int kVec = 16 / sizeof(T);
  const bool vec = vocab % kVec == 0 && reinterpret_cast<uintptr_t>(x) % 16 == 0;
  if (vec) {
    ArgmaxKernel<T, kVec><<<samples, kArgmaxThreads, 0, stream>>>(x, row_index, out, valid, rows, vocab);
  } else {
    ArgmaxKernel<T, 1><<<samples, kArgmaxThreads, 0, stream>>>(x, row_index, out, valid, rows, vocab);
  }
  return cudaGetLastError();
}

}  // namespace

extern "C" {

// out = a + b over `n` elements of `dtype` (0=f32,1=f16,2=bf16), f32
// accumulation. `out` may alias `a` or `b` exactly (residual add). Returns a
// cudaError_t as int; -3 for an unsupported dtype.
int velos_elementwise_add(const void* a, const void* b, void* out, size_t n, int dtype,
                          void* stream) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  switch (dtype) {
    case 0:
      return static_cast<int>(launch_add<float>(static_cast<const float*>(a),
                                                 static_cast<const float*>(b),
                                                 static_cast<float*>(out), n, s));
    case 1:
      return static_cast<int>(launch_add<__half>(static_cast<const __half*>(a),
                                                  static_cast<const __half*>(b),
                                                  static_cast<__half*>(out), n, s));
    case 2:
      return static_cast<int>(launch_add<nv_bfloat16>(static_cast<const nv_bfloat16*>(a),
                                                       static_cast<const nv_bfloat16*>(b),
                                                       static_cast<nv_bfloat16*>(out), n, s));
    default:
      return -3;
  }
}

// out = sigmoid(gate) * x over `n` elements of `dtype` (0=f32,1=f16,2=bf16),
// f32 sigmoid and product. `out` may alias `gate` or `x` exactly (in-place
// gating). Returns a cudaError_t as int; -3 for an unsupported dtype.
int velos_sigmoid_and_mul(const void* gate, const void* x, void* out, size_t n, int dtype,
                          void* stream) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  switch (dtype) {
    case 0:
      return static_cast<int>(launch_sigmoid_mul<float>(static_cast<const float*>(gate),
                                                         static_cast<const float*>(x),
                                                         static_cast<float*>(out), n, s));
    case 1:
      return static_cast<int>(launch_sigmoid_mul<__half>(static_cast<const __half*>(gate),
                                                         static_cast<const __half*>(x),
                                                         static_cast<__half*>(out), n, s));
    case 2:
      return static_cast<int>(launch_sigmoid_mul<nv_bfloat16>(
          static_cast<const nv_bfloat16*>(gate), static_cast<const nv_bfloat16*>(x),
          static_cast<nv_bfloat16*>(out), n, s));
    default:
      return -3;
  }
}

// out[r, j] = silu(x[r, j]) * x[r, d + j] over `rows` rows of a `[rows, 2d]`
// `x` into `[rows, d]` `out`, `dtype` 0=f32,1=f16,2=bf16, f32 math. `out` must
// not overlap `x`. Returns a cudaError_t as int; -3 for an unsupported dtype.
int velos_silu_and_mul(const void* x, void* out, size_t rows, size_t d, int dtype,
                       void* stream) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  switch (dtype) {
    case 0:
      return static_cast<int>(launch_silu_mul<float>(static_cast<const float*>(x),
                                                      static_cast<float*>(out), rows, d, s));
    case 1:
      return static_cast<int>(launch_silu_mul<__half>(static_cast<const __half*>(x),
                                                       static_cast<__half*>(out), rows, d, s));
    case 2:
      return static_cast<int>(launch_silu_mul<nv_bfloat16>(
          static_cast<const nv_bfloat16*>(x), static_cast<nv_bfloat16*>(out), rows, d, s));
    default:
      return -3;
  }
}

// out[o] = src[gather(o)]: repack a strided `src` into the dense, row-major
// `out` of the same shape. `dims`/`strides` are host pointers of length `rank`
// (element strides of `src`); `n` is the element count (Π dims). dtype selects
// the element width only (0=f32,1=f16,2=bf16) — this moves elements, never
// casts. Returns a cudaError_t as int; -3 for an unsupported dtype.
int velos_materialize(const void* src, void* out, const int64_t* dims, const int64_t* strides,
                      int rank, size_t n, int dtype, void* stream) {
  MaterializeParams p;
  p.rank = rank;
  for (int i = 0; i < rank && i < kMaxRank; ++i) {
    p.dims[i] = dims[i];
    p.strides[i] = strides[i];
  }
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  switch (dtype) {
    case 0:
      return static_cast<int>(launch_materialize<float>(
          static_cast<const float*>(src), static_cast<float*>(out), p, n, s));
    case 1:
      return static_cast<int>(launch_materialize<__half>(
          static_cast<const __half*>(src), static_cast<__half*>(out), p, n, s));
    case 2:
      return static_cast<int>(launch_materialize<nv_bfloat16>(
          static_cast<const nv_bfloat16*>(src), static_cast<nv_bfloat16*>(out), p, n, s));
    default:
      return -3;
  }
}

// Elementwise dtype conversion of `n` contiguous elements, `src_dtype` -> `dst_dtype`
// (0=f32,1=f16,2=bf16, any pairing). Returns a cudaError_t as int; -3 for an
// unsupported dtype.
int velos_cast(const void* src, void* out, size_t n, int src_dtype, int dst_dtype, void* stream) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
#define VELOS_CAST_CASE(SC, ST, DC, DT)                                   \
  if (src_dtype == SC && dst_dtype == DC) {                               \
    return static_cast<int>(launch_cast<ST, DT>(src, out, n, s));         \
  }
  VELOS_CAST_CASE(0, float, 0, float)
  VELOS_CAST_CASE(0, float, 1, __half)
  VELOS_CAST_CASE(0, float, 2, nv_bfloat16)
  VELOS_CAST_CASE(1, __half, 0, float)
  VELOS_CAST_CASE(1, __half, 1, __half)
  VELOS_CAST_CASE(1, __half, 2, nv_bfloat16)
  VELOS_CAST_CASE(2, nv_bfloat16, 0, float)
  VELOS_CAST_CASE(2, nv_bfloat16, 1, __half)
  VELOS_CAST_CASE(2, nv_bfloat16, 2, nv_bfloat16)
#undef VELOS_CAST_CASE
  return -3;
}

// `table` is `[rows, row_bytes]` bytes, `ids` `[tokens]` int32, `out`
// `[tokens, row_bytes]` bytes, all on the device. Returns a cudaError_t as int.
int velos_embedding_gather(const void* table, const int32_t* ids, void* out, int64_t rows,
                           int64_t row_bytes, int64_t tokens, int64_t vocab_start, void* stream) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (tokens == 0 || row_bytes == 0) return 0;
  const auto aligned = [&](size_t a) {
    return row_bytes % a == 0 && reinterpret_cast<uintptr_t>(table) % a == 0 &&
           reinterpret_cast<uintptr_t>(out) % a == 0;
  };
  if (aligned(16)) {
    return static_cast<int>(
        launch_embedding_gather<uint4>(table, ids, out, rows, row_bytes, tokens, vocab_start, s));
  }
  if (aligned(4)) {
    return static_cast<int>(
        launch_embedding_gather<uint32_t>(table, ids, out, rows, row_bytes, tokens, vocab_start, s));
  }
  return static_cast<int>(
      launch_embedding_gather<uint8_t>(table, ids, out, rows, row_bytes, tokens, vocab_start, s));
}

// `k`/`v` are `[tokens, row_bytes]` bytes, `slots` `[tokens, 2]` int32 (page, slot);
// the caches are addressed at page 0 with per-page / per-slot byte strides.
// Returns a cudaError_t as int.
int velos_paged_kv_append(const void* k, const void* v, const int32_t* slots, void* k_cache,
                          void* v_cache, int64_t tokens, int64_t row_bytes,
                          int64_t k_page_bytes, int64_t k_slot_bytes, int64_t v_page_bytes,
                          int64_t v_slot_bytes, void* stream) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (tokens == 0 || row_bytes == 0) return 0;
  const int64_t ks[2] = {k_page_bytes, k_slot_bytes};
  const int64_t vs[2] = {v_page_bytes, v_slot_bytes};
  const auto aligned = [&](int64_t a) {
    const auto at = [&](const void* p) { return reinterpret_cast<uintptr_t>(p) % a == 0; };
    return row_bytes % a == 0 && at(k) && at(v) && at(k_cache) && at(v_cache) &&
           ks[0] % a == 0 && ks[1] % a == 0 && vs[0] % a == 0 && vs[1] % a == 0;
  };
  if (aligned(16)) {
    return static_cast<int>(
        launch_paged_kv_append<uint4>(k, v, slots, k_cache, v_cache, tokens, row_bytes, ks, vs, s));
  }
  if (aligned(4)) {
    return static_cast<int>(launch_paged_kv_append<uint32_t>(k, v, slots, k_cache, v_cache, tokens,
                                                             row_bytes, ks, vs, s));
  }
  return static_cast<int>(
      launch_paged_kv_append<uint8_t>(k, v, slots, k_cache, v_cache, tokens, row_bytes, ks, vs, s));
}

// Dynamic activation quantizer: pack `src[m,k]` (`dtype` 0=f32,1=f16,2=bf16) into
// FP8 e4m3 `packed_out` (byte storage, same `m·k` layout) with one f32 scale per
// `block_rows × block_cols` tile written to `scale_out`. `scale = tile_amax / 448`,
// elements rounded to nearest-even and saturated to ±448 — the exact CPU
// reference semantics. `scale_layout` picks the scale arrangement: 0 = row-major
// over the block grid (length `⌈m/block_rows⌉·⌈k/block_cols⌉`); 1 = MN-major
// TMA-aligned (length `⌈k/block_cols⌉·align(⌈m/block_rows⌉,4)`, pad zeroed) — the
// DeepGEMM SM90 `sfa` layout. Returns a cudaError_t as int; -3 for an unsupported
// dtype.
int velos_quantize_fp8(const void* src, void* packed_out, void* scale_out, int m, int k,
                       int block_rows, int block_cols, int scale_layout, int dtype, void* stream) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  auto* packed = static_cast<__nv_fp8_storage_t*>(packed_out);
  auto* scales = static_cast<float*>(scale_out);
  switch (dtype) {
    case 0:
      return static_cast<int>(launch_quantize_fp8<float>(
          static_cast<const float*>(src), packed, scales, m, k, block_rows, block_cols, scale_layout, s));
    case 1:
      return static_cast<int>(launch_quantize_fp8<__half>(
          static_cast<const __half*>(src), packed, scales, m, k, block_rows, block_cols, scale_layout, s));
    case 2:
      return static_cast<int>(launch_quantize_fp8<nv_bfloat16>(
          static_cast<const nv_bfloat16*>(src), packed, scales, m, k, block_rows, block_cols, scale_layout, s));
    default:
      return -3;
  }
}

// Row argmax over the contiguous `[rows, vocab]` matrix `x` of `dtype`
// (0=f32,1=f16,2=bf16): for each of `samples` outputs, `row_index[i]` (or `i`
// when `row_index` is null) names the row, `out[i]` is the lowest index of that
// row's largest value (0 if nothing exceeds -inf) and `valid[i]` says that value
// is finite. A row index outside `[0, rows)` writes 0 / invalid and reads nothing.
// Returns a cudaError_t as int; -3 for an unsupported dtype.
int velos_argmax(const void* x, const int32_t* row_index, int32_t* out, uint8_t* valid, int rows,
                 int vocab, int samples, int dtype, void* stream) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (samples <= 0 || vocab <= 0) return 0;
  switch (dtype) {
    case 0:
      return static_cast<int>(launch_argmax<float>(static_cast<const float*>(x), row_index, out,
                                                   valid, rows, vocab, samples, s));
    case 1:
      return static_cast<int>(launch_argmax<__half>(static_cast<const __half*>(x), row_index, out,
                                                    valid, rows, vocab, samples, s));
    case 2:
      return static_cast<int>(launch_argmax<nv_bfloat16>(static_cast<const nv_bfloat16*>(x),
                                                         row_index, out, valid, rows, vocab,
                                                         samples, s));
    default:
      return -3;
  }
}

}  // extern "C"
