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
#include <cuda_runtime.h>

#include <cstddef>

namespace {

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

template <typename T>
cudaError_t launch_materialize(const T* src, T* out, const MaterializeParams& p, size_t n,
                               cudaStream_t stream) {
  if (n == 0) return cudaSuccess;  // empty tensor: nothing to move
  constexpr int kBlock = 256;
  size_t grid = (n + kBlock - 1) / kBlock;
  if (grid > 65535) grid = 65535;  // grid-stride loop covers the overflow
  MaterializeKernel<T><<<static_cast<unsigned>(grid), kBlock, 0, stream>>>(src, out, p, n);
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

}  // extern "C"
