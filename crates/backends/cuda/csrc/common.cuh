// Utilities shared by this backend's hand-written kernels. Included by each
// `*.cu` in this directory; every symbol is a template or `constexpr` and so
// costs nothing at link time.
//
// Kept in a header rather than duplicated per translation unit because the two
// kernels that use it — the gated delta recurrence and rms_norm — must agree
// exactly on what "accumulate in f32" means for each storage dtype. A drifted
// copy would show up as two operators disagreeing about bf16 rounding.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

/// Storage-dtype conversion. `to` widens a stored element into the `f32` every
/// kernel here accumulates in; `from` rounds a result back to storage dtype.
///
/// Rounding happens only at a store, never between accumulation steps: a kernel
/// that reads `q`/`k`/`v` as bf16 contributes bf16-rounded inputs but keeps full
/// `f32` precision in whatever it accumulates and carries. That split is part of
/// the operators' contracts (`hal_api::ops`), and it is why these are the only
/// two conversions in the file — a third would be a kernel that disagrees.
template <typename E>
struct Conv;

template <>
struct Conv<float> {
  static __device__ __forceinline__ float to(float x) { return x; }
  static __device__ __forceinline__ float from(float x) { return x; }
};

template <>
struct Conv<__half> {
  static __device__ __forceinline__ float to(__half x) { return __half2float(x); }
  static __device__ __forceinline__ __half from(float x) { return __float2half(x); }
};

template <>
struct Conv<__nv_bfloat16> {
  static __device__ __forceinline__ float to(__nv_bfloat16 x) { return __bfloat162float(x); }
  static __device__ __forceinline__ __nv_bfloat16 from(float x) { return __float2bfloat16(x); }
};

/// Lanes per warp: the stride a row's elements are split by, so that consecutive
/// lanes touch consecutive addresses.
constexpr int kLanes = 32;

/// Sums `v` across the warp's lanes, leaving the total in every lane.
///
/// A butterfly (`xor` shuffle) rather than a tree into lane 0: callers here want
/// the total in *every* lane — each of them goes on to scale its own elements by
/// it — so the broadcast is not an extra step, it is the required shape.
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int offset = kLanes / 2; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

/// Storage-dtype codes crossing the C ABI. These mirror `hal_api::DType`'s
/// ordering for the three dtypes this backend reports, and the Rust wrapper
/// checks its own mapping against them rather than casting.
constexpr int kDtypeF32 = 0;
constexpr int kDtypeF16 = 1;
constexpr int kDtypeBf16 = 2;

/// A `dtype` code that names no storage type this backend can instantiate.
constexpr int kErrUnknownDtype = -1;
