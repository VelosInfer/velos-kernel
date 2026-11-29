// Utilities for the native gated delta prefill and decode kernels. Every symbol
// is a template or `constexpr` and costs nothing at link time.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <mutex>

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

/// Waits until the kernel this one follows through a programmatic dependency (a
/// graph edge of that type) has completed and its writes are visible; does nothing
/// when the kernel is launched the ordinary way. The first statement of every kernel
/// that reads what an earlier kernel wrote.
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // Once this kernel's inputs are in, let the kernel behind it start launching.
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

/// Sums `v` across the warp's lanes, leaving the total in every lane.
///
/// A butterfly (`xor` shuffle) rather than a tree into lane 0: callers here want
/// the total in *every* lane to update their state elements, so the broadcast
/// is included in the reduction.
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

/// Raises a kernel's dynamic shared-memory limit on the **current device**, once
/// per device.
///
/// A function attribute belongs to a device: `cudaFuncSetAttribute` on device 0
/// leaves the same kernel on device 1 at the default 48 KB, and a launch there that
/// asks for more fails with `invalid value`. A process that drives several GPUs
/// (tensor-parallel ranks are threads, one per device) therefore cannot set the
/// attribute once in a `static`; keep one `PerDeviceSmem` per kernel instead.
class PerDeviceSmem {
 public:
  template <typename Kernel>
  cudaError_t ensure(Kernel kernel, int bytes) {
    int dev = 0;
    cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess) return e;
    if (dev < 0 || dev >= kMaxDevices) return cudaErrorInvalidDevice;
    std::lock_guard<std::mutex> lock(mu_);
    if (done_[dev]) return cudaSuccess;
    e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (e == cudaSuccess) done_[dev] = true;
    return e;
  }

 private:
  static constexpr int kMaxDevices = 64;
  std::mutex mu_;
  bool done_[kMaxDevices] = {};
};
