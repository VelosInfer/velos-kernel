// Serialises the host-side submission of FlashInfer kernels, per device.
//
// FlashInfer's launchers call `cudaFuncSetAttribute` on a kernel and then launch
// that same kernel, on every call. When two host threads do that on one device at
// once, a launch can fail with `invalid argument` (seen in the norm, sampling and
// top-k launchers). Taking this lock around the two calls removes the race. It
// guards only host-side submission, never device work, so it is held for
// microseconds, and under graph capture for the same short span. Threads driving
// different devices (tensor-parallel ranks) take different locks.
#pragma once

#include <cuda_runtime.h>

#include <mutex>

class LaunchGuard {
 public:
  LaunchGuard() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) dev = 0;
    lock_ = &locks()[dev];
    lock_->lock();
  }
  ~LaunchGuard() { lock_->unlock(); }
  LaunchGuard(const LaunchGuard&) = delete;
  LaunchGuard& operator=(const LaunchGuard&) = delete;

 private:
  static constexpr int kMaxDevices = 64;
  static std::mutex* locks() {
    static std::mutex mu[kMaxDevices];
    return mu;
  }
  std::mutex* lock_;
};
