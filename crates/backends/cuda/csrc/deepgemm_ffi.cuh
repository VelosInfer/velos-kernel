// Shared contract between the hand-written DeepGEMM FFI shim
// (deepgemm_ffi.cu) and the offline-generated per-variant launchers
// (variant_<id>.cu, emitted by scripts/deepgemm_codegen.py).
//
// Both TUs must agree on the argument bundle and the two dispatch entry points,
// so the definition lives here and is #include'd by each. Nothing in this file
// touches NVRTC / JIT — it is a plain struct + two function declarations.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace velos_deepgemm {

// Uniform argument bundle handed to every generated launcher, so the generated
// dispatch switch and every per-variant launcher share one stable signature
// regardless of the config baked into that variant. `grouping` is `m_indices`
// for the contiguous form and `masked_m` for the masked form; `expected_m` is
// the masked scheduling hint (0 and unused for the contiguous form).
struct GroupedGemmArgs {
  const void* a;
  const float* sfa;
  const void* b;
  const float* sfb;
  void* d;
  const int32_t* grouping;
  uint32_t expected_m;
  uint32_t m;
  uint32_t n;
  uint32_t k;
  uint32_t num_groups;
  cudaStream_t stream;
};

// Defined by the generated "deepgemm_dispatch.inc": map a variant id to the
// matching precompiled launcher and invoke it. Return a cudaError_t as int, or
// -1 for an unknown / absent variant id.
int dispatch_contiguous(int variant_id, const GroupedGemmArgs& args);
int dispatch_masked(int variant_id, const GroupedGemmArgs& args);
// Dense (GemmType::Normal, num_groups == 1): `grouping` is null and `expected_m`
// is 0; the argument bundle is otherwise shared with the grouped forms.
int dispatch_dense(int variant_id, const GroupedGemmArgs& args);

}  // namespace velos_deepgemm
