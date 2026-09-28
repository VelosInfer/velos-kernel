// DeepGEMM SM90 (Hopper) FFI wrapper — m-grouped FP8 GEMM (contiguous + masked).
//
// This is the *stable, hand-written* half of the DeepGEMM integration. The
// per-config CUDA kernels and their host launchers are not written here: they
// are emitted offline by scripts/deepgemm_codegen.py, which drives DeepGEMM's
// own SM90 JIT (the real get_best_config<SM90ArchSpec> heuristic + generated
// sm90_fp8_gemm_1d2d launcher) once per distinct config, and captured as a set
// of .cu files plus the dispatch table generated into "deepgemm_dispatch.inc".
// scripts/build_deepgemm.sh compiles all of them together into
// libdeepgemm_ffi.a. Nothing here (or in the .inc) touches NVRTC or any JIT/
// compile entry point at run time — variant selection already happened offline
// and collapsed to an integer switch.
//
// Scope (locked to the Qwen3.5-35B-A3B MoE expert GEMMs):
//   * FP8 e4m3 inputs, K-major.
//   * per-token 1x128 activation scale (sfa), 128x128 weight block scale (sfb).
//   * bf16 output, f32 accumulation.
//   * grouped by per-row m_indices (contiguous) or per-group masked_m (masked).
//
// The C ABI returns a cudaError_t as int; two negative sentinels are reserved:
//   -1  no launcher compiled for this variant id (dispatch default arm)
//   -2  a problem shape the launcher rejects
// Any positive value is a cudaError_t. (Mirrors flashinfer_ffi.cu's convention;
// the Rust side maps these in crate::deepgemm::check_ffi.)

#include <cuda_runtime.h>

#include <cstdint>

// GroupedGemmArgs + dispatch_{contiguous,masked} declarations, shared verbatim
// with the generated per-variant launchers (variant_<id>.cu).
#include "deepgemm_ffi.cuh"

extern "C" {

// Contiguous m-grouped FP8 GEMM. `m_indices` is [m] i32 (per-row group id).
int deepgemm_grouped_contiguous_run(int variant_id, const void* a, const float* sfa, const void* b,
                                    const float* sfb, void* d, const int32_t* m_indices, uint32_t m,
                                    uint32_t n, uint32_t k, uint32_t num_groups, void* stream) {
  velos_deepgemm::GroupedGemmArgs args{
      a, sfa, b, sfb, d, m_indices, /*expected_m=*/0u, m, n, k, num_groups,
      static_cast<cudaStream_t>(stream)};
  return velos_deepgemm::dispatch_contiguous(variant_id, args);
}

// Masked m-grouped FP8 GEMM. `masked_m` is [num_groups] i32 (valid rows/group);
// `expected_m` is the average valid M scheduling hint.
int deepgemm_grouped_masked_run(int variant_id, const void* a, const float* sfa, const void* b,
                                const float* sfb, void* d, const int32_t* masked_m,
                                uint32_t expected_m, uint32_t m, uint32_t n, uint32_t k,
                                uint32_t num_groups, void* stream) {
  velos_deepgemm::GroupedGemmArgs args{
      a, sfa, b, sfb, d, masked_m, expected_m, m, n, k, num_groups,
      static_cast<cudaStream_t>(stream)};
  return velos_deepgemm::dispatch_masked(variant_id, args);
}

// Dense FP8 GEMM (GemmType::Normal). No grouping: `grouping` is nullptr,
// `expected_m` is 0, and `num_groups` is fixed at 1.
int deepgemm_dense_run(int variant_id, const void* a, const float* sfa, const void* b,
                       const float* sfb, void* d, uint32_t m, uint32_t n, uint32_t k,
                       void* stream) {
  velos_deepgemm::GroupedGemmArgs args{
      a, sfa, b, sfb, d, /*grouping=*/nullptr, /*expected_m=*/0u, m, n, k, /*num_groups=*/1u,
      static_cast<cudaStream_t>(stream)};
  return velos_deepgemm::dispatch_dense(variant_id, args);
}

}  // extern "C"

// Generated last: per-variant launcher declarations + the two dispatch switch
// bodies that define velos_deepgemm::dispatch_{contiguous,masked}. Emitted into
// the build's output dir by deepgemm_codegen.py and reached via nvcc -I; absent
// from a checkout, which is why this .cu only compiles under build_deepgemm.sh.
#include "deepgemm_dispatch.inc"
