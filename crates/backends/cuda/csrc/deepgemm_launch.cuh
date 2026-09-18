// Torch-free launch layer for DeepGEMM SM90 FP8 1D2D grouped GEMM (AOT).
//
// Provenance: faithful port of DeepGEMM v2.1.1.post3
//   - TMA descriptor builders: csrc/jit_kernels/impls/runtime_utils.hpp
//       (make_tma_2d_desc / make_tma_a_desc / make_tma_b_desc /
//        make_tma_cd_desc / make_tma_sf_desc)
//   - launch config + kernel launch: csrc/jit/handle.hpp
//       (construct_launch_config + launch_kernel)
// The upstream versions take `torch::Tensor` and only ever read
// element_size() / scalar_type() / data_ptr(). This port replaces the tensor
// with (raw pointer, element size, CUtensorMapDataType) so nothing links
// against libtorch at runtime — matching velos-kernel's offline-AOT model.
//
// Scale-layout contract (caller supplies kernel-ready scales):
//   sfa : f32, MN-major, m-contiguous, TMA-aligned  (== dg.transform_sf_into_required_layout(.., is_sfa=True))
//   sfb : f32, raw pointer (NOT via TMA)            (== dg.transform_sf_into_required_layout(.., is_sfa=False))
#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

namespace velos_deepgemm {

// runtime_utils.hpp:70 mode_into_tensor_map_swizzle (swizzle_base == 0 path;
// SM90 1D2D never uses the 32B-atom base).
__host__ inline CUtensorMapSwizzle dg_swizzle(int mode) {
    switch (mode) {
        case 0:
        case 16: return CU_TENSOR_MAP_SWIZZLE_NONE;
        case 32: return CU_TENSOR_MAP_SWIZZLE_32B;
        case 64: return CU_TENSOR_MAP_SWIZZLE_64B;
        case 128: return CU_TENSOR_MAP_SWIZZLE_128B;
        default: return CU_TENSOR_MAP_SWIZZLE_128B;  // unreachable for our configs
    }
}

// runtime_utils.hpp:89 make_tma_2d_desc, torch-free.
__host__ inline CUresult dg_tma_2d(CUtensorMap* out, const void* ptr,
                                   CUtensorMapDataType dtype, int elem_size,
                                   int gmem_inner, int gmem_outer,
                                   int smem_inner, int smem_outer,
                                   long gmem_outer_stride_elems, int swizzle) {
    if (swizzle != 0)
        smem_inner = swizzle / elem_size;
    const cuuint64_t gdims[2] = {(cuuint64_t)gmem_inner, (cuuint64_t)gmem_outer};
    const cuuint32_t sdims[2] = {(cuuint32_t)smem_inner, (cuuint32_t)smem_outer};
    const cuuint64_t gstr[1] = {(cuuint64_t)(gmem_outer_stride_elems * (long)elem_size)};
    const cuuint32_t estr[2] = {1, 1};
    return cuTensorMapEncodeTiled(out, dtype, 2, const_cast<void*>(ptr), gdims, gstr,
                                  sdims, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                  dg_swizzle(swizzle), CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

// get_tma_aligned_size(x, elem) = align(x, 16/elem)  (utils/math.hpp)
__host__ inline int dg_tma_aligned(int x, int elem_size) {
    const int a = 16 / elem_size;
    return (x + a - 1) / a * a;
}

static constexpr CUtensorMapDataType DG_FP8 = CU_TENSOR_MAP_DATA_TYPE_UINT8;    // e4m3, elem 1
static constexpr CUtensorMapDataType DG_BF16 = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16; // elem 2
static constexpr CUtensorMapDataType DG_F32 = CU_TENSOR_MAP_DATA_TYPE_FLOAT32;   // elem 4

// K-major A: inner=k, outer=m*num_groups; smem (block_k, block_m). (make_tma_a_desc)
__host__ inline CUresult dg_desc_a(CUtensorMap* out, const void* a, int m, int k,
                                   int block_m, int block_k, int num_groups, int swz) {
    return dg_tma_2d(out, a, DG_FP8, 1, k, m * num_groups, block_k, block_m, k, swz);
}

// K-major B: inner=k, outer=n*num_groups; smem (block_k, block_n). (make_tma_b_desc)
__host__ inline CUresult dg_desc_b(CUtensorMap* out, const void* b, int n, int k,
                                   int block_n, int block_k, int num_groups, int swz) {
    return dg_tma_2d(out, b, DG_FP8, 1, k, n * num_groups, block_k, block_n, k, swz);
}

// D (bf16): inner=n, outer=m*num_groups; smem (block_n, block_m). (make_tma_cd_desc)
__host__ inline CUresult dg_desc_d(CUtensorMap* out, const void* d, int m, int n,
                                   int block_m, int block_n, int num_groups, int swz) {
    return dg_tma_2d(out, d, DG_BF16, 2, n, m * num_groups, block_n, block_m, n, swz);
}

// SFA (f32, MN-major): inner=aligned_m, outer=ceil(k/block_k)*num_groups; smem (block_m,1),
// swizzle 0. (make_tma_sf_desc; f32 => the block_k*4 multiplier collapses to *1)
__host__ inline CUresult dg_desc_sfa(CUtensorMap* out, const void* sfa, int m, int k,
                                     int block_m, int block_k, int num_groups) {
    const int aligned_m = dg_tma_aligned(m, 4);
    const int k_blocks = (k + block_k - 1) / block_k;
    return dg_tma_2d(out, sfa, DG_F32, 4, aligned_m, k_blocks * num_groups,
                     block_m, 1, aligned_m, 0);
}

// construct_launch_config + launch_kernel (handle.hpp), runtime-API form.
// `kernel` is the address of a concrete sm90_fp8_gemm_1d2d_impl<...> instantiation.
__host__ inline cudaError_t dg_launch(const void* kernel,
                                      int num_sms, int num_threads, int smem_size, int cluster,
                                      float* sfb, int* grouped_layout,
                                      uint32_t m, uint32_t n, uint32_t k,
                                      const CUtensorMap& ta, const CUtensorMap& tb,
                                      const CUtensorMap& td, const CUtensorMap& tsfa,
                                      cudaStream_t stream) {
    if (smem_size > 0) {
        cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
        if (e != cudaSuccess) return e;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(num_sms, 1, 1);
    cfg.blockDim = dim3(num_threads, 1, 1);
    cfg.dynamicSmemBytes = smem_size;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[1];
    int na = 0;
    if (cluster > 1) {
        attrs[0].id = cudaLaunchAttributeClusterDimension;
        attrs[0].val.clusterDim.x = (unsigned)cluster;
        attrs[0].val.clusterDim.y = 1;
        attrs[0].val.clusterDim.z = 1;
        na = 1;
    }
    cfg.numAttrs = na;
    cfg.attrs = na ? attrs : nullptr;
    // Arg order matches sm90_fp8_gemm_1d2d_impl(sfb, grouped_layout, m, n, k, ta, tb, td, tsfa).
    void* args[] = {&sfb, &grouped_layout, &m, &n, &k,
                    (void*)&ta, (void*)&tb, (void*)&td, (void*)&tsfa};
    return cudaLaunchKernelExC(&cfg, kernel, args);
}

}  // namespace velos_deepgemm
