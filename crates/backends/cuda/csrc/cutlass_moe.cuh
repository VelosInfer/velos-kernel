// CUTLASS 3.x ptr-array grouped GEMM for the bf16/f16 MoE expert layer (sm90a).
//
// Adapted from vLLM v0.27.1 (Apache-2.0):
//   csrc/libtorch_stable/quantization/w8a8/cutlass/moe/grouped_mm_c3x.cuh
//   csrc/libtorch_stable/quantization/w8a8/cutlass/moe/get_group_starts.cuh
//   csrc/libtorch_stable/quantization/w8a8/cutlass/moe/moe_data.cu
// See cutlass_moe.cu for what changed. This header holds the GEMM template
// (`cutlass_3x_group_gemm`, vLLM's struct of the same name), the device kernel
// that turns expert offsets into per-group problem shapes, pointers and strides
// (vLLM's `get_group_gemm_starts` + `compute_problem_sizes_from_expert_offsets`
// in one kernel), and the launcher (vLLM's `cutlass_group_gemm_caller`).
//
// Everything sits in an anonymous namespace, as in vLLM: each kernel
// instantiation is then local to its translation unit and cannot collide with
// an identical CUTLASS instantiation linked from another archive.

#pragma once

// The grouped GEMM is launched as a programmatic dependent of the argument
// kernel. CUTLASS's sm90 kernels only execute `griddepcontrol.wait` (before they
// read the problem shapes) when this is defined, so it is a correctness
// requirement here, not a tuning flag.
#ifndef CUTLASS_ENABLE_GDC_FOR_SM90
#define CUTLASS_ENABLE_GDC_FOR_SM90 1
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/device_kernel.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/fusion/operations.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/kernel_hardware_info.h"

namespace {

using ProblemShape = cutlass::gemm::GroupProblemShape<cute::Shape<int, int, int>>;
using UnderlyingProblemShape = ProblemShape::UnderlyingProblemShape;

using ElementAccumulator = float;
using OperatorClass = cutlass::arch::OpClassTensorOp;

using LayoutA = cutlass::layout::RowMajor;
using LayoutA_Transpose = typename cutlass::layout::LayoutTranspose<LayoutA>::type;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutB_Transpose = typename cutlass::layout::LayoutTranspose<LayoutB>::type;
using LayoutD = cutlass::layout::RowMajor;
using LayoutD_Transpose = typename cutlass::layout::LayoutTranspose<LayoutD>::type;
using LayoutC = LayoutD;
using LayoutC_Transpose = LayoutD_Transpose;

constexpr int kErrUnknownDtype = -1;
constexpr int kErrUnsupported = -2;
/// Alignment of every array carved out of the caller's workspace (CUTLASS's
/// tensor-map copies need 64 bytes).
constexpr size_t kWorkspaceAlign = 256;
/// Every stride array element: one dynamic int64 leading dimension.
constexpr size_t kStrideBytes = sizeof(int64_t);
constexpr int kArgsThreads = 256;
/// Devices whose cluster occupancy is cached; higher ordinals use CUTLASS's
/// own grid heuristic.
constexpr int kMaxDevices = 64;

// D = 1 * acc: no C operand (ElementC = void) and no scales. In vLLM the FP8
// variant carries a per-token/per-channel scale epilogue instead.
template <typename ElementAB_, typename ArchTag_, typename TileShape_, typename ClusterShape_,
          typename KernelSchedule_, typename EpilogueSchedule_, bool swap_ab_ = false>
struct cutlass_3x_group_gemm {
  static constexpr bool swap_ab = swap_ab_;
  using ElementAB = ElementAB_;
  using ElementC = void;
  using ElementD = ElementAB_;
  using ArchTag = ArchTag_;
  using TileShape = TileShape_;
  using ClusterShape = ClusterShape_;

  static constexpr int AlignmentAB = 128 / cutlass::sizeof_bits<ElementAB>::value;
  static constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementD>::value;

  using EpilogueOp = cutlass::epilogue::fusion::LinearCombination<ElementD, ElementAccumulator,
                                                                  ElementC, ElementAccumulator>;

  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      ArchTag, OperatorClass, TileShape, ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto, ElementAccumulator, ElementAccumulator,
      ElementC, cute::conditional_t<swap_ab, LayoutC_Transpose*, LayoutC*>, AlignmentC, ElementD,
      cute::conditional_t<swap_ab, LayoutD_Transpose*, LayoutD*>, AlignmentC, EpilogueSchedule_,
      EpilogueOp>::CollectiveOp;

  static constexpr size_t CEStorageSize = sizeof(typename CollectiveEpilogue::SharedStorage);
  using Stages =
      typename cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(CEStorageSize)>;

  // swap_ab computes out^T = b[e] · a^T: the weights become the M operand and
  // the expert's rows the N operand, so a few rows per expert pad a narrow N
  // tile instead of a 64-row M tile.
  using CollectiveMainloop = cute::conditional_t<
      swap_ab,
      typename cutlass::gemm::collective::CollectiveBuilder<
          ArchTag, OperatorClass, ElementAB, LayoutB_Transpose*, AlignmentAB, ElementAB,
          LayoutA_Transpose*, AlignmentAB, ElementAccumulator, TileShape, ClusterShape, Stages,
          KernelSchedule_>::CollectiveOp,
      typename cutlass::gemm::collective::CollectiveBuilder<
          ArchTag, OperatorClass, ElementAB, LayoutA*, AlignmentAB, ElementAB, LayoutB*,
          AlignmentAB, ElementAccumulator, TileShape, ClusterShape, Stages,
          KernelSchedule_>::CollectiveOp>;

  using KernelType =
      cutlass::gemm::kernel::GemmUniversal<ProblemShape, CollectiveMainloop, CollectiveEpilogue>;

  struct GemmKernel : public KernelType {};
};

// ── workspace ────────────────────────────────────────────────────────────────

inline size_t align_up(size_t x, size_t a) { return (x + a - 1) / a * a; }

/// Offsets (bytes, from the aligned workspace base) of the per-group arrays the
/// argument kernel writes; CUTLASS's own workspace follows at `bytes`.
struct ArgsLayout {
  size_t problem_sizes, a_ptrs, b_ptrs, d_ptrs, ab_strides, d_strides, bytes;
};

inline ArgsLayout args_layout(int experts) {
  const size_t e = static_cast<size_t>(experts);
  size_t off = 0;
  auto take = [&](size_t bytes) {
    const size_t at = off;
    off = align_up(off + bytes, kWorkspaceAlign);
    return at;
  };
  ArgsLayout l{};
  l.problem_sizes = take(e * sizeof(UnderlyingProblemShape));
  l.a_ptrs = take(e * sizeof(void*));
  l.b_ptrs = take(e * sizeof(void*));
  l.d_ptrs = take(e * sizeof(void*));
  l.ab_strides = take(e * kStrideBytes);
  l.d_strides = take(e * kStrideBytes);
  l.bytes = off;
  return l;
}

/// CUTLASS's workspace for `Gemm`: per-SM tensor-map copies for A, B and D. It
/// depends on the group count and SM count only, never on the problem shapes.
template <typename Gemm>
size_t cutlass_workspace_bytes(int experts, int sm_count) {
  using GemmKernel = typename Gemm::GemmKernel;
  typename GemmKernel::Arguments args{};
  args.mode = cutlass::gemm::GemmUniversalMode::kGrouped;
  args.problem_shape = ProblemShape{experts, nullptr, nullptr};
  args.hw_info.sm_count = sm_count;
  return GemmKernel::get_workspace_size(args);
}

/// Total scratch `cutlass_group_gemm_caller<Gemm>` needs, including the slack
/// that lets it align an arbitrary workspace pointer.
template <typename Gemm>
size_t group_gemm_workspace_bytes(int experts, int sm_count) {
  return kWorkspaceAlign + args_layout(experts).bytes +
         align_up(cutlass_workspace_bytes<Gemm>(experts, sm_count), kWorkspaceAlign);
}

// ── per-group arguments ──────────────────────────────────────────────────────

// One thread per expert. Expert e owns rows offsets[e]..offsets[e+1] of `a` and
// `out` and the slab b[e]; an empty expert gets an M = 0 (N = 0 when swapped)
// problem, which the group scheduler assigns no tiles. Offsets are clamped into
// [0, rows_cap] so a bad routing table cannot address rows outside the operands.
//
// The arrays are written as the plain values CUTLASS reads them as, like vLLM's
// int32 [E, 3] problem sizes and int64 [E] stride tensors: a problem shape is
// three ints, and each stride holds a single dynamic int64 leading dimension
// (k for A and B, n for D, whichever mode it sits in). Plain parameter types
// also keep nvcc's host stub from having to name types local to this TU.
template <bool kSwapAB, int kElemBytes>
__global__ void __launch_bounds__(kArgsThreads)
    group_gemm_args_kernel(const int32_t* __restrict__ offsets, int experts, int rows_cap, int n,
                           int k, const char* a, const char* b, char* out,
                           int32_t* __restrict__ problem_sizes, const char** __restrict__ a_ptrs,
                           const char** __restrict__ b_ptrs, char** __restrict__ d_ptrs,
                           int64_t* __restrict__ ab_strides, int64_t* __restrict__ d_strides) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  // The GEMM behind this kernel may start its prologue now; it executes
  // griddepcontrol.wait before reading anything written here.
  asm volatile("griddepcontrol.launch_dependents;");
  asm volatile("griddepcontrol.wait;" ::: "memory");  // as a dependent of the permutation
#endif
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= experts) return;
  const int lo = min(max(offsets[e], 0), rows_cap);
  const int hi = min(max(offsets[e + 1], lo), rows_cap);
  const int m = hi - lo;
  int32_t* shape = problem_sizes + 3 * static_cast<int64_t>(e);
  shape[0] = kSwapAB ? n : m;
  shape[1] = kSwapAB ? m : n;
  shape[2] = k;
  ab_strides[e] = k;
  d_strides[e] = n;
  a_ptrs[e] = a + static_cast<int64_t>(lo) * k * kElemBytes;
  b_ptrs[e] = b + static_cast<int64_t>(e) * n * k * kElemBytes;
  d_ptrs[e] = out + static_cast<int64_t>(lo) * n * kElemBytes;
}

// The argument kernel for a batch with fewer rows than experts (a decode step:
// 8 rows over 256 experts). At most `rows_cap` experts can own a row, so the GEMM
// only needs `groups = rows_cap` problems, not one per expert. One block lists the
// non-empty experts, in expert order, into the first slots and pads the rest with
// empty (M = 0) problems. CUTLASS's group scheduler reads every group's problem
// shape once per CTA, 32 groups per dependent global load, so 8 groups cost one
// load where 256 cost eight. Same per-group values as `group_gemm_args_kernel`.
template <bool kSwapAB, int kElemBytes>
__global__ void __launch_bounds__(kArgsThreads)
    group_gemm_args_compact_kernel(const int32_t* __restrict__ offsets, int experts, int groups,
                                   int rows_cap, int n, int k, const char* a, const char* b,
                                   char* out, int32_t* __restrict__ problem_sizes,
                                   const char** __restrict__ a_ptrs,
                                   const char** __restrict__ b_ptrs, char** __restrict__ d_ptrs,
                                   int64_t* __restrict__ ab_strides,
                                   int64_t* __restrict__ d_strides) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
  asm volatile("griddepcontrol.wait;" ::: "memory");  // as a dependent of the permutation
#endif
  constexpr int kWarps = kArgsThreads / 32;
  __shared__ int warp_count[kWarps];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  auto write_group = [&](int g, int e, int lo, int m) {
    int32_t* shape = problem_sizes + 3 * static_cast<int64_t>(g);
    shape[0] = kSwapAB ? n : m;
    shape[1] = kSwapAB ? m : n;
    shape[2] = k;
    ab_strides[g] = k;
    d_strides[g] = n;
    a_ptrs[g] = a + static_cast<int64_t>(lo) * k * kElemBytes;
    b_ptrs[g] = b + static_cast<int64_t>(e) * n * k * kElemBytes;
    d_ptrs[g] = out + static_cast<int64_t>(lo) * n * kElemBytes;
  };
  int listed = 0;  // non-empty experts placed so far; the same in every thread
  for (int e0 = 0; e0 < experts; e0 += kArgsThreads) {
    const int e = e0 + threadIdx.x;
    int lo = 0, m = 0;
    if (e < experts) {
      lo = min(max(offsets[e], 0), rows_cap);
      m = min(max(offsets[e + 1], lo), rows_cap) - lo;
    }
    const unsigned mask = __ballot_sync(0xffffffffu, m > 0);
    if (lane == 0) warp_count[warp] = __popc(mask);
    __syncthreads();
    int before = 0, total = 0;
#pragma unroll
    for (int i = 0; i < kWarps; ++i) {
      before += i < warp ? warp_count[i] : 0;
      total += warp_count[i];
    }
    if (m > 0) {
      // A malformed table can name more non-empty experts than rows_cap; the
      // surplus is dropped rather than written past the arrays.
      const int g = listed + before + __popc(mask & ((1u << lane) - 1u));
      if (g < groups) write_group(g, e, lo, m);
    }
    listed += total;
    __syncthreads();  // warp_count is rewritten by the next chunk
  }
  for (int g = listed + threadIdx.x; g < groups; g += kArgsThreads) write_group(g, 0, 0, 0);
}

// ── launch ───────────────────────────────────────────────────────────────────

/// One grouped GEMM call as the C ABI received it (see cutlass_moe.cu).
struct GroupGemmCall {
  void* out;
  const void* a;
  const void* b;
  const int32_t* offsets;
  int experts, rows_cap, n, k;
  void* workspace;
  size_t workspace_bytes;
  cudaStream_t stream;
  int partition_sms = 0;
};

/// Clusters of `GemmKernel` that can be resident on `device` at once, for the
/// persistent grid size; 0 for 1x1x1 clusters (the grid is then one CTA per
/// SM). Without it CUTLASS sizes clustered grids with a heuristic that assumes
/// H100's 18-SM GPCs, which can oversubscribe other parts and push a cluster
/// into a second wave. Queried once per device, never per call.
template <typename GemmKernel>
cudaError_t max_active_clusters(int device, int smem_bytes, int& clusters) {
  using ClusterShape = typename GemmKernel::ClusterShape;
  constexpr unsigned cx = cute::size<0>(ClusterShape{});
  constexpr unsigned cy = cute::size<1>(ClusterShape{});
  constexpr unsigned cz = cute::size<2>(ClusterShape{});
  clusters = 0;
  if constexpr (cx * cy * cz == 1) {
    return cudaSuccess;
  } else {
    static std::atomic<int> cache[kMaxDevices];  // 0 = not queried yet
    if (device < 0 || device >= kMaxDevices) return cudaSuccess;
    int v = cache[device].load(std::memory_order_relaxed);
    if (v == 0) {
      cudaLaunchAttribute attr = {};
      attr.id = cudaLaunchAttributeClusterDimension;
      attr.val.clusterDim.x = cx;
      attr.val.clusterDim.y = cy;
      attr.val.clusterDim.z = cz;
      cudaLaunchConfig_t cfg = {};
      cfg.gridDim = dim3(cx, cy, cz);
      cfg.blockDim = GemmKernel::get_block_shape();
      cfg.dynamicSmemBytes = static_cast<size_t>(smem_bytes);
      cfg.attrs = &attr;
      cfg.numAttrs = 1;
      const cudaError_t err = cudaOccupancyMaxActiveClusters(
          &v, reinterpret_cast<const void*>(cutlass::device_kernel<GemmKernel>), &cfg);
      if (err != cudaSuccess) return err;
      v = v > 0 ? v : -1;
      cache[device].store(v, std::memory_order_relaxed);
    }
    clusters = v > 0 ? v : 0;
    return cudaSuccess;
  }
}

// vLLM's cutlass_group_gemm_caller without the torch allocations: the argument
// kernel fills the per-group arrays in `c.workspace`, then the grouped GEMM runs
// on device-side problem shapes (host shapes = nullptr), so nothing here reads
// routing data on the host or synchronizes. The GEMM is launched directly with
// cudaLaunchKernelEx (cluster + programmatic-dependent-launch attributes) rather
// than through GemmUniversalAdapter::run, which reports failures as a bare
// cutlass::Status after consuming the CUDA error.
template <typename Gemm>
int cutlass_group_gemm_caller(const GroupGemmCall& c, bool pdl = true) {
  static constexpr bool swap_ab = Gemm::swap_ab;
  using GemmKernel = typename Gemm::GemmKernel;
  using ElementAB = typename Gemm::ElementAB;
  using ElementD = typename Gemm::ElementD;
  using StrideAB = typename GemmKernel::InternalStrideA;
  using StrideC = typename GemmKernel::InternalStrideC;
  using StrideD = typename GemmKernel::InternalStrideD;
  static_assert(std::is_same_v<StrideAB, typename GemmKernel::InternalStrideB>,
                "A and B are both K-major and share one stride array");
  static_assert(std::is_same_v<StrideC, StrideD>, "the (absent) C shares D's strides");
  static_assert(sizeof(StrideAB) == kStrideBytes && sizeof(StrideD) == kStrideBytes,
                "one int64 leading dimension per group");
  static_assert(sizeof(UnderlyingProblemShape) == 3 * sizeof(int32_t), "(M, N, K) as 3 ints");
  static_assert(sizeof(ElementAB) == 2 && std::is_same_v<ElementAB, ElementD>, "16-bit in/out");

  int device = 0, sm_count = 0;
  cudaError_t err = cudaGetDevice(&device);
  if (err == cudaSuccess) {
    err = cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
  }
  if (err != cudaSuccess) return static_cast<int>(err);

  const ArgsLayout layout = args_layout(c.experts);
  const uintptr_t raw = reinterpret_cast<uintptr_t>(c.workspace);
  const uintptr_t base = align_up(raw, kWorkspaceAlign);
  const size_t cutlass_bytes = cutlass_workspace_bytes<Gemm>(c.experts, sm_count);
  if (c.workspace == nullptr ||
      (base - raw) + layout.bytes + cutlass_bytes > c.workspace_bytes) {
    return kErrUnsupported;
  }
  char* ws = reinterpret_cast<char*>(base);
  void* cutlass_ws = ws + layout.bytes;

  // Fewer rows than experts (a decode step): at most `rows_cap` experts own a
  // row, so only that many groups are listed (see group_gemm_args_compact_kernel).
  const bool compact = c.rows_cap < c.experts;
  const int groups = compact ? c.rows_cap : c.experts;
  if (compact) {
    group_gemm_args_compact_kernel<swap_ab, sizeof(ElementAB)><<<1, kArgsThreads, 0, c.stream>>>(
        c.offsets, c.experts, groups, c.rows_cap, c.n, c.k, static_cast<const char*>(c.a),
        static_cast<const char*>(c.b), static_cast<char*>(c.out),
        reinterpret_cast<int32_t*>(ws + layout.problem_sizes),
        reinterpret_cast<const char**>(ws + layout.a_ptrs),
        reinterpret_cast<const char**>(ws + layout.b_ptrs),
        reinterpret_cast<char**>(ws + layout.d_ptrs),
        reinterpret_cast<int64_t*>(ws + layout.ab_strides),
        reinterpret_cast<int64_t*>(ws + layout.d_strides));
  } else {
    const unsigned blocks = static_cast<unsigned>((c.experts + kArgsThreads - 1) / kArgsThreads);
    group_gemm_args_kernel<swap_ab, sizeof(ElementAB)><<<blocks, kArgsThreads, 0, c.stream>>>(
        c.offsets, c.experts, c.rows_cap, c.n, c.k, static_cast<const char*>(c.a),
        static_cast<const char*>(c.b), static_cast<char*>(c.out),
        reinterpret_cast<int32_t*>(ws + layout.problem_sizes),
        reinterpret_cast<const char**>(ws + layout.a_ptrs),
        reinterpret_cast<const char**>(ws + layout.b_ptrs),
        reinterpret_cast<char**>(ws + layout.d_ptrs),
        reinterpret_cast<int64_t*>(ws + layout.ab_strides),
        reinterpret_cast<int64_t*>(ws + layout.d_strides));
  }
  err = cudaGetLastError();
  if (err != cudaSuccess) return static_cast<int>(err);

  auto* problem_sizes = reinterpret_cast<UnderlyingProblemShape*>(ws + layout.problem_sizes);
  auto* a_ptrs = reinterpret_cast<const ElementAB**>(ws + layout.a_ptrs);
  auto* b_ptrs = reinterpret_cast<const ElementAB**>(ws + layout.b_ptrs);
  auto* d_ptrs = reinterpret_cast<ElementD**>(ws + layout.d_ptrs);
  auto* ab_strides = reinterpret_cast<StrideAB*>(ws + layout.ab_strides);
  auto* d_strides = reinterpret_cast<StrideD*>(ws + layout.d_strides);
  typename GemmKernel::MainloopArguments mainloop_args;
  if constexpr (swap_ab) {
    mainloop_args = typename GemmKernel::MainloopArguments{b_ptrs, ab_strides, a_ptrs, ab_strides};
  } else {
    mainloop_args = typename GemmKernel::MainloopArguments{a_ptrs, ab_strides, b_ptrs, ab_strides};
  }
  typename GemmKernel::EpilogueArguments epilogue_args{{}, nullptr, d_strides, d_ptrs, d_strides};
  epilogue_args.thread.alpha = 1.0f;
  epilogue_args.thread.beta = 0.0f;

  const int smem = GemmKernel::SharedStorageSize;
  const void* kernel = reinterpret_cast<const void*>(cutlass::device_kernel<GemmKernel>);
  err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (err != cudaSuccess) return static_cast<int>(err);
  using ClusterShape = typename GemmKernel::ClusterShape;
  constexpr int cluster_size = cute::size(ClusterShape{});
  int clusters = 0;
  err = max_active_clusters<GemmKernel>(device, smem, clusters);
  if (err != cudaSuccess) return static_cast<int>(err);
  // Allocate scratch for a whole-device launch so it can be reused across
  // placements. Give the persistent scheduler the SM count of this stream.
  const int launch_sms = c.partition_sms > 0 ? std::min(c.partition_sms, sm_count) : sm_count;
  const cutlass::KernelHardwareInfo hw_info{device, launch_sms,
                                            std::min(clusters, launch_sms / cluster_size)};

  typename GemmKernel::Arguments args{cutlass::gemm::GemmUniversalMode::kGrouped,
                                      ProblemShape{groups, problem_sizes, nullptr},
                                      mainloop_args, epilogue_args, hw_info};
  if (!GemmKernel::can_implement(args)) return kErrUnsupported;
  if (GemmKernel::initialize_workspace(args, cutlass_ws, c.stream) != cutlass::Status::kSuccess) {
    return kErrUnsupported;
  }
  typename GemmKernel::Params params = GemmKernel::to_underlying_arguments(args, cutlass_ws);

  cudaLaunchAttribute attrs[2] = {};
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim.x = cute::size<0>(ClusterShape{});
  attrs[0].val.clusterDim.y = cute::size<1>(ClusterShape{});
  attrs[0].val.clusterDim.z = cute::size<2>(ClusterShape{});
  attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[1].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = GemmKernel::get_grid_shape(params);
  cfg.blockDim = GemmKernel::get_block_shape();
  cfg.dynamicSmemBytes = static_cast<size_t>(smem);
  cfg.stream = c.stream;
  cfg.attrs = attrs;
  cfg.numAttrs = pdl ? 2 : 1;
  void* kernel_params[] = {&params};
  err = cudaLaunchKernelExC(&cfg, kernel, kernel_params);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();  // the launch error is returned; do not leave it pending
    return static_cast<int>(err);
  }
  return static_cast<int>(cudaGetLastError());
}

}  // namespace
