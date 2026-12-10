// BF16/F16 expert GEMM for the mixture-of-experts layer: CUTLASS 3.x ptr-array
// grouped GEMM (sm90a, TMA + warp-specialized WGMMA) over expert-contiguous rows.
//
// Adapted from vLLM v0.27.1 (Apache-2.0, https://github.com/vllm-project/vllm):
//   csrc/libtorch_stable/quantization/w8a8/cutlass/moe/grouped_mm_c3x.cuh
//   csrc/libtorch_stable/quantization/w8a8/cutlass/moe/grouped_mm_c3x_sm90.cu
//   csrc/libtorch_stable/quantization/w8a8/cutlass/moe/get_group_starts.cuh
//   csrc/libtorch_stable/quantization/w8a8/cutlass/moe/moe_data.cu
//   (driven as in vllm/model_executor/layers/fused_moe/experts/cutlass_moe.py)
// vLLM instantiates this GEMM only for FP8 inputs. What changed:
//   * bf16/f16 inputs and output (same dtype); f32 accumulation.
//   * No FP8 scales: the epilogue is a plain linear combination with alpha = 1,
//     beta = 0 and no C operand (ElementC = void), replacing ScaledEpilogueArray.
//   * Our own device kernel (group_gemm_args_kernel, cutlass_moe.cuh) turns the
//     int32 expert offsets into per-expert problem shapes ((m_e, n, k), or
//     (n, m_e, k) for swap-AB configs) and A/B/D pointer and stride arrays inside
//     the caller's workspace, so nothing is allocated, nothing is read back and
//     the whole call is CUDA-graph capturable. vLLM splits this across
//     get_group_gemm_starts and compute_problem_sizes_from_expert_offsets and
//     allocates the arrays with torch.
//   * Tile, cluster and schedule configs re-chosen for bf16 and tuned on an H20
//     (78 SMs, ~148 TFLOPS bf16 dense, 4 TB/s): see the config table below.
//   * The GEMM is launched as a programmatic dependent (PDL) of the argument
//     kernel; launch errors come back as the real cudaError_t.
//
// Plain C ABI like the other velos kernels (common.cuh): a dtype code
// (1 = f16, 2 = bf16), a cudaError_t-as-int return, -1 for an unknown dtype and
// -2 for a shape, alignment or workspace this code cannot run.

#include "cutlass_moe.cuh"

#include <algorithm>

namespace {

using cutlass::arch::Sm90;
using Pingpong = cutlass::gemm::KernelPtrArrayTmaWarpSpecializedPingpong;
using PingpongEpilogue = cutlass::epilogue::PtrArrayTmaWarpSpecializedPingpong;

// ── configs ──────────────────────────────────────────────────────────────────
//
// Tuned on an H20 (78 SMs, E = 256, top-8, n in {512, 1024, 2048}, k in {256,
// 512, 2048}) from a sweep of ~60 tile/cluster/schedule/swap combinations.
// fp8's 128-wide K tile is 64 bf16 elements (the same 128-byte swizzle row).
// What the sweep showed:
//   * Every winner is swap-AB pingpong with a 1x1x1 cluster. The H20's tensor
//     cores are slow enough that a narrow token tile (N = 16 or 32) costs
//     little MMA efficiency, while it pads far less than a 64-row M tile; even
//     at 256 rows per expert, 128x32 beat vLLM's default 64x256 (non-swapped,
//     cluster 1x2) by 4-5%.
//   * Few rows per expert (<= 8, i.e. up to 256 tokens here) is weight-bandwidth
//     bound: a 16-wide token tile, with as many weight bytes per tile as k
//     allows. For k <= 512 a 256-row weight tile amortizes the per-tile
//     epilogue and tensor-map switch over 2x the bytes (down projections: up to
//     20% faster than 128x16); for large k a 64-row tile with K = 256 keeps more
//     CTAs busy when only a handful of experts are touched.
//   * More rows per expert is compute-bound: a 32-wide token tile, 256 weight
//     rows when k <= 512 (fewer, larger tiles), 128 rows otherwise.
//   * Clusters (1x2, 2x1) and cooperative schedules were at best ~1% better on
//     a few shapes; vLLM's n >= 8192 / k >= 8192 branches have no H20 shape to
//     tune against and are not instantiated.

template <typename InType>
struct sm90_16bit_config_M8_K512 {
  // rows per expert in [0, 8], k <= 512
  using KernelSchedule = Pingpong;
  using EpilogueSchedule = PingpongEpilogue;
  using TileShape = cute::Shape<cute::_256, cute::_16, cute::_128>;
  using ClusterShape = cute::Shape<cute::_1, cute::_1, cute::_1>;
  using Cutlass3xGemm = cutlass_3x_group_gemm<InType, Sm90, TileShape, ClusterShape,
                                              KernelSchedule, EpilogueSchedule, true>;
};

template <typename InType>
struct sm90_16bit_config_M8 {
  // rows per expert in [0, 8], k > 512
  using KernelSchedule = Pingpong;
  using EpilogueSchedule = PingpongEpilogue;
  using TileShape = cute::Shape<cute::_64, cute::_16, cute::_256>;
  using ClusterShape = cute::Shape<cute::_1, cute::_1, cute::_1>;
  using Cutlass3xGemm = cutlass_3x_group_gemm<InType, Sm90, TileShape, ClusterShape,
                                              KernelSchedule, EpilogueSchedule, true>;
};

template <typename InType>
struct sm90_16bit_config_default_K512 {
  // rows per expert in (8, inf), k <= 512
  using KernelSchedule = Pingpong;
  using EpilogueSchedule = PingpongEpilogue;
  using TileShape = cute::Shape<cute::_256, cute::_32, cute::_64>;
  using ClusterShape = cute::Shape<cute::_1, cute::_1, cute::_1>;
  using Cutlass3xGemm = cutlass_3x_group_gemm<InType, Sm90, TileShape, ClusterShape,
                                              KernelSchedule, EpilogueSchedule, true>;
};

template <typename InType>
struct sm90_16bit_config_default {
  // rows per expert in (8, inf), k > 512
  using KernelSchedule = Pingpong;
  using EpilogueSchedule = PingpongEpilogue;
  using TileShape = cute::Shape<cute::_128, cute::_32, cute::_64>;
  using ClusterShape = cute::Shape<cute::_1, cute::_1, cute::_1>;
  using Cutlass3xGemm = cutlass_3x_group_gemm<InType, Sm90, TileShape, ClusterShape,
                                              KernelSchedule, EpilogueSchedule, true>;
};

// ── dispatch ─────────────────────────────────────────────────────────────────

/// vLLM keys on m alone, which assumes one expert count; the tile choice
/// really follows the rows each expert gets, so m is taken per expert.
constexpr int kSmallRowsPerExpert = 8;
constexpr int kShortK = 512;

template <typename InType>
int run_cutlass_moe_mm_sm90(const GroupGemmCall& c, int m) {
  using Cutlass3xGemmM8K512 = typename sm90_16bit_config_M8_K512<InType>::Cutlass3xGemm;
  using Cutlass3xGemmM8 = typename sm90_16bit_config_M8<InType>::Cutlass3xGemm;
  using Cutlass3xGemmDefaultK512 = typename sm90_16bit_config_default_K512<InType>::Cutlass3xGemm;
  using Cutlass3xGemmDefault = typename sm90_16bit_config_default<InType>::Cutlass3xGemm;
  const int64_t rows_per_expert = (static_cast<int64_t>(m) + c.experts - 1) / c.experts;
  if (rows_per_expert <= kSmallRowsPerExpert) {
    return c.k <= kShortK ? cutlass_group_gemm_caller<Cutlass3xGemmM8K512>(c)
                          : cutlass_group_gemm_caller<Cutlass3xGemmM8>(c);
  }
  return c.k <= kShortK ? cutlass_group_gemm_caller<Cutlass3xGemmDefaultK512>(c)
                        : cutlass_group_gemm_caller<Cutlass3xGemmDefault>(c);
}

/// Scratch the largest config needs, so one workspace serves every dispatch.
template <typename InType>
size_t workspace_bytes_sm90(int experts, int sm_count) {
  using Cutlass3xGemmM8K512 = typename sm90_16bit_config_M8_K512<InType>::Cutlass3xGemm;
  using Cutlass3xGemmM8 = typename sm90_16bit_config_M8<InType>::Cutlass3xGemm;
  using Cutlass3xGemmDefaultK512 = typename sm90_16bit_config_default_K512<InType>::Cutlass3xGemm;
  using Cutlass3xGemmDefault = typename sm90_16bit_config_default<InType>::Cutlass3xGemm;
  return std::max({group_gemm_workspace_bytes<Cutlass3xGemmM8K512>(experts, sm_count),
                   group_gemm_workspace_bytes<Cutlass3xGemmM8>(experts, sm_count),
                   group_gemm_workspace_bytes<Cutlass3xGemmDefaultK512>(experts, sm_count),
                   group_gemm_workspace_bytes<Cutlass3xGemmDefault>(experts, sm_count)});
}

constexpr int kDtypeF16 = 1;
constexpr int kDtypeBf16 = 2;
/// SM count assumed when the device cannot be queried (sizes the per-SM
/// tensor-map copies generously).
constexpr int kFallbackSmCount = 256;

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

}  // namespace

// ── C ABI ────────────────────────────────────────────────────────────────────

// Bytes of device scratch velos_cutlass_moe_gemm needs for `experts` groups
// (problem sizes, pointer and stride arrays, CUTLASS's own workspace), rounded
// up; must not depend on the routing.
extern "C" size_t velos_cutlass_moe_gemm_workspace_size(int experts) {
  if (experts <= 0) return 0;
  int device = 0, sm_count = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
      sm_count <= 0) {
    (void)cudaGetLastError();
    sm_count = kFallbackSmCount;
  }
  const size_t bytes = std::max(workspace_bytes_sm90<cutlass::half_t>(experts, sm_count),
                                workspace_bytes_sm90<cutlass::bfloat16_t>(experts, sm_count));
  return align_up(bytes, kWorkspaceAlign);
}

// Grouped GEMM over expert-contiguous rows: for each expert e, rows
// offsets[e]..offsets[e+1] of `a` ([rows_cap, k] row-major) times b[e] ([n, k]
// row-major, so out = a · b[e]^T) into the same rows of `out` ([rows_cap, n]
// row-major). `expert_offsets` is [experts + 1] int32 in device memory
// (non-decreasing, offsets[experts] <= rows_cap); experts may be empty.
// `m_hint` is the host-known number of rows in use (tokens*topk), the config
// dispatch key (like vLLM's m). dtype: 1 = f16, 2 = bf16.
// Returns cudaError_t as int; -1 unknown dtype; -2 unsupported shape/alignment
// or workspace too small.
//
// `m_hint` only selects the config; the result never depends on it. Rows past
// offsets[experts] are neither read nor written. n and k must be multiples of 8
// and a, b, out 16-byte aligned (TMA). `partition_sms` is the stream's Green
// Context SM count, or zero for a whole-device stream.
extern "C" int velos_cutlass_moe_gemm(void* out, const void* a, const void* b,
                                      const int32_t* expert_offsets, int experts, int rows_cap,
                                      int n, int k, int m_hint, int dtype, void* workspace,
                                      size_t workspace_bytes, cudaStream_t stream, int partition_sms) {
  if (dtype != kDtypeF16 && dtype != kDtypeBf16) return kErrUnknownDtype;
  if (experts < 0 || rows_cap < 0 || n < 0 || k < 0 || m_hint < 0) return kErrUnsupported;
  if (experts == 0 || rows_cap == 0 || n == 0) return 0;  // no output element to compute
  if (k == 0 || n % 8 != 0 || k % 8 != 0) return kErrUnsupported;
  if (!out || !a || !b || !expert_offsets || !aligned16(out) || !aligned16(a) || !aligned16(b)) {
    return kErrUnsupported;
  }
  const GroupGemmCall c{out, a, b, expert_offsets, experts, rows_cap, n, k,
                        workspace, workspace_bytes, stream, partition_sms};
  return dtype == kDtypeBf16 ? run_cutlass_moe_mm_sm90<cutlass::bfloat16_t>(c, m_hint)
                             : run_cutlass_moe_mm_sm90<cutlass::half_t>(c, m_hint);
}
