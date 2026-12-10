// FlashInfer v0.6.18 Hopper (SM90, FA3-style) batch prefill over a paged KV cache,
// behind a plain C ABI that mirrors the FA2 wrapper in `flashinfer_ffi.cu`: size the
// scheduler's workspace, plan on the host, run on the device.
//
// FlashInfer defines the Hopper kernels' params structs and dispatch functions under
// the same names as the FA2 ones (`BatchPrefillPagedParams`,
// `BatchPrefillWithPagedKVCacheDispatched`, in namespace `flashinfer`), so the two
// cannot share a translation unit, and two same-named templates with different
// bodies must not meet in one program either. This file therefore renames the
// namespace before any FlashInfer header is read: everything here lives in
// `flashinfer_sm90`, and no symbol of this object collides with `flashinfer_ffi.cu`.
//
// Scope (one shipped configuration, like the FA2 wrapper): bf16, head_dim 256
// (qk == vo), GQA, causal or full mask, no sliding window, no logits soft cap. The
// kernel does not fuse the query heads of a KV group, so it pays off for chunks of
// many query rows; the caller keeps the FA2 path for decode-sized batches.
#define flashinfer flashinfer_sm90

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <vector>

#include "launch_lock.h"

#include <flashinfer/allocator.h>
#include <flashinfer/layout.cuh>
#include <flashinfer/utils.cuh>
#include <flashinfer/attention/mask.cuh>
#include <flashinfer/attention/scheduler.cuh>
#include <flashinfer/attention/hopper/attention_updater.cuh>
#include <flashinfer/attention/hopper/variant_helper.cuh>
#include <flashinfer/attention/hopper/variants.cuh>
#include <flashinfer/attention/hopper/default_params.cuh>
#include <flashinfer/attention/hopper/prefill_sm90.cuh>
#include <flashinfer/cutlass_utils.cuh>

namespace {

using DTypeQ = flashinfer::cutlass_dtype_t<nv_bfloat16>;
using DTypeKV = DTypeQ;
using DTypeO = DTypeQ;
using IdType = int32_t;
using Params = flashinfer::BatchPrefillPagedParams<DTypeQ, DTypeKV, DTypeO, IdType>;
using Variant = flashinfer::DefaultAttention</*use_logits_soft_cap=*/false>;

constexpr uint32_t kHeadDim = 256;
constexpr int kCtaTileQ = 128;  // the scheduler's query tile for head_dim 256
constexpr int kInvalidGraphPlan = -3;
constexpr int kUnsupported = -4;

int num_sms() {
  int dev = 0, n = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
  return n;
}

// Unlike the eager allocation, the graph allocation must depend only on the
// capture's fixed shape, including its padding request. Keep the arithmetic in
// 64 bits: PrefillSM90Plan stores work counts and offsets within the schedule as
// int32_t, even though this ABI receives unsigned shape arguments.
int graph_workspace_bytes(uint32_t total_num_rows, uint32_t batch_size,
                          uint32_t num_qo_heads, size_t* out_int_bytes) {
  if (out_int_bytes == nullptr || batch_size == 0 || num_qo_heads == 0 ||
      total_num_rows > static_cast<uint32_t>(std::numeric_limits<IdType>::max()) ||
      batch_size > static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
      num_qo_heads > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
    return kInvalidGraphPlan;
  }
  const int64_t max_per_head =
      (static_cast<int64_t>(total_num_rows) + kCtaTileQ - 1) / kCtaTileQ + batch_size - 1;
  const int64_t max_works = max_per_head > 4096 ? max_per_head : max_per_head * num_qo_heads;
  if (max_works > std::numeric_limits<IdType>::max()) return kInvalidGraphPlan;

  int device = 0, sm_count = 0;
  cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess) return static_cast<int>(status);
  status = cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
  if (status != cudaSuccess) return static_cast<int>(status);
  if (sm_count <= 0) return kInvalidGraphPlan;

  // Each of the seven per-work arrays and work_indptr is 16-byte aligned.
  // Reserve the same conservative alignment slack as the eager sizing ABI.
  const uint64_t bytes = 7 * (sizeof(IdType) * static_cast<uint64_t>(max_works) + 16) +
                         sizeof(IdType) * (static_cast<uint64_t>(sm_count) + 1) + 16 + 256;
  if (bytes > std::numeric_limits<size_t>::max()) return kInvalidGraphPlan;
  *out_int_bytes = static_cast<size_t>(bytes);
  return 0;
}

}  // namespace

extern "C" {

// Bytes of device int workspace (and of the pinned staging buffer, which mirrors
// it) the Hopper scheduler needs for this batch. There is no float workspace: the
// kernel is persistent and does not split the KV range. Returns -1 for a head_dim
// other than 256.
int flashinfer_sm90_workspace_size(const int32_t* qo_indptr_h, uint32_t batch_size,
                                   uint32_t total_num_rows, uint32_t num_qo_heads,
                                   uint32_t head_dim, size_t* out_int_bytes) {
  if (head_dim != kHeadDim) return -1;
  int64_t works_per_head = 0;
  for (uint32_t i = 0; i < batch_size; ++i) {
    const int64_t qo_len = qo_indptr_h[i + 1] - qo_indptr_h[i];
    works_per_head += (qo_len + kCtaTileQ - 1) / kCtaTileQ;
  }
  // Same rule as PrefillSM90Plan: one schedule shared by all heads once it is long.
  const int64_t max_per_head = (total_num_rows + kCtaTileQ - 1) / kCtaTileQ + batch_size - 1;
  const int64_t works = max_per_head > 4096 ? works_per_head : works_per_head * num_qo_heads;
  // Seven per-work arrays and the per-CTA work_indptr, each 16-byte aligned.
  *out_int_bytes = static_cast<size_t>(7 * (4 * works + 16) + 4 * (num_sms() + 1) + 16 + 256);
  return 0;
}

// Graph counterpart: no actual qo_indptr is needed to size the workspace. The
// caller keeps rows, batch (including padding), heads, device and workspace
// addresses fixed for the lifetime of the captured graph.
int flashinfer_sm90_graph_workspace_size(uint32_t total_num_rows, uint32_t batch_size,
                                         uint32_t num_qo_heads, uint32_t head_dim,
                                         size_t* out_int_bytes) {
  if (head_dim != kHeadDim) return -1;
  return graph_workspace_bytes(total_num_rows, batch_size, num_qo_heads, out_int_bytes);
}

// Host-side scheduling. `kv_len_h` is the KV length in tokens per request (pages
// are not enough: the last page is partly filled). Writes the scheduler's arrays to
// the device int workspace via the pinned buffer and serialises the plan into
// `plan_info_out` (9 int64s).
int flashinfer_sm90_plan(void* int_ws, void* pinned_int_ws, size_t int_ws_bytes,
                         const int32_t* qo_indptr_h, const int32_t* kv_page_indptr_h,
                         const int32_t* kv_len_h, uint32_t total_num_rows, uint32_t batch_size,
                         uint32_t num_qo_heads, uint32_t num_kv_heads, uint32_t head_dim,
                         uint32_t page_size, int32_t causal, void* stream,
                         int64_t* plan_info_out, int partition_sms) {
  if (head_dim != kHeadDim) return -1;
  if (num_kv_heads == 0 || num_qo_heads % num_kv_heads != 0) return -2;
  flashinfer::PrefillPlanSM90Info plan_info;
  cudaError_t status = flashinfer::PrefillSM90Plan<IdType>(
      /*float_buffer=*/nullptr, /*float_workspace_size_in_bytes=*/0, int_ws, pinned_int_ws,
      int_ws_bytes, plan_info, const_cast<IdType*>(qo_indptr_h),
      const_cast<IdType*>(kv_page_indptr_h), const_cast<IdType*>(kv_len_h), total_num_rows,
      batch_size, num_qo_heads, num_kv_heads, kHeadDim, kHeadDim, page_size, causal != 0,
      /*enable_cuda_graph=*/false, /*sizeof_dtype_o=*/2, static_cast<cudaStream_t>(stream), partition_sms);
  if (status != cudaSuccess) return static_cast<int>(status);
  const std::vector<int64_t> v = plan_info.ToVector();
  for (size_t i = 0; i < v.size(); ++i) plan_info_out[i] = v[i];
  return 0;
}

// Refill the schedule before graph replay, using the capture's fixed total rows
// and batch size. Actual request lengths may change, including the padding
// request. Upstream's graph planner reserves the maximum possible tile count
// for this fixed shape, so all nine plan fields and kernel argument pointers
// stay fixed; work_indptr determines which entries are active on this step.
// No valid-mask parameter is needed by the Hopper persistent scheduler.
int flashinfer_sm90_graph_plan(void* int_ws, void* pinned_int_ws, size_t int_ws_bytes,
                               const int32_t* qo_indptr_h, const int32_t* kv_page_indptr_h,
                               const int32_t* kv_len_h, uint32_t total_num_rows,
                               uint32_t batch_size, uint32_t num_qo_heads,
                               uint32_t num_kv_heads, uint32_t head_dim, uint32_t page_size,
                               int32_t causal, void* stream, int64_t* plan_info_out,
                               int partition_sms) {
  if (head_dim != kHeadDim) return -1;
  if (num_kv_heads == 0 || num_qo_heads % num_kv_heads != 0) return -2;
  if (int_ws == nullptr || pinned_int_ws == nullptr || qo_indptr_h == nullptr ||
      kv_page_indptr_h == nullptr || kv_len_h == nullptr || plan_info_out == nullptr ||
      page_size == 0 || page_size > static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
      reinterpret_cast<uintptr_t>(int_ws) % 16 != 0 ||
      reinterpret_cast<uintptr_t>(pinned_int_ws) % 16 != 0) {
    return kInvalidGraphPlan;
  }
  size_t required_bytes = 0;
  const int size_status =
      graph_workspace_bytes(total_num_rows, batch_size, num_qo_heads, &required_bytes);
  if (size_status != 0) return size_status;
  if (int_ws_bytes < required_bytes || qo_indptr_h[0] != 0 || kv_page_indptr_h[0] < 0) {
    return kInvalidGraphPlan;
  }
  for (uint32_t i = 0; i < batch_size; ++i) {
    const int64_t qo_start = qo_indptr_h[i], qo_end = qo_indptr_h[i + 1];
    const int64_t page_start = kv_page_indptr_h[i], page_end = kv_page_indptr_h[i + 1];
    if (qo_end < qo_start || qo_end > total_num_rows || page_end < page_start ||
        kv_len_h[i] < 0 || static_cast<int64_t>(kv_len_h[i]) >
                                 (page_end - page_start) * page_size) {
      return kInvalidGraphPlan;
    }
  }

  // Catch host allocation/validation exceptions inside the C ABI. CUDA errors
  // retain their normal positive cudaError_t return codes.
  try {
    flashinfer::PrefillPlanSM90Info plan_info;
    const cudaError_t status = flashinfer::PrefillSM90Plan<IdType>(
        /*float_buffer=*/nullptr, /*float_workspace_size_in_bytes=*/0, int_ws, pinned_int_ws,
        int_ws_bytes, plan_info, const_cast<IdType*>(qo_indptr_h),
        const_cast<IdType*>(kv_page_indptr_h), const_cast<IdType*>(kv_len_h), total_num_rows,
        batch_size, num_qo_heads, num_kv_heads, kHeadDim, kHeadDim, page_size, causal != 0,
        /*enable_cuda_graph=*/true, /*sizeof_dtype_o=*/2, static_cast<cudaStream_t>(stream), partition_sms);
    if (status != cudaSuccess) return static_cast<int>(status);
    const std::vector<int64_t> v = plan_info.ToVector();
    for (size_t i = 0; i < v.size(); ++i) plan_info_out[i] = v[i];
    return 0;
  } catch (const std::exception&) {
    return kInvalidGraphPlan;
  }
}

// Device-side launch. Tensor conventions are those of `flashinfer_prefill_run`
// (the FA2 wrapper): q [rows, num_qo_heads, 256] with strides q_stride_n/q_stride_h;
// paged K/V with the first three dim strides in k_strides/v_strides and `layout`
// 0 = NHD, 1 = HND; o [rows, num_qo_heads, 256] contiguous. Returns `kUnsupported`
// (before launching) when K and V do not share page and row strides, which the
// kernel's paged loader requires.
int flashinfer_sm90_run(void* int_ws, const int64_t* plan_info_vec, const void* q,
                        const void* k_data, const void* v_data, const int64_t* k_strides,
                        const int64_t* v_strides, const int32_t* kv_page_indices_d, void* o,
                        float* lse, uint32_t num_qo_heads, uint32_t num_kv_heads,
                        uint32_t page_size, uint32_t head_dim, int64_t q_stride_n,
                        int64_t q_stride_h, int32_t layout, float sm_scale, int32_t causal,
                        uint32_t total_num_rows, void* stream, int partition_sms) {
  LaunchGuard guard;  // see launch_lock.h
  if (head_dim != kHeadDim) return -1;
  if (num_kv_heads == 0 || num_qo_heads % num_kv_heads != 0) return -2;
  flashinfer::PrefillPlanSM90Info plan_info;
  plan_info.FromVector(std::vector<int64_t>(plan_info_vec, plan_info_vec + 9));

  const bool nhd = layout == 0;
  Params params{};
  params.q_ptr = const_cast<DTypeQ*>(static_cast<const DTypeQ*>(q));
  params.k_ptr = const_cast<DTypeKV*>(static_cast<const DTypeKV*>(k_data));
  params.v_ptr = const_cast<DTypeKV*>(static_cast<const DTypeKV*>(v_data));
  params.o_ptr = static_cast<DTypeO*>(o);
  params.lse_ptr = lse;
  params.q_stride_n = q_stride_n;
  params.q_stride_h = q_stride_h;
  params.o_stride_n = static_cast<int64_t>(num_qo_heads) * kHeadDim;
  params.o_stride_h = kHeadDim;
  // k_strides = (page, dim1, dim2): NHD is (page, token, head), HND (page, head, token).
  params.k_page_stride = k_strides[0];
  params.v_page_stride = v_strides[0];
  params.k_stride_n = nhd ? k_strides[1] : k_strides[2];
  params.k_stride_h = nhd ? k_strides[2] : k_strides[1];
  params.v_stride_n = nhd ? v_strides[1] : v_strides[2];
  params.v_stride_h = nhd ? v_strides[2] : v_strides[1];
  if (params.k_page_stride != params.v_page_stride || params.k_stride_n != params.v_stride_n) {
    return kUnsupported;
  }
  params.nnz_qo = total_num_rows;
  params.num_qo_heads = static_cast<int>(num_qo_heads);
  params.num_kv_heads = static_cast<int>(num_kv_heads);
  params.group_size = static_cast<int>(num_qo_heads / num_kv_heads);
  params.page_size = static_cast<int>(page_size);
  params.window_left = -1;
  params.causal = causal != 0;
  params.additional_params.logits_soft_cap = 0.0f;
  params.additional_params.sm_scale =
      sm_scale > 0.0f ? sm_scale : 1.0f / std::sqrt(static_cast<float>(kHeadDim));

  params.qo_tile_indices =
      flashinfer::GetPtrFromBaseOffset<IdType>(int_ws, plan_info.qo_tile_indices_offset);
  params.qo_indptr = flashinfer::GetPtrFromBaseOffset<IdType>(int_ws, plan_info.qo_indptr_offset);
  params.kv_indptr = flashinfer::GetPtrFromBaseOffset<IdType>(int_ws, plan_info.kv_indptr_offset);
  params.qo_lens = flashinfer::GetPtrFromBaseOffset<IdType>(int_ws, plan_info.qo_len_offset);
  params.kv_lens = flashinfer::GetPtrFromBaseOffset<IdType>(int_ws, plan_info.kv_len_offset);
  params.head_indices =
      flashinfer::GetPtrFromBaseOffset<IdType>(int_ws, plan_info.head_indices_offset);
  params.work_indptr =
      flashinfer::GetPtrFromBaseOffset<IdType>(int_ws, plan_info.work_indptr_offset);
  params.batch_indices =
      flashinfer::GetPtrFromBaseOffset<IdType>(int_ws, plan_info.batch_indices_offset);
  params.kv_indices = const_cast<IdType*>(kv_page_indices_d);

  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  using flashinfer::MaskMode;
  cudaError_t status = cudaSuccess;
#define VELOS_SM90_LAUNCH(MASK, SAME)                                                         \
  status = flashinfer::BatchPrefillWithPagedKVCacheDispatched<                                \
      kHeadDim, kHeadDim, MASK, /*LEFT_SLIDING_WINDOW=*/false, SAME, Variant, Params>(        \
      params, /*enable_pdl=*/false, s, partition_sms)
  if (causal) {
    if (plan_info.same_schedule_for_all_heads) VELOS_SM90_LAUNCH(MaskMode::kCausal, true);
    else VELOS_SM90_LAUNCH(MaskMode::kCausal, false);
  } else {
    if (plan_info.same_schedule_for_all_heads) VELOS_SM90_LAUNCH(MaskMode::kNone, true);
    else VELOS_SM90_LAUNCH(MaskMode::kNone, false);
  }
#undef VELOS_SM90_LAUNCH
  return static_cast<int>(status);
}

}  // extern "C"
