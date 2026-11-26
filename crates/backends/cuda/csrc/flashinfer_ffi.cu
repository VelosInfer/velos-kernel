// FlashInfer v0.6.18 FFI wrapper — full_attention (softmax GQA) operator.
//
// Scope of this first version (locked to the 10 full_attention layers of
// Qwen3.5-MoE; the 30 Gated-DeltaNet linear-attention layers are a separate
// later workstream):
//
//   * bf16 core, fp32 accumulation
//   * head_dim = 256 (qk == vo), GQA (num_qo_heads / num_kv_heads groups)
//   * causal masking (optionally non-causal)
//   * PAGED KV cache + RAGGED query  ->  this is the vLLM-usable shape:
//       - chunked prefill      : each request's query is an arbitrary chunk
//                                (qo_indptr per-request length), attending to
//                                all KV already resident in its pages.
//       - mixed chunk + decode : a decode row is simply qo_len == 1 in the same
//                                qo_indptr; BatchPrefillWithPagedKVCache handles
//                                heterogeneous qo lengths in one batch.
//   * output-gate, M-RoPE and FP8 weight dequant stay OUTSIDE this kernel — the
//     attention core is plain bf16 softmax attention.
//
// This mirrors FlashInfer's own torch binding (csrc/batch_prefill.cu) but with a
// plain C ABI so the Rust HAL can drive it: a host-side `plan` (scheduler /
// work-partition) + a device-side `run` (kernel launch), sharing a caller-owned
// workspace. Because the launcher template is defined header-only in
// prefill.cuh, compiling this single .cu instantiates the kernel (that is the
// multi-minute nvcc step scripts/build_flashinfer.sh performs offline).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <vector>

#include "launch_lock.h"

#include <flashinfer/allocator.h>
#include <flashinfer/fastdiv.cuh>
#include <flashinfer/layout.cuh>
#include <flashinfer/norm.cuh>
#include <flashinfer/page.cuh>
#include <flashinfer/pos_enc.cuh>
#include <flashinfer/utils.cuh>
#include <flashinfer/attention/mask.cuh>
#include <flashinfer/attention/variants.cuh>
#include <flashinfer/attention/scheduler.cuh>
#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/prefill.cuh>

namespace {

using DTypeQ = nv_bfloat16;
using DTypeKV = nv_bfloat16;
using DTypeO = nv_bfloat16;
using IdType = int32_t;

using flashinfer::MaskMode;
using flashinfer::PosEncodingMode;
using flashinfer::PrefillPlanInfo;
using flashinfer::QKVLayout;

// Single shipped configuration: head_dim 256, bf16. Kept as a compile-time
// constant so the (bf16, 256, causal/non-causal) kernel is the only thing nvcc
// instantiates — matches the default FA2 AOT set (flashinfer/aot.py: (256,256)).
constexpr uint32_t kHeadDim = 256;

// Returned when the scheduler refuses a batch. FlashInfer reports bad input by
// throwing, which must not cross this C ABI, so the plan entry points catch it.
// In graph mode that is a request whose query length differs from
// `uniform_q_len`, or a batch that no longer fits the padded grid.
constexpr int kPlanRejected = -5;

using Params = flashinfer::BatchPrefillPagedParams<DTypeQ, DTypeKV, DTypeO, IdType>;

// No custom mask / sliding window / logits soft-cap / alibi for full_attention.
using AttentionVariant =
    flashinfer::DefaultAttention</*use_custom_mask=*/false, /*use_sliding_window=*/false,
                                 /*use_logits_soft_cap=*/false, /*use_alibi=*/false>;

}  // namespace

extern "C" {

// ---------------------------------------------------------------------------
// Phase 0: workspace sizing.
//
// Computes the float / int scratch the scheduler needs for this batch shape.
// The caller allocates three buffers before calling `plan`:
//   * device float workspace  (>= *out_float_ws_bytes; 0 when no split-KV)
//   * device int   workspace  (>= *out_int_ws_bytes)
//   * pinned-host int staging buffer (same size as the device int workspace)
//
// `qo_indptr_h` / `kv_page_indptr_h` are HOST pointers ([batch_size + 1]).
// `kv_page_indptr_h` is in units of PAGES (paged_kv_indptr), not tokens — the
// scheduler reads page counts and multiplies its chunk size by page_size.
// Returns a cudaError_t as int (0 == cudaSuccess).
// ---------------------------------------------------------------------------
// `enable_cuda_graph` / `uniform_q_len` select graph-stable planning (see the
// plan notes below); `uniform_q_len` is only read when `enable_cuda_graph` is set,
// and 0 there means "ragged": tiles are sized for the batch's worst case.
int flashinfer_prefill_workspace_size(const int32_t* qo_indptr_h, const int32_t* kv_page_indptr_h,
                                      uint32_t total_num_rows, uint32_t batch_size,
                                      uint32_t num_qo_heads, uint32_t num_kv_heads,
                                      uint32_t head_dim, uint32_t page_size, void* stream,
                                      int32_t enable_cuda_graph, int64_t uniform_q_len,
                                      size_t* out_float_ws_bytes, size_t* out_int_ws_bytes) {
  if (head_dim != kHeadDim) return -1;
  size_t float_ws = 0, int_ws = 0;
  cudaError_t status;
  try {
    status = flashinfer::PrefillPlanWorkspaceSize<IdType>(
        float_ws, int_ws, const_cast<IdType*>(qo_indptr_h), const_cast<IdType*>(kv_page_indptr_h),
        total_num_rows, batch_size, num_qo_heads, num_kv_heads, head_dim, head_dim, page_size,
        /*enable_cuda_graph=*/enable_cuda_graph != 0, /*sizeof_dtype_o=*/2, /*window_left=*/-1,
        /*fixed_split_size=*/-1, /*disable_split_kv=*/false, /*num_colocated_ctas=*/0,
        /*uniform_q_len=*/enable_cuda_graph != 0 ? uniform_q_len : 0,
        static_cast<cudaStream_t>(stream), /*kv_dtype_bytes=*/2);
  } catch (const std::exception&) {
    return kPlanRejected;
  }
  *out_float_ws_bytes = float_ws;
  *out_int_ws_bytes = int_ws;
  return static_cast<int>(status);
}

// ---------------------------------------------------------------------------
// Phase 1: plan (host-side scheduler).
//
// Runs FlashInfer's work-partitioning over the batch shape, materialises the
// scheduling arrays into the pinned-host staging buffer and copies them to the
// device int workspace (async on `stream`). Serialises PrefillPlanInfo into
// `plan_info_out` (exactly 15 int64 entries) — an opaque blob the caller keeps
// and passes back to `run`. Re-run only when the batch shape changes; the int /
// float workspaces must stay alive across the plan -> run boundary.
// ---------------------------------------------------------------------------
// `enable_cuda_graph` makes the plan graph-stable: the grid (`padded_batch_size`),
// the CTA tile, and whether split-KV is on depend only on the batch *shape*
// (batch size, total rows, heads, page size, `uniform_q_len`), never on how long
// each request's KV is. A launch captured once therefore stays valid when this
// is re-run, into the same workspace, for the same shape with new `indptr`
// contents: the new work assignment and KV chunk size land in device memory the
// kernel reads at run time. Every request must then have exactly `uniform_q_len`
// query rows (decode: 1) when that is non-zero.
int flashinfer_prefill_plan(void* float_ws, size_t float_ws_bytes, void* int_ws,
                            void* pinned_int_ws, size_t int_ws_bytes, const int32_t* qo_indptr_h,
                            const int32_t* kv_page_indptr_h, uint32_t total_num_rows,
                            uint32_t batch_size, uint32_t num_qo_heads, uint32_t num_kv_heads,
                            uint32_t head_dim, uint32_t page_size, void* stream,
                            int32_t enable_cuda_graph, int64_t uniform_q_len,
                            int64_t* plan_info_out) {
  if (head_dim != kHeadDim) return -1;
  PrefillPlanInfo plan_info;
  cudaError_t status;
  try {
    status = flashinfer::PrefillPlan<IdType>(
        float_ws, float_ws_bytes, int_ws, pinned_int_ws, int_ws_bytes, plan_info,
        const_cast<IdType*>(qo_indptr_h), const_cast<IdType*>(kv_page_indptr_h), total_num_rows,
        batch_size, num_qo_heads, num_kv_heads, head_dim, head_dim, page_size,
        /*enable_cuda_graph=*/enable_cuda_graph != 0, /*sizeof_dtype_o=*/2, /*window_left=*/-1,
        /*fixed_split_size=*/-1, /*disable_split_kv=*/false, /*num_colocated_ctas=*/0,
        /*uniform_q_len=*/enable_cuda_graph != 0 ? uniform_q_len : 0,
        static_cast<cudaStream_t>(stream), /*kv_dtype_bytes=*/2);
  } catch (const std::exception&) {
    return kPlanRejected;
  }
  if (status != cudaSuccess) return static_cast<int>(status);

  std::vector<int64_t> serialized = plan_info.ToVector();  // exactly 15 entries
  for (size_t i = 0; i < serialized.size(); ++i) plan_info_out[i] = serialized[i];
  return 0;
}

// ---------------------------------------------------------------------------
// Phase 2: run (device-side kernel launch).
//
// Tensor layout expectations (raw pointers, elements not bytes for strides):
//   q                : [total_qo_rows, num_qo_heads, head_dim] bf16, ragged by
//                      qo_indptr_d; strides q_stride_n (row) / q_stride_h (head).
//   k_data / v_data  : paged bf16 cache. k_strides / v_strides are the first 3
//                      dim strides of the cache tensor (page, dim1, dim2); the
//                      innermost head_dim stride is 1. layout: 0 = NHD
//                      [pages, page_size, heads, head_dim], 1 = HND
//                      [pages, heads, page_size, head_dim].
//   kv_page_indices_d: [nnz_pages] flat page ids (device).
//   kv_page_indptr_d : [batch_size + 1] page indptr (device).
//   kv_last_page_len : [batch_size] valid entries in each request's last page.
//   qo_indptr_d      : [batch_size + 1] query-row offsets (device).
//   o                : [total_qo_rows, num_qo_heads, head_dim] bf16 output.
//   lse              : optional [total_qo_rows, num_qo_heads] fp32, or nullptr.
// sm_scale <= 0 defaults to 1/sqrt(head_dim). Returns cudaError_t as int.
// ---------------------------------------------------------------------------
int flashinfer_prefill_run(void* float_ws, void* int_ws, const int64_t* plan_info_vec,
                           const void* q, const void* k_data, const void* v_data,
                           const int64_t* k_strides, const int64_t* v_strides,
                           const int32_t* qo_indptr_d, const int32_t* kv_page_indptr_d,
                           const int32_t* kv_page_indices_d, const int32_t* kv_last_page_len_d,
                           void* o, float* lse, uint32_t batch_size, uint32_t num_qo_heads,
                           uint32_t num_kv_heads, uint32_t page_size, uint32_t head_dim,
                           int64_t q_stride_n, int64_t q_stride_h, int32_t layout, float sm_scale,
                           int32_t causal, void* stream) {
  LaunchGuard guard;  // see launch_lock.h
  if (head_dim != kHeadDim) return -1;
  if (num_kv_heads == 0 || num_qo_heads % num_kv_heads != 0) return -2;

  PrefillPlanInfo plan_info;
  plan_info.FromVector(std::vector<int64_t>(plan_info_vec, plan_info_vec + 15));

  const QKVLayout kv_layout = static_cast<QKVLayout>(layout);
  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

  // Build the paged-KV descriptor with independent K/V strides (cache tensors
  // need not be contiguous), mirroring csrc/batch_prefill.cu.
  flashinfer::paged_kv_t<DTypeKV, IdType> paged_kv(
      num_kv_heads, page_size, kHeadDim, batch_size, kv_layout,
      const_cast<DTypeKV*>(static_cast<const DTypeKV*>(k_data)),
      const_cast<DTypeKV*>(static_cast<const DTypeKV*>(v_data)), k_strides, v_strides,
      const_cast<IdType*>(kv_page_indices_d), const_cast<IdType*>(kv_page_indptr_d),
      const_cast<IdType*>(kv_last_page_len_d));

  // Default-constructed params zero-init the fields we don't touch (FP4 scale
  // strides, block_valid_mask, total_num_rows, multi-item scoring pointers).
  Params params;
  params.q = const_cast<DTypeQ*>(static_cast<const DTypeQ*>(q));
  params.paged_kv = paged_kv;
  params.q_indptr = const_cast<IdType*>(qo_indptr_d);
  params.o = static_cast<DTypeO*>(o);
  params.lse = lse;
  params.num_qo_heads = num_qo_heads;
  params.group_size = flashinfer::uint_fastdiv(num_qo_heads / paged_kv.num_heads);
  params.q_stride_n = static_cast<IdType>(q_stride_n);
  params.q_stride_h = static_cast<IdType>(q_stride_h);
  params.window_left = -1;  // full causal, no sliding window
  params.logits_soft_cap = 0.0f;
  params.sm_scale = sm_scale > 0.0f ? sm_scale : 1.0f / std::sqrt(static_cast<float>(kHeadDim));

  // Scheduling arrays live in the plan-populated int/float workspace, addressed
  // by the byte offsets PrefillPlanInfo carries.
  params.request_indices =
      flashinfer::GetPtrFromBaseOffset<IdType>(int_ws, plan_info.request_indices_offset);
  params.qo_tile_indices =
      flashinfer::GetPtrFromBaseOffset<IdType>(int_ws, plan_info.qo_tile_indices_offset);
  params.kv_tile_indices =
      flashinfer::GetPtrFromBaseOffset<IdType>(int_ws, plan_info.kv_tile_indices_offset);
  params.o_indptr = flashinfer::GetPtrFromBaseOffset<IdType>(int_ws, plan_info.o_indptr_offset);
  params.kv_chunk_size_ptr =
      flashinfer::GetPtrFromBaseOffset<IdType>(int_ws, plan_info.kv_chunk_size_ptr_offset);

  DTypeO* tmp_v = nullptr;
  float* tmp_s = nullptr;
  if (plan_info.split_kv) {
    params.merge_indptr =
        flashinfer::GetPtrFromBaseOffset<IdType>(int_ws, plan_info.merge_indptr_offset);
    tmp_v = flashinfer::GetPtrFromBaseOffset<DTypeO>(float_ws, plan_info.v_offset);
    tmp_s = flashinfer::GetPtrFromBaseOffset<float>(float_ws, plan_info.s_offset);
    // Graph-stable plans pad the grid beyond the real work; the mask makes the
    // padding blocks return at once (same wiring as FlashInfer's torch binding).
    if (plan_info.enable_cuda_graph) {
      params.block_valid_mask =
          flashinfer::GetPtrFromBaseOffset<bool>(int_ws, plan_info.block_valid_mask_offset);
    }
  }
  if (plan_info.enable_cuda_graph) {
    // The real row count lives on the device, so a replay reads the current one.
    params.total_num_rows =
        flashinfer::GetPtrFromBaseOffset<uint32_t>(int_ws, plan_info.total_num_rows_offset);
  }
  params.padded_batch_size = plan_info.padded_batch_size;
  params.max_total_num_rows = plan_info.total_num_rows;
  params.partition_kv = false;  // the kernel manages KV partitioning internally

  // cta_tile_q is chosen by the scheduler at plan time (16/32/64/128), so it is
  // a runtime value dispatched to a compile-time template arg. head_dim and
  // mask mode are known at compile time. This yields at most 4 (cta_tile_q) x 2
  // (causal / non-causal) instantiations — the same set the torch binding
  // compiles for this config.
  cudaError_t status = cudaSuccess;
  DISPATCH_CTA_TILE_Q(plan_info.cta_tile_q, CTA_TILE_Q, {
    if (causal) {
      status = flashinfer::BatchPrefillWithPagedKVCacheDispatched<
          CTA_TILE_Q, kHeadDim, kHeadDim, PosEncodingMode::kNone,
          /*use_fp16_qk_reduction=*/false, MaskMode::kCausal, AttentionVariant, Params>(
          params, tmp_v, tmp_s, /*enable_pdl=*/false, cu_stream);
    } else {
      status = flashinfer::BatchPrefillWithPagedKVCacheDispatched<
          CTA_TILE_Q, kHeadDim, kHeadDim, PosEncodingMode::kNone,
          /*use_fp16_qk_reduction=*/false, MaskMode::kNone, AttentionVariant, Params>(
          params, tmp_v, tmp_s, /*enable_pdl=*/false, cu_stream);
    }
  });
  return static_cast<int>(status);
}

}  // extern "C"

// ===========================================================================
// Norm group (RMSNorm / GemmaRMSNorm).
//
// Co-located in this archive because they WRAP FlashInfer's norm kernels and so
// share its include tree; a plain C ABI so the Rust HAL drives them exactly like
// the attention wrapper. dtype selector matches the Rust side: 0 = f32, 1 = f16,
// 2 = bf16. FlashInfer accumulates in f32 and rounds to the storage dtype at the
// store (kernel-api.md §4.2), so these are bit-comparable to the CPU reference
// within bf16 tol. (The hand-written elementwise `add` deliberately lives in a
// separate translation unit / archive — csrc/velos_kernels.cu — since it is our
// own kernel and needs none of FlashInfer's headers.)
// ===========================================================================

namespace {

template <typename T>
cudaError_t launch_rmsnorm(const void* input, const void* weight, void* output,
                           uint32_t batch_size, uint32_t d, float eps, bool gemma,
                           cudaStream_t stream) {
  LaunchGuard guard;  // see launch_lock.h
  T* in = const_cast<T*>(static_cast<const T*>(input));
  T* w = const_cast<T*>(static_cast<const T*>(weight));
  T* out = static_cast<T*>(output);
  // Contiguous rows: stride == d for both input and output.
  if (gemma) {
    return flashinfer::norm::GemmaRMSNorm<T>(in, w, out, batch_size, d, d, d, eps, false, stream);
  }
  return flashinfer::norm::RMSNorm<T>(in, w, out, batch_size, d, d, d, eps, false, stream);
}

}  // namespace

extern "C" {

// RMSNorm: out = x * rsqrt(mean(x^2)+eps) * weight, rows contiguous
// ([batch_size, d]), f32 reduction. dtype as above. Returns cudaError_t as int.
int velos_rmsnorm(const void* input, const void* weight, void* output, uint32_t batch_size,
                  uint32_t d, float eps, int dtype, void* stream) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  switch (dtype) {
    case 0: return static_cast<int>(launch_rmsnorm<float>(input, weight, output, batch_size, d, eps, false, s));
    case 1: return static_cast<int>(launch_rmsnorm<__half>(input, weight, output, batch_size, d, eps, false, s));
    case 2: return static_cast<int>(launch_rmsnorm<nv_bfloat16>(input, weight, output, batch_size, d, eps, false, s));
    default: return -3;
  }
}

// GemmaRMSNorm: identical, with the zero-centred (1 + weight) gamma formed in
// f32. dtype as above. Returns cudaError_t as int.
int velos_gemma_rmsnorm(const void* input, const void* weight, void* output, uint32_t batch_size,
                        uint32_t d, float eps, int dtype, void* stream) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  switch (dtype) {
    case 0: return static_cast<int>(launch_rmsnorm<float>(input, weight, output, batch_size, d, eps, true, s));
    case 1: return static_cast<int>(launch_rmsnorm<__half>(input, weight, output, batch_size, d, eps, true, s));
    case 2: return static_cast<int>(launch_rmsnorm<nv_bfloat16>(input, weight, output, batch_size, d, eps, true, s));
    default: return -3;
  }
}

}  // extern "C"


// ===========================================================================
// Position group (RoPE).
//
// Wraps FlashInfer's BatchQKApplyRotaryPosIds (flashinfer/pos_enc.cuh, already
// included above). Q and K are rotated together in one launch — they share the
// per-token position schedule. Layout is contiguous [nnz, num_heads, head_dim],
// so the shim derives the row/head strides itself; the output pointers may
// alias the inputs for in-place operation. Partial rotary: only the leading
// rotary_dim lanes are rotated. cos/sin are computed on the fly from rope_theta
// (matching apply_rope_pos_ids), f32 math. dtype selector matches the Rust side
// (0 = f32, 1 = f16, 2 = bf16); pos_ids is always int32. interleave == false is
// NeoX (rotate-half); true is GPT-J interleaved. Returns cudaError_t as int,
// with -3 for an uncompiled dtype.
// ===========================================================================

namespace {

template <typename T>
cudaError_t launch_apply_rope(const void* q, const void* k, void* q_rope, void* k_rope,
                              const int32_t* pos_ids, uint32_t nnz, uint32_t num_qo_heads,
                              uint32_t num_kv_heads, uint32_t rotary_dim, uint32_t head_dim,
                              bool interleave, float rope_scale, float rope_theta,
                              cudaStream_t stream) {
  T* q_in = const_cast<T*>(static_cast<const T*>(q));
  T* k_in = const_cast<T*>(static_cast<const T*>(k));
  T* q_out = static_cast<T*>(q_rope);
  T* k_out = static_cast<T*>(k_rope);
  int32_t* pos = const_cast<int32_t*>(pos_ids);
  // Contiguous [nnz, num_heads, head_dim]: stride between heads is head_dim,
  // between tokens is num_heads * head_dim. Outputs share the input layout.
  size_t q_stride_h = head_dim;
  size_t q_stride_n = static_cast<size_t>(num_qo_heads) * head_dim;
  size_t k_stride_h = head_dim;
  size_t k_stride_n = static_cast<size_t>(num_kv_heads) * head_dim;
  return flashinfer::BatchQKApplyRotaryPosIds<T, int32_t>(
      q_in, k_in, q_out, k_out, pos, nnz, num_qo_heads, num_kv_heads, rotary_dim, head_dim,
      q_stride_n, q_stride_h, k_stride_n, k_stride_h,
      q_stride_n, q_stride_h, k_stride_n, k_stride_h,
      interleave, rope_scale, rope_theta, stream);
}

}  // namespace

extern "C" {

// RoPE over nnz tokens: rotates Q ([nnz, num_qo_heads, head_dim]) and K ([nnz,
// num_kv_heads, head_dim]) by pos_ids. dtype/interleave as above. Returns
// cudaError_t as int (-3 = uncompiled dtype).
int velos_apply_rope(const void* q, const void* k, void* q_rope, void* k_rope,
                     const int* pos_ids, uint32_t nnz, uint32_t num_qo_heads,
                     uint32_t num_kv_heads, uint32_t rotary_dim, uint32_t head_dim, int interleave,
                     float rope_scale, float rope_theta, int dtype, void* stream) {
  LaunchGuard guard;  // see launch_lock.h
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  bool il = interleave != 0;
  const int32_t* pos = static_cast<const int32_t*>(pos_ids);
  switch (dtype) {
    case 0:
      return static_cast<int>(launch_apply_rope<float>(q, k, q_rope, k_rope, pos, nnz, num_qo_heads,
                                                        num_kv_heads, rotary_dim, head_dim, il,
                                                        rope_scale, rope_theta, s));
    case 1:
      return static_cast<int>(launch_apply_rope<__half>(q, k, q_rope, k_rope, pos, nnz,
                                                         num_qo_heads, num_kv_heads, rotary_dim,
                                                         head_dim, il, rope_scale, rope_theta, s));
    case 2:
      return static_cast<int>(launch_apply_rope<nv_bfloat16>(
          q, k, q_rope, k_rope, pos, nnz, num_qo_heads, num_kv_heads, rotary_dim, head_dim, il,
          rope_scale, rope_theta, s));
    default:
      return -3;
  }
}

}  // extern "C"

// Non-speculative sampling. These shims mirror the pinned FlashInfer sampling,
// renorm and topk entry points, without Python/TVM or hidden device allocation.
#include <flashinfer/sampling.cuh>
#include <flashinfer/topk.cuh>
#include <flashinfer/air_top_p.cuh>

struct VelosSamplingParams {
  float* input;
  void* output;
  uint8_t* valid;
  int32_t* indices;
  float* temperature;
  int32_t* top_k;
  float* top_p;
  float* min_p;
  uint64_t* seed;
  uint64_t* offset;
  // The caller's intermediate [rows, vocab] matrices of the combined kernels (ops 6/7):
  // top-k-first uses tmp0 (op 7: and tmp1), joint op 7 uses tmp0, joint op 6 none.
  float* tmp0;
  float* tmp1;
  float temperature_value;
  int32_t top_k_value;
  float top_p_value;
  float min_p_value;
  uint64_t seed_value;
  uint64_t offset_value;
  uint32_t rows, vocab, samples;
  int32_t joint, deterministic;
};

namespace {
namespace fs = flashinfer::sampling;
size_t sampling_align(size_t n) { return (n + 255) & ~size_t(255); }
size_t sampling_softmax_bytes(uint32_t r, uint32_t v) {
  return r <= 128 && v >= 24576
      ? sampling_align(size_t(r) * ((size_t(v) + 8191) / 8192) * sizeof(fs::PartialSoftmaxResult)) : 0;
}
size_t sampling_radix_bytes(uint32_t r) {
  // num_groups <= rows. Reset before EVERY invocation, including graph replay.
  return sampling_align(size_t(r) * sizeof(fs::RadixRowState));
}
size_t sampling_air_bytes(uint32_t r, uint32_t v) {
  using namespace fs::air_top_p;
  // Reserve the deterministic (larger uint64 histogram) layout for both modes.
  return sampling_align(sizeof(Counter<float>) * size_t(r)) +
         sampling_align(sizeof(uint64_t) * NUM_BUCKETS * size_t(r)) +
         sampling_align(sizeof(IdxT) * NUM_BUCKETS * size_t(r)) +
         2 * sampling_align(sizeof(float) * size_t(calcBufLen<float>(v)) * r);
}
cudaError_t sampling_softmax(float* in, float* out, const VelosSamplingParams& p,
                            float* temp, float t, void* ws, size_t bytes, cudaStream_t stream) {
  return fs::OnlineSoftmax<float>(in, out, p.rows, p.vocab, temp, t, ws, bytes, false, stream);
}
cudaError_t sampling_topk(float* in, float* out, const VelosSamplingParams& p,
                         void* ws, bool mask, cudaStream_t stream) {
  auto status = cudaMemsetAsync(ws, 0, sampling_radix_bytes(p.rows), stream);
  if (status != cudaSuccess) return status;
  auto states = static_cast<fs::RadixRowState*>(ws);
  return mask ? fs::RadixTopKMaskLogitsMultiCTA<float, int32_t>(
                    in, out, p.top_k, p.rows, p.top_k_value, p.vocab, states, stream)
              : fs::RadixTopKRenormProbMultiCTA<float, int32_t>(
                    in, out, p.top_k, p.rows, p.top_k_value, p.vocab, states, stream);
}
}  // namespace

extern "C" size_t velos_sampling_workspace_size(int op, uint32_t rows, uint32_t vocab) {
  switch (op) {
    case 0: return sampling_softmax_bytes(rows, vocab);
    case 8: case 10: return sampling_radix_bytes(rows);
    case 9: return vocab < fs::air_top_p::NUM_BUCKETS ? 0 : sampling_air_bytes(rows, vocab);
    case 6: case 7:
      // The [rows, vocab] matrices between the stages are the caller's tmp0/tmp1.
      // What stays in the workspace is the stages' own state, and they run one
      // after another over the same region.
      return std::max(sampling_radix_bytes(rows), sampling_softmax_bytes(rows, vocab));
    default: return 0;
  }
}

extern "C" int velos_sampling(int op, const VelosSamplingParams* params, void* workspace,
                               size_t workspace_size, cudaStream_t stream) {
  LaunchGuard guard;  // see launch_lock.h
  const auto& p = *params;
  if (workspace_size < velos_sampling_workspace_size(op, p.rows, p.vocab))
    return int(cudaErrorInvalidValue);
  auto out = static_cast<int32_t*>(p.output);
  auto matrix_out = static_cast<float*>(p.output);
  auto valid = reinterpret_cast<bool*>(p.valid);
  const bool deterministic = p.deterministic != 0;
  switch (op) {
    case 0:
      return sampling_softmax(p.input, matrix_out, p, p.temperature, p.temperature_value,
                              workspace, workspace_size, stream);
    case 1:
      return fs::SamplingFromProb<float, int32_t>(p.input, out, valid, p.indices, p.samples,
          p.vocab, deterministic, p.seed, p.seed_value, p.offset, p.offset_value, stream);
    case 2:
      return fs::SamplingFromLogits<float, int32_t>(p.input, out, p.indices, p.samples,
          p.vocab, deterministic, p.seed, p.seed_value, p.offset, p.offset_value, stream);
    case 3:
      // Upstream host signature spells top_k_arr as T*, while the launched
      // kernel reads IdType*. Match upstream csrc/sampling.cu's pointer cast.
      return fs::TopKSamplingFromProb<float, int32_t>(p.input, out, valid, p.indices,
          reinterpret_cast<float*>(p.top_k), p.samples, p.top_k_value, p.vocab,
          deterministic, p.seed, p.seed_value, p.offset, p.offset_value, stream);
    case 4:
      return fs::TopPSamplingFromProb<float, int32_t>(p.input, out, valid, p.indices,
          p.top_p, p.samples, p.top_p_value, p.vocab, deterministic,
          p.seed, p.seed_value, p.offset, p.offset_value, stream);
    case 5:
      return fs::MinPSamplingFromProb<float, int32_t>(p.input, p.min_p, out, valid,
          p.indices, p.samples, p.min_p_value, p.vocab, deterministic,
          p.seed, p.seed_value, p.offset, p.offset_value, stream);
    case 6: case 7: {
      // Matrices needed: top-k-first 2 (op 7) / 1 (op 6); joint 1 (op 7) / 0 (op 6).
      // The Rust side checks the count; a null here would be a wild write.
      const int temps = op == 7 ? (p.joint == 0 ? 2 : 1) : (p.joint == 0 ? 1 : 0);
      if ((temps > 0 && p.tmp0 == nullptr) || (temps > 1 && p.tmp1 == nullptr))
        return int(cudaErrorInvalidValue);
      float* tmp0 = p.tmp0;
      float* tmp1 = p.tmp1;
      auto scratch = static_cast<uint8_t*>(workspace);
      const size_t scratch_size = workspace_size;
      float* probs = p.input;
      cudaError_t status;
      if (p.joint == 0) {
        status = sampling_topk(p.input, tmp0, p, scratch, op == 7, stream);
        if (status != cudaSuccess) return status;
        probs = tmp0;
        if (op == 7) {
          status = sampling_softmax(tmp0, tmp1, p, nullptr, 1.0f, scratch, scratch_size, stream);
          if (status != cudaSuccess) return status;
          probs = tmp1;
        }
        return fs::TopPSamplingFromProb<float, int32_t>(probs, out, valid, p.indices,
            p.top_p, p.samples, p.top_p_value, p.vocab, deterministic,
            p.seed, p.seed_value, p.offset, p.offset_value, stream);
      }
      if (op == 7) {
        status = sampling_softmax(p.input, tmp0, p, nullptr, 1.0f, scratch, scratch_size, stream);
        if (status != cudaSuccess) return status;
        probs = tmp0;
      }
      return fs::TopKTopPSamplingFromProb<float, int32_t>(probs, p.top_k, p.top_p, out,
          valid, p.indices, p.samples, p.top_k_value, p.top_p_value, p.vocab, deterministic,
          p.seed, p.seed_value, p.offset, p.offset_value, stream);
    }
    case 8: case 10:
      return sampling_topk(p.input, matrix_out, p, workspace, op == 10, stream);
    case 9: {
      if (p.vocab < fs::air_top_p::NUM_BUCKETS)
        return fs::TopPRenormProb<float>(p.input, matrix_out, p.top_p,
            p.rows, p.top_p_value, p.vocab, stream);
      cudaError_t status = deterministic
          ? fs::air_top_p::AirTopPRenormProb<true, float>(p.input, matrix_out, p.top_p,
                p.rows, p.top_p_value, p.vocab, workspace, stream)
          : fs::air_top_p::AirTopPRenormProb<false, float>(p.input, matrix_out, p.top_p,
                p.rows, p.top_p_value, p.vocab, workspace, stream);
      return status == cudaSuccess ? cudaGetLastError() : status;
    }
    default: return int(cudaErrorInvalidValue);
  }
}
