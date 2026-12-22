// Hand-written CUDA kernels for Qwen4-35B-A3B (`hal_api::ops` Qwen4 extensions).
//
//   * `velos_gemma_rms_norm_grouped`      grouped GemmaRMSNorm `(1 + w)`
//   * `velos_scaled_silu`                 u = x * scale; silu(u)
//   * `velos_hc_widen`                    [T, H] -> [T, C * H] broadcast
//   * `velos_hc_mix_reduce`               (1 / C) * sum_c sigmoid(mix) * normed
//   * `velos_hc_combine`                  residual + 2 * sigmoid(logit / C) * branch
//   * `velos_ple_gate_mul`                signed-sqrt dot gate * value
//   * `velos_embedding_fp8`               per-tensor FP8 E4M3 embedding gather + dequant
//   * `velos_ple_ngram_hash`              EOS-ignoring n-gram hash + rolling state pool
//   * `velos_rope_single`                 single-tensor partial NeoX / interleaved RoPE
//   * `velos_qsa_compress_k_append`       QSA tail + mean + GemmaRMSNorm + RoPE + paged store
//   * `velos_qsa_indexer_select`          QSA ReLU-dot scorer + streaming bitonic top-k
//   * `velos_qsa_sparse_paged_attention`  QSA sparse paged GQA online-softmax attention
//
// Every kernel calls `pdl_wait()` as its first statement, accumulates in f32,
// rounds to storage dtype only at stores (except where HF explicitly rounds
// intermediates as noted), and uses `int64_t` for tensor element offsets.
//
// Return codes: 0 on success, `kErrUnknownDtype` (-1) for an unsupported dtype
// code, `kErrUnsupported` (-2) for a shape/config past the kernel's limits, or a
// positive `cudaError_t`.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "common.cuh"

namespace {

constexpr int kErrUnsupported = -2;
constexpr int kWarpsPerBlock = 4;
constexpr int kBlockThreads = kWarpsPerBlock * kLanes;  // 128
constexpr int kLargeBlockThreads = 256;
constexpr int kLargeGroupThreshold = 512;
constexpr int kMaxGrid1D = 65535;
constexpr int kMaxNgramSize = 16;
constexpr int kMaxQsaBudget = 2048;
constexpr int kMaxQsaHeadDim = 256;
constexpr size_t kSafeSmemBytes = 46 * 1024;
constexpr int kQsaAttnWarps = 8;
constexpr int kQsaAttnThreads = kQsaAttnWarps * kLanes;  // 256
constexpr int kQsaKvTile = 16;
constexpr int kQsaMaxElemsPerLane = kMaxQsaHeadDim / kLanes;  // 8
constexpr int32_t kSentinelIdx = 0x7fffffff;

template <typename F>
int by_dtype(int dtype, F&& f) {
  switch (dtype) {
    case kDtypeF32:
      return f(static_cast<float*>(nullptr));
    case kDtypeF16:
      return f(static_cast<__half*>(nullptr));
    case kDtypeBf16:
      return f(static_cast<__nv_bfloat16*>(nullptr));
    default:
      return kErrUnknownDtype;
  }
}

__host__ __device__ __forceinline__ int blocks_for(int64_t n, int per_block) {
  return static_cast<int>((n + per_block - 1) / per_block);
}

__host__ __forceinline__ unsigned grid_1d(int64_t n, int per_block) {
  const int64_t g = (n + per_block - 1) / per_block;
  return static_cast<unsigned>(g > kMaxGrid1D ? kMaxGrid1D : g);
}

__host__ __forceinline__ int next_pow2(int x) {
  int p = 1;
  while (p < x) p <<= 1;
  return p;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + expf(-x));
}

/// Sums `v` across all threads of the block (`blockDim.x` a multiple of 32,
/// at most 1024), leaving the total in every thread. Safe to call back-to-back.
__device__ __forceinline__ float block_sum(float v, float* warp_buf) {
  const int lane = threadIdx.x & (kLanes - 1);
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  v = warp_sum(v);
  if (lane == 0) warp_buf[warp] = v;
  __syncthreads();
  float total = (lane < warps) ? warp_buf[lane] : 0.0f;
  total = warp_sum(total);
  __syncthreads();
  return total;
}

/// Decodes one OCP FP8 E4M3 byte to f32, matching `cpu/src/ops/fp8.rs`.
/// No infinities; `S.1111.111` is NaN; subnormals step by `2^-9`.
__device__ __forceinline__ float fp8_e4m3_to_f32_dev(uint8_t byte) {
  const float sign = (byte & 0x80u) ? -1.0f : 1.0f;
  const int exp = static_cast<int>((byte >> 3) & 0x0Fu);
  const int mant = static_cast<int>(byte & 0x07u);
  if (exp == 0) {
    return sign * (static_cast<float>(mant) * (1.0f / 512.0f));
  }
  if (exp == 0x0F && mant == 0x07) {
    return nanf("");
  }
  return sign * ldexpf(static_cast<float>(8 + mant), exp - 10);
}

// ── 1. grouped GemmaRMSNorm ─────────────────────────────────────────────────

template <typename E>
__global__ void gemma_rms_norm_grouped_warp_kernel(const E* __restrict__ x,
                                                   const E* __restrict__ weight, E* out,
                                                   int64_t total_groups, int num_groups,
                                                   int group_size, float eps) {
  pdl_wait();
  const int64_t gidx = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kLanes;
  if (gidx >= total_groups) return;  // warp-uniform
  const int lane = threadIdx.x & (kLanes - 1);
  const int g = static_cast<int>(gidx % num_groups);
  const int64_t w_base = static_cast<int64_t>(g) * group_size;
  const int64_t x_base = gidx * group_size;
  const E* xr = x + x_base;
  const E* wr = weight + w_base;
  E* orow = out + x_base;

  float sum_sq = 0.0f;
  for (int d = lane; d < group_size; d += kLanes) {
    const float v = Conv<E>::to(xr[d]);
    sum_sq += v * v;
  }
  sum_sq = warp_sum(sum_sq);
  const float inv_rms = rsqrtf(sum_sq / static_cast<float>(group_size) + eps);
  // Each index d is read before being written, so exact aliasing (out == x) is safe.
  for (int d = lane; d < group_size; d += kLanes) {
    const float v = Conv<E>::to(xr[d]);
    const float w = 1.0f + Conv<E>::to(wr[d]);
    orow[d] = Conv<E>::from(v * inv_rms * w);
  }
}

template <typename E>
__global__ void gemma_rms_norm_grouped_block_kernel(const E* __restrict__ x,
                                                    const E* __restrict__ weight, E* out,
                                                    int num_groups, int group_size, float eps) {
  pdl_wait();
  __shared__ float warp_buf[kLargeBlockThreads / kLanes];
  const int64_t gidx = static_cast<int64_t>(blockIdx.x);
  const int g = static_cast<int>(gidx % num_groups);
  const int64_t w_base = static_cast<int64_t>(g) * group_size;
  const int64_t x_base = gidx * group_size;
  const E* xr = x + x_base;
  const E* wr = weight + w_base;
  E* orow = out + x_base;

  float sum_sq = 0.0f;
  for (int d = threadIdx.x; d < group_size; d += blockDim.x) {
    const float v = Conv<E>::to(xr[d]);
    sum_sq += v * v;
  }
  // block_sum synchronizes all threads before any write occurs, so out == x is safe.
  sum_sq = block_sum(sum_sq, warp_buf);
  const float inv_rms = rsqrtf(sum_sq / static_cast<float>(group_size) + eps);
  for (int d = threadIdx.x; d < group_size; d += blockDim.x) {
    const float v = Conv<E>::to(xr[d]);
    const float w = 1.0f + Conv<E>::to(wr[d]);
    orow[d] = Conv<E>::from(v * inv_rms * w);
  }
}

// ── 2. scaled_silu / HC ops / ple_gate_mul ──────────────────────────────────

template <typename E>
__global__ void scaled_silu_kernel(const E* __restrict__ x, E* out, int64_t n, float scale) {
  pdl_wait();
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    const float u = Conv<E>::to(x[i]) * scale;
    out[i] = Conv<E>::from(silu_f32(u));
  }
}

template <typename E>
__global__ void hc_widen_kernel(const E* __restrict__ input, E* out, int64_t total,
                                int hc_count, int hidden) {
  pdl_wait();
  const int64_t ch = static_cast<int64_t>(hc_count) * hidden;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += stride) {
    const int64_t t = i / ch;
    const int64_t rem = i - t * ch;
    const int64_t h = rem % hidden;
    out[i] = input[t * hidden + h];
  }
}

template <typename E>
__global__ void hc_mix_reduce_kernel(const E* __restrict__ normed,
                                     const E* __restrict__ mix_logits, E* out,
                                     int64_t total, int hc_count, int hidden) {
  pdl_wait();
  const int64_t ch = static_cast<int64_t>(hc_count) * hidden;
  const float inv_c = 1.0f / static_cast<float>(hc_count);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += stride) {
    const int64_t t = i / hidden;
    const int64_t h = i - t * hidden;
    const int64_t base = t * ch + h;
    float acc = 0.0f;
    for (int c = 0; c < hc_count; ++c) {
      const int64_t off = base + static_cast<int64_t>(c) * hidden;
      acc += sigmoid_f32(Conv<E>::to(mix_logits[off])) * Conv<E>::to(normed[off]);
    }
    out[i] = Conv<E>::from(acc * inv_c);
  }
}

template <typename E>
__global__ void hc_combine_kernel(const E* __restrict__ residual,
                                  const E* __restrict__ branch_out,
                                  const E* __restrict__ inject_logits, E* out,
                                  int64_t total, int hc_count, int hidden) {
  pdl_wait();
  const int64_t ch = static_cast<int64_t>(hc_count) * hidden;
  const float inv_c = 1.0f / static_cast<float>(hc_count);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += stride) {
    const int64_t t = i / ch;
    const int64_t rem = i - t * ch;
    const int64_t c = rem / hidden;
    const int64_t h = rem - c * hidden;
    const float w = 2.0f * sigmoid_f32(Conv<E>::to(inject_logits[t * hc_count + c]) * inv_c);
    const float r = Conv<E>::to(residual[i]);
    const float b = Conv<E>::to(branch_out[t * hidden + h]);
    out[i] = Conv<E>::from(r + w * b);
  }
}

template <typename E>
__global__ void ple_gate_mul_warp_kernel(const E* __restrict__ key_normed,
                                         const E* __restrict__ query_normed,
                                         const E* __restrict__ value, E* out,
                                         int64_t total_pairs, int hc_count, int hidden) {
  pdl_wait();
  const int64_t pair = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kLanes;
  if (pair >= total_pairs) return;  // warp-uniform
  const int lane = threadIdx.x & (kLanes - 1);
  const int64_t t = pair / hc_count;
  const int64_t kv_base = pair * hidden;
  const int64_t v_base = t * hidden;

  float dot = 0.0f;
  for (int h = lane; h < hidden; h += kLanes) {
    dot += Conv<E>::to(key_normed[kv_base + h]) * Conv<E>::to(query_normed[kv_base + h]);
  }
  dot = warp_sum(dot) / sqrtf(static_cast<float>(hidden));
  const float sign = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
  const float g = sign * sqrtf(fmaxf(fabsf(dot), 1e-6f));
  const float s = sigmoid_f32(g);
  for (int h = lane; h < hidden; h += kLanes) {
    out[kv_base + h] = Conv<E>::from(s * Conv<E>::to(value[v_base + h]));
  }
}

template <typename E>
__global__ void ple_gate_mul_block_kernel(const E* __restrict__ key_normed,
                                          const E* __restrict__ query_normed,
                                          const E* __restrict__ value, E* out,
                                          int hc_count, int hidden) {
  pdl_wait();
  __shared__ float warp_buf[kLargeBlockThreads / kLanes];
  const int64_t pair = static_cast<int64_t>(blockIdx.x);
  const int64_t t = pair / hc_count;
  const int64_t kv_base = pair * hidden;
  const int64_t v_base = t * hidden;

  float dot = 0.0f;
  for (int h = threadIdx.x; h < hidden; h += blockDim.x) {
    dot += Conv<E>::to(key_normed[kv_base + h]) * Conv<E>::to(query_normed[kv_base + h]);
  }
  dot = block_sum(dot, warp_buf) / sqrtf(static_cast<float>(hidden));
  const float sign = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
  const float g = sign * sqrtf(fmaxf(fabsf(dot), 1e-6f));
  const float s = sigmoid_f32(g);
  for (int h = threadIdx.x; h < hidden; h += blockDim.x) {
    out[kv_base + h] = Conv<E>::from(s * Conv<E>::to(value[v_base + h]));
  }
}

// ── 3. FP8 per-tensor embedding gather ──────────────────────────────────────

template <typename OutE>
__global__ void embedding_fp8_kernel(const uint8_t* __restrict__ table,
                                     const void* __restrict__ scale_ptr, int scale_is_bf16,
                                     const int32_t* __restrict__ ids, OutE* out,
                                     int64_t rows, int64_t width, int64_t vocab_start) {
  pdl_wait();
  const int64_t t = static_cast<int64_t>(blockIdx.x);
  const int32_t raw_id = ids[t];
  const int64_t local = static_cast<int64_t>(raw_id) - vocab_start;
  const bool valid = raw_id >= 0 && local >= 0 && local < rows;
  OutE* dst = out + t * width;
  if (!valid) {
    const OutE zero = Conv<OutE>::from(0.0f);
    for (int64_t d = threadIdx.x; d < width; d += blockDim.x) {
      dst[d] = zero;
    }
    return;
  }
  const float scale = scale_is_bf16
                          ? __bfloat162float(*static_cast<const __nv_bfloat16*>(scale_ptr))
                          : *static_cast<const float*>(scale_ptr);
  const uint8_t* src = table + local * width;
  for (int64_t d = threadIdx.x; d < width; d += blockDim.x) {
    dst[d] = Conv<OutE>::from(fp8_e4m3_to_f32_dev(src[d]) * scale);
  }
}

// ── 4. PLE n-gram hash + rolling context state ──────────────────────────────

__global__ void ple_ngram_hash_kernel(const int32_t* __restrict__ token_ids,
                                      const int64_t* __restrict__ layer_multipliers,
                                      const int64_t* __restrict__ head_vocab_sizes,
                                      const int64_t* __restrict__ head_offsets,
                                      int32_t* __restrict__ out_ids,
                                      int32_t* __restrict__ pool,
                                      const int32_t* __restrict__ cu_seqlens,
                                      const int32_t* __restrict__ state_indices,
                                      int32_t eos_token_id, int ngram_size,
                                      int heads_per_ngram) {
  pdl_wait();
  __shared__ int32_t s_prev[kMaxNgramSize];
  __shared__ int64_t s_mult[kMaxNgramSize];

  const int seq = blockIdx.x;
  const int t0 = cu_seqlens[seq];
  const int t1 = cu_seqlens[seq + 1];
  const int seq_len = t1 - t0;
  if (seq_len <= 0) return;  // block-uniform

  const int ctx_len = ngram_size - 1;
  const int ngram_heads = ctx_len * heads_per_ngram;
  const int slot = state_indices[seq];
  if (slot < 0) {
    const int64_t base = static_cast<int64_t>(t0) * ngram_heads;
    const int64_t count = static_cast<int64_t>(seq_len) * ngram_heads;
    for (int64_t i = threadIdx.x; i < count; i += blockDim.x) {
      out_ids[base + i] = 0;
    }
    return;  // block-uniform
  }

  int32_t* my_pool = pool + static_cast<int64_t>(slot) * ctx_len;
  if (threadIdx.x < ctx_len) {
    const int32_t encoded = my_pool[threadIdx.x];
    s_prev[threadIdx.x] = (encoded == 0) ? eos_token_id : (encoded - 1);
  }
  if (threadIdx.x < ngram_size) {
    s_mult[threadIdx.x] = layer_multipliers[threadIdx.x];
  }
  __syncthreads();

  auto get_h = [&](int idx) -> int32_t {
    return (idx < ctx_len) ? s_prev[idx] : token_ids[t0 + (idx - ctx_len)];
  };

  for (int t = threadIdx.x; t < seq_len; t += blockDim.x) {
    const int p = ctx_len + t;
    const int32_t cur = get_h(p);
    // Unsigned 64-bit multiplication gives defined two's-complement wrapping_mul.
    uint64_t mixed = static_cast<uint64_t>(static_cast<int64_t>(cur)) *
                     static_cast<uint64_t>(s_mult[0]);
    bool seen_eos = false;
    const int64_t out_base = static_cast<int64_t>(t0 + t) * ngram_heads;
    for (int s = 1; s < ngram_size; ++s) {
      const int32_t tok_s = get_h(p - s);
      if (tok_s == eos_token_id) seen_eos = true;
      const int32_t shifted_s = seen_eos ? eos_token_id : tok_s;
      mixed ^= static_cast<uint64_t>(static_cast<int64_t>(shifted_s)) *
               static_cast<uint64_t>(s_mult[s]);
      const int64_t mixed_i64 = static_cast<int64_t>(mixed);
      const int h_base = (s - 1) * heads_per_ngram;
      for (int k = 0; k < heads_per_ngram; ++k) {
        const int h = h_base + k;
        const int64_t vocab = head_vocab_sizes[h];
        int64_t rem = mixed_i64 % vocab;
        if (rem < 0) rem += vocab;
        out_ids[out_base + h] = static_cast<int32_t>(rem + head_offsets[h]);
      }
    }
  }
  __syncthreads();

  if (threadIdx.x < ctx_len) {
    const int j = threadIdx.x;
    const int32_t tok = get_h(seq_len + j);
    my_pool[j] = (tok == eos_token_id) ? 0 : (tok + 1);
  }
}

// ── 5. single-tensor RoPE ───────────────────────────────────────────────────

template <typename E>
__global__ void rope_single_kernel(const E* __restrict__ input,
                                   const int32_t* __restrict__ pos_ids, E* out,
                                   int64_t num_tokens, int num_heads, int head_dim,
                                   int rotary_dim, float rope_theta, float inv_scale,
                                   int interleave) {
  pdl_wait();
  const int half = rotary_dim / 2;
  const int work_per_head = half + (head_dim - rotary_dim);
  const int64_t total = num_tokens * num_heads * work_per_head;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += stride) {
    const int64_t head_idx = idx / work_per_head;
    const int u = static_cast<int>(idx - head_idx * work_per_head);
    const int64_t base = head_idx * head_dim;
    if (u < half) {
      const int64_t t = head_idx / num_heads;
      const float pos = static_cast<float>(pos_ids[t]) * inv_scale;
      const float inv_freq =
          powf(rope_theta, -2.0f * static_cast<float>(u) / static_cast<float>(rotary_dim));
      float sin_v, cos_v;
      sincosf(pos * inv_freq, &sin_v, &cos_v);
      const int i0 = interleave ? (2 * u) : u;
      const int i1 = interleave ? (2 * u + 1) : (u + half);
      // Both lanes of the pair are read by this sole owning thread before either write.
      const float x0 = Conv<E>::to(input[base + i0]);
      const float x1 = Conv<E>::to(input[base + i1]);
      out[base + i0] = Conv<E>::from(x0 * cos_v - x1 * sin_v);
      out[base + i1] = Conv<E>::from(x1 * cos_v + x0 * sin_v);
    } else {
      const int d = rotary_dim + (u - half);
      out[base + d] = input[base + d];
    }
  }
}

// ── 6. QSA compress-K + tail state + paged append ───────────────────────────

template <typename E>
__global__ void qsa_compress_k_append_kernel(
    const E* __restrict__ k_raw, const int32_t* __restrict__ positions,
    const E* __restrict__ k_norm_weight, float eps, int rotary_dim, float rope_theta,
    float inv_scale, int interleave, int compress_ratio, int units_per_page,
    const int32_t* __restrict__ qo_indptr, const int32_t* __restrict__ page_indptr,
    const int32_t* __restrict__ page_indices, E* __restrict__ comp_k_cache,
    int64_t comp_k_page_stride, int64_t comp_k_slot_stride, E* __restrict__ tail_k_pool,
    int32_t* __restrict__ tail_pos_pool, const int32_t* __restrict__ tail_slots, int head_dim) {
  pdl_wait();
  extern __shared__ float s_buf[];  // [head_dim]
  __shared__ float warp_buf[kBlockThreads / kLanes];

  const int seq = blockIdx.x;
  const int slot = tail_slots[seq];
  if (slot < 0) return;  // block-uniform

  const int q_start = qo_indptr[seq];
  const int q_end = qo_indptr[seq + 1];
  const int q_len = q_end - q_start;
  if (q_len <= 0) return;  // block-uniform

  const int past_len = positions[q_start];
  if (past_len < 0) return;  // block-uniform

  const int total_len = past_len + q_len;
  const int g = compress_ratio;
  const int gm1 = g - 1;
  const int first_blk = past_len / g;
  const int end_blk = total_len / g;
  const int old_tail_len = past_len - first_blk * g;
  const int new_tail_len = total_len - end_blk * g;
  const int page_base = page_indptr[seq];
  const int half = rotary_dim / 2;
  const float g_f = static_cast<float>(g);

  E* my_tail_k = tail_k_pool + static_cast<int64_t>(slot) * gm1 * head_dim;
  int32_t* my_tail_pos = tail_pos_pool + static_cast<int64_t>(slot) * gm1;

  for (int b = first_blk; b < end_blk; ++b) {
    const int m0 = b * g;
    const int group_start_pos = (m0 < past_len) ? my_tail_pos[m0 - first_blk * g]
                                                : positions[q_start + (m0 - past_len)];

    // Mean in f32 rounded to storage dtype (matches HF keys.float().mean(dim=2).to(k.dtype)).
    float local_sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      float sum = 0.0f;
      for (int j = 0; j < g; ++j) {
        const int m = m0 + j;
        const E val = (m < past_len)
                          ? my_tail_k[static_cast<int64_t>(m - first_blk * g) * head_dim + d]
                          : k_raw[static_cast<int64_t>(q_start + (m - past_len)) * head_dim + d];
        sum += Conv<E>::to(val);
      }
      const float mean_act = Conv<E>::to(Conv<E>::from(sum / g_f));
      s_buf[d] = mean_act;
      local_sq += mean_act * mean_act;
    }

    const float total_sq = block_sum(local_sq, warp_buf);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);

    // GemmaRMSNorm (1 + w) in f32 rounded to storage dtype before RoPE.
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      const float normed = s_buf[d] * inv_rms * (1.0f + Conv<E>::to(k_norm_weight[d]));
      s_buf[d] = Conv<E>::to(Conv<E>::from(normed));
    }
    __syncthreads();

    const int page_idx = page_indices[page_base + b / units_per_page];
    const int slot_in_page = b % units_per_page;
    E* dst = comp_k_cache + static_cast<int64_t>(page_idx) * comp_k_page_stride +
             static_cast<int64_t>(slot_in_page) * comp_k_slot_stride;
    const float rope_pos = static_cast<float>(group_start_pos) * inv_scale;
    for (int j = threadIdx.x; j < half; j += blockDim.x) {
      const float inv_freq =
          powf(rope_theta, -2.0f * static_cast<float>(j) / static_cast<float>(rotary_dim));
      float sin_v, cos_v;
      sincosf(rope_pos * inv_freq, &sin_v, &cos_v);
      const int i0 = interleave ? (2 * j) : j;
      const int i1 = interleave ? (2 * j + 1) : (j + half);
      const float x0 = s_buf[i0];
      const float x1 = s_buf[i1];
      dst[i0] = Conv<E>::from(x0 * cos_v - x1 * sin_v);
      dst[i1] = Conv<E>::from(x1 * cos_v + x0 * sin_v);
    }
    for (int d = rotary_dim + threadIdx.x; d < head_dim; d += blockDim.x) {
      dst[d] = Conv<E>::from(s_buf[d]);
    }
    __syncthreads();
  }

  // Only block first_blk read my_tail_k/my_tail_pos; all blocks are done before this write.
  if (end_blk == first_blk) {
    for (int i = 0; i < q_len; ++i) {
      const int dst_t = old_tail_len + i;
      const int src_t = q_start + i;
      if (threadIdx.x == 0) {
        my_tail_pos[dst_t] = positions[src_t];
      }
      for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        my_tail_k[static_cast<int64_t>(dst_t) * head_dim + d] =
            k_raw[static_cast<int64_t>(src_t) * head_dim + d];
      }
    }
  } else {
    for (int i = 0; i < new_tail_len; ++i) {
      const int m = end_blk * g + i;
      const int src_t = q_start + (m - past_len);
      if (threadIdx.x == 0) {
        my_tail_pos[i] = positions[src_t];
      }
      for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        my_tail_k[static_cast<int64_t>(i) * head_dim + d] =
            k_raw[static_cast<int64_t>(src_t) * head_dim + d];
      }
    }
  }
}

// ── 7. QSA indexer select (streaming bitonic top-k) ─────────────────────────

__device__ __forceinline__ bool qsa_idx_better(float sa, int32_t ia, float sb, int32_t ib) {
  return (sa > sb) || (sa == sb && ia < ib);
}

__device__ __forceinline__ int find_seq_for_token(const int32_t* __restrict__ qo_indptr,
                                                  int num_sequences, int token) {
  int lo = 0;
  int hi = num_sequences;
  while (lo + 1 < hi) {
    const int mid = (lo + hi) >> 1;
    if (qo_indptr[mid] <= token) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

template <typename E>
__global__ void qsa_indexer_select_kernel(
    const E* __restrict__ q, const int32_t* __restrict__ positions,
    const int32_t* __restrict__ qo_indptr, const int32_t* __restrict__ page_indptr,
    const int32_t* __restrict__ page_indices, const E* __restrict__ comp_k_cache,
    int64_t comp_k_page_stride, int64_t comp_k_slot_stride, int32_t* __restrict__ out_blocks,
    int num_sequences, int h_idx, int d_idx, int compress_ratio, int units_per_page,
    int block_budget, int p, int cache_q) {
  pdl_wait();
  extern __shared__ float smem[];
  float* s_score = smem;                                       // [2 * p]
  int32_t* s_idx = reinterpret_cast<int32_t*>(s_score + 2 * p);  // [2 * p]
  float* s_q = reinterpret_cast<float*>(s_idx + 2 * p);        // [h_idx * d_idx] if cache_q

  const int t = blockIdx.x;
  const int32_t pos = positions[t];
  const int64_t num_complete64 =
      (pos < 0) ? 0 : (static_cast<int64_t>(pos) + 1) / compress_ratio;
  int32_t* out_row = out_blocks + static_cast<int64_t>(t) * block_budget;

  // Fast path: every completed block fits inside the budget.
  if (num_complete64 <= block_budget) {
    const int num_complete = static_cast<int>(num_complete64);
    for (int i = threadIdx.x; i < block_budget; i += blockDim.x) {
      out_row[i] = (i < num_complete) ? i : -1;
    }
    return;  // block-uniform
  }

  const int num_complete = static_cast<int>(num_complete64);
  const int seq = find_seq_for_token(qo_indptr, num_sequences, t);
  const int page_base = page_indptr[seq];
  const E* q_tok = q + static_cast<int64_t>(t) * h_idx * d_idx;
  const int q_elems = h_idx * d_idx;
  const float sqrt_d = sqrtf(static_cast<float>(d_idx));

  if (cache_q) {
    for (int i = threadIdx.x; i < q_elems; i += blockDim.x) {
      s_q[i] = Conv<E>::to(q_tok[i]);
    }
  }
  for (int i = threadIdx.x; i < p; i += blockDim.x) {
    s_score[i] = -INFINITY;
    s_idx[i] = kSentinelIdx;
  }
  __syncthreads();

  const int lane = threadIdx.x & (kLanes - 1);
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;

  // Maintain top-p sorted descending in [0..p). For each chunk of <= p new blocks
  // placed in [p..2p), bitonic-sort [p..2p) ascending, then bitonic-merge [0..2p)
  // descending so [0..p) holds the updated top-p with smaller-index tie-breaking.
  for (int base = 0; base < num_complete; base += p) {
    for (int j = warp; j < p; j += warps) {
      const int b = base + j;
      if (b < num_complete) {  // warp-uniform
        const int page_idx = page_indices[page_base + b / units_per_page];
        const int slot_in_page = b % units_per_page;
        const E* k_ptr = comp_k_cache + static_cast<int64_t>(page_idx) * comp_k_page_stride +
                         static_cast<int64_t>(slot_in_page) * comp_k_slot_stride;
        float score = 0.0f;
        for (int h = 0; h < h_idx; ++h) {
          float dot = 0.0f;
          const int64_t q_off = static_cast<int64_t>(h) * d_idx;
          for (int d = lane; d < d_idx; d += kLanes) {
            const float qv = cache_q ? s_q[q_off + d] : Conv<E>::to(q_tok[q_off + d]);
            dot += qv * Conv<E>::to(k_ptr[d]);
          }
          dot = warp_sum(dot);
          if (dot > 0.0f) score += dot;
        }
        if (lane == 0) {
          s_score[p + j] = score / sqrt_d;
          s_idx[p + j] = b;
        }
      } else {
        if (lane == 0) {
          s_score[p + j] = -INFINITY;
          s_idx[p + j] = kSentinelIdx;
        }
      }
    }
    __syncthreads();

    // Sort [p..2p) ascending (worse first, better last).
    for (int k = 2; k <= p; k <<= 1) {
      for (int j = k >> 1; j > 0; j >>= 1) {
        for (int tid = threadIdx.x; tid < (p >> 1); tid += blockDim.x) {
          const int mask = j - 1;
          const int pos_in_half = ((tid & ~mask) << 1) | (tid & mask);
          const int a = p + pos_in_half;
          const int b = a + j;
          const bool want_asc = (pos_in_half & k) == 0;
          const float sa = s_score[a];
          const float sb = s_score[b];
          const int32_t ia = s_idx[a];
          const int32_t ib = s_idx[b];
          const bool do_swap = want_asc ? qsa_idx_better(sa, ia, sb, ib)
                                        : qsa_idx_better(sb, ib, sa, ia);
          if (do_swap) {
            s_score[a] = sb;
            s_idx[a] = ib;
            s_score[b] = sa;
            s_idx[b] = ia;
          }
        }
        __syncthreads();
      }
    }

    // Merge bitonic [0..2p) (descending [0..p), ascending [p..2p)) into descending [0..2p).
    for (int j = p; j > 0; j >>= 1) {
      for (int tid = threadIdx.x; tid < p; tid += blockDim.x) {
        const int mask = j - 1;
        const int a = ((tid & ~mask) << 1) | (tid & mask);
        const int b = a + j;
        const float sa = s_score[a];
        const float sb = s_score[b];
        const int32_t ia = s_idx[a];
        const int32_t ib = s_idx[b];
        if (qsa_idx_better(sb, ib, sa, ia)) {
          s_score[a] = sb;
          s_idx[a] = ib;
          s_score[b] = sa;
          s_idx[b] = ia;
        }
      }
      __syncthreads();
    }
  }

  for (int i = threadIdx.x; i < block_budget; i += blockDim.x) {
    out_row[i] = s_idx[i];
  }
}

// ── 8. QSA sparse paged GQA attention ───────────────────────────────────────

template <typename E>
__global__ void qsa_sparse_paged_attention_kernel(
    const E* __restrict__ q, const int32_t* __restrict__ positions,
    const int32_t* __restrict__ selected_blocks, const int32_t* __restrict__ qo_indptr,
    const int32_t* __restrict__ kv_page_indptr, const int32_t* __restrict__ kv_page_indices,
    const E* __restrict__ k_cache, const E* __restrict__ v_cache, int64_t k_page_stride,
    int64_t k_slot_stride, int64_t k_head_stride, int64_t v_page_stride, int64_t v_slot_stride,
    int64_t v_head_stride, E* out, int num_sequences, int num_q_heads, int num_kv_heads,
    int head_dim, int block_budget, int compress_ratio, int page_size, float scale) {
  pdl_wait();
  extern __shared__ float smem[];
  float* s_k = smem;                          // [kQsaKvTile * head_dim]
  float* s_v = smem + kQsaKvTile * head_dim;  // [kQsaKvTile * head_dim]
  __shared__ int32_t s_tok[kQsaKvTile];
  __shared__ int s_tile_len;
  __shared__ int s_next_cur;

  const int t = blockIdx.x;
  const int kv_head = blockIdx.y;
  const int group_size = num_q_heads / num_kv_heads;
  const int q_head_base = kv_head * group_size;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & (kLanes - 1);

  const int32_t pos = positions[t];
  const int64_t visible64 = (pos < 0) ? 0 : (static_cast<int64_t>(pos) + 1);
  if (visible64 <= 0) {
    for (int g = warp; g < group_size; g += kQsaAttnWarps) {
      E* out_row = out + (static_cast<int64_t>(t) * num_q_heads + q_head_base + g) * head_dim;
      for (int d = lane; d < head_dim; d += kLanes) {
        out_row[d] = Conv<E>::from(0.0f);
      }
    }
    return;  // block-uniform
  }

  const int visible = static_cast<int>(visible64);
  const int num_complete = visible / compress_ratio;
  const int tail_start = num_complete * compress_ratio;
  const int tail_len = visible - tail_start;
  const int sel_total = block_budget * compress_ratio;
  const int total_slots = sel_total + tail_len;
  const int seq = find_seq_for_token(qo_indptr, num_sequences, t);
  const int kv_page_base = kv_page_indptr[seq];
  const int32_t* sel_row = selected_blocks + static_cast<int64_t>(t) * block_budget;

  // Process up to kQsaAttnWarps query heads simultaneously per wave so register
  // usage stays bounded for arbitrary group_size while K/V tiles are shared.
  for (int g0 = 0; g0 < group_size; g0 += kQsaAttnWarps) {
    const int g = g0 + warp;
    const bool active = g < group_size;
    const int q_head = q_head_base + g;

    float q_reg[kQsaMaxElemsPerLane];
    float acc[kQsaMaxElemsPerLane];
    float m_i = -INFINITY;
    float l_i = 0.0f;

    if (active) {
      const E* q_row = q + (static_cast<int64_t>(t) * num_q_heads + q_head) * head_dim;
#pragma unroll
      for (int c = 0; c < kQsaMaxElemsPerLane; ++c) {
        const int d = lane + c * kLanes;
        q_reg[c] = (d < head_dim) ? Conv<E>::to(q_row[d]) : 0.0f;
        acc[c] = 0.0f;
      }
    }

    int slot_cur = 0;
    while (slot_cur < total_slots) {
      if (threadIdx.x == 0) {
        int count = 0;
        int cur = slot_cur;
        while (cur < total_slots && count < kQsaKvTile) {
          int tok = -1;
          if (cur < sel_total) {
            const int bi = cur / compress_ratio;
            const int bo = cur - bi * compress_ratio;
            const int b = sel_row[bi];
            if (b < 0 || b >= num_complete) {
              cur = (bi + 1) * compress_ratio;
              continue;
            }
            tok = b * compress_ratio + bo;
          } else {
            tok = tail_start + (cur - sel_total);
          }
          s_tok[count++] = tok;
          ++cur;
        }
        s_tile_len = count;
        s_next_cur = cur;
      }
      __syncthreads();

      const int tile_len = s_tile_len;
      slot_cur = s_next_cur;
      if (tile_len == 0) break;  // block-uniform

      const int load_elems = tile_len * head_dim;
      for (int idx = threadIdx.x; idx < load_elems; idx += blockDim.x) {
        const int tk = idx / head_dim;
        const int d = idx - tk * head_dim;
        const int tok = s_tok[tk];
        const int page_idx = kv_page_indices[kv_page_base + tok / page_size];
        const int slot_in_page = tok % page_size;
        const int64_t k_off = static_cast<int64_t>(page_idx) * k_page_stride +
                              static_cast<int64_t>(slot_in_page) * k_slot_stride +
                              static_cast<int64_t>(kv_head) * k_head_stride + d;
        const int64_t v_off = static_cast<int64_t>(page_idx) * v_page_stride +
                              static_cast<int64_t>(slot_in_page) * v_slot_stride +
                              static_cast<int64_t>(kv_head) * v_head_stride + d;
        s_k[idx] = Conv<E>::to(k_cache[k_off]);
        s_v[idx] = Conv<E>::to(v_cache[v_off]);
      }
      __syncthreads();

      if (active) {  // warp-uniform
        for (int tk = 0; tk < tile_len; ++tk) {
          const float* k_row = s_k + tk * head_dim;
          float dot = 0.0f;
#pragma unroll
          for (int c = 0; c < kQsaMaxElemsPerLane; ++c) {
            const int d = lane + c * kLanes;
            if (d < head_dim) dot += q_reg[c] * k_row[d];
          }
          dot = warp_sum(dot);
          const float score = dot * scale;
          const float m_new = fmaxf(m_i, score);
          const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
          const float p = (score == -INFINITY) ? 0.0f : expf(score - m_new);
          l_i = l_i * alpha + p;
          const float* v_row = s_v + tk * head_dim;
#pragma unroll
          for (int c = 0; c < kQsaMaxElemsPerLane; ++c) {
            const int d = lane + c * kLanes;
            if (d < head_dim) acc[c] = acc[c] * alpha + p * v_row[d];
          }
          m_i = m_new;
        }
      }
      __syncthreads();
    }

    if (active) {
      E* out_row = out + (static_cast<int64_t>(t) * num_q_heads + q_head) * head_dim;
      const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
#pragma unroll
      for (int c = 0; c < kQsaMaxElemsPerLane; ++c) {
        const int d = lane + c * kLanes;
        if (d < head_dim) out_row[d] = Conv<E>::from(acc[c] * inv_l);
      }
    }
    __syncthreads();
  }
}

}  // namespace

// ── C ABI ───────────────────────────────────────────────────────────────────

extern "C" {

int velos_gemma_rms_norm_grouped(const void* x, const void* weight, void* out, int64_t rows,
                                 int num_groups, int group_size, float eps, int dtype,
                                 void* stream) {
  if (rows == 0 || num_groups == 0 || group_size == 0) return 0;
  if (num_groups < 0 || group_size < 0) return kErrUnsupported;
  const int64_t total_groups = rows * num_groups;
  return by_dtype(dtype, [&](auto* tag) {
    using E = std::remove_pointer_t<decltype(tag)>;
    if (group_size >= kLargeGroupThreshold) {
      gemma_rms_norm_grouped_block_kernel<E>
          <<<static_cast<unsigned>(total_groups), kLargeBlockThreads, 0,
             static_cast<cudaStream_t>(stream)>>>(
              static_cast<const E*>(x), static_cast<const E*>(weight), static_cast<E*>(out),
              num_groups, group_size, eps);
    } else {
      gemma_rms_norm_grouped_warp_kernel<E>
          <<<static_cast<unsigned>(blocks_for(total_groups, kWarpsPerBlock)), kBlockThreads, 0,
             static_cast<cudaStream_t>(stream)>>>(
              static_cast<const E*>(x), static_cast<const E*>(weight), static_cast<E*>(out),
              total_groups, num_groups, group_size, eps);
    }
    return static_cast<int>(cudaGetLastError());
  });
}

int velos_scaled_silu(const void* x, void* out, int64_t n, float scale, int dtype, void* stream) {
  if (n == 0) return 0;
  return by_dtype(dtype, [&](auto* tag) {
    using E = std::remove_pointer_t<decltype(tag)>;
    scaled_silu_kernel<E>
        <<<grid_1d(n, kLargeBlockThreads), kLargeBlockThreads, 0,
           static_cast<cudaStream_t>(stream)>>>(static_cast<const E*>(x), static_cast<E*>(out), n,
                                                scale);
    return static_cast<int>(cudaGetLastError());
  });
}

int velos_hc_widen(const void* input, void* out, int64_t tokens, int hc_count, int hidden,
                   int dtype, void* stream) {
  if (tokens == 0 || hc_count == 0 || hidden == 0) return 0;
  if (hc_count < 0 || hidden < 0) return kErrUnsupported;
  const int64_t total = tokens * hc_count * hidden;
  return by_dtype(dtype, [&](auto* tag) {
    using E = std::remove_pointer_t<decltype(tag)>;
    hc_widen_kernel<E>
        <<<grid_1d(total, kLargeBlockThreads), kLargeBlockThreads, 0,
           static_cast<cudaStream_t>(stream)>>>(static_cast<const E*>(input), static_cast<E*>(out),
                                                total, hc_count, hidden);
    return static_cast<int>(cudaGetLastError());
  });
}

int velos_hc_mix_reduce(const void* normed, const void* mix_logits, void* out, int64_t tokens,
                        int hc_count, int hidden, int dtype, void* stream) {
  if (tokens == 0 || hc_count == 0 || hidden == 0) return 0;
  if (hc_count < 0 || hidden < 0) return kErrUnsupported;
  const int64_t total = tokens * hidden;
  return by_dtype(dtype, [&](auto* tag) {
    using E = std::remove_pointer_t<decltype(tag)>;
    hc_mix_reduce_kernel<E>
        <<<grid_1d(total, kLargeBlockThreads), kLargeBlockThreads, 0,
           static_cast<cudaStream_t>(stream)>>>(static_cast<const E*>(normed),
                                                static_cast<const E*>(mix_logits),
                                                static_cast<E*>(out), total, hc_count, hidden);
    return static_cast<int>(cudaGetLastError());
  });
}

int velos_hc_combine(const void* residual, const void* branch_out, const void* inject_logits,
                     void* out, int64_t tokens, int hc_count, int hidden, int dtype, void* stream) {
  if (tokens == 0 || hc_count == 0 || hidden == 0) return 0;
  if (hc_count < 0 || hidden < 0) return kErrUnsupported;
  const int64_t total = tokens * hc_count * hidden;
  return by_dtype(dtype, [&](auto* tag) {
    using E = std::remove_pointer_t<decltype(tag)>;
    hc_combine_kernel<E>
        <<<grid_1d(total, kLargeBlockThreads), kLargeBlockThreads, 0,
           static_cast<cudaStream_t>(stream)>>>(
            static_cast<const E*>(residual), static_cast<const E*>(branch_out),
            static_cast<const E*>(inject_logits), static_cast<E*>(out), total, hc_count, hidden);
    return static_cast<int>(cudaGetLastError());
  });
}

int velos_ple_gate_mul(const void* key_normed, const void* query_normed, const void* value,
                       void* out, int64_t tokens, int hc_count, int hidden, int dtype,
                       void* stream) {
  if (tokens == 0 || hc_count == 0 || hidden == 0) return 0;
  if (hc_count < 0 || hidden < 0) return kErrUnsupported;
  const int64_t total_pairs = tokens * hc_count;
  return by_dtype(dtype, [&](auto* tag) {
    using E = std::remove_pointer_t<decltype(tag)>;
    if (hidden >= kLargeGroupThreshold) {
      ple_gate_mul_block_kernel<E>
          <<<static_cast<unsigned>(total_pairs), kLargeBlockThreads, 0,
             static_cast<cudaStream_t>(stream)>>>(
              static_cast<const E*>(key_normed), static_cast<const E*>(query_normed),
              static_cast<const E*>(value), static_cast<E*>(out), hc_count, hidden);
    } else {
      ple_gate_mul_warp_kernel<E>
          <<<static_cast<unsigned>(blocks_for(total_pairs, kWarpsPerBlock)), kBlockThreads, 0,
             static_cast<cudaStream_t>(stream)>>>(
              static_cast<const E*>(key_normed), static_cast<const E*>(query_normed),
              static_cast<const E*>(value), static_cast<E*>(out), total_pairs, hc_count, hidden);
    }
    return static_cast<int>(cudaGetLastError());
  });
}

int velos_embedding_fp8(const uint8_t* table, const void* scale, int scale_is_bf16,
                        const int32_t* ids, void* out, int64_t rows, int64_t width, int64_t tokens,
                        int64_t vocab_start, int out_dtype, void* stream) {
  if (tokens == 0 || width == 0) return 0;
  if (rows < 0 || width < 0 || tokens < 0) return kErrUnsupported;
  int block = 32;
  while (block < kLargeBlockThreads && block < width) block *= 2;
  return by_dtype(out_dtype, [&](auto* tag) {
    using OutE = std::remove_pointer_t<decltype(tag)>;
    embedding_fp8_kernel<OutE>
        <<<static_cast<unsigned>(tokens), block, 0, static_cast<cudaStream_t>(stream)>>>(
            table, scale, scale_is_bf16, ids, static_cast<OutE*>(out), rows, width, vocab_start);
    return static_cast<int>(cudaGetLastError());
  });
}

int velos_ple_ngram_hash(const int32_t* token_ids, const int64_t* layer_multipliers,
                         const int64_t* head_vocab_sizes, const int64_t* head_offsets,
                         int32_t* out_ids, int32_t* pool, const int32_t* cu_seqlens,
                         const int32_t* state_indices, int num_sequences, int32_t eos_token_id,
                         int ngram_size, int heads_per_ngram, void* stream) {
  if (num_sequences == 0) return 0;
  if (num_sequences < 0 || ngram_size < 2 || ngram_size > kMaxNgramSize || heads_per_ngram < 1) {
    return kErrUnsupported;
  }
  ple_ngram_hash_kernel<<<static_cast<unsigned>(num_sequences), kBlockThreads, 0,
                          static_cast<cudaStream_t>(stream)>>>(
      token_ids, layer_multipliers, head_vocab_sizes, head_offsets, out_ids, pool, cu_seqlens,
      state_indices, eos_token_id, ngram_size, heads_per_ngram);
  return static_cast<int>(cudaGetLastError());
}

int velos_rope_single(const void* input, const int32_t* pos_ids, void* out, int64_t num_tokens,
                      int num_heads, int head_dim, int rotary_dim, float rope_theta,
                      float rope_scale, int interleave, int dtype, void* stream) {
  if (num_tokens == 0 || num_heads == 0 || head_dim == 0) return 0;
  if (num_heads < 0 || head_dim < 0 || rotary_dim < 0 || rotary_dim > head_dim ||
      (rotary_dim % 2) != 0 || rope_scale == 0.0f) {
    return kErrUnsupported;
  }
  const int half = rotary_dim / 2;
  const int64_t work_per_head = half + (head_dim - rotary_dim);
  const int64_t total = num_tokens * num_heads * work_per_head;
  const float inv_scale = 1.0f / rope_scale;
  return by_dtype(dtype, [&](auto* tag) {
    using E = std::remove_pointer_t<decltype(tag)>;
    rope_single_kernel<E>
        <<<grid_1d(total, kLargeBlockThreads), kLargeBlockThreads, 0,
           static_cast<cudaStream_t>(stream)>>>(
            static_cast<const E*>(input), pos_ids, static_cast<E*>(out), num_tokens, num_heads,
            head_dim, rotary_dim, rope_theta, inv_scale, interleave);
    return static_cast<int>(cudaGetLastError());
  });
}

int velos_qsa_compress_k_append(const void* k_raw, const int32_t* positions,
                                const void* k_norm_weight, float eps, int rotary_dim,
                                float rope_theta, float rope_scale, int interleave,
                                int compress_ratio, int units_per_page, const int32_t* qo_indptr,
                                const int32_t* page_indptr, const int32_t* page_indices,
                                void* comp_k_cache, int64_t comp_k_page_stride,
                                int64_t comp_k_slot_stride, void* tail_k_pool,
                                int32_t* tail_pos_pool, const int32_t* tail_slots,
                                int num_sequences, int head_dim, int dtype, void* stream) {
  if (num_sequences == 0 || head_dim == 0) return 0;
  if (num_sequences < 0 || head_dim < 0 || compress_ratio < 2 || units_per_page < 1 ||
      rotary_dim < 0 || rotary_dim > head_dim || (rotary_dim % 2) != 0 || rope_scale == 0.0f) {
    return kErrUnsupported;
  }
  const size_t smem_bytes = static_cast<size_t>(head_dim) * sizeof(float);
  if (smem_bytes > kSafeSmemBytes) return kErrUnsupported;
  const float inv_scale = 1.0f / rope_scale;
  return by_dtype(dtype, [&](auto* tag) {
    using E = std::remove_pointer_t<decltype(tag)>;
    qsa_compress_k_append_kernel<E>
        <<<static_cast<unsigned>(num_sequences), kBlockThreads, smem_bytes,
           static_cast<cudaStream_t>(stream)>>>(
            static_cast<const E*>(k_raw), positions, static_cast<const E*>(k_norm_weight), eps,
            rotary_dim, rope_theta, inv_scale, interleave, compress_ratio, units_per_page,
            qo_indptr, page_indptr, page_indices, static_cast<E*>(comp_k_cache), comp_k_page_stride,
            comp_k_slot_stride, static_cast<E*>(tail_k_pool), tail_pos_pool, tail_slots, head_dim);
    return static_cast<int>(cudaGetLastError());
  });
}

int velos_qsa_indexer_select(const void* q, const int32_t* positions, const int32_t* qo_indptr,
                             const int32_t* page_indptr, const int32_t* page_indices,
                             const void* comp_k_cache, int64_t comp_k_page_stride,
                             int64_t comp_k_slot_stride, int32_t* out_blocks, int num_tokens,
                             int num_sequences, int h_idx, int d_idx, int compress_ratio,
                             int units_per_page, int block_budget, int dtype, void* stream) {
  if (num_tokens == 0 || block_budget == 0) return 0;
  if (num_tokens < 0 || num_sequences < 1 || h_idx < 1 || d_idx < 1 || compress_ratio < 2 ||
      units_per_page < 1 || block_budget < 1 || block_budget > kMaxQsaBudget) {
    return kErrUnsupported;
  }
  const int p = next_pow2(block_budget);
  const size_t topk_bytes = static_cast<size_t>(2 * p) * (sizeof(float) + sizeof(int32_t));
  const size_t q_bytes = static_cast<size_t>(h_idx) * static_cast<size_t>(d_idx) * sizeof(float);
  const bool cache_q = (topk_bytes + q_bytes) <= kSafeSmemBytes;
  const size_t smem_bytes = topk_bytes + (cache_q ? q_bytes : 0);
  if (smem_bytes > kSafeSmemBytes) return kErrUnsupported;
  return by_dtype(dtype, [&](auto* tag) {
    using E = std::remove_pointer_t<decltype(tag)>;
    qsa_indexer_select_kernel<E>
        <<<static_cast<unsigned>(num_tokens), kLargeBlockThreads, smem_bytes,
           static_cast<cudaStream_t>(stream)>>>(
            static_cast<const E*>(q), positions, qo_indptr, page_indptr, page_indices,
            static_cast<const E*>(comp_k_cache), comp_k_page_stride, comp_k_slot_stride, out_blocks,
            num_sequences, h_idx, d_idx, compress_ratio, units_per_page, block_budget, p,
            cache_q ? 1 : 0);
    return static_cast<int>(cudaGetLastError());
  });
}

int velos_qsa_sparse_paged_attention(
    const void* q, const int32_t* positions, const int32_t* selected_blocks,
    const int32_t* qo_indptr, const int32_t* kv_page_indptr, const int32_t* kv_page_indices,
    const void* k_cache, const void* v_cache, int64_t k_page_stride, int64_t k_slot_stride,
    int64_t k_head_stride, int64_t v_page_stride, int64_t v_slot_stride, int64_t v_head_stride,
    void* out, int num_tokens, int num_sequences, int num_q_heads, int num_kv_heads, int head_dim,
    int block_budget, int compress_ratio, int page_size, float sm_scale, int dtype, void* stream) {
  if (num_tokens == 0 || num_q_heads == 0 || num_kv_heads == 0) return 0;
  if (num_tokens < 0 || num_sequences < 1 || num_q_heads < 1 || num_kv_heads < 1 ||
      (num_q_heads % num_kv_heads) != 0 || head_dim < 1 || head_dim > kMaxQsaHeadDim ||
      block_budget < 0 || compress_ratio < 2 || page_size < 1) {
    return kErrUnsupported;
  }
  const float scale =
      (sm_scale == 0.0f) ? (1.0f / sqrtf(static_cast<float>(head_dim))) : sm_scale;
  const size_t smem_bytes = static_cast<size_t>(2 * kQsaKvTile * head_dim) * sizeof(float);
  const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(num_kv_heads));
  return by_dtype(dtype, [&](auto* tag) {
    using E = std::remove_pointer_t<decltype(tag)>;
    qsa_sparse_paged_attention_kernel<E>
        <<<grid, kQsaAttnThreads, smem_bytes, static_cast<cudaStream_t>(stream)>>>(
            static_cast<const E*>(q), positions, selected_blocks, qo_indptr, kv_page_indptr,
            kv_page_indices, static_cast<const E*>(k_cache), static_cast<const E*>(v_cache),
            k_page_stride, k_slot_stride, k_head_stride, v_page_stride, v_slot_stride,
            v_head_stride, static_cast<E*>(out), num_sequences, num_q_heads, num_kv_heads, head_dim,
            block_budget, compress_ratio, page_size, scale);
    return static_cast<int>(cudaGetLastError());
  });
}

}  // extern "C"
