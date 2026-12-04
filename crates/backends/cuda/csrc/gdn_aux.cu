// Auxiliary kernels of the Qwen3.5 gated-DeltaNet layer: the pieces around the
// delta-rule scan in `gated_delta.cu`.
//
//   * `velos_l2_norm`        per-row L2 normalisation with a scale (q / k heads)
//   * `velos_rms_norm_gated` RMSNorm times silu(gate) (the output norm)
//   * `velos_gdn_gating`     decay gate g and write strength beta
//   * `velos_causal_conv1d`  depthwise causal convolution with a rolling state
//
// The CPU backend (`backends/cpu/src/ops/{norm,gated_delta}.rs`) is the scalar
// oracle for all four. Each kernel keeps the oracle's expression order, so the
// only differences are f32 summation order (lane-strided instead of sequential)
// and fused multiply-add contraction by nvcc.
//
// Every kernel accumulates in f32 and rounds to storage dtype once, at the
// store. The two norms read each element before writing the same index, so an
// `out` that aliases its input exactly is allowed.

#include <cstdint>
#include <type_traits>

#include <cuda_runtime.h>

#include "common.cuh"

namespace {

constexpr int kWarpsPerBlock = 4;
constexpr int kBlockThreads = kWarpsPerBlock * kLanes;

/// One warp per row: lanes stride the row, so consecutive lanes touch
/// consecutive addresses.
template <typename E>
__global__ void l2_norm_kernel(const E* __restrict__ x, E* out, int64_t rows, int hidden, float eps,
                               float scale) {
  pdl_wait();
  const int64_t row = (int64_t)blockIdx.x * kWarpsPerBlock + threadIdx.x / kLanes;
  if (row >= rows) return;  // uniform per warp, so the shuffles below stay converged
  const int lane = threadIdx.x % kLanes;
  const E* xr = x + row * hidden;
  E* orow = out + row * hidden;

  float sum_sq = 0.0f;
  for (int i = lane; i < hidden; i += kLanes) {
    const float v = Conv<E>::to(xr[i]);
    sum_sq += v * v;
  }
  sum_sq = warp_sum(sum_sq);
  const float inv = scale / sqrtf(sum_sq + eps);
  for (int i = lane; i < hidden; i += kLanes) {
    orow[i] = Conv<E>::from(Conv<E>::to(xr[i]) * inv);
  }
}

/// `gate` is a window of a wider matrix: row `r` is head `r % heads` of token
/// `r / heads`, which starts `gate_stride` elements after the previous token's (a
/// packed gate has `heads == 1`, `gate_stride == hidden`).
template <typename E>
__global__ void rms_norm_gated_kernel(const E* __restrict__ x, const E* __restrict__ gate,
                                      const E* __restrict__ w, E* out, int64_t rows, int hidden,
                                      int heads, int64_t gate_stride, float eps) {
  pdl_wait();
  const int64_t row = (int64_t)blockIdx.x * kWarpsPerBlock + threadIdx.x / kLanes;
  if (row >= rows) return;
  const int lane = threadIdx.x % kLanes;
  const E* xr = x + row * hidden;
  const E* gr = gate + (row / heads) * gate_stride + (row % heads) * (int64_t)hidden;
  E* orow = out + row * hidden;

  float sum_sq = 0.0f;
  for (int i = lane; i < hidden; i += kLanes) {
    const float v = Conv<E>::to(xr[i]);
    sum_sq += v * v;
  }
  sum_sq = warp_sum(sum_sq);
  const float inv_rms = 1.0f / sqrtf(sum_sq / (float)hidden + eps);
  for (int i = lane; i < hidden; i += kLanes) {
    const float g = Conv<E>::to(gr[i]);
    const float silu = g / (1.0f + expf(-g));
    orow[i] = Conv<E>::from(Conv<E>::to(xr[i]) * inv_rms * Conv<E>::to(w[i]) * silu);
  }
}

template <typename E>
__global__ void gdn_gating_kernel(const E* __restrict__ a, const E* __restrict__ b,
                                  const float* __restrict__ a_log,
                                  const float* __restrict__ dt_bias, float* g, float* beta,
                                  int64_t total, int hv, int64_t a_stride, int64_t b_stride) {
  pdl_wait();
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int h = (int)(i % hv);
  const int64_t t = i / hv;
  const float x = Conv<E>::to(a[t * a_stride + h]) + dt_bias[h];
  const float softplus = fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
  g[i] = expf(-expf(a_log[h]) * softplus);
  beta[i] = 1.0f / (1.0f + expf(-Conv<E>::to(b[t * b_stride + h])));
}

/// Widest causal-conv kernel the per-thread window holds in registers.
constexpr int kMaxConvWidth = 8;
constexpr int kConvThreads = 128;
/// `velos_causal_conv1d` status for a `width` outside `1..=kMaxConvWidth`.
constexpr int kErrConvWidth = -2;

/// Tokens each thread walks before it stops; a sequence is split into tiles of
/// this many tokens along the grid's `y` axis.
constexpr int kConvTile = 64;

/// One thread per (sequence, token tile, channel). The convolution has no
/// recurrence: an output depends only on the `W - 1` inputs before it, so a tile
/// seeds its window from `x` (or, before the sequence start, from the pool slot or
/// zeros) instead of waiting for the previous tile. Tap `W - 1` takes the current
/// token, as in the oracle.
///
/// `x` rows are `x_stride` elements apart (a window of a wider matrix), and the
/// output is cut into three tensors by channel: `[0, cq)` to `out_q`, `[cq, cq + ck)` to
/// `out_k`, the rest to `out_v`, each contiguous `[T, its width]`. A packed output is
/// `out_q` alone with `cq == channels`.
///
/// The first tile of a sequence also writes the new state: it is the only tile
/// that reads the slot, so every read and write of a slot is by one thread and
/// needs no ordering against the other tiles. The state is the last `W - 1`
/// inputs, taken from `x` directly (or from the old state when the sequence is
/// shorter than that).
template <typename E>
__global__ void causal_conv1d_kernel(const E* __restrict__ x, int64_t x_stride,
                                     const E* __restrict__ weight, E* __restrict__ out_q,
                                     E* __restrict__ out_k, E* __restrict__ out_v, int cq, int ck,
                                     E* pool, const int* __restrict__ cu,
                                     const int* __restrict__ slots, int channels, int width,
                                     int use_initial, int silu) {
  pdl_wait();
  const int c = blockIdx.x * kConvThreads + threadIdx.x;
  if (c >= channels) return;
  // This channel's destination: its tensor, that tensor's width, and its column.
  E* const out = c < cq ? out_q : c < cq + ck ? out_k : out_v;
  const int64_t ow = c < cq ? cq : c < cq + ck ? ck : channels - cq - ck;
  const int oc = c < cq ? c : c < cq + ck ? c - cq : c - cq - ck;
  const int seq = blockIdx.z;
  const int t0 = cu[seq];
  const int t1 = cu[seq + 1];
  const int ts = t0 + blockIdx.y * kConvTile;
  const bool first = blockIdx.y == 0;
  if (ts >= t1 && !first) return;
  const int te = min(ts + kConvTile, t1);
  const int wm1 = width - 1;
  // A negative slot is a padding sequence: it starts from zeros and keeps nothing.
  const int slot = slots[seq];
  const bool has_state = slot >= 0;
  use_initial = use_initial && has_state;
  E* st = has_state ? pool + ((int64_t)slot * channels + c) * wm1 : nullptr;
  const E* wrow = weight + (int64_t)c * width;

  const float wcur = Conv<E>::to(wrow[wm1]);
  float tap[kMaxConvWidth];
  float win[kMaxConvWidth];
#pragma unroll
  for (int j = 0; j < kMaxConvWidth; ++j) {
    tap[j] = j < wm1 ? Conv<E>::to(wrow[j]) : 0.0f;
    win[j] = 0.0f;
    if (j < wm1) {
      const int p = ts - wm1 + j;
      if (p >= t0) {
        win[j] = Conv<E>::to(x[(int64_t)p * x_stride + c]);
      } else if (use_initial) {
        win[j] = Conv<E>::to(st[p - t0 + wm1]);
      }
    }
  }

  // The state a later launch continues from is read here, before any write of it.
  float last[kMaxConvWidth];
  if (first) {
#pragma unroll
    for (int j = 0; j < kMaxConvWidth; ++j) {
      last[j] = 0.0f;
      if (j < wm1) {
        const int p = t1 - wm1 + j;
        if (p >= t0) {
          last[j] = Conv<E>::to(x[(int64_t)p * x_stride + c]);
        } else if (use_initial) {
          last[j] = Conv<E>::to(st[p - t0 + wm1]);
        }
      }
    }
  }

#pragma unroll 4
  for (int t = ts; t < te; ++t) {
    const float xv = Conv<E>::to(x[(int64_t)t * x_stride + c]);
    float acc = wcur * xv;
#pragma unroll
    for (int j = 0; j < kMaxConvWidth; ++j) {
      if (j < wm1) acc += tap[j] * win[j];
    }
    if (silu) acc = acc / (1.0f + expf(-acc));
    out[(int64_t)t * ow + oc] = Conv<E>::from(acc);
#pragma unroll
    for (int j = 0; j < kMaxConvWidth; ++j) {
      if (j < wm1) win[j] = (j + 1 < wm1) ? win[j + 1] : xv;
    }
  }

  if (first && has_state) {
#pragma unroll
    for (int j = 0; j < kMaxConvWidth; ++j) {
      if (j < wm1) st[j] = Conv<E>::from(last[j]);
    }
  }
}

/// Calls `f` with a null pointer of the storage type `dtype` names, or reports
/// `kErrUnknownDtype`.
template <typename F>
int by_dtype(int dtype, F&& f) {
  switch (dtype) {
    case kDtypeF32:
      return f((float*)nullptr);
    case kDtypeF16:
      return f((__half*)nullptr);
    case kDtypeBf16:
      return f((__nv_bfloat16*)nullptr);
    default:
      return kErrUnknownDtype;
  }
}

constexpr int blocks_for(int64_t n, int per_block) {
  return (int)((n + per_block - 1) / per_block);
}

}  // namespace

// ── C ABI ───────────────────────────────────────────────────────────────────
//
// Each returns a `cudaError_t` as `int`, or a negative sentinel: -1 for a
// `dtype` code with no instantiation, -2 (conv only) for an unsupported width.
// The Rust wrappers in `src/kernels.rs` mirror these signatures and have
// already validated every operand.

extern "C" int velos_l2_norm(const void* x, void* out, int64_t rows, int hidden, float eps,
                             float scale, int dtype, void* stream) {
  if (rows == 0 || hidden == 0) return 0;
  return by_dtype(dtype, [&](auto* tag) {
    using E = std::remove_pointer_t<decltype(tag)>;
    l2_norm_kernel<E><<<blocks_for(rows, kWarpsPerBlock), kBlockThreads, 0, (cudaStream_t)stream>>>(
        (const E*)x, (E*)out, rows, hidden, eps, scale);
    return (int)cudaGetLastError();
  });
}

extern "C" int velos_rms_norm_gated(const void* x, const void* gate, const void* weight, void* out,
                                    int64_t rows, int hidden, int heads, int64_t gate_stride,
                                    float eps, int dtype, void* stream) {
  if (rows == 0 || hidden == 0) return 0;
  return by_dtype(dtype, [&](auto* tag) {
    using E = std::remove_pointer_t<decltype(tag)>;
    rms_norm_gated_kernel<E>
        <<<blocks_for(rows, kWarpsPerBlock), kBlockThreads, 0, (cudaStream_t)stream>>>(
            (const E*)x, (const E*)gate, (const E*)weight, (E*)out, rows, hidden, heads, gate_stride,
            eps);
    return (int)cudaGetLastError();
  });
}

extern "C" int velos_gdn_gating(const void* a, const void* b, int64_t a_stride, int64_t b_stride,
                                const float* a_log, const float* dt_bias, float* g, float* beta,
                                int64_t rows, int hv, int dtype, void* stream) {
  const int64_t total = rows * hv;
  if (total == 0) return 0;
  return by_dtype(dtype, [&](auto* tag) {
    using E = std::remove_pointer_t<decltype(tag)>;
    gdn_gating_kernel<E><<<blocks_for(total, 256), 256, 0, (cudaStream_t)stream>>>(
        (const E*)a, (const E*)b, a_log, dt_bias, g, beta, total, hv, a_stride, b_stride);
    return (int)cudaGetLastError();
  });
}

extern "C" int velos_causal_conv1d(const void* x, int64_t x_stride, const void* weight, void* out_q,
                                   void* out_k, void* out_v, int cq, int ck, void* pool,
                                   const int* cu_seqlens, const int* state_indices,
                                   int num_sequences, int max_seq_len, int channels, int width,
                                   int use_initial_state, int silu, int dtype, void* stream) {
  if (width < 1 || width > kMaxConvWidth) return kErrConvWidth;
  if (num_sequences == 0 || channels == 0) return 0;
  const dim3 grid((unsigned)blocks_for(channels, kConvThreads),
                  (unsigned)(max_seq_len > 0 ? blocks_for(max_seq_len, kConvTile) : 1),
                  (unsigned)num_sequences);
  return by_dtype(dtype, [&](auto* tag) {
    using E = std::remove_pointer_t<decltype(tag)>;
    causal_conv1d_kernel<E><<<grid, kConvThreads, 0, (cudaStream_t)stream>>>(
        (const E*)x, x_stride, (const E*)weight, (E*)out_q, (E*)out_k, (E*)out_v, cq, ck,
        (E*)pool, cu_seqlens, state_indices, channels, width, use_initial_state, silu);
    return (int)cudaGetLastError();
  });
}
