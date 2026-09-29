// Hand-written CUDA for the `Norm` group: row-wise RMS normalisation.
//
// Compiled offline by `scripts/build_cuda_kernels.sh` into the same
// `libvelos_kernels.a` as the gated delta kernels and linked behind the
// `native-kernels` feature. The reference semantics are the CPU backend's
// (`backends/cpu/src/ops/norm.rs`):
//
//   out[r, :] = input[r, :] / sqrt(mean(input[r, :]^2) + eps) * weight
//
// with the mean square accumulated in f32 whatever the storage dtype, which
// `common.cuh`'s `Conv` is what enforces.
//
// # Layout: one warp per row
//
// The reduction is over the innermost dimension, so the work splits by row and
// the only cross-lane step is a sum. A warp per row makes that sum a butterfly —
// five shuffles, no shared memory, no barrier — and gives the second pass the
// total in every lane, which is where it is needed: each lane scales exactly the
// elements it accumulated.
//
// The row is walked twice, once to accumulate and once to scale and store, rather
// than held in registers. Registers would have to be sized for the widest hidden
// the kernel might see, and at the widths this runs at (`hidden` runs to several
// thousand) that is both a compile-time instantiation per width and a register
// budget that costs occupancy. The second walk re-reads elements the first one
// just touched, so it is an L1 hit, and the kernel is bandwidth-bound on the
// store either way.
//
// That choice is what lets the kernel be fully general in `hidden` and `rows`
// with a single instantiation per storage dtype: the block count follows from
// `rows`, and nothing about a row's width has to be known at compile time.

#include <cuda_runtime.h>

#include <cstddef>

#include "common.cuh"

namespace {

/// Warps per CTA, and so rows in flight per block.
constexpr int kWarps = 8;
constexpr int kThreads = kWarps * kLanes;

/// One warp per row, allocating `hidden` across its `kLanes` lanes.
///
/// Exact aliasing of `out` onto `in` is safe — and asked for by the contract —
/// because element `i` is read and written by the same lane and by no other, so
/// the second walk never reads a slot another lane has already overwritten.
template <typename E>
__global__ void rms_norm_kernel(E* __restrict__ out, const E* __restrict__ in,
                                const E* __restrict__ weight, int rows, int hidden, float eps) {
  const int lane = threadIdx.x % kLanes;
  const int warp = threadIdx.x / kLanes;
  const int row = blockIdx.x * kWarps + warp;

  // `row` is warp-uniform, so either the whole warp retires or none of it does
  // and the shuffles below always run with every lane present.
  if (row >= rows) {
    return;
  }

  // 64-bit offset: a large batch times a wide row overflows 32 bits well before
  // the device runs out of memory.
  const E* const x = in + (std::size_t)row * hidden;
  E* const y = out + (std::size_t)row * hidden;

  float sum_sq = 0.0f;
  for (int i = lane; i < hidden; i += kLanes) {
    const float v = Conv<E>::to(x[i]);
    sum_sq += v * v;
  }
  sum_sq = warp_sum(sum_sq);

  // Reciprocal of a square root rather than `rsqrtf`: the latter's approximation
  // is fine for a normalizer but not for matching the CPU reference's arithmetic
  // at f32 tolerance, and one division per row is nothing against the traffic.
  const float inv_rms = 1.0f / sqrtf(sum_sq / (float)hidden + eps);

  for (int i = lane; i < hidden; i += kLanes) {
    y[i] = Conv<E>::from(Conv<E>::to(x[i]) * inv_rms * Conv<E>::to(weight[i]));
  }
}

}  // namespace

/// RMS norm entry point. Shape, dtype and device validation lives in the Rust
/// wrapper (`crates/backends/cuda/src/ops/norm.rs`), which mirrors this argument
/// order and — like the CPU backend — has already rejected a `weight` that does
/// not match `hidden`.
///
/// `rows` is the product of every extent but the last, so the kernel sees a flat
/// `[rows, hidden]` however many axes the caller's descriptor carried.
extern "C" int velos_rms_norm(void* out, const void* in, const void* weight, int rows, int hidden,
                              float eps, int dtype, void* stream) {
  cudaStream_t const s = (cudaStream_t)stream;
  const dim3 grid((unsigned)((rows + kWarps - 1) / kWarps));

  switch (dtype) {
    case kDtypeF32:
      rms_norm_kernel<float><<<grid, kThreads, 0, s>>>((float*)out, (const float*)in,
                                                       (const float*)weight, rows, hidden, eps);
      break;
    case kDtypeF16:
      rms_norm_kernel<__half><<<grid, kThreads, 0, s>>>((__half*)out, (const __half*)in,
                                                        (const __half*)weight, rows, hidden, eps);
      break;
    case kDtypeBf16:
      rms_norm_kernel<__nv_bfloat16><<<grid, kThreads, 0, s>>>(
          (__nv_bfloat16*)out, (const __nv_bfloat16*)in, (const __nv_bfloat16*)weight, rows,
          hidden, eps);
      break;
    default:
      return kErrUnknownDtype;
  }
  return (int)cudaGetLastError();
}
