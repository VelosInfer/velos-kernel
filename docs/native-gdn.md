# Native Gated Delta / SSM operators

The CPU backend implements the gated delta rule in Rust. The CUDA backend
implements prefill and decode in `crates/backends/cuda/csrc/gated_delta.cu`,
compiled offline with nvcc and linked under the `velos_kernels` feature:

```text
HAL tensors and CUDA stream
        -> Rust validation and launch arguments
        -> C ABI in libvelos_kernels.a
        -> native CUDA kernel
```

Building and running these operators requires no Python, PyO3, PyTorch,
CuTe DSL, or runtime kernel compilation. The shared Velos archive builds from
repository sources and the CUDA toolkit, together with the other hand-written
Velos kernels, independently of vendor submodules.

## Operator contract

Both backends implement the same recurrence, with FP32 gates and accumulation:

```text
S <- alpha * S
u <- v - S * k
S <- S + beta * (u outer k)
o <- S * q
```

The FP32 state pool is `[pool, HV, V, K]`, with `K` contiguous. The q/k/v/out
storage dtype may be F32, F16, or BF16. The native CUDA kernels support
`1 <= K <= 256`. Head counts may differ; each must be nonzero and divide
`HV = max(num_q_heads, num_v_heads)`.

Prefill takes precomputed `alpha` and `beta`, ragged `cu_seqlens`, distinct
indexed state slots, and an option to continue from initial state. Decode
forms `alpha = exp(-exp(A_log) * softplus(a + dt_bias))` and
`beta = sigmoid(b)` from FP32 projections. The operator performs neither q/k
normalization nor query scaling, and has no fused RMSNorm.

Prefill scans each sequence in token order, parallelizing heads and value
rows. A long single sequence may therefore need a future chunked CUDA scan
to reach higher throughput.

## Build and test on H20

On `H20Node04` in `ycy_velos_h20`:

```bash
./scripts/build_velos_kernels.sh sm90
cargo test --locked --workspace
cargo test --locked -p velos-kernel \
  --features velos_kernels \
  --test gated_delta
```

The GDN integration tests use identical inputs through `CpuBackend` and
`CudaBackend`. They compare both output and the entire recurrent state pool,
including untouched slots, and cover F32/F16/BF16, ragged prefill, grouped
heads, indexed state, reset/continuation, and prefill-to-decode continuation.
The test harness stages tensors without reimplementing the CPU recurrence.

Validation on 2026-10-12 used H20Node04 (SM90) in `ycy_velos_h20`, image
`vllm/vllm-openai:v0.27.0-x86_64`, with CUDA 13.0. The archive was compiled
from scratch in an isolated source directory without vendor submodules.
`python` and `python3` were replaced on PATH by commands that fail if invoked.

- Default workspace: 102 tests passed.
- Workspace with `velos_kernels`: 112 tests passed, including all 25 GDN
  integration tests.
- Plain `cuda` backend compile check passed.
- The workspace Cargo dependency tree, including all optional features, has
  no PyO3/Python dependency. `Cargo.lock` matches the develop baseline.
- `ldd` on the native GDN test executable reports CUDA/system libraries and
  no Python or PyTorch libraries.
