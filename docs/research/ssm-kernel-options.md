# GDN/SSM kernel options without Python or DSL

Date: 2026-10-12

This note records a source-level review of the available GDN/SSM kernel paths
under the constraint that the VelosInfer backend must not add a Python runtime,
PyO3 bridge, CuTe/DSL generation, or runtime JIT.

The community does provide native CUDA GDN source. In particular, llama.cpp
has a scalar-gate kernel for both single-token and multi-token execution, and
`h100_gdn_cuda` has SM90 chunked prefill kernels. The earlier conclusion that
only our own CUDA implementation could cover both paths was too broad. These
are source reuse candidates; none has been ported or validated against the
VelosInfer HAL on H20 in this investigation.

## Local contract

The current HAL contract is the gated delta recurrence in
[`crates/hal_api/src/ops/gated_delta.rs`](../../crates/hal_api/src/ops/gated_delta.rs):

```text
S <- alpha * S
u <- v - S * k
S <- S + beta * (u outer k)
o <- S * q
```

The state pool is `[pool, HV, V, K]` with value-major, key-contiguous inner
layout. Prefill receives precomputed `alpha` and `beta`, supports ragged
`cu_seqlens`, and writes final state into indexed pool slots. Decode receives
raw `a`, `b`, `A_log`, and `dt_bias`, forms the gates in the kernel, and updates
one indexed pool slot per batch row. The current native CUDA implementation is
`crates/backends/cuda/csrc/gated_delta.cu`; its Rust entry points are in
`crates/backends/cuda/src/kernels.rs` and
`crates/backends/cuda/src/ops/gated_delta.rs`.

## FlashInfer

### Pinned submodule used by this branch

The branch pins FlashInfer `v0.6.18` at commit
`69ff11fc4954396d98326656dc85debd2223f637`. Its GDN implementation is exposed
through Python modules such as:

- `flashinfer/gdn_decode.py`
- `flashinfer/gdn_prefill.py`
- `flashinfer/gdn_kernels/gdn_decode_pretranspose.py`
- `flashinfer/gdn_kernels/gdn_decode_nontranspose.py`
- `flashinfer/gdn_kernels/delta_rule_dsl/*.py`

The implementation is CuTe DSL/Python JIT. The pinned tree does not provide a
GDN `.cu` implementation, a public `.cuh` runner, a stable C ABI, or a static
library that the Rust backend can link. The former `flashinfer-gdn` bridge
therefore embedded Python and passed tensors through DLPack; replacing it with
ordinary Rust FFI has no existing non-Python symbol to call. The bridge is
removed from the current GDN integration in favor of native CUDA.

### Current FlashInfer mainline

FlashInfer main at commit
[`e9c723a90888a9523c190c779860c19f0f7b7c0f`](https://github.com/flashinfer-ai/flashinfer/tree/e9c723a90888a9523c190c779860c19f0f7b7c0f)
now contains generated source-only files under `csrc/gdn/cake/`. This is a
useful correction to the older submodule inspection, but it does not solve the
H20 requirement:

- `csrc/gdn/cake/README.md` says the frozen sources target `SM100a` and
  `SM103a`.
- `flashinfer/jit/cake_gdn.py::arch_for_compute_capability` accepts only
  `(10, 0)` and `(10, 3)` and raises for `SM90`.
- The loader still invokes Python, calls `nvcc` to build a cubin, and embeds it
  into a TVM-FFI host shim. It is source-only at the repository level, but it is
  still a Python JIT integration and is not an H20 path.

The separate `csrc/gdn/gdn_cp/` files have the same `SM100/SM103` scope. They
are not a portable SM90 implementation.

Primary sources:
[Cake README](https://github.com/flashinfer-ai/flashinfer/blob/e9c723a90888a9523c190c779860c19f0f7b7c0f/csrc/gdn/cake/README.md),
[architecture dispatch](https://github.com/flashinfer-ai/flashinfer/blob/e9c723a90888a9523c190c779860c19f0f7b7c0f/flashinfer/jit/cake_gdn.py#L910).

## llama.cpp / ggml

llama.cpp at commit
[`08ffba21e5c2f1728b6b405c05ff3913f65706d4`](https://github.com/ggml-org/llama.cpp/tree/08ffba21e5c2f1728b6b405c05ff3913f65706d4)
contains a native CUDA GDN implementation in
[`ggml/src/ggml-cuda/gated_delta_net.cu`](https://github.com/ggml-org/llama.cpp/blob/08ffba21e5c2f1728b6b405c05ff3913f65706d4/ggml/src/ggml-cuda/gated_delta_net.cu).
The same file supports KDA as a separate template branch; its `KDA=false`
branch implements scalar-gate GDN, rather than requiring a KDA rewrite.

- The kernel loops over `n_tokens`, so it handles one-token decode and
  multi-token prefill. State stays in registers across tokens and reductions
  use warp shuffles. The launcher contains an explicit TODO for a chunked
  prefill kernel; this is sequential recurrence, not evidence of tensor-core
  chunked prefill throughput.
- Its scalar-gate branch computes `decay = exp(g)`,
  `delta = beta * (v - decay * S * k)`, and
  `S_new = decay * S + delta outer k`. This agrees with the local recurrence
  mathematically after accounting for its state-matrix naming. The contiguous
  state row is a value row with K elements, matching the local inner layout
  for square state matrices. Floating-point operation ordering differs and
  requires numerical validation.
- The ggml API requires F32 q/k/v/g/beta/state, and the CUDA launcher
  specializes square `K=V` dimensions 16, 32, 64 and 128. It does not perform
  q/k L2 normalization or RMSNorm inside the GDN kernel. The host sets output
  scale to `1/sqrt(dim)`; our adapter would set the kernel scale to 1.
- Source uses ordinary CUDA/warp operations, not Blackwell-only tensor-core
  instructions. The CUDA CMake targets include SM90; there is no SM100-only
  restriction for this source. This makes it an H20 port candidate, not an
  H20 validation result.
- Its public wrapper takes ggml context/tensors. Reusing device code without
  the ggml backend requires our own C ABI launcher, indexed state pool,
  ragged sequence lengths, F16/BF16 activation support, generalized head
  mapping, and separate prefill/decode gate handling. It consumes logarithmic
  decay and precomputed beta, whereas our prefill consumes already
  exponentiated alpha and decode computes gates from raw FP32 projections.
  Its modulo-based q/k head mapping must also be changed to the HAL's
  contiguous head grouping.

Primary sources:
[CUDA recurrence and token loop](https://github.com/ggml-org/llama.cpp/blob/08ffba21e5c2f1728b6b405c05ff3913f65706d4/ggml/src/ggml-cuda/gated_delta_net.cu#L72),
[CUDA launch specializations](https://github.com/ggml-org/llama.cpp/blob/08ffba21e5c2f1728b6b405c05ff3913f65706d4/ggml/src/ggml-cuda/gated_delta_net.cu#L178),
[F32 ggml API](https://github.com/ggml-org/llama.cpp/blob/08ffba21e5c2f1728b6b405c05ff3913f65706d4/ggml/src/ggml.c#L6376),
[SM90 build target](https://github.com/ggml-org/llama.cpp/blob/08ffba21e5c2f1728b6b405c05ff3913f65706d4/ggml/src/ggml-cuda/CMakeLists.txt#L49),
[MIT license](https://github.com/ggml-org/llama.cpp/blob/08ffba21e5c2f1728b6b405c05ff3913f65706d4/LICENSE).

## H100 GDN CUDA

The independent `kingsleykimm/h100_gdn_cuda` project at commit
[`afe3ded6e2573596b0f61b07a21b0e098d32bf59`](https://github.com/kingsleykimm/h100_gdn_cuda/tree/afe3ded6e2573596b0f61b07a21b0e098d32bf59)
provides native CUDA GDN chunked prefill and recurrent decode, including
variable-length APIs. Its CUDA header kernels use CUTLASS/CuTe **C++**
templates and SM90 TMA/WGMMA, not CuTe Python DSL.

The CMake configuration explicitly targets `90a` and makes Python bindings
optional through `BUILD_PYBIND`. The core still uses LibTorch tensors and
C++ shape specialization/JIT. Consequently, disabling Python bindings alone
does not produce our desired static C ABI integration with no JIT. For that
route, the kernels would need offline specialization and our own launcher.

There are material dtype differences: the documented chunked path uses BF16
activations, beta and stored state (gate FP32), while the recurrent source
takes BF16 beta/gate and loads/stores BF16 state through TMA. The local HAL
requires FP32 gates and an FP32 state pool. A source port must preserve that
contract and verify the layout, query scale, head mapping and gate semantics.
No H20 build or correctness/performance test of this candidate was run here.

Primary sources:
[API and dtype documentation](https://github.com/kingsleykimm/h100_gdn_cuda/blob/afe3ded6e2573596b0f61b07a21b0e098d32bf59/README.md),
[build configuration](https://github.com/kingsleykimm/h100_gdn_cuda/blob/afe3ded6e2573596b0f61b07a21b0e098d32bf59/CMakeLists.txt),
[recurrent CUDA source](https://github.com/kingsleykimm/h100_gdn_cuda/blob/afe3ded6e2573596b0f61b07a21b0e098d32bf59/gdn_cuda/include/gdn_cuda/kernels/sm90_bf16_gdn_recurrent.cuh),
[chunked state CUDA source](https://github.com/kingsleykimm/h100_gdn_cuda/blob/afe3ded6e2573596b0f61b07a21b0e098d32bf59/gdn_cuda/include/gdn_cuda/kernels/sm90_bf16_chunked_seq_state_update.cuh),
[MIT license](https://github.com/kingsleykimm/h100_gdn_cuda/blob/afe3ded6e2573596b0f61b07a21b0e098d32bf59/LICENSE).

## vLLM

vLLM main at commit
[`d5f356dae093d2e47b97af7c9cd8d2fc1aedc56f`](https://github.com/vllm-project/vllm/tree/d5f356dae093d2e47b97af7c9cd8d2fc1aedc56f)
contains a genuine pure CUDA GDN decode source:

- `csrc/libtorch_stable/gdn/fused_gdn_decode_kernel.cu`
- kernel: `gdn_decode_post_conv_mtp_kernel`
- host entry: `fused_gdn_decode_post_conv_mtp`

The device code is Apache-2.0 licensed and contains the same gated delta
recurrence. It uses `[slots, HV, 128, 128]` state, indexed state slots, GQA
head grouping, and FP32/BF16 state variants. This is a close upstream decode
candidate, alongside the less-fused llama.cpp kernel.

It is not directly reusable as a library call in VelosInfer:

- the public host entry takes `torch::stable::Tensor`, not a C ABI;
- it fuses packed BF16 QKV input, q/k L2 normalization, output gating, and
  gated RMSNorm;
- it is specialized to `K = V = 128` and MTP decode shapes;
- the current vLLM CMake gate only builds this source with CUDA >= 13 and its
  listed architectures.

To use it without Python, we would have to copy/adapt the CUDA device code,
remove the libtorch wrapper and fused RMSNorm/output gate, add VelosInfer's
`extern "C"` launcher, and revalidate gate math and state update ordering. It
would improve or replace decode only; vLLM's GDN prefill path remains
FlashInfer/CuTe or Triton in the inspected tree.

Primary sources:
[CUDA GDN source](https://github.com/vllm-project/vllm/blob/d5f356dae093d2e47b97af7c9cd8d2fc1aedc56f/csrc/libtorch_stable/gdn/fused_gdn_decode_kernel.cu),
[CUDA >=13 and SM90a build gate](https://github.com/vllm-project/vllm/blob/d5f356dae093d2e47b97af7c9cd8d2fc1aedc56f/CMakeLists.txt#L1120).
The build gate is an upstream packaging constraint; it does not establish that
an extracted, adapted device algorithm intrinsically needs CUDA 13.

## SGLang

SGLang main at commit
[`20948cdcc69041d3185a640ac853cd3ac0a665f7`](https://github.com/sgl-project/sglang/tree/20948cdcc69041d3185a640ac853cd3ac0a665f7)
has GDN routes through FlashInfer, CuTe DSL, or Triton/FLA in the inspected
tree. A standalone CUDA GDN source was not identified in those routes.

SGLang does contain pure CUDA KDA sources:

- `python/sglang/kernels/jit/csrc/attention/kda_packed_decode.cuh`
- `python/sglang/kernels/jit/csrc/attention/kda_fused_decode.cuh`
- `python/sglang/kernels/jit/csrc/attention/kda_prefill.cu`

These are Kimi Delta Attention, not the local GDN contract. The packed decode
kernel uses per-key-dimension gates (`a` and `dt_bias` shaped by `K`), performs
q/k L2 normalization, and assumes `K = V = 128`; the local HAL has one scalar
`a`/`dt_bias` gate per state head and does not include that normalization in the
operator contract. The KDA prefill source uses `tcgen05`/TMEM and targets
SM100/SM103, so it cannot run on H20/SM90.

Primary sources:
[packed KDA decode](https://github.com/sgl-project/sglang/blob/20948cdcc69041d3185a640ac853cd3ac0a665f7/python/sglang/kernels/jit/csrc/attention/kda_packed_decode.cuh),
[Blackwell KDA prefill](https://github.com/sgl-project/sglang/blob/20948cdcc69041d3185a640ac853cd3ac0a665f7/python/sglang/kernels/jit/csrc/attention/kda_prefill.cu),
[FlashInfer GDN route](https://github.com/sgl-project/sglang/blob/20948cdcc69041d3185a640ac853cd3ac0a665f7/python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py).

## TensorRT-LLM

TensorRT-LLM main at commit
[`e1b0ee3032c99dd5ad329a9ed2083bba17064148`](https://github.com/NVIDIA/TensorRT-LLM/tree/e1b0ee3032c99dd5ad329a9ed2083bba17064148)
uses FlashInfer and Triton for GDN. Its native CUDA Mamba sources are for
Mamba2 selective state updates, not the gated delta rule. No standalone GDN
CUDA/C ABI was found.

## Decision matrix

| Candidate | Pure CUDA/C++ source | H20/SM90 | Matches local GDN contract | Python/DSL-free direct integration |
|---|---:|---:|---:|---:|
| Pinned FlashInfer v0.6.18 GDN | No | Yes through CuTe runtime | Adapter only | No |
| FlashInfer main Cake GDN | Yes, generated `.cu` | No, SM100/103 only | Close, but fixed routes | No, loader is Python JIT |
| llama.cpp GDN | Yes, single/multi-token | SM90 target supported upstream; port untested here | Close core; F32 and square dims, adapters needed | Yes after source adaptation |
| H100 GDN CUDA | Yes, chunked/recurrent | SM90a target; port untested here | BF16 state/gates and layout adaptations needed | Source route possible; existing C++ core still JIT/LibTorch |
| vLLM fused GDN decode | Yes | Likely adaptable; upstream gate is CUDA >=13 | Decode core is close; fixed 128 and fused extras | Yes after source adaptation |
| SGLang KDA CUDA | Yes | Decode may target SM90; prefill is SM100/103 | No, KDA gate/normalization contract differs | Yes after substantial rewrite |
| TensorRT-LLM native Mamba | Yes | Not a GDN implementation | No | Not applicable |
| Current VelosInfer native CUDA | Yes | Yes; already validated on H20 | Yes | Yes |

## Recommendation

Community source reuse can satisfy the no-Python/no-DSL requirement with an
offline CUDA build and our own native launcher. The strongest simple full-path
candidate found is llama.cpp's scalar-gate CUDA kernel; investigate adapting
that source before committing to maintaining an entirely new recurrence
implementation. It still scans prefill tokens sequentially. For optimized
SM90 chunked prefill, `h100_gdn_cuda` is a separate candidate whose FP32-state
adaptation and offline specialization need deeper work. vLLM provides another
decode candidate but requires removing fused normalization/output gating.

The current CPU/native CUDA implementation remains the existing correctness
oracle and validated path while evaluating these ports. No replacement kernel
was implemented, compiled or benchmarked in this investigation. Compare both
output and full state pool with CPUBackend, including continuation, ragged
sequences, dtype combinations and generalized head mappings, before selecting
an upstream port. Preserve the upstream MIT or Apache-2.0 attribution when
copying or adapting source.
