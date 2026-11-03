# Qwen3.5 GDN kernel dispatch in vLLM and SGLang

Date: 2026-10-12

This note distinguishes the kernel used by a model from CUDA sources that
merely exist in an upstream repository. The hardware of interest is NVIDIA
H20, compute capability 9.0 / Hopper. “DSL” means Triton or CuTe Python DSL;
both compile to GPU code, but neither is an offline CUDA C++ source integration.

## H20 default dispatch comparison

The scope of this table is the Qwen3.5 / Qwen3.5-MoE GDN layers. It does not
describe the model's full-attention, convolution, GEMM or MoE kernels.

| Framework/version | Prefill | Ordinary decode | Speculative target verify/decode |
|---|---|---|---|
| vLLM 0.27.0, installed in the user's container | FlashInfer CuTe Python DSL | Triton DSL | Triton DSL in the inspected model path |
| SGLang source `20948cd` | FlashInfer CuTe Python DSL when auto-selection conditions are met; otherwise Triton | Triton DSL | Default verify and tree verify use Triton DSL |
| Newer vLLM source `d5f356d` | FlashInfer CuTe Python DSL | Triton DSL | Native CUDA C++ for supported speculative/MTP batches; otherwise Triton |

These are source/configuration dispatch findings, not a profiler trace of a
running model. Explicit backend settings can change the selection.

## vLLM 0.27.0 in the user's H20 container

Read-only package metadata from host `H20Node04`, container `ycy_velos_h20`,
reported `vllm==0.27.0` and `flashinfer-python==0.6.16.post3`. The container
was built from `vllm/vllm-openai:v0.27.0-x86_64`. The installed Qwen GDN file
was also inspected: its backend resolver and recurrent-decode call sites match
the v0.27.0 dispatch described below. No model execution, server launch arguments
or profiler trace was inspected in this investigation.

### H20 prefill uses FlashInfer's CuTe Python DSL

`_resolve_gdn_prefill_backend` reads `gdn_prefill_backend`, defaulting to
`auto`. SM90 enables FlashInfer without the extra Blackwell constraints, and
the auto selector returns `flashinfer`. The model's FlashInfer wrapper calls
`chunk_gated_delta_rule` from `flashinfer.gdn_prefill`.

The FlashInfer v0.6.16 upstream source used to identify the implementation
explicitly labels its SM90 branch `SM90 Hopper path (CuTe DSL kernel)` and
calls `chunk_gated_delta_rule_sm90`. That symbol is imported from
`delta_rule_prefill_dsl_sm90` in `gdn_kernels/delta_rule_dsl/delta_rule_sm90.py`.
The source citation is the v0.6.16 tag; the installed package metadata has the
additional `.post3` suffix.

Sources:
[vLLM prefill selector](https://github.com/vllm-project/vllm/blob/v0.27.0/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L85),
[FlashInfer v0.6.16 SM90 prefill](https://github.com/flashinfer-ai/flashinfer/blob/v0.6.16/flashinfer/gdn_prefill.py#L517),
[FlashInfer SM90 DSL import](https://github.com/flashinfer-ai/flashinfer/blob/v0.6.16/flashinfer/gdn_kernels/delta_rule_dsl/__init__.py).

### Ordinary and speculative decode use Triton

The ordinary, non-speculative decode fast path calls
`fused_recurrent_gated_delta_rule_packed_decode`. Its device kernel is decorated
with `@triton.jit` in the vendored FLA implementation. Generic/speculative
recurrent branches call `fused_sigmoid_gating_delta_rule_update`, whose device
implementation also uses Triton. The installed v0.27.0 Qwen dispatch does not
contain the newer `gdn_decode_kernel` / `fused_gdn_decode_post_conv_mtp` routing.

Sources:
[ordinary model decode call](https://github.com/vllm-project/vllm/blob/v0.27.0/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L1604),
[packed recurrent Triton kernel](https://github.com/vllm-project/vllm/blob/v0.27.0/vllm/third_party/flash_linear_attention/ops/fused_recurrent.py#L255),
[generic/speculative model call](https://github.com/vllm-project/vllm/blob/v0.27.0/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L1377),
[generic sigmoid-gating Triton implementation](https://github.com/vllm-project/vllm/blob/v0.27.0/vllm/third_party/flash_linear_attention/ops/fused_sigmoid_gating.py).

## Newer vLLM: native CUDA is a speculative/MTP exception

Scope: previously inspected vLLM commit
[`d5f356dae093d2e47b97af7c9cd8d2fc1aedc56f`](https://github.com/vllm-project/vllm/tree/d5f356dae093d2e47b97af7c9cd8d2fc1aedc56f),
not the v0.27.0 package installed in the user's container.

Qwen3.5 linear-attention layers instantiate `QwenGatedDeltaNetAttention`.
The SM90 auto-prefill selection remains FlashInfer, and ordinary decode still
calls the packed Triton recurrent implementation.

This snapshot also routes supported speculative/MTP decode batches to the
native custom op `fused_gdn_decode_post_conv_mtp`, implemented in
`csrc/libtorch_stable/gdn/fused_gdn_decode_kernel.cu`. Its selector
`VLLM_GDN_DECODE_KERNEL` defaults to `cuda`, but this selector does not replace
the ordinary single-token decode path. `_can_use_fused_gdn_mtp_decode` and
`_forward_core_fused_norm` require speculative tokens, no ordinary decode tokens
in that batch, no prefills, supported head grouping, supported state dtype,
at most 8 MTP steps, and a built native op. The constructor also checks BF16
model/cache tensors, K=V=128 and the supported layout/activation. The upstream
CMake build requires CUDA 13 or newer and includes SM90a among its targets.

Sources:
[Qwen3.5 layer construction](https://github.com/vllm-project/vllm/blob/d5f356dae093d2e47b97af7c9cd8d2fc1aedc56f/vllm/model_executor/models/qwen3_5.py#L148),
[SM90 prefill selector](https://github.com/vllm-project/vllm/blob/d5f356dae093d2e47b97af7c9cd8d2fc1aedc56f/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L93),
[ordinary decode call](https://github.com/vllm-project/vllm/blob/d5f356dae093d2e47b97af7c9cd8d2fc1aedc56f/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L1766),
[native MTP call](https://github.com/vllm-project/vllm/blob/d5f356dae093d2e47b97af7c9cd8d2fc1aedc56f/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L1844),
[MTP eligibility](https://github.com/vllm-project/vllm/blob/d5f356dae093d2e47b97af7c9cd8d2fc1aedc56f/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L1894),
[speculative-only dispatch](https://github.com/vllm-project/vllm/blob/d5f356dae093d2e47b97af7c9cd8d2fc1aedc56f/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L1963),
[constructor compatibility checks](https://github.com/vllm-project/vllm/blob/d5f356dae093d2e47b97af7c9cd8d2fc1aedc56f/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L628),
[CUDA selector default](https://github.com/vllm-project/vllm/blob/d5f356dae093d2e47b97af7c9cd8d2fc1aedc56f/vllm/envs.py#L1229),
[native CUDA source](https://github.com/vllm-project/vllm/blob/d5f356dae093d2e47b97af7c9cd8d2fc1aedc56f/csrc/libtorch_stable/gdn/fused_gdn_decode_kernel.cu),
[native build constraints](https://github.com/vllm-project/vllm/blob/d5f356dae093d2e47b97af7c9cd8d2fc1aedc56f/CMakeLists.txt#L1120).

## SGLang source snapshot

Scope: SGLang commit
[`20948cdcc69041d3185a640ac853cd3ac0a665f7`](https://github.com/sgl-project/sglang/tree/20948cdcc69041d3185a640ac853cd3ac0a665f7).
No installed SGLang package, launch arguments, model execution or profiler
trace on the user's H20 container was inspected. The conclusions below describe
this source snapshot and its configuration rules, not an observed running server.

The Qwen3.5 MoE linear-attention layers instantiate `Qwen3_5GatedDeltaNet`,
which constructs `RadixLinearAttention`. The hybrid attention registry identifies
Qwen3.5 as a GDN model and constructs `GDNAttnBackend` and its per-phase kernel
dispatcher. Its ordinary full-attention layers and MoE/GEMM kernels are separate
from this GDN dispatch.

Sources:
[Qwen3.5 GDN construction](https://github.com/sgl-project/sglang/blob/20948cdcc69041d3185a640ac853cd3ac0a665f7/python/sglang/srt/models/qwen3_5.py#L466),
[linear decoder construction](https://github.com/sgl-project/sglang/blob/20948cdcc69041d3185a640ac853cd3ac0a665f7/python/sglang/srt/models/qwen3_5.py#L1104),
[GDN hybrid registry](https://github.com/sgl-project/sglang/blob/20948cdcc69041d3185a640ac853cd3ac0a665f7/python/sglang/srt/layers/attention/attention_registry.py#L433),
[dispatcher construction](https://github.com/sgl-project/sglang/blob/20948cdcc69041d3185a640ac853cd3ac0a665f7/python/sglang/srt/layers/attention/linear/gdn_backend.py#L535).

### H20 defaults and overrides

`linear_attn_backend` defaults to `triton`; the decode, prefill and verify
overrides default to `None`. Decode therefore uses Triton unless overridden.
The SSM temporal-state dtype defaults to FP32, but model config, environment
or CLI configuration can override it. The prefill selection can automatically
replace the base Triton default with FlashInfer on eligible SM90 setups.

| GDN phase on H20 | Source-default selection | Kernel authoring mechanism |
|---|---|---|
| Ordinary single-token decode | `TritonGDNKernel`, including its packed-decode fast path | Triton DSL |
| Prefill, eligible FlashInfer auto-default | `FlashInferGDNKernel` -> FlashInfer `chunk_gated_delta_rule` | CuTe Python DSL on SM90 |
| Prefill, auto-default conditions not met | `TritonGDNKernel` -> FLA `chunk_gated_delta_rule` | Triton DSL |
| Ordinary speculative target verify with default Triton decode | Resolved verify backend `triton` | Triton DSL |
| Tree speculative verify | Triton regardless of linear MTP verify selection | Triton DSL |

SM90 FlashInfer auto-prefill eligibility requires no explicit prefill override,
base backend `triton`, no deterministic-inference or page-major state layout,
no dynamic chunking, a prefill chunk size in `[1, 32768]`, K=V=128, FP32 state,
and an importable FlashInfer GDN implementation. Consequently “SGLang default
prefill is FlashInfer” must be qualified by these conditions and version.

Sources:
[base and override defaults](https://github.com/sgl-project/sglang/blob/20948cdcc69041d3185a640ac853cd3ac0a665f7/python/sglang/srt/arg_groups/fields/exec_.py#L441),
[state dtype defaults](https://github.com/sgl-project/sglang/blob/20948cdcc69041d3185a640ac853cd3ac0a665f7/python/sglang/srt/configs/mamba_utils.py#L47),
[SM90 auto-prefill conditions](https://github.com/sgl-project/sglang/blob/20948cdcc69041d3185a640ac853cd3ac0a665f7/python/sglang/srt/layers/attention/linear/gdn_backend.py#L190),
[per-phase resolution and default verify](https://github.com/sgl-project/sglang/blob/20948cdcc69041d3185a640ac853cd3ac0a665f7/python/sglang/srt/layers/attention/linear/utils.py#L81),
[packed Triton decode](https://github.com/sgl-project/sglang/blob/20948cdcc69041d3185a640ac853cd3ac0a665f7/python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py#L121),
[Triton prefill](https://github.com/sgl-project/sglang/blob/20948cdcc69041d3185a640ac853cd3ac0a665f7/python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py#L203),
[verify backend selection](https://github.com/sgl-project/sglang/blob/20948cdcc69041d3185a640ac853cd3ac0a665f7/python/sglang/srt/layers/attention/linear/gdn_backend.py#L347),
[tree verify routing](https://github.com/sgl-project/sglang/blob/20948cdcc69041d3185a640ac853cd3ac0a665f7/python/sglang/srt/layers/attention/linear/gdn_backend.py#L506).

Explicit `--linear-attn-backend cutedsl` selects SGLang CuTe DSL decode on
SM90. Its CuTe prefill implementation requires SM100+, so this same option
falls back to Triton prefill on H20. Explicit FlashInfer decode or verify uses
FlashInfer's Python GDN APIs, with a Triton alignment fallback where specified;
it does not select SGLang's native CUDA KDA kernels. KDA is a different operator.

Sources:
[CuTe decode selection and H20 prefill fallback](https://github.com/sgl-project/sglang/blob/20948cdcc69041d3185a640ac853cd3ac0a665f7/python/sglang/srt/layers/attention/linear/gdn_backend.py#L273),
[CuTe kernel call](https://github.com/sgl-project/sglang/blob/20948cdcc69041d3185a640ac853cd3ac0a665f7/python/sglang/srt/layers/attention/linear/kernels/gdn_cutedsl.py#L96),
[FlashInfer API imports](https://github.com/sgl-project/sglang/blob/20948cdcc69041d3185a640ac853cd3ac0a665f7/python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py#L136),
[FlashInfer decode and alignment fallback](https://github.com/sgl-project/sglang/blob/20948cdcc69041d3185a640ac853cd3ac0a665f7/python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py#L387).

### FlashInfer backend name does not establish native CUDA C++

SGLang's FlashInfer prefill adapter calls `flashinfer.gdn_prefill.chunk_gated_delta_rule`
without specifying a different backend, after preparing normalized q/k and
FP32 alpha/beta. In the inspected FlashInfer source snapshot
[`e9c723a90888a9523c190c779860c19f0f7b7c0f`](https://github.com/flashinfer-ai/flashinfer/tree/e9c723a90888a9523c190c779860c19f0f7b7c0f),
the SM90 branch explicitly calls the CuTe DSL Hopper implementation, and
SM90 context-parallel dispatch also calls `cp_delta_rule_dsl_sm90`. Generated
Cake CUDA sources target SM100a/SM103a and are not this H20 route.

Sources:
[SGLang FlashInfer prefill call](https://github.com/sgl-project/sglang/blob/20948cdcc69041d3185a640ac853cd3ac0a665f7/python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py#L566),
[FlashInfer SM90 CuTe dispatch](https://github.com/flashinfer-ai/flashinfer/blob/e9c723a90888a9523c190c779860c19f0f7b7c0f/flashinfer/gdn_prefill.py#L1437),
[FlashInfer SM90 CP DSL dispatch](https://github.com/flashinfer-ai/flashinfer/blob/e9c723a90888a9523c190c779860c19f0f7b7c0f/flashinfer/gdn_prefill.py#L1292),
[CuTe DSL kernel imports](https://github.com/flashinfer-ai/flashinfer/blob/e9c723a90888a9523c190c779860c19f0f7b7c0f/flashinfer/gdn_kernels/__init__.py#L102),
[Cake architecture scope](https://github.com/flashinfer-ai/flashinfer/blob/e9c723a90888a9523c190c779860c19f0f7b7c0f/csrc/gdn/cake/README.md#L3).

These paths provide no evidence that ordinary Qwen3.5 GDN execution on H20
uses a source-only native CUDA implementation. They use Python dispatch and
DSL kernels. A kernel availability survey cannot replace the versioned
model-to-backend dispatch trace above.
