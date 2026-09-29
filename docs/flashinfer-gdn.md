# FlashInfer Gated Delta / SSM path

The CUDA backend has an opt-in `flashinfer-gdn` feature for the Gated Delta
Rule (GDN) / SSM operators. FlashInfer v0.6.x exposes these kernels through
Python CuTe DSL, so the backend uses a small PyO3 bridge:

```text
HAL tensors and CUDA stream
        -> DLPack zero-copy views
        -> flashinfer.gdn_decode / flashinfer.gdn_prefill
        -> CuTe DSL CUDA kernel
```

The existing hand-written CUDA implementation remains linked under the same
feature and is selected per launch when FlashInfer cannot accept the request.

## Supported H20 / SM90 fast paths

| Entry point | FlashInfer implementation | Conditions |
| --- | --- | --- |
| Decode | `gated_delta_rule_decode_pretranspose` | SM90+, f16/bf16 q/k/v/out, f32 state pool, `K = V = 128`; arbitrary distinct state slots |
| Prefill | `chunk_gated_delta_rule` | SM90, f16/bf16 q/k/v/out, f32 state pool, `K = V = 128`; dense sequential slots `0..num_sequences` |

The bridge passes `scale=1.0` and disables q/k L2 normalization to match the
HAL Gated Delta contract. Decode casts the f32 raw `a`/`b` projections to the
activation dtype in a temporary tensor because FlashInfer's SM90 entry point
requires those inputs to match q/k/v. Prefill uses `use_cp=False` and passes
the HAL `cu_seqlens` buffer directly.

SM90 FlashInfer prefill does not support indexed state pools. A non-sequential
pool, f32 activations, a different head width, or any unsupported dtype goes to
the native CUDA fallback. A missing FlashInfer Python module also falls back;
an actual vendor launch error is returned as a driver error.

## Build and test on H20

The feature requires the CUDA/Python environment that provides FlashInfer and
PyTorch. On `H20Node04` in `ycy_velos_h20`:

```bash
cargo test -p velos-kernel \
  --features flashinfer-gdn \
  --test cuda_ops \
  -- --nocapture
```

The `flashinfer_gdn_is_preferred_for_sm90_decode_and_prefill` test asserts both
FlashInfer variant names and compares the output/state against the scalar
recurrence. The complete gated-delta suite also runs in the same command and
exercises native fallback cases.
