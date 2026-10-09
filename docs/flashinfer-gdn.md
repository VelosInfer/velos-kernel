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
| Decode | `gated_delta_rule_decode_pretranspose` | SM90+, bf16 q/k/v/out, f32 state pool, `K = V = 128`, `batch * HV > 1`; arbitrary distinct state slots |
| Prefill | `chunk_gated_delta_rule` | SM90, f16/bf16 q/k/v/out, f32 state pool, `K = V = 128`; dense sequential slots `0..num_sequences` |

The bridge passes `scale=1.0` and disables q/k L2 normalization to match the
HAL Gated Delta contract. Decode casts the f32 raw `a`/`b` projections to the
activation dtype in a temporary tensor because FlashInfer's SM90 entry point
requires those inputs to match q/k/v. Prefill uses `use_cp=False` and passes
the HAL `cu_seqlens` buffer directly.

The tested FlashInfer `0.6.16.post3` legacy decode kernel vector-loads q/k/v
as BF16, even though its Python API accepts FP16. FP16 decode uses the native
CUDA implementation to preserve the input values. A single-row, single-head
decode also uses native CUDA because CuTe cannot infer the scalar gate layout.
An empty decode returns after validation without launching a kernel.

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
  --test gated_delta \
  -- --nocapture
```

The `flashinfer_gdn_is_preferred_for_sm90_decode_and_prefill` test asserts both
FlashInfer variant names and compares the output and recurrent state from
`CudaBackend` against `CpuBackend` using identical inputs. It covers both reset
and seeded FP16 prefill, indexed seeded BF16 decode, and untouched state slots.
The same suite also compares FP16/scalar-gate native fallback, chunked prefill,
and prefill-to-decode continuation against the CPU backend.
The integration tests generate inputs and stage tensors without implementing a
second gated delta recurrence.
