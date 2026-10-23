# Sampling 接入

非投机 sampling 沿用现有 `Executor → SamplingOps → CPU/CUDA` 链路。
CUDA 通过薄 C ABI 调用 FlashInfer，没有复制或重写其采样内核。
依据子模块提交 `69ff11fc4954396d98326656dc85debd2223f637`，不依据其他版本的在线 API。

## 范围

| 算子 | CUDA 实现 |
| --- | --- |
| `softmax` | `OnlineSoftmax`，支持标量/每行 temperature |
| `sampling_from_probs` | `SamplingFromProb` |
| `sampling_from_logits` | `SamplingFromLogits` |
| `top_k_sampling_from_probs` | `TopKSamplingFromProb` |
| `top_p_sampling_from_probs` | `TopPSamplingFromProb` |
| `min_p_sampling_from_probs` | `MinPSamplingFromProb` |
| `top_k_top_p_sampling_from_probs` | top-k-first：top-k renorm + top-p sampling；joint：`TopKTopPSamplingFromProb` |
| `top_k_top_p_sampling_from_logits` | top-k-first：mask + softmax + top-p sampling；joint：softmax + joint sampling |
| `top_k_renorm_probs` | `RadixTopKRenormProbMultiCTA` |
| `top_p_renorm_probs` | 小词表 `TopPRenormProb`，其余 `AirTopPRenormProb`，与上游 dispatch 一致 |
| `top_k_mask_logits` | `RadixTopKMaskLogitsMultiCTA` |

不包含 speculative sampling。HAL 保留独立入口，没有统一的大 sample 操作。

## 数据与参数契约

- 当前支持连续 F32 `[rows, vocab]` 输入、F32 矩阵输出、I32 token/indices、Bool validity。
  上游部分 transform 支持的 F16/BF16，以及 I64 token 输出，当前返回不支持的 dtype 错误；调用方应先转换。
- `SamplingTransformArgs` 用于矩阵操作；`SamplingArgs` 用于抽样；可选参数放在
  `SamplingOptions`（`Default`、`non_exhaustive`）中。未被该算子消费的字段忽略。
- temperature 必须正且有限；top-k 在 `[1, vocab]`；top-p 在 `(0,1]`；min-p 在 `[0,1]`。
- top-k 保留 kth 值的全部并列项，top-p 保留累计质量达到 p 的边界值的全部并列项。
- combined 默认为 `TopKFirst`（先过滤并归一化，再 top-p），也支持 `Joint`（原始概率上的交集）。
- `indices` 可把多个输出映射到同一个输入行。直接 sampling 的阈值按输出行索引；
  combined TopKFirst 的 top-k 按输入行索引，top-p 按输出行索引。
- `sampling_from_logits` 不输出 validity，要求 `valid: None`；其余 sampling 要提供 Bool 输出。
- 输入 logits 不含 NaN/+inf，每行至少一个有限数；概率非负、有限且已归一化。
  GPU 不会把 tensor 值拷回主机检查，tensor 阈值和 indices 值合法性由调用方保证。
  metadata 和标量参数错误同步返回。输入、输出及 workspace 不能重叠。

## 工作区和执行

先调用 `exec.sampling_workspace_size(op, rows, vocab)`，再用设备 allocator 分配相应字节数
（256 字节对齐），以 `Workspace` 作为 Executor 方法的第二个参数传入。
Executor 将其借用到本次 `LaunchCtx`，不把临时借用存成 `'static`。零需求可传 size=0 的 workspace。

CPU 的查询返回 0，参考实现使用 host 临时向量。CUDA 查询是保守大小，combined 为两张
临时矩阵加可复用 scratch，覆盖两种过滤模式。后续可在不改变语义的情况下优化工作区大小。
CUDA launch 不分配设备内存、不同步；所有依赖操作和 radix 状态清零均在传入 stream 上。
调用方必须保证 tensor/workspace 活到 stream 完成，同一工作区不能在不同 stream 上并发复用。

## 随机状态

`SamplingRng` 显式提供 seed/offset，可以是标量，也可以是 U64 `[1]` 设备 tensor。
算子只读取，不隐式更新。每个 decode step 应推进 offset/seed；CUDA Graph 重放时可更新设备
状态而不重建 graph。输出行参与随机流选择，batch 重排会改变请求对应的随机流。

CUDA 使用 FlashInfer 的 Philox，CPU 使用 SplitMix64 + CDF 参考采样。
一致性目标是分布、过滤支持集和边界语义；不保证相同 seed 跨 CPU/GPU 输出相同 token。
`deterministic` 转发给支持它的 FlashInfer 内核，并非跨硬件逐位一致承诺。

## 验证

```bash
cargo test --test sampling
cargo test --workspace
# 在有 CUDA toolkit 与 NVIDIA GPU 的主机上：
./scripts/build_flashinfer.sh sm90
cargo test --features flashinfer --test sampling
```

集中式测试通过真实 allocator、stream、Executor 驱动 CPU；启用 flashinfer 后，有 GPU 时
还运行相同的 transform、分布和边界检查，并验证工作区不足、CUDA Graph 重放及设备 offset 更新。
GPU 不可用时 CUDA 路径跳过；CPU 通过不能替代 GPU 验证。
