# Sampling 接入

非投机 sampling 沿用现有 `Executor → SamplingOps → CPU/CUDA` 链路。
CUDA 通过薄 C ABI 调用 FlashInfer，没有复制或重写其采样内核。
依据子模块提交 `69ff11fc4954396d98326656dc85debd2223f637`，不依据其他版本的在线 API。

## 范围

对外只有两个入口，由参数里的枚举选择 kernel：

- `exec.sample(SamplingArgs, ws)`：输出 token。`source: SamplingInput` × `filter: SamplingFilter` 选 kernel。
  组合 kernel 的中间矩阵放在 `SamplingArgs::temps`（见下文）。
- `exec.sampling_transform(SamplingTransformArgs, ws)`：输出矩阵。`transform: SamplingTransform` 选 kernel。

每个枚举变体只携带它的 kernel 实际读取的参数。`SamplingOp` 保留为内部 kernel 编号，
用于 workspace 查询、trace 名和 C ABI op id，可由 `args.op()` 从参数推导。

| `sample` 组合 | `SamplingOp` | CUDA 实现 |
| --- | --- | --- |
| `Probs` + `None` | `SamplingFromProbs` | `SamplingFromProb` |
| `Logits` + `None` | `SamplingFromLogits` | `SamplingFromLogits`，valid 由 Rust 侧 `cuMemsetD8Async` 置 1 |
| `Probs` + `TopK` | `TopKSamplingFromProbs` | `TopKSamplingFromProb` |
| `Probs` + `TopP` | `TopPSamplingFromProbs` | `TopPSamplingFromProb` |
| `Probs` + `MinP` | `MinPSamplingFromProbs` | `MinPSamplingFromProb` |
| `Probs` + `TopKTopP` | `TopKTopPSamplingFromProbs` | top-k-first：top-k renorm + top-p sampling；joint：`TopKTopPSamplingFromProb` |
| `Logits` + `TopKTopP` | `TopKTopPSamplingFromLogits` | top-k-first：mask + softmax + top-p sampling；joint：softmax + joint sampling |
| `Logits` + `TopK`/`TopP`/`MinP` | — | FlashInfer 无原生 kernel，返回 `UnsupportedConfig`；调用方先 softmax 再走 `Probs` |

| `SamplingTransform` | CUDA 实现 |
| --- | --- |
| `Softmax { temperature }` | `OnlineSoftmax`，支持标量/每行 temperature |
| `TopKRenormProbs { top_k }` | `RadixTopKRenormProbMultiCTA` |
| `TopPRenormProbs { top_p }` | 小词表 `TopPRenormProb`，其余 `AirTopPRenormProb`，与上游 dispatch 一致 |
| `TopKMaskLogits { top_k }` | `RadixTopKMaskLogitsMultiCTA` |

不包含 speculative sampling。不支持的组合在共享 validation 里拒绝，CPU 与 CUDA 接受的组合一致。

## 数据与参数契约

- 当前支持连续 F32 `[rows, vocab]` 输入、F32 矩阵输出、I32 token/indices、Bool validity。
  上游部分 transform 支持的 F16/BF16，以及 I64 token 输出，当前返回不支持的 dtype 错误；调用方应先转换。
- `SamplingTransformArgs` 用于矩阵操作；`SamplingArgs` 用于抽样。两者都带 `deterministic`，
  转发给支持它的 FlashInfer 内核。
- temperature 必须正且有限；top-k 在 `[1, vocab]`；top-p 在 `(0,1]`；min-p 在 `[0,1]`。
  `Logits` 输入在 kernel 内按 T=1 softmax；需要 temperature 时先 `Softmax { temperature }` 再从 `Probs` 采样。
- top-k 保留 kth 值的全部并列项，top-p 保留累计质量达到 p 的边界值的全部并列项。
- `TopKTopP` 的 `order` 为 `TopKFirst`（先过滤并归一化，再 top-p）或 `Joint`（原始概率上的交集）。
- `indices` 可把多个输出映射到同一个输入行。直接 sampling 的阈值按输出行索引；
  `TopKTopP` + `TopKFirst` 的 top-k 按输入行索引，top-p 按输出行索引。
- 所有组合都必须提供 Bool `[samples]` 的 `valid` 输出。
- 输入 logits 不含 NaN/+inf，每行至少一个有限数；概率非负、有限且已归一化。
  GPU 不会把 tensor 值拷回主机检查，tensor 阈值和 indices 值合法性由调用方保证。
  metadata 和标量参数错误同步返回。输入、输出及 workspace 不能重叠。

## 临时矩阵与工作区

组合 kernel（`TopKTopP`）在两个阶段之间要传递 `[rows, vocab]` 的 F32 矩阵。它们和输入一样大，
所以是调用方分配的普通 tensor 操作数（`SamplingArgs::temps`），不属于 workspace，
调用方按 tensor 精确计量。个数由 `args.temp_matrices()` 给出（也可用
`SamplingOp::temp_matrices(order)` 在操作数建好之前查询），先填 `first` 再填 `second`；
个数或形状不对返回 `InvalidArgument` / `ShapeMismatch`。launch 之后内容不再有意义，
同一条 stream 上的下一次 launch 可以复用同一批 tensor。

| 组合 | `first` | `second` |
| --- | --- | --- |
| `Logits` + `TopKTopP`，`TopKFirst` | top-k 掩码后的 logits | `first` 的 softmax |
| `Logits` + `TopKTopP`，`Joint` | 输入的 softmax | 不用 |
| `Probs` + `TopKTopP`，`TopKFirst` | top-k renorm 后的概率 | 不用 |
| 其他 | 不用 | 不用 |

workspace 只放 kernel 自己的小状态（radix 直方图、分块 softmax 的部分结果），
先调用 `exec.sampling_workspace_size(op, rows, vocab)`（`op` 取 `args.op()`，或在初始化时直接
指定最大配置，如 `TopKTopPSamplingFromLogits`），再用设备 allocator 分配相应字节数
（256 字节对齐），以 `Workspace` 作为 Executor 方法的第二个参数传入。
Executor 将其借用到本次 `LaunchCtx`，不把临时借用存成 `'static`。零需求可传 size=0 的 workspace。

CPU 的查询返回 0，参考实现使用 host 临时向量，不读写 `temps`（形状和个数照样检查，
两个后端接受的参数一致）。CUDA 的查询是保守大小，覆盖两种过滤模式：组合 kernel 取 radix 状态
（每行约 3 KiB）与分块 softmax 的部分结果（只在 rows ≤ 128 时用）两者的较大者。
CUDA launch 不分配设备内存、不同步；所有依赖操作和 radix 状态清零均在传入 stream 上。
调用方必须保证 tensor/workspace 活到 stream 完成，同一工作区不能在不同 stream 上并发复用。
输入、输出、`temps` 和 workspace 两两不能重叠。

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
