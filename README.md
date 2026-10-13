# hal_api

Velos 推理引擎的硬件抽象层：为 engine 提供一套与硬件无关的算子接口，使 engine 无需感知不同后端的算子差异。

workspace 包含算子接口及独立的后端 crate（`hal_api_cpu`、`hal_api_cuda`、……），并新增与算子语义分离的 `velos_runtime` 接口 crate。

```
        engine：批处理 / 调度 / KV cache 策略 / 模型图 / 采样
 ─────────────────────────────────────────────────────────────  hal_api
        backend：CPU 参考实现 / CUDA / ROCm / Metal / NPU ...
```

## 当前状态

以下列出算子抽象层的主要接口；CPU/CUDA 的实现位于 `crates/backends/`，runtime 的接口阶段见下一节。

| 模块 | 内容 |
| --- | --- |
| `error` | `KernelError` / `Result` |
| `dtype` | `DType`、`AccumDType` |
| `shape` | `Shape`、`Strides`、`Layout`、`LayoutRequirement` |
| `tensor` | `DevicePtr`、`TensorDesc`、`TensorRef` / `TensorMut` |
| `quant` | `QuantScheme`、`PackFormat`、`QuantizedTensorRef` / `Mut` |
| `memory` | `DeviceAllocator`、`Allocation`、`Workspace`、`VirtualMemory` |
| `stream` | `Stream`、`Event`、`LaunchCtx`、`GraphCapture`、`ComputePartition` |
| `device` | `DeviceId`、`DeviceProperties`、`Capabilities`、`OpGroup` |
| `backend` | `KernelBackend`、`DeviceContext`、`Kernels`、`BackendPlugin` |
| `frontend` | 调用方一侧（`backend` 的对偶）：`Registry`（后端发现，进程单例）、`Executor`（调用绑定）。后端不引用本模块 |

已声明的算子组位于 `crates/hal_api/src/ops/`，清单与分组理由见设计文档。

## Runtime 接口

`crates/velos_runtime` 定义 Device、Region、Stream、Event、Graph、Module、原生库接入与后端 trait，已补充共享的 graph 绑定元数据校验、静态内存布局规划、录制生命周期转换、池协调元数据、录制依赖汇合及访问白名单检查。当前主要完成公共接口、句柄转发与契约说明，尚未接入原生录制、异步执行队列或 CPU/CUDA runtime，也尚未迁移现有 `hal_api`。

接手开发从 [docs/design/runtime-api.md](docs/design/runtime-api.md) 开始；其中说明最终签名、资源安全条件，以及下一阶段必须实现的行为。

## 设计文档

[docs/design/kernel-api.md](docs/design/kernel-api.md) —— 分层、关键设计决策与取舍、接口说明、算子分组目录、待确认的开放问题。

[docs/design/runtime-semantics.md](docs/design/runtime-semantics.md) —— runtime 执行语义及修订。

[docs/design/runtime-architecture.md](docs/design/runtime-architecture.md) —— 模块边界、身份关系、GraphPool 时序与迁移方案。

## 构建

```bash
cargo check
cargo doc --open
```

独立检查 runtime 接口：

```bash
cargo check -p velos_runtime
cargo test -p velos_runtime
cargo doc -p velos_runtime --no-deps
```

## License

Apache-2.0
