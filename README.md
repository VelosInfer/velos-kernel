# hal_api

Velos 推理引擎的硬件抽象层：为 engine 提供一套与硬件无关的算子接口，使 engine 无需感知不同后端的算子差异。

本仓库**只定义接口**。具体算子由独立的后端 crate（`hal_api_cpu`、`hal_api_cuda`、……）实现。

```
        engine：批处理 / 调度 / KV cache 策略 / 模型图 / 采样
 ─────────────────────────────────────────────────────────────  hal_api
        backend：CPU 参考实现 / CUDA / ROCm / Metal / NPU ...
```

## 当前状态

草案阶段，尚未有任何实现。已落地的接口：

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

算子组本身尚未声明，清单与分组理由见设计文档。

## 设计文档

[docs/design/kernel-api.md](docs/design/kernel-api.md) —— 分层、关键设计决策与取舍、接口说明、算子分组目录、待确认的开放问题。

## 构建

```bash
cargo check
cargo doc --open
```

## License

Apache-2.0
