# Velos Kernel Graph Capture 设计

状态：**已评审，进入 M1 实现**
版本：v0.0.4（2026-10-28）
适用范围：`hal_api` 的 `stream.rs` / `base/error.rs` / `base/device.rs` / `executor/`，`backends/cuda`，`backends/cpu`，根 crate `tests/`
前置阅读：`kernel-api.md` §3.4（异步契约）、§3.5（workspace）、§3.14（graph capture）；`exec-layer.md` §5.4

> **v0.0.4 变更（2026-10-28）**：去掉 `CaptureOptions.upload`，预上传只走 `ExecutableGraph::upload()`；修正 instantiate 写法；图内动态性只记录扩展点、不预留接口（§4.6）；明确 CPU 软件重放与跨后端的边界（§5.2）；§10 待确认事项全部确认。
>
> **v0.0.3 变更（2026-10-27）**：graph 层只管录制与自身收敛（§4.5），不读任何算子信息；Executor 不再按算子拦截。本期不加算子级入图能力元数据，入图能力以文档形式维护（§4.3）。
>
> **v0.0.2 变更**：对齐 vLLM 的 CUDA Graph 分层。graph 原语不感知 bucket，也不感知任何具体算子；bucket、padding、选图都是调用方的职责。删除 v0.0.1 的 attention `PlanMode` 一节；plan 冻结项的动态更新方案已评估并暂缓（§8）。

## 1. 背景与目标

autoregressive decode 每步发射同样的几百个 launch，逐个提交的 CPU 开销占了 step 时间的可观比例。把这段序列录成 CUDA Graph、每步重放一次，可以把提交成本压到一次。

目标：

- 在**现有** hal_api 抽象（`GraphCapture` / `ExecutableGraph`）上补齐录制原语，使调用方能按 vLLM 的方式使用：每个 capture size 录一张图，运行时按实际 batch 选图重放；不能入图的算子（目前是 attention）在图段之间 eager 执行。
- graph 原语只管录制与自身收敛，不认识任何算子；哪些算子入图由上层决定。
- 录制期间的非法操作在进入 driver 之前被拦下并报出可归因的错误，而不是让 capture 静默失效。
- CPU 参考后端实现同语义的录制/重放，使根 `tests/` 能在无 GPU 主机上验证 capture 契约。

非目标：

- bucket / capture size 策略、padding、选图（dispatcher）、图缓存：调用方职责（§6）。
- 图内动态性：节点参数更新、device 侧更新、conditional node（§8）。
- 让 attention 支持整图（FULL）录制：这是 attention 算子自身的适配工作，不属于 graph 设计（附录 A.3）。

## 2. 分层职责

| 层 | 负责 | 不负责 |
|---|---|---|
| graph 原语（hal_api + 后端） | begin / end / abort capture，instantiate，launch，upload，capture 状态查询，自身收敛检查（§4.5） | bucket、shape、算子种类 |
| 算子 | 满足入图契约（§4.3） | 知道自己是否正在被录制 |
| Executor | `capture` 封装（配对 begin/end/abort、首错保留、拒绝 sizing 模式） | 选图、padding、按算子拦截 |
| 调用方（engine） | 决定哪些算子入图、在哪里切段；capture sizes、padding、dispatcher、FULL / PIECEWISE / NONE 模式选择、warmup、地址稳定 | — |

这与 vLLM 的划分一致：`CUDAGraphWrapper` 只做录制和重放，不校验；`CudagraphDispatcher` 是可用图 key 的唯一来源；attention 后端通过 `AttentionCGSupport` 声明能力，模式不支持时自动降级。

### 2.1 为什么不引入 velos_runtime

`feat/runtime-api` 分支的 `crates/velos_runtime` 设计了一套完整的 graph 模型（`GraphPool`、`GraphRecording`、`GraphMemoryPlanner`、`ExternalBinding` 等），但它未合入，且只有元数据层，没有任何后端实现。本设计在 `feat/graph`（= `develop`）上扩展 hal_api 已有接口，因为现有基础设施已经具备 graph 的前提：

- ops 不分配内存，只用调用方给的 `Workspace`。因此录进图的节点没有图内分配，**不需要 PyTorch 那样的 graph mempool**，所有地址都来自调用方的分配。
- `VirtualMemory` 保证地址稳定（`memory.rs` 文档已写明这是为 graph 服务）。

从 velos_runtime 借用的规则：

| 规则 | 落点 |
|---|---|
| 录制结束做 final-join 检查 | `end_capture` 对未 join 的 fork stream 报 `CaptureInvalidated` |
| 保留第一个错误 | `Executor::capture` 闭包出错时 abort，返回闭包的错误而非 abort 的错误 |
| 部分提交后需要 drain | `launch` 返回错误时 stream 状态未知，调用方须 `synchronize` 后再用 |

## 3. 现状盘点

已有：

- `hal_api::stream::GraphCapture { begin_capture, end_capture, abort_capture }`、`ExecutableGraph { launch, node_count, as_any }`（`stream.rs:206-239`），lib 已 re-export。
- `DeviceContext::graph_capture() -> Option<&dyn GraphCapture>`（`backend.rs:89-92`）。
- `FeatureSet::graph_capture: bool`（`base/device.rs:156`）。
- CUDA 所有 op 都通过 `raw_stream(lc)` 取流，流均为 `STREAM_NON_BLOCKING`，没有 op 发射到 legacy stream 0。
- CUDA 后端 `src/` 与 `csrc/` 中没有可变全局状态（无 mutable static / `OnceLock` / `thread_local` / `Mutex`）。

缺失：

- 两个后端的 `graph_capture()` 都返回 `None`，`FeatureSet::graph_capture` 都是 false。
- 接口过薄：无 capture mode、无 capture 状态查询、无 upload，`launch` 不表达"地址必须存活"这一安全前提。
- 错误类型无 capture 变体，`CUDA_ERROR_STREAM_CAPTURE_*` 统一落入 `Driver`。
- 后端没有任何地方检查 capture 状态（全代码无 `cuStreamIsCapturing` / `cuStreamGetCaptureInfo`）。
- 若干算子和 stream 方法录制不安全（附录 A）。

## 4. 接口设计：hal_api

### 4.1 `stream.rs`

```rust
/// How strictly the driver polices unsafe calls while a capture is active.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum CaptureMode {
    /// Only unsafe calls made from the capturing thread fail; other TP worker
    /// threads are unaffected.
    #[default]
    ThreadLocal,
    /// Unsafe calls from any thread fail while this capture is active.
    Global,
    /// No policing. The caller takes responsibility.
    Relaxed,
}

/// Options for [`GraphCapture::begin_capture`].
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct CaptureOptions {
    pub mode: CaptureMode,
}

/// Capture state of one stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureStatus {
    Idle,
    Active,
    /// The driver has invalidated the capture; only `abort_capture` is useful.
    Invalidated,
}

pub trait Stream: Send + Sync {
    // ...existing methods unchanged...

    /// Whether this stream is recording. Defaults to `Idle` for backends
    /// without capture support.
    fn capture_status(&self) -> Result<CaptureStatus> {
        Ok(CaptureStatus::Idle)
    }
}

pub trait GraphCapture: Send + Sync {
    /// Begins capturing work enqueued on `stream`.
    fn begin_capture(&self, stream: &dyn Stream, opts: CaptureOptions) -> Result<()>;
    /// Ends capture and instantiates the recorded sequence. Fails with
    /// `CaptureInvalidated` if a forked stream was never joined back.
    fn end_capture(&self, stream: &dyn Stream) -> Result<Box<dyn ExecutableGraph>>;
    /// Aborts capture and discards what was recorded, for use on the error path.
    fn abort_capture(&self, stream: &dyn Stream) -> Result<()>;
}

pub trait ExecutableGraph: Send + Sync {
    /// Device the graph was instantiated on.
    fn device(&self) -> DeviceId;

    /// Enqueues the whole recorded sequence on `stream`.
    ///
    /// # Safety
    /// Every address referenced at capture time (operands, workspace, host
    /// copy sources and destinations) must still be alive, and the bytes they
    /// hold must be valid input for this replay. On error the stream may hold a
    /// partial submission; synchronize before reusing it.
    unsafe fn launch(&self, stream: &dyn Stream) -> Result<()>;

    /// Uploads the graph's device-side resources ahead of the first launch,
    /// so the first replay does not pay for it. Affects latency only, never
    /// correctness; calling it is optional.
    fn upload(&self, stream: &dyn Stream) -> Result<()>;

    /// Number of nodes recorded, for logging and sanity checks.
    fn node_count(&self) -> usize;

    /// Escape hatch for backend-specific downcasting.
    fn as_any(&self) -> &dyn Any;
}
```

要点：

- 原语里没有 bucket、shape 或算子的概念。一张图就是"一段被录下来的 stream 工作"。
- `begin_capture` 增加 `CaptureOptions` 是破坏性变更，但目前没有任何实现者或调用者，成本为零。
- `launch` 标为 `unsafe`：重放读写的是录制时的裸地址，类型系统无法证明它们仍存活，与 `DevicePtr` 不带生命周期是同一问题。
- 多 stream 不新增 API：fork/join 用现有 `record_event` / `wait_event`，CUDA 原生把它们翻译为图依赖。
- `ExecutableGraph` 的 `Drop` 即释放；CUDA 的 `cuGraphExecDestroy` 对仍在执行的图是安全的。
- `LaunchCtx` **不变**：算子不需要知道自己是否正在被录制。
- **upload**：instantiate 只在 host 侧生成可执行图，device 侧资源（launch 描述、参数块等）默认在首次 `launch` 时才上传，首次重放因此偏慢。`upload()` 把这一步提前到调用方指定的时机（通常是 warmup）。预上传只有这一个入口，`CaptureOptions` 不带 upload 选项。

### 4.2 `base/error.rs`

```rust
/// An operation that is illegal while capturing was rejected before it
/// reached the driver; the capture is still intact.
CaptureViolation { op: &'static str, reason: &'static str },
/// The driver invalidated the capture (illegal call, unjoined fork, ...);
/// the caller must abort it.
CaptureInvalidated { op: &'static str },
```

CUDA 侧 `map_driver` 把 `CUDA_ERROR_STREAM_CAPTURE_*` 系列映射到 `CaptureInvalidated`。

### 4.3 `base/device.rs`

只改一处：`FeatureSet::graph_capture` 与 `graph_capture()` 的返回值来自同一次探测，与 VMM / green context 的现有做法一致。

**本期不加算子级的入图能力元数据。** graph 层只管录制，不读、也不需要任何算子信息；"哪些算子能录、在哪里切段"是上层规划期的决定（§6）。在 engine 真正需要程序化地做这个决定之前，入图能力以文档形式维护（下表 + 附录 A），由 §7 的一致性测试验证。

**入图契约**：一个算子被认为可以入图，当且仅当：

1. 不分配、不释放内存（含 pinned host）。
2. 不同步、不查询 stream / event 状态、不回读 host。
3. 不使用 host callback。
4. host 侧做的决策（grid、kernel 选择、参数值、节点数）只依赖 tensor shape，不依赖每步的数据内容。
5. 每步变化的数据只通过 device 内存传入（内容可变，地址不变）。

当前状态：

| op group | CUDA | CPU | 说明 |
|---|---|---|---|
| Norm、Elementwise、Position、Transform、Quant、LinearAttention | 可入图 | 可入图 | 审计无 blocker（附录 A.4） |
| Matmul | 可入图（`gemm`，M3；待 GPU 验证） | 可入图 | cuBLAS 改为每 stream 持久 handle + 显式 workspace（附录 A.1 #2）；同一 stream 的第一次 `gemm` 必须在录制外 |
| Attention | 不可入图 | 可入图 | CUDA 的 FlashInfer plan 依赖每个 batch 的数据（附录 A.3）；CPU 无 scheduler |
| Collective | 不可入图 | 不可入图 | NCCL capture 未验证；CPU 单 rank 重放会在 `Barrier` 上阻塞 |

**将来加元数据时的形态**（记录备用，不在本期实现）：`Capabilities` 上的 `capture_support: Vec<(OpGroup, CaptureSupport)>`，级别沿用 vLLM `AttentionCGSupport` 的 `Never` < `UniformSingleTokenDecode` < `UniformBatch` < `Always`。它只给上层读，graph 层与 Executor 仍不消费；加入它不改动 graph 原语的任何接口。

### 4.4 Executor

```rust
impl Executor {
    /// Records everything `f` enqueues through this executor into a graph.
    ///
    /// Pairs begin and end/abort automatically. If `f` errors or the capture
    /// is invalidated, aborts and returns the *first* error. Rejects sizing
    /// (dry-run) mode, which would record an empty graph.
    pub fn capture<F>(&self, opts: CaptureOptions, f: F) -> Result<Box<dyn ExecutableGraph>>
    where
        F: FnOnce(&Executor) -> Result<()>;

    /// Replays `g` on this executor's stream and emits a single
    /// `graph_launch` trace record.
    ///
    /// # Safety
    /// Same as [`ExecutableGraph::launch`].
    pub unsafe fn launch_graph(&self, g: &dyn ExecutableGraph) -> Result<()>;
}
```

录制期间的行为：

- **不按算子拦截**：`dispatch` 照常转发，不知道也不检查被调用的是哪个算子；录了不可入图的算子是上层的规划错误（§6）。
- `pinned_scratch` 与经 Executor 发起的同步返回 `CaptureViolation`。
- trace hook 照常运行，记录带 `captured` 标记；重放只产生一条 `graph_launch` 记录。
- `copy_h2d` / `copy_d2h` 的 host 侧必须是 pinned 内存。`Workspace` 不携带内存种类，Executor 无从判断，所以这是调用方契约而非运行时检查。

### 4.5 graph 层的检查范围：只管自身收敛

graph 层的每项检查都只依赖 stream / graph 的状态，不依赖"当前调的是哪个算子"：

| 检查 | 落点 |
|---|---|
| begin 与 end / abort 一一配对；拒绝嵌套录制；拒绝在非发起录制的 stream 上 end | `GraphCapture` 实现 + `Executor::capture` |
| capture 失效后只允许 abort | `capture_status` + `end_capture` |
| fork 出去的 stream 在 end 前全部 join 回来 | `end_capture`（final-join） |
| 被录制 stream 上破坏录制的 Stream 方法：`synchronize`、`is_complete`、host callback、对录制中 event 的查询 | 后端 `Stream` 实现 |
| 闭包出错时 abort 并保留首个错误；拒绝 sizing 模式 | `Executor::capture` |
| driver 能发现的非法操作（录制中分配、跨流同步等） | driver 报错，经 `map_driver` 映射为 `CaptureInvalidated` |

上层误用（例如把 CUDA attention 录进图）的后果是重放结果错误或 driver 报出笼统的失效，而不是一个定位到算子的错误。主要防线是上层在规划期对照入图能力表做断言；调试时上层可以用 Executor 已有的 PreHook 机制挂一个"录制期检查"hook，这是可插拔的上层工具，不进 dispatch。

### 4.6 图内动态性：不预留接口，只记录扩展点

本期不做，也不预先写签名。理由：以后加入基本无破坏性，而现在定接口很可能定错。

| 能力 | 将来的扩展点 | 说明 |
|---|---|---|
| 整图更新（`cuGraphExecUpdate`） | `ExecutableGraph` 上加带默认实现（返回 `Unsupported`）的方法，输入是一张新录的图 | 与算子无关，形态最确定 |
| 节点参数更新（host 侧 / device 侧） | 算子在 launch 时经 `LaunchInfo`（`#[non_exhaustive]`）回传节点句柄 | 需要算子配合，会引入 graph 与算子的耦合，等有真实场景再定 |
| conditional node | 同上 | 需在录制中创建 handle、由 kernel 写条件值 |

其余可用的扩展余地：`CaptureOptions` 是 `#[non_exhaustive]`，加字段不破坏调用方；`ExecutableGraph::as_any` 允许后端先做实验性能力而不改 hal_api。

## 5. 后端实现要点

### 5.1 CUDA

- **新增 `src/graph.rs`**：`CudaGraphCapture`（持有 `Arc<CudaContext>`）与 `CudaExecGraph`。
  - `begin_capture` → `cuStreamBeginCapture_v2`（mode 映射 `CaptureMode`）。
  - `end_capture` → `cuStreamEndCapture` → `cuGraphInstantiateWithFlags(flags = 0)` → `cuGraphDestroy` 释放模板图。（`CUDA_GRAPH_INSTANTIATE_FLAG_UPLOAD` 只适用于 `cuGraphInstantiateWithParams`，不用。）
  - `launch` → `cuGraphLaunch`；`upload` → `cuGraphUpload`；`Drop` → `cuGraphExecDestroy`。
  - 所需符号均在 cudarc 0.19.9 `sys`（`cuda-12080`）中。
- **stream guard**：`CudaStreamHandle::capture_status` 用 `cuStreamIsCapturing`。`synchronize`、`synchronize_timeout`、`is_complete` 先查状态，录制中返回 `CaptureViolation`。
- **host callback**：录制中 `enqueue_host_callback` 返回 `CaptureViolation`（`FnOnce` 无法重放，且现有 trampoline 首次执行即释放闭包）。
- **event**：录制中 `record_event` 产生的 event 只用于 fork/join；对它调 `synchronize` / `is_complete` / `elapsed_since` 返回 `CaptureViolation`。
- **allocator / VMM**：不逐个调用检查。依赖 ThreadLocal 模式下 driver 报错，经 `map_driver` 变为 `CaptureInvalidated`；文档写明"录制中不得分配"。
- **错误归因**：暂不改动 csrc 里的 `cudaGetLastError`。改成 `cudaPeekAtLastError` 不可取：它不清除错误，之后每个算子都会报同一个旧错误。录制失效最终由 `end_capture` 以 `CaptureInvalidated` 报出，归因偏差只影响中间某个算子的返回值。需要精确归因时再在 FFI 边界统一处理。
- **错误映射**：`map_driver` 把 `CUDA_ERROR_STREAM_CAPTURE_*`（900–906）、`CUDA_ERROR_CAPTURED_EVENT`、`CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD` 映射为 `CaptureInvalidated`，其余仍是 `Driver`。
- **能力上报**：`capabilities()` 增加 `graph_capture` 参数；`graph_capture()` 返回 `Some`。

### 5.2 CPU

- `CpuStream` 增加录制状态：`Idle` 时内联执行（现状不变），`Active` 时把工作追加到录制缓冲。
- op 入口在校验之后统一经 `stream::submit(lc, closure)`：Idle 时内联执行，录制中追加为节点；stream 的三个 copy 方法同样经它提交：
  - 闭包只捕获 `DevicePtr`（裸地址）、`TensorDesc` 和 host 切片的 (指针, 长度)，不捕获借用；
  - 重放时 host 切片按录制的地址与长度重新读取，与 CUDA memcpy 节点重读 host 源的语义一致。
- `end_capture` 返回 `CpuExecGraph`，`launch` 按序执行闭包，`node_count` 为闭包数。
- 同步、callback、event 查询在录制中返回 `CaptureViolation`，与 CUDA 一致。
- `upload()` 是 no-op。
- collective（`all_reduce` / `submit_group`）在录制中返回 `CaptureViolation`：它在 `Barrier` 上汇合所有 rank，单 rank 重放会阻塞。
- 跨 stream 录制（fork/join）不支持：录制只覆盖发起录制的那条 stream。
- 在录制中的 stream 上 `launch` 一张图，整张图记为一个节点（相当于 CUDA 的 child graph）。
- 思路与 velos_runtime 的 `GraphMode::Software` 一致。collective 理论上可重放（要求所有 rank 同步重放，与 NCCL 入图同一前提），本期不纳入。

### 5.3 跨后端：只有同一后端的工作能进同一张图

图按 `DeviceContext` / stream 录制：`CudaCtx` 的 `GraphCapture` 只录 CUDA stream 上的工作，CPU 算子跑在另一个 `DeviceContext` 的 `CpuStream` 上，进不了这张图。因此：

- CPU 软件重放（`CpuExecGraph`）只在一次录制的全部工作都在 CPU 后端上时成立。
- GPU 后端中混入的 CPU 算子对上层而言与 CUDA attention 一样，是一个 PIECEWISE 切段点，graph 层无需特殊处理。
- CUDA host 节点（录制中的 `cuLaunchHostFunc`）技术上可重放，但不能调 CUDA API、数据须 host 可访问，且让 GPU 等 host，不采用。

## 6. 调用方用法（engine，参照 vLLM）

以下全部属于调用方，graph 原语不参与，写在这里只为说明原语够用。

**模式**：

| 模式 | 做法 | 前提 |
|---|---|---|
| FULL | 整个 forward 录成一张图 | 所有用到的 op group 支持该 batch 组成 |
| PIECEWISE | 在不可入图的算子（attention）处切段，每段一张图，段间 eager 执行 | 段内的算子全部可入图（§4.3） |
| NONE | 全部 eager | — |

velos 当前的现实选择是 **PIECEWISE**：attention 在 CUDA 上不可入图，每层 attention 之间的 norm / matmul / elementwise / rope / quant 各录成一段。

**每个 capture size 的录制流程**：

1. 按 capture size 准备地址固定的输入/输出 buffer（可以是按最大 size 分配、按 size 切片的同一块）。所有中间张量和 workspace 同样地址固定，图存活期间不释放。
2. 以该 size eager 跑一次（warmup：模块加载、`cudaFuncSetAttribute`、cuBLAS handle 创建都发生在这一步）。
3. `executor.capture(opts, |ex| { ...发射这一段... })`，得到一张图。PIECEWISE 下每段一次。
4. 以 `(capture size, 段序号)` 为 key 缓存图。

**每步运行**：

1. dispatcher 把实际 token 数向上取整到 capture size，选出模式与 key；没有匹配的 key 就走 NONE。
2. 把本步输入写进固定 buffer（H2D 用 pinned 源），padding 部分填无害值。
3. 依次 `launch_graph(seg_i)` 与 eager attention 交替发射，全部在同一条 stream 上。

**调用方须保证**：

- 录制时 host 侧只跑一次的校验（例如 gated_delta 的 slot / seqlen 检查），之后每步写入的 device 元数据合法性由调用方负责。
- 同一张图不能与自身并发执行；不同图若共享中间 buffer，须在同一条 stream 上串行。

## 7. 测试（根 `tests/`）

在 CPU 上必跑，CUDA feature 下同样运行：

- 录制 → 改写输入 buffer 内容 → 重放，结果反映新内容（地址稳定、内容可变）。
- 录制时的 shape / 参数被冻结：重放不重新读 `desc`。
- 录制中调用 `synchronize`、`pinned_scratch`、host callback 返回 `CaptureViolation`，之后 capture 仍可正常 `end`。
- 收敛检查：嵌套 begin、在非发起 stream 上 end、失效后 end 均返回错误。
- `Executor::capture` 闭包出错 → 自动 abort，返回闭包的错误。
- sizing 模式下 `capture` 被拒绝。
- PIECEWISE 形态：两段图夹一个 eager 算子，重放结果与全 eager 一致。
- 多 stream fork/join（CUDA，M2）：join 后 `end` 成功；不 join 时 `end` 返回 `CaptureInvalidated`。CPU 不支持跨 stream 录制，从录制外的 stream 等待录制中的 event 返回 `CaptureViolation`。
- 一致性测试：对 §4.3 表中每个可入图的 op group，eager 结果与重放结果逐位一致，且改写输入内容后重放结果随之变化。这是入图能力表的验证手段。

## 8. 已评估、暂缓：让 plan 类算子整图入图

FlashInfer 的 plan 在 host 上读每个 batch 的 indptr，产出两类结果：device 上的工作表（kernel 运行时读取，不受录制影响），以及 host 上的 `plan_info`。后者在 launch 时决定 grid（`padded_batch_size`）、kernel 模板（`cta_tile_q` × causal）、merge kernel 是否存在（`split_kv`）以及若干按值参数，录制时会被冻结。评估过三种消除冻结的方案：

| 方案 | 做法 | 问题 |
|---|---|---|
| A 静态上界 | FlashInfer graph 模式：grid 取上界、空 CTA 由 `block_valid_mask` 早退、`split_kv` 恒真、`cta_tile_q` 按最坏情况 | 有性能浪费；很多 attention 实现宁可不入图，用 launch 换性能 |
| B host 侧节点更新 | 每步 plan 后 `cuGraphExecKernelNodeSetParams`（可改 grid / 参数 / function）+ `cuGraphNodeSetEnabled` | 每层一次 host API 调用，不确定是否比 attention 留在图外多出的 launch 更便宜，坏情况下不如不入图 |
| C device 侧更新 | CUDA 12.4+ device-updatable kernel node，前驱 kernel 调 `cudaGraphKernelNodeSetGridDim` / `SetParam` / `SetEnabled` | 不能换 function（只能预录多变体或用 SWITCH conditional node）；需把调度器重写为 device kernel；`devNode` 句柄需录制后回填；含此类节点的图不能 clone、不能整图 update；社区尚无成熟应用 |

结论：三者都暂缓，按 vLLM 现行方案走 PIECEWISE，attention 留在图外（§6）。将来 attention 要进 FULL 图时，它属于算子的适配工作，graph 原语唯一可能新增的是 B 所需的通用能力"按节点更新参数"，仍与具体算子无关。C 作为 host-free decode 的远期方向记录。

## 9. 开发顺序

| 里程碑 | 内容 | 验收 |
|---|---|---|
| M1 | hal_api 接口（§4）、错误变体、Executor 封装、CPU 参考实现、根 `tests/` | CPU 上 §7 全部通过；不带 cuda feature 的 `cargo build` 通过 |
| M2 | CUDA `graph.rs`、stream / callback / event guard、错误映射、能力上报 | `tests/graph_capture.rs` 的 CUDA 段（copy 重放、guard、配对、fork/join）通过；各 op 的 eager 与重放一致性在有 GPU 的机器上补 |
| M3 | cuBLAS 每流持久 handle + `cublasSetWorkspace`（算子适配） | Matmul 通过一致性测试；PIECEWISE 形态的一层 decode 可录制重放 |
| 后续 | NCCL capture 验证；按需评估 §8 | — |

## 10. 已确认决策（2026-10-28）

1. `ExecutableGraph::launch` 声明为 `unsafe`，不校验重放时地址是否仍可用（§4.1）。
2. CPU 实现软件录制/重放，限于全部工作都在 CPU 后端（§5.2、§5.3）。
3. 默认 capture mode 为 ThreadLocal（§4.1）。
4. 本期不加算子级入图能力元数据，入图能力以文档 + 一致性测试维护（§4.3）。
5. 图内动态性不预留接口，只记录扩展点（§4.6）。
6. 预上传只保留 `ExecutableGraph::upload()`（§4.1）。

## 附录 A：录制安全审计（算子适配清单）

graph 机制之外、各算子与 stream 方法自身的问题，是 §4.3 入图能力表的依据。严重度：**blocker** = 录制失败或重放结果错误；**needs-change** = 能录，但参数被冻结或依赖脆弱前提。路径相对 `crates/backends/cuda/`。

### A.1 blocker

| # | 问题 | 位置 | 处理 |
|---|---|---|---|
| 1 | 无 capture 实现 | `src/context.rs:325` | M2 |
| 2 | cuBLAS 每次调用 `cublasCreate` / `cublasDestroy`：前者分配设备资源，后者隐式同步设备并释放默认 workspace（录进图的 GEMM 节点仍引用它）；未调 `cublasSetWorkspace` | `src/ffi/cublas.rs` | 已修（M3）：`CublasHandles` 按 stream 懒建 handle + 32 MiB workspace（`cublasSetWorkspace`），随 context 释放；录制中首次使用返回 `CaptureViolation`；每次调用只做 `cublasSetStream` + `gemm_ex`。workspace 由后端自持，而不是走 `lc.workspace`：后者需要给 `MatmulOps` 加 workspace 查询，改动面更大，收益只是省掉每 stream 32 MiB |
| 3 | host callback trampoline 首次执行即释放闭包，重放时 use-after-free 再 double free | `src/stream.rs:145-150` | M2：录制中拒绝 |
| 4 | 录制中可达的同步 / 查询 / 分配：stream `synchronize` / `synchronize_timeout` / `is_complete`，event `synchronize` / `is_complete` / `elapsed_since`，allocator `malloc_*` / `free_*`，VMM `cuMemCreate` / `cuMemMap` / `cuMemUnmap`，`Executor::pinned_scratch` | `src/stream.rs`、`src/alloc.rs`、`src/vmem.rs`、`hal_api/executor/mod.rs:376-382` | M1/M2：guard + 错误映射 |

### A.2 needs-change / 契约说明

- **错误归因**：6 处 `<<<>>>` 之后的 `cudaGetLastError()` 会报出并清除线程上更早的 cudart 错误，capture 失效可能被归到错误的算子上。
- **首次 launch 不能在录制中**：cudart 动态链接，未设置 `CUDA_MODULE_LOADING`，lazy loading 可能把 kernel 首次加载放进 capture。由调用方 warmup 解决（§6）。未针对所用 toolkit 版本验证。
- **host 侧按 shape 做的决策被冻结**（shape 不变时无害，属于入图契约第 4 条允许的范围）：rope 按 `nnz` 选 kernel；DeepGEMM 按 `m` / `expected_m` 选 variant，TMA 描述符把操作数地址按值冻结进参数；gated_delta 的 `vblocks` 决定 grid。
- **节点数随输入变化的提前返回**：`n==0`（materialize）、`ntiles==0`（quantize）、`batch==0`（gated_delta decode）。录制 size 为 0 的图没有意义，调用方不应这样做。
- **只在录制时运行一次的 host 校验**：gated_delta 的 `check_cu_seqlens` / `check_slots` / `check_distinct_slots` 读 host 副本，kernel 读 device 副本（§6"调用方须保证"）。
- **`copy_h2d` / `copy_d2h` 不检查 pinned**：pageable 内存不是合法的异步 capture 源；memcpy 节点保存 host 地址，每次重放重读（h2d）或重写（d2h）。

### A.3 Attention（CUDA 不可入图的原因）

- sizing 与 plan 写死 `enable_cuda_graph=false`，`padded_batch_size`、`cta_tile_q`、`split_kv` 随 batch 数据变化，run 在 host 侧据此定 grid 与模板（`csrc/flashinfer_ffi.cu:101,131,222-234`）。
- plan 写 pinned `host_int` 后 `cudaMemcpyAsync` 到 device；若 prepare 被录制，memcpy 节点每次重放重读被后续 plan 覆盖的缓冲。
- `padded_batch_size==0` 时提前返回；`split_kv` 时多一个 merge 节点。
- `ShapeFingerprint` 只含 `total_qo_rows` / `batch_size` / `num_pages`，不足以保证调度有效，且只是 `debug_assert`。
- 文档与实现不符：`hal_api/ops/attention.rs:25-28` 描述的 handle-less 路径已在 2026-09-14 删除，文档未同步。

PIECEWISE 下 attention 在图外 eager 执行，以上问题都不影响。

### A.4 无问题项

rms_norm / gemma_rms_norm、elementwise、materialize、quantize（`cudaMemsetAsync` 可录为 memset 节点）、`copy_d2d`、`record_event` / `wait_event`（fork/join 在 capture 中合法）、`create_stream`、green-context 流（同为 non-blocking）。IPC 只在 setup 期调用。

### A.5 NCCL

`ncclAllReduce` 能否录制取决于 NCCL 版本（未验证）；group 状态是 thread-local，须在录制线程上发起；未使用 `ncclCommRegister`。验证前视为不可入图。

### A.6 CPU 后端现状

- 所有 op 在调用线程上内联执行，忽略 `LaunchCtx`；`CpuStream` 的同步立即返回、event 是无计时标记、callback 立即调用、copy 立即 `copy_nonoverlapping`。
- op 不经 `Stream` 提交工作，录制必须在 op 入口拦截（§5.2 的 `submit`）。
- 操作数是借用，闭包无法持有；但 `DevicePtr` 是裸地址，可按地址重放。
- collective 经全局 `OnceLock` 注册表上的 `Barrier` 汇合，单 rank 重放会阻塞。
