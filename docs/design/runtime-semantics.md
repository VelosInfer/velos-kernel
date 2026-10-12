# Velos Runtime 语义规范（草稿）

状态：**草稿**
版本：v0.0.5
适用范围：runtime 层，包括 Device、Memory、Stream、Event、Graph、Module/Launch。上层的 Scheduler / Executor 在另外的仓库实现，不在本文范围内。
说明：本文从语义出发重新设计，不以仓库中现有的 `hal_api` 接口为前提。§10 的接口是示意草图，不是最终签名。

> **变更（v0.0.5）：补齐资源与提交契约。** 配套的 [runtime-architecture.md](runtime-architecture.md) 给出模块划分、目标接口、共享池布局、录制状态机与迁移方案。本文 §13 的修订优先于此前章节中尚未更新的表述与 §10 的旧接口草图。两份文档均为待评审设计，尚未实现。

接口声明阶段已新增 `crates/velos_runtime`；当前签名和收敛说明见 [runtime-api.md](runtime-api.md)。本文定义的是执行引擎需要满足的语义，尚未由 CPU/CUDA 实现验证。

> **变更（v0.0.4）：收敛待定问题。** 条件节点与设备侧节点更新作为不可降级的能力暴露（§4.3、§7.7）；`GraphPool` 改为建立在调用方提供的 Region 上，推荐全局只用一个池，eager 激活可以与之共用同一块内存（§7.5）；录制期间禁止 `record_timed` 定为正式规则（§6.5）；删除 rebind 快速路径、节点优先级、多池物理内存复用三项。

> **变更（v0.0.3）：内存改为静态分配模型。** runtime 不再提供缓存分配器，热路径上没有分配和释放；跨 stream 复用、借用等规则随之删除（§5.4）。同时澄清了 External 与每步输入的关系：每步输入写进地址稳定的 External buffer 即可，不需要额外拷贝（§5.3）。

> **变更（v0.0.2）：同步原语由 timeline 模型改为不可变 event 模型。**
>
> 理由：两种模型在性能上没有本质差别；目标计算卡（CUDA、HIP、昇腾 CANN、寒武纪 CNRT、Level Zero）的原生原语都是 event 形状，timeline 主要来自 Vulkan、D3D12、Metal 这类图形 API，选 timeline 会让每个后端多一层映射。timeline 的实际好处（语义无歧义、回收便宜、方便排查卡死）来自“不可变”和“按 stream 编序号”，这两点在 event 模型里都保留了。放弃的是先 wait 后 signal 和主机侧 signal，它们在推理 runtime 中很少需要，以后作为可选能力加入（§12）。计时改为通过 `TimedEvent` 在类型上区分（§6.4）。

---

## 1. 目标与非目标

### 目标

- 在“已有可执行 kernel”的基础上，提供跨后端一致的**异步执行语义**：顺序、依赖、可见性、录制与回放。
- 首个后端是 CUDA；语义要能映射到其他计算卡（ROCm 以及差异较大的 NPU），并有一个 CPU 参考后端。
- 语义**简单、确定**：要么成功，要么返回明确的错误，runtime 不做隐式恢复。

### 非目标

| 不做 | 理由 |
| --- | --- |
| 调度、多 stream 分配、算子编排 | 上层 Scheduler / Executor 的职责 |
| 自动重新 capture、多份 exec 缓存 | 属于上层策略，runtime 只返回 `Stale` |
| 解析 kernel 参数或 TMA 描述符 | 属于 kernel 层的派生状态，见 §7.6 |
| 集合通信 | 由 NCCL/RCCL 等库负责，通过原生句柄与 stream 对接 |

---

## 2. 设计原则

1. **语义先于 API。** 先用自己的话定义行为，再由各后端实现，不镜像 CUDA 的 API 形状。
2. **全部显式，没有隐式状态。** 不存在“当前设备”“当前 stream”“默认 stream”，所有调用显式传入对象。
3. **必选核心加可查询的能力。** 核心语义所有后端都必须实现；其余能力通过 `Capabilities` 查询后使用。能力分两类：**可降级的**，缺失时语义不变、只是性能变差；**不可降级的**，缺失时返回 `Unsupported`，上层必须准备另一条路径。
4. **一致性测试即规范。** 每条语义都对应 §11 中的测试，所有后端都必须通过。
5. **保留原生句柄出口。** 第三方库需要原始句柄；使用原始句柄的代码不在语义保证范围内。
6. **类型只区分能力，不区分使用场景。** 能力不同（如计时）用不同类型表达；同一能力在不同场景下的限制（如录制期间）用运行时检查表达。

---

## 3. 术语

| 术语 | 含义 |
| --- | --- |
| Region | 一段**稳定的虚拟地址**加上它背后的物理内存 |
| Placement | 物理内存所在的位置：设备显存、主机锁页内存、主机一致性内存 |
| Generation | Region 的版本号，只在虚拟地址被重新分配时递增 |
| Event | stream 上某个位置的**不可变**标记，由 `record` 产生，用于表达完成状态和依赖 |
| TimedEvent | 带时间戳的 Event，可以计算两个点之间的耗时 |
| seq | Event 在所属 stream 上的序号，同一 stream 上严格递增 |
| GraphOwned 内存 | 从 graph 内存池分配的内存，地址由 graph 固定 |
| External 内存 | 由 graph 外部提供的内存，**默认地址稳定** |
| ExternalBinding | 一次录制或 launch 中，某块 External 内存的具名绑定及其指纹 |
| Stale | launch 时外部绑定的指纹与录制时不一致 |

---

## 4. Device

### 4.1 标识与拓扑

- `DeviceId` 由后端名和序号组成；另外提供稳定的 `uuid`（序号会受可见设备环境变量影响）。
- `Platform` 负责枚举设备，并提供设备间的链路信息（链路类型、是否 P2P 可达）。

### 4.2 属性（只读，必须通过查询获得，禁止写死）

- 名称、`uuid`、架构标识（如 `sm_90`、`gfx942`）和特性标志。架构标识由 kernel 层用来选择 kernel 变体，runtime 不解释它的含义。
- 显存总量、计算单元数、最大共享内存。
- SIMD 宽度（warp/wavefront，NVIDIA 为 32，AMD CDNA 为 64）。
- 最小分配对齐、VMM 映射粒度（如果支持 VMM）。
- 时间戳精度。

### 4.3 能力

| 能力 | 可否降级 | 缺失时的行为 |
| --- | --- | --- |
| `vmm` | 可降级 | Region 降级为一次性分配：地址仍然稳定，但不能挂载或卸下物理页 |
| `native_graph` | 可降级 | Graph 降级为软件命令列表回放，语义不变 |
| `stream_priority` | 可降级 | 优先级参数被忽略 |
| `conditional_nodes` | 不可降级 | 录制条件分支（IF、WHILE、SWITCH 分别标明）返回 `Unsupported`；要求 `native_graph` |
| `device_updatable_nodes` | 不可降级 | 声明设备侧可更新的节点返回 `Unsupported`；要求 `native_graph` |
| `partition` | 不可降级 | 返回 `Unsupported` |
| `p2p`、`ipc_export` | 不可降级 | 返回 `Unsupported` |
| `timestamp` | 不可降级 | `record_timed` 返回 `Unsupported` |
| `coherent_host` | 不可降级 | 不提供一致性主机内存这种 placement |

条件节点和设备侧更新无法在主机侧模拟：模拟就需要主机同步拿到条件值或新参数，而这正是它们要消除的开销。

### 4.4 设备失效

后端报告不可恢复的错误（例如 CUDA 的 sticky 错误）后，该 Device 被标记为**已失效**。此后它及其派生对象上的所有调用都快速返回 `DeviceLost`。

---

## 5. Memory

### 5.1 Region

- Region 的虚拟地址在其生命周期内**不变**。
- 支持 `vmm` 时，可以对 Region 的子范围挂载或卸下物理页，也可以更换 placement；虚拟地址不变，`generation` 也不变。
- 不支持 `vmm` 时，Region 是一次性分配，`map` / `unmap` 返回 `Unsupported`。
- `map` / `unmap` 是**冷路径**操作（同步、较慢）。调用方必须保证没有正在执行的工作访问被卸下的范围。
- **部分映射时**：访问未挂载物理页的地址属于非法访问，包括 TMA 等硬件寻址方式在描述符维度之内的访问。

### 5.2 指针与主机内存

- 设备侧使用的所有地址都必须落在 runtime 创建的 Region 内（上层可以自行切分 Region），包括主机锁页内存，这样后端才能识别 placement。
- 第一版不支持可分页（pageable）的主机内存参与异步拷贝。
- 对齐：runtime 分配的地址至少满足 `min_alloc_alignment`，并且不低于 256 字节。

### 5.3 两类内存

graph 只区分两类内存：

- **GraphOwned**：在录制期间从 `GraphPool` 分配，地址在 graph 生命周期内固定。
- **External**：由外部提供，**默认地址稳定**。

**地址每一步都会变化的数据不能作为 External 绑定。** 上层应当把这类数据写进地址稳定的 buffer：通常是上层在初始化时分配好、并声明为 External 的输入 buffer（如 input ids、positions、block table），每一步直接写入，不需要额外的设备到设备拷贝；也可以写进录制时分配的 GraphOwned buffer。主机产生的数据从主机拷到设备的那一次拷贝与 graph 无关，不在此列。

### 5.4 分配模型：静态分配为默认

- **热路径上没有分配和释放。** 权重、KV cache、graph 内存池、eager 路径的激活 arena、库的 workspace，都在初始化时按上界一次性分配。上界来自配置（每步最大 token 数、最大序列数等）和 profiling 得到的激活峰值。
- runtime 只提供大块的 Region，**不提供缓存分配器**。把 Region 切分成小块、规划生命周期，是上层内存规划器的职责；如果上层需要动态分配，由上层自己实现。
- **Region 的创建和释放是冷路径操作**，只发生在初始化、重新配置和退出时。`release(region, after)` 在 `after` 中的所有 event 完成之后才真正回收 Region；调用方负责把所有可能仍在使用它的工作的 event 都放进 `after`。
- **唯一的“回收”手段是 VMM 的挂载和卸下**（§5.1），用于 sleep mode、权重热替换、多模型共享设备等低频场景。虚拟地址不变，graph 不失效。

---

## 6. Stream 与 Event

### 6.1 Stream 的顺序与可见性

- 同一 stream 内的命令**按提交顺序执行**，并且前一条命令的内存写入对后一条命令**可见**。
- 不同 stream 之间没有任何隐式顺序；依赖只能通过 `record` 和 `wait` 建立，建立依赖的同时也建立了可见性。
- 主机只有在某个 event 的 `synchronize` 成功返回、或 `query` 返回已完成之后，才能看到该 event 之前的设备写入。
- 不存在默认 stream，也不存在 stream 之间的隐式同步。

### 6.2 Stream 支持的命令

`launch`、`copy`、`fill`、`record`、`record_timed`、`wait`。主机回调不属于核心语义（见 §12）。

### 6.3 Event

- `stream.record()` 每次返回一个**新的** Event。Event 是不可变的，不存在“对同一个 event 再次 record”的操作，因此不存在 record 覆盖导致的竞态。
- Event 只能通过 `record` 得到，因此“等待一个从未 record 过的 event”在接口层面无法构造。
- `stream.wait(&e)`：这条命令之后的工作，要等到 `e` 完成才执行。等待同一 stream 上的 event 是空操作。
- `e.query()`：返回是否已完成。`e.synchronize(timeout)`：主机阻塞等待，超时返回 `Timeout`。
- **按序完成**：同一 stream 上的 Event 按 `seq` 顺序完成，序号大的完成意味着序号小的也已完成。这一性质同样覆盖通过原生句柄提交到同一 stream 的工作。

### 6.4 TimedEvent

- `stream.record_timed()` 返回 `TimedEvent`，需要 `caps.timestamp`。
- `TimedEvent` 可以通过 `as_event()` 用在任何需要 `Event` 的地方（例如 `wait`）。
- `end.elapsed(&start)` 返回两点之间的耗时。两个 TimedEvent 必须属于同一设备，且都已完成，否则分别返回 `InvalidArgument` 或 `NotReady`。
- 与 `Event` 的区别在于回收规则：`TimedEvent` 持有自己的原生资源，直到句柄被丢弃（见 §6.6）。

### 6.5 录制期间的 Event

录制期间不引入新类型，而是对 `Event` 加运行时限制：

- 录制期间 `record` 得到的 Event 只是**图内的依赖位置**，不是真实的完成点。它只能被**同一次录制**内的 `wait` 使用。
- 对它调用 `query` / `synchronize`：录制期间返回 `IllegalDuringRecord`，录制结束后返回 `InvalidArgument`。
- 录制期间 `wait` 一个录制之外的 Event，返回 `IllegalDuringRecord`。
- 录制期间调用 `record_timed` 返回 `IllegalDuringRecord`。图内计时既浪费回放性能，也不作为采集来源；图的耗时用 launch 前后的 TimedEvent 测量，更细的分析交给 nsys 这类外部工具。

### 6.6 后端实现约束（以 CUDA 为例）

这些约束不改变语义，但实现必须遵守，否则会破坏 §6.3 和 §6.5。

- **原生 event 来自池子**：池空时才创建；`Event` 使用不带计时的原生 event（CUDA 中为 `CU_EVENT_DISABLE_TIMING`），`TimedEvent` 单独建池。
- **按 stream 维护序号**：每个 stream 记录 `next_seq`、`completed_seq`，以及尚未确认完成的 `(seq, 原生 event)` 队列。
- **`completed_seq` 只在主机观察到原生 event 完成时推进**（`query` 返回已完成或 `synchronize` 返回）。提交 `wait`、录制、或任何调用方意图都不能推进它。
- **录制期间的 Event 不占用 stream 的真实序号**，也不进入上述队列，后端内部用单独的种类区分（例如 `enum { Eager { seq }, Recorded { recording_id } }`）。
- **提前回收**：`Event` 被确认完成后，其原生 event 立即还回池子；之后对该句柄的 `query` / `wait` 只靠比较 `seq` 回答。每次 `record` 时顺带检查最旧的若干 event，使回收成本平摊。`TimedEvent` 的原生 event 在句柄被丢弃时才回收。
- **互斥**：“从队列取出原生 event 并提交 `cuStreamWaitEvent`”与“回收该原生 event”必须在同一把锁下互斥，否则复用后的原生 event 可能让 wait 等错对象。
- **跳过 wait**：eager 执行时，对已确认完成的 Event 可以不提交 wait；前提是后端保证“完成即对之后的工作全局可见”。不满足该前提的后端应降级为只插入内存屏障。
- **等待合并**：等待方 stream 可以记录“对每个源 stream 已等到的最大 seq”，对更小的 seq 跳过 wait。录制期间只允许基于图结构的合并（单独维护一份记录），**绝不能**基于 `completed_seq` 跳过，因为图会被反复回放。

### 6.7 线程模型

- `Stream` 可以跨线程共享，但同一 stream 上的提交由调用方保证串行，或者由后端加锁串行化。规范只保证：同一 stream 上的命令顺序等于这些提交调用完成的先后顺序。
- `Event` 的 `query`、`synchronize` 和 `wait` 是线程安全的。

---

## 7. Graph

### 7.1 生命周期

```
begin_record(stream, pool) → GraphRecording → end() → Graph → instantiate() → GraphExec → launch()
```

### 7.2 录制

- 录制从一个**起始 stream** 开始。其他 stream 通过 `wait` 一个在本次录制中 record 的 Event 加入录制；结束前，起始 stream 必须 `wait` 所有加入的 stream 最后 record 的 Event（汇合），否则 `end()` 返回 `UnjoinedStream`。
- 录制期间：
  - 禁止主机同步或查询，禁止创建或释放 Region；违反时返回 `IllegalDuringRecord`。
  - Event 的限制见 §6.5；`record` / `wait` 由后端翻译成图的依赖边。
  - 主机侧的分支判断在录制时被固化，回放时不会重新执行。
- 录制期间需要的 GraphOwned 内存通过 `recording.alloc()` 从 `GraphPool` 分配，第三方库的 workspace 也必须来自这里。
- 算子层通过 `recording.declare_external()` 声明本次录制用到的 External 内存，runtime 据此生成指纹。
- 第三方库首次调用的初始化必须在录制之前完成（warmup），这是调用方的责任。

### 7.3 地址白名单

通过 runtime `launch` 提交、且参数布局中标记为指针的参数，必须落在本次录制的 `GraphPool` 或已声明的 External 范围内，否则立即返回 `UnboundAddress`。通过原生句柄提交的工作不在检查范围内。

### 7.4 Launch 与 Stale

- `GraphExec::launch(stream, externals)` 必须先校验每个外部绑定的指纹：
  - 指纹包括地址、长度、布局键、generation；
  - 绑定集合（名字）必须和录制时完全一致。
- 不一致时返回 `Stale { name }`，**不提交任何工作，也不隐式重新 capture**。是否重新录制由调用方决定。
- 成功时，launch 之后由 runtime 在该 stream 上 `record`，并返回这个边界 Event。它是普通的 eager Event，正常参与完成状态的跟踪。runtime 用它来标记 `GraphPool` 的使用情况，外部内存的所有者可以用它来判断何时可以安全释放。

### 7.5 Graph 内存池

- `GraphPool` **建立在调用方提供的 Region 上**：`recording.alloc()` 从这个 Region 中切分，不使用后端自己的图内存节点（例如 CUDA 录制期间的 `cudaMallocAsync`）。
- 多个 graph（例如不同分桶）可以共享同一个 `GraphPool`。共享同一个池的 graph **必须在同一个 stream 上 launch**（强制检查），所以它们天然串行。
- **推荐全局只用一个池。** 这意味着同一时刻最多只有一个图实例在运行：一张图内部用多个 stream 并行不受影响，受影响的是两张图并发执行（例如 prefill 图与 decode 图并发、双批次重叠）。确实需要并发时，再为另一组图创建第二个池。
- GraphOwned 的输出在**同一个池中任意 graph 下一次 launch 之前**有效。调用方必须在那之前消费或拷走。
- **与 eager 激活共用内存**：上层可以把同一个 Region 同时用作 eager 路径的激活 arena。runtime 看不到 eager 路径对这块内存的使用，所以**由上层保证 eager 工作与图的执行在时间上不重叠**：要么在同一个 stream 上，要么用 event 排好先后。

### 7.6 派生值

kernel 层可能从绑定派生出各种值：指针加偏移、TMA 描述符、显存中的指针表。runtime 不解析它们。规范只承诺：**派生值在源绑定的指纹不变期间有效**。

### 7.7 后端实现

- **有原生 capture 的后端（CUDA）**：用原生 capture 生成可执行图，以覆盖第三方库的提交；算子层的声明和 runtime 的调用记录作为元数据。
- **没有原生 graph 的后端**：录制 runtime 自身的调用，生成命令列表，在主机侧回放；语义不变。
- **条件节点与设备侧更新**（`conditional_nodes`、`device_updatable_nodes`）：用于探索推理中由设备侧数据决定执行路径的场景，例如：
  - 用 SWITCH 在一张图里按设备上的实际 token 数选择分桶分支；
  - MoE 路由 kernel 在设备上算出每个 expert 的 token 数后，直接修改后续 expert GEMM 节点的 grid；
  - 用 IF 跳过没有分到 token 的 expert，或不需要执行的投机解码验证分支；
  - 用 WHILE 在一张图里连续执行多步 decode。

  分支体本身是一张子图，录制接口需要支持进入和退出分支体，算子层的外部绑定声明和地址白名单也要覆盖子图。具体接口见 §12。

---

## 8. Module 与 Launch

- `Device::load_module(blob)`：从后端特定的二进制格式加载模块（cubin/PTX、hsaco、SPIR-V 等），`blob` 自带格式标记。
- `Module::function(name)`：取出可启动的函数。
- `LaunchCfg`：grid、block、动态共享内存。不支持某一维度的后端，在 `DeviceProps` 中说明自己如何解释，并对非法配置返回 `InvalidArgument`。
- `PackedArgs`：打包好的参数字节加上参数布局（每个参数的偏移、大小、是否为指针）。后端负责把它转换成自己的启动参数格式。布局里的指针标记同时用于 §7.3 的白名单检查。

---

## 9. 错误模型

| 错误 | 含义 |
| --- | --- |
| `OutOfMemory` | 分配失败 |
| `InvalidArgument` | 参数非法 |
| `Unsupported(cap)` | 后端不具备该能力 |
| `DeviceLost` | 设备已失效，见 §4.4 |
| `Stale { name }` | 外部绑定指纹不一致，见 §7.4 |
| `IllegalDuringRecord` | 录制期间的非法操作 |
| `UnjoinedStream` | 录制结束时仍有 stream 未汇合 |
| `UnboundAddress` | 白名单检查失败 |
| `NotReady` | 计时所需的 event 尚未完成 |
| `Timeout` | 主机等待超时 |
| `Backend { code, message }` | 其他后端错误，保留原始错误码 |

**异步错误**：设备执行过程中发生的错误，在下一次 `query`、`synchronize` 或任意提交调用时暴露。如果错误不可恢复，设备进入失效状态。

---

## 10. 接口草图

```rust
// ---------- 标识与描述 ----------
pub struct DeviceId { pub backend: &'static str, pub ordinal: u32 }

pub struct DeviceProps {
    pub name: String,
    pub uuid: [u8; 16],
    pub arch: String,              // 例如 "sm_90"、"gfx942"，由 kernel 层解释
    pub total_memory: u64,
    pub compute_units: u32,
    pub simd_width: u32,
    pub max_shared_memory: u32,
    pub min_alloc_alignment: u64,
    pub vmm_granularity: Option<u64>,
    pub timestamp_period_ns: Option<f64>,
}

pub struct Capabilities {
    pub vmm: bool,
    pub native_graph: bool,
    pub stream_priority: Option<PriorityRange>,
    pub conditional_nodes: ConditionalKinds,   // IF / WHILE / SWITCH 各自是否支持
    pub device_updatable_nodes: bool,
    pub partition: bool,
    pub p2p: bool,
    pub ipc_export: bool,
    pub timestamp: bool,
    pub coherent_host: bool,
}

// ---------- 平台与设备 ----------
pub trait Platform: Send + Sync {
    fn name(&self) -> &'static str;
    fn devices(&self) -> Result<Vec<Arc<dyn Device>>>;
    fn link(&self, a: DeviceId, b: DeviceId) -> Option<LinkInfo>;
}

pub trait Device: Send + Sync {
    fn id(&self) -> DeviceId;
    fn props(&self) -> &DeviceProps;
    fn caps(&self) -> &Capabilities;

    fn create_stream(&self, desc: &StreamDesc) -> Result<Arc<dyn Stream>>;
    fn regions(&self) -> &dyn RegionAllocator;
    /// 池建立在调用方提供的 Region 上；上层可以把同一个 Region 同时用作 eager 激活 arena
    fn create_graph_pool(&self, backing: Arc<dyn Region>) -> Result<Arc<dyn GraphPool>>;
    fn load_module(&self, blob: &ModuleBlob) -> Result<Arc<dyn Module>>;
}

// ---------- 内存 ----------
pub type DevicePtr = u64;

pub enum Placement { Device, HostPinned, HostCoherent }

pub struct RegionDesc {
    pub len: u64,
    pub placement: Placement,
    pub elastic: bool,             // true 时只预留地址，物理页按需 map；要求 caps.vmm
}

pub trait RegionAllocator: Send + Sync {
    fn create(&self, desc: &RegionDesc) -> Result<Arc<dyn Region>>;
    /// 冷路径：after 中所有 event 完成后才真正回收
    fn release(&self, region: Arc<dyn Region>, after: &[Event]) -> Result<()>;
}

pub trait Region: Send + Sync {
    fn va(&self) -> DevicePtr;
    fn len(&self) -> u64;
    fn generation(&self) -> u64;
    fn map(&self, offset: u64, len: u64, placement: Placement) -> Result<()>;   // 需要 caps.vmm
    fn unmap(&self, offset: u64, len: u64) -> Result<()>;                       // 需要 caps.vmm
}

// ---------- Stream 与 Event ----------
pub struct StreamDesc { pub priority: Priority }

/// 不可变句柄；内部只是 (stream, seq) 或录制期间的依赖位置，克隆很便宜
#[derive(Clone)]
pub struct Event { /* ... */ }

impl Event {
    pub fn stream(&self) -> StreamId;
    pub fn seq(&self) -> Option<u64>;  // 录制期间的 event 返回 None
    pub fn query(&self) -> Result<bool>;
    pub fn synchronize(&self, timeout: Duration) -> Result<()>;
}

/// 自己持有原生资源，句柄丢弃时回收
pub struct TimedEvent { /* ... */ }

impl TimedEvent {
    pub fn as_event(&self) -> &Event;
    pub fn elapsed(&self, start: &TimedEvent) -> Result<Duration>;
}

pub trait Stream: Send + Sync {
    fn id(&self) -> StreamId;
    fn device(&self) -> DeviceId;

    fn launch(&self, f: &dyn Function, cfg: &LaunchCfg, args: &PackedArgs) -> Result<()>;
    fn copy(&self, dst: DevicePtr, src: DevicePtr, len: u64) -> Result<()>;
    fn fill(&self, dst: DevicePtr, pattern: u32, len: u64) -> Result<()>;

    fn record(&self) -> Result<Event>;
    fn record_timed(&self) -> Result<TimedEvent>;   // 需要 caps.timestamp
    fn wait(&self, event: &Event) -> Result<()>;

    fn begin_record(&self, pool: &Arc<dyn GraphPool>) -> Result<Box<dyn GraphRecording>>;

    /// 逃生口：返回 CUstream 等原始句柄，使用方自行负责语义
    unsafe fn native_handle(&self) -> NativeHandle;
}

// ---------- Graph ----------
pub struct ExternalBinding {
    pub name: &'static str,
    pub ptr: DevicePtr,
    pub len: u64,
    pub layout_key: u64,           // 由算子层给出的布局哈希（dtype/shape/stride），runtime 不解释
    pub generation: u64,
}

pub trait GraphPool: Send + Sync {}

pub trait GraphRecording {
    fn alloc(&mut self, len: u64, align: u64) -> Result<DevicePtr>;
    fn declare_external(&mut self, binding: &ExternalBinding) -> Result<()>;
    fn end(self: Box<Self>) -> Result<Graph>;
}

pub struct Graph { /* 可执行图或命令列表，加上外部绑定指纹等元数据 */ }

impl Graph {
    pub fn instantiate(&self) -> Result<GraphExec>;
    pub fn dump_dot(&self) -> String;
}

pub struct GraphExec { /* ... */ }

impl GraphExec {
    /// 先校验外部绑定指纹，不一致返回 Err(Stale)，不提交任何工作；
    /// 成功时返回 launch 之后的边界 Event
    pub fn launch(&self, stream: &dyn Stream, externals: &[ExternalBinding]) -> Result<Event>;
}

// ---------- Module 与 Launch ----------
pub struct ModuleBlob<'a> { pub format: BinaryFormat, pub bytes: &'a [u8] }

pub trait Module: Send + Sync {
    fn function(&self, name: &str) -> Result<Arc<dyn Function>>;
}

pub trait Function: Send + Sync {}

pub struct LaunchCfg { pub grid: [u32; 3], pub block: [u32; 3], pub shared_mem: u32 }

pub struct ArgDesc { pub offset: u32, pub size: u32, pub is_ptr: bool }

pub struct PackedArgs<'a> { pub bytes: &'a [u8], pub layout: &'a [ArgDesc] }
```

---

## 11. 一致性测试（每个后端都必须通过）

**Stream 与 Event**
- 同一 stream 内的顺序与可见性：后一个 kernel 必须读到前一个 kernel 的写入。
- 跨 stream 只有在 `wait` 之后才能看到结果；随机打乱 stream 的分配，结果不变。
- 同一 stream 上 record 的 Event 的 `seq` 严格递增；序号大的已完成时，序号小的 `query` 也返回已完成。
- `synchronize` 返回后，主机能看到该 event 之前的写入。
- 乱序等待：S1 依次 record a、b，S2 先 wait b 再 wait a，并在中间穿插其他线程的 `query` 和 `record`，结果始终正确。
- 提交了 `wait` 但尚未完成时，被等待 event 的 `query` 不会返回已完成。
- 多线程压力测试：并发的 `wait`、`query`、`record` 下，原生 event 的复用不会让任何 wait 等错对象。
- `TimedEvent` 的耗时非负；在未完成的 TimedEvent 上计算耗时返回 `NotReady`。

**Memory**
- Region 的地址在 `map` / `unmap` 前后不变，`generation` 不变。
- 不支持 `vmm` 的后端，`map` 返回 `Unsupported`，其余行为不变。
- 释放：`after` 中的 event 尚未完成时，Region 不会被回收，正在执行的工作仍能正常访问它。

**Graph**
- 录制后回放的结果与 eager 执行逐位一致；回放多次后结果仍然一致（检验录制期间没有基于完成状态跳过依赖边）。
- 外部绑定的地址、长度、布局键、generation 任一改变，launch 都返回 `Stale`，并且没有提交任何工作。
- 录制期间的非法操作、未汇合的 stream、白名单之外的指针，分别返回对应的错误。
- 对录制期间 record 的 Event 调用 `query`，录制中与录制后分别返回 `IllegalDuringRecord` 与 `InvalidArgument`。
- 共享池的 graph 在不同 stream 上 launch 时返回错误。
- `recording.alloc()` 返回的地址都落在池的 backing Region 内。
- 录制期间调用 `record_timed` 返回 `IllegalDuringRecord`。
- 不支持 `conditional_nodes` / `device_updatable_nodes` 的后端，相应的录制调用返回 `Unsupported`。
- 没有原生 graph 的后端，以上测试同样通过。

---

## 12. 待定问题

1. **可由主机触发的 event、先 wait 后 signal**：作为可选能力加入（例如基于 CUDA 的外部信号量或 stream memory operations），不进入核心语义；要同时解决逻辑 stream 复用硬件队列导致的死锁。
2. **主机回调**：stream 执行到某个位置时调用主机函数（CUDA 的 `cudaLaunchHostFunc`）。倾向于**不纳入核心语义**：CUDA 的回调不能调用 CUDA API、会卡住后续工作、延迟可观；同样的效果可以由上层用“线程加 event 的 `synchronize`”实现。
3. **条件节点与设备侧更新的录制接口**：进入和退出分支体的形式（例如 `begin_if(handle)` / `end_if()`）、条件句柄如何交给设备侧 kernel、设备侧可更新节点如何声明，以及子图中的外部绑定与白名单如何处理（§7.7）。
4. **多设备**：跨设备的 `wait`、P2P 拷贝、导出句柄，以及 Region 在多设备上的访问权限设置。
5. **算力分区**：把一张卡的计算单元切成互不重叠的子集，不同 stream 只在各自的子集上运行（CUDA 的 green context、AMD 的 CU mask）。场景是 prefill 与 decode 同卡共存时为 decode 保留 SM，以及为通信 kernel 固定保留少量 SM。待定的是表达方式：在 `StreamDesc` 中指定分区，还是先创建“分区设备”再在其上创建 stream。

---

## 13. v0.0.5 语义修订（待评审，优先适用）

以下修订用于消除前述草稿中的歧义。详细接口及设计理由见 [runtime-architecture.md](runtime-architecture.md)。

1. **上下文身份**：DeviceId 不足以识别资源所属实例，增加 ContextId。第一版核心操作仅接受同 context 的对象；不同实例即使指向同一物理设备，也返回 `ForeignContext`。跨设备和跨 context 的操作由后续扩展定义。
2. **Region 身份**：增加不复用的 RegionId。第一版不在同一个 Region 内重新预留地址，generation 不变；重建生成新 RegionId。外部绑定指纹同时包括 context、RegionId、generation、offset、len 和 layout。map/unmap 不修改这些身份，但不保证内容、placement 相关派生状态继续有效。
3. **内存关闭**：`release(region, after)` 的目标接口改为显式 `close_after` 状态转换。被接受后禁止新提交，after 完成才回收；调用方保证 after 覆盖已有访问且未来不再访问。现存 Arc/slice 不能使已关闭地址重新有效。最后 owner 的 Drop 必须通过冷路径等待或延迟销毁保证安全，不能立即 free。graph launch 自身所需的资源有内部保活。
4. **地址表达**：保留后端不透明 base + offset，使用携带 Region owner 和边界的 BufferSlice 做校验；主机地址与设备地址分别查询。异步访问生命周期、别名和 map/unmap 的无并发访问条件无法自动验证，目标 Rust 接口明确标记相应 unsafe 前置条件。
5. **主机可见性**：Event 完成只使主机可访问的输出可见。设备显存仍需 D2H；不允许主机与设备无同步地同时修改一致性内存。
6. **提交顺序**：同 stream 不重叠调用保持程序顺序；重叠调用按后端提交锁中的线性化顺序排列，不承诺等于调用返回顺序。graph 提交、边界 event 与池登记是同一个提交事务。
7. **共享池布局**：每次录制独立从 offset 0 开始 bump 分配，录制内不回收；不同图可覆盖同一池地址，池容量按最大图峰值计算。池创建时固定 launch stream。录制独占池，池有未完成 launch 时 begin_record 返回 `Busy`。跨 stream 消费 GraphOwned 输出时，下一次池 launch 必须依赖消费者完成。
8. **录制状态**：第一版录制限定创建线程，禁止嵌套或交叉占用 stream。首次录制错误使录制失效；abort、失败 end 和 Drop 必须解除所有 stream 与池状态。join 检查参与 stream 的最终节点是否到达 root 终点，而非仅检查是否曾经 wait。录制中禁止同步、Region 变更的范围为该 context。
9. **软件降级范围**：native_graph 可降级仅对 runtime 命令和有 ReplayCommand 适配器的算子/库成立。软件录制不得立即执行 CPU 算子，不得借用调用栈参数。无适配器的原生提交返回 `UnsupportedCapture`。原生集成通过持提交锁的 interop 作用域声明资源；直接逃生口仍由调用方承担语义。
10. **绑定与参数**：重复 binding key 非法；集合、身份或布局不一致返回 Stale 且零提交。参数字节、布局和资源元数据在录制中被拥有，scalar 固化；每步可变数据放在稳定 buffer。白名单校验声明访问范围，不能验证 kernel 的真实访问，也不解析间接指针或 TMA。派生状态只在其完整依赖不变时有效，地址不变不是充分条件。
11. **提交失败**：Stale 和预检失败零提交；提交阶段失败可能已有工作入队。新增 `SubmissionProgress::{None, Partial, Unknown}`。Partial/Unknown 时池进入 NeedsDrain 并保留资源，恢复前不得重试或复用。超时不取消工作。
12. **验证范围**：图和 eager 的逐位一致仅适用于确定性操作，其余沿用算子容差。缺失能力测试验证 Unsupported；支持能力才运行对应成功用例。内联 CPU 外还需可延迟的测试队列验证真正的 in-flight 生命周期。

新增错误包括 `ForeignContext`、`Busy`、`RecordingInvalidated`、`UnsupportedCapture`、`ResourceClosed`、`NeedsDrain`；携带提交进度的错误结构见配套架构提案。条件节点、设备侧更新、分区与多设备接口第一版暂不实现，不应把 §10 草图视为已完整支持这些能力。
