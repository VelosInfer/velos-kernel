# Runtime 模块与接口设计提案

状态：待评审；创建于 2026-10-09，说明补充于 2026-10-11。本文给出目标接口，不表示当前代码已经实现。

本文与 [runtime-semantics.md](runtime-semantics.md) 配套：语义文档规定行为，本文件规定模块职责、资源模型、接口与迁移路径。下述接口为 Rust 设计签名，省略派生实现和后端私有字段，不是可直接编译的声明文件。现有算子的数学语义、参数结构、workspace 查询与变体查表策略继续保留。

接口声明已落在 `crates/velos_runtime`。签名收敛和接手责任见 [runtime-api.md](runtime-api.md)：省略 generation、采用类型化拥有参数、定义 ReplayCommand/CommandEncoder，以及关闭/drain 的观察方式。代码中的公共句柄目前仅转发后端契约；共同状态机与驱动执行仍待实现。本文的旧签名草图用于解释设计，不作为当前接口代码的精确声明。

## 1. 先确定边界

建议把 runtime 从算子接口中拆成独立 crate，但暂不把每个模块拆成 crate。

```text
上层 Scheduler / 模型 Executor / 内存规划器
                  ↓
hal_api：Tensor、Ops、Kernels、薄 Executor、变体选择辅助
                  ↓
velos_runtime：Device、Region、Stream、Event、Graph、Module、Interop
                  ↑
CPU / CUDA 后端实现 runtime 与各自的 Kernels
```

`velos_runtime` 不依赖 `hal_api`，不理解 dtype、shape、TMA、attention、GEMM，也不选择算子变体。`hal_api` 依赖 runtime，但 runtime 不访问算子注册表。后端可以同时实现两层；首轮仍保留现有 `backends/cpu` 与 `backends/cuda` crate，避免立即拆解 FFI 和构建系统。

现有 `hal_api::Executor` 是绑定 stream/workspace 的算子转发器，不是模型调度器，应继续保留在 `hal_api`。语义文档所说“不在本仓库”的 Executor 指上层模型执行器。

| 目标模块 | 负责 | 不负责 |
| --- | --- | --- |
| `identity` | BackendId、DeviceId、ContextId、StreamId、RegionId | 算子能力 |
| `device` | Platform、设备实例、属性、runtime 能力、失效状态 | 模型放置策略 |
| `memory` | Region、BufferSlice、映射与关闭、主机地址访问 | 缓存分配器、激活生命周期规划 |
| `stream` | 有序提交、copy、fill、kernel launch | 自动分配多流、隐式依赖 |
| `event` | 不可变完成点、计时、超时、资源回收 | 请求完成回调 |
| `graph` | 录制状态机、外部绑定、共享池、实例化、回放 | 分桶策略、自动重新录制 |
| `module` | 二进制加载、Function、参数 ABI | 算子变体选择、描述符构造 |
| `interop` | 受约束的原生提交作用域、外部资源保活 | 任意第三方提交的完整验证 |
| `backend` | 后端实现契约、类型擦除、提交锁与命令描述 | 对用户暴露驱动私有对象 |
| `error` | 错误分类、提交进度、设备失效 | 自动恢复 |

共同状态机与验证放在 runtime 的具体句柄中，驱动操作放在后端 trait 中。面向用户使用 `Device`、`Stream`、`Region` 等具体且廉价可克隆的句柄；不要求每个后端重新实现一遍池绑定、指纹校验、录制状态机。这也避免当前到处通过 `as_any` 猜句柄来源。

### 1.1 “共同状态机”具体指什么

这里的“共同”指 CPU、CUDA 等后端共用一份实现。“状态机”指对象记住自己目前处于什么阶段，并规定每个操作会让它进入哪个阶段、哪些阶段下要拒绝操作。不是一个管理所有对象的全局状态机，也不负责给模型调度任务。

例如，对同一个 stream 调用 launch，在正常执行与录制期间应该做不同的事：正常时提交执行，录制时生成图中的命令。哪个阶段允许 launch、发生录制错误后还能不能继续提交，是所有后端必须一致的规则。

```mermaid
stateDiagram-v2
    [*] --> Eager
    Eager --> Recording: begin_record 成功
    Recording --> Eager: end 成功并生成 Graph
    Recording --> Invalidated: 录制操作失败
    Recording --> Eager: abort 或 Drop 清理
    Invalidated --> Eager: end 报错并清理 / abort / Drop
```

图中画的是 stream 的录制模式。GraphRecording 本身另有 Recording/Ended/Aborted 等生命周期；end 之后 stream 回到 Eager，而生成的 Graph 继续存在。

| 所属对象 | 公共状态与转换 | 一个实际例子 |
| --- | --- | --- |
| Device/context | Healthy → Lost | 后端报告不可恢复错误，公共层标记失效，之后统一拒绝提交 |
| Region | Live → Closing → Closed | close_after 被接受后，已有工作继续访问，新提交被拒绝；依赖完成后释放 |
| Stream/Recording | Eager → Recording → Eager；错误时先 Invalidated | 录制中 record 返回图依赖位置；end/abort 后恢复正常提交 |
| GraphPool | 是否被录制占用、未完成 launch、是否 NeedsDrain | 池有未完成工作时不能开始录制；正常的下一次同流 launch 可以排队 |
| Event 完成跟踪 | 源 stream 的 completed_seq 单调推进 | 后端 query 确认完成后推进，提交 wait 本身不表示源已完成 |

这些状态仍需要后端提供事实与操作：例如查询原生 event 是否完成、开始/结束原生 capture、释放资源。公共层决定何时调用，以及成功或失败后怎样更新状态；后端保证驱动调用和必要的内存可见性。不是把 CUDA 与 CPU 的驱动细节统一成同一实现。

### 1.2 “验证”与状态机是什么关系

验证是操作的前置检查；状态机是跨多次操作保存的生命周期规则。两者有交集，例如“Region 是否已关闭”就是根据状态做验证。

```text
用户调用 graph.launch(stream, bindings)
    ↓
公共层持锁检查：context 相同？池允许 launch？绑定指纹一致？
    ├─ 失败：返回错误，不调用后端提交
    └─ 通过：调用后端执行图 / 软件命令列表
                 ↓
           根据结果登记完成边界，或标记 NeedsDrain
```

公共验证还包括 slice 范围与算术溢出、参数布局、录制期间的非法操作、辅助 stream 是否汇合。硬件特有的 block 上限、二进制格式、驱动状态等由后端检查。kernel 真正会访问多少内存、两条流是否存在用户数据竞争，仍不是这些检查能够自动证明的。

## 2. 身份、所有权与安全边界

### 2.1 先看对象，再看它们的 ID

ID 是对象身份的标签，不是额外的一套需要用户管理的资源。通常用户拿到 Device、Stream、Region 句柄即可；它们的 ID 主要用于公共层校验和日志。

```mermaid
flowchart TD
    B[后端 cuda：BackendId] --> D[物理设备 GPU 0：DeviceId]
    D --> A[第一次打开的 runtime 实例 A：ContextId A]
    D --> C[第二次打开的 runtime 实例 B：ContextId B]
    A --> S1[计算流：StreamId S1]
    A --> S2[拷贝流：StreamId S2]
    A --> R[内存区域：RegionId R1]
    R --> V1[输入 slice：offset 0 / len 4 KiB]
    R --> V2[输出 slice：offset 4 KiB / len 4 KiB]
    S1 --> E[完成点：S1 / seq 7]
    C --> S3[另一实例的流：StreamId S3]
```

Stream 和 Region 是同一个 context 下的两类资源，Region 不属于某条 stream。S1 与 S2 可以访问 R1，访问顺序由 event 安排；S3 在第一版中不能使用 R1，因为它属于另一 context。

| 名称 | 回答的问题 | 示例 |
| --- | --- | --- |
| BackendId | 哪套后端实现？ | cuda、cpu |
| DeviceId | 选了哪台设备？ | cuda 的可见设备 0；稳定物理识别另看 uuid |
| ContextId | 这次资源属于哪个打开实例？ | runtime 实例 A |
| StreamId | 在该实例的哪条队列上提交？ | A 的计算流 S1 |
| RegionId | 属于哪一次内存区域创建？ | A 中创建的 R1 |

内部身份可以表达为 `(ContextId, 局部 StreamId)` 或 `(ContextId, 局部 RegionId)`；不要求所有 ID 都用同一种全局 UUID，也不要求调用方手动生成。

### 2.2 三个简单例子

**例一：克隆句柄与重新打开不同。** `let b = a.clone()` 指向同一个 runtime 实例，所以 ContextId 相同；再次 `open(GPU0)` 按本提案得到另一实例，因此 ContextId 不同。第一版拒绝两实例资源混用是我们选择的简化规则；ContextId 也不要求与厂商原生 context 句柄一一对应。

**例二：地址相同不代表是同一块内存。** 创建 R1 得到地址 0x1000，录制 graph 后关闭 R1；后来创建 R2，分配器可能又给出 0x1000。只比较地址会误以为旧图还有效；比较 RegionId 则发现 R1 ≠ R2，拒绝回放。就像房号相同，但租约已经换了一份。

**例三：slice 和 event 不需要再各加一个独立 ID。** R1 的两个 slice 用 `(R1, offset, len)` 区分；S1 的两个普通 event 用 `(S1, seq)` 区分。graph 的 BindingKey 是“input_ids”这类输入槽位的名字，不是内存身份；它在每次 launch 时对应的 Region/slice 才决定是否 Stale。

`generation` 在第一版不提供额外区分能力，因为一个 Region 不重新预留地址、重建又有新 RegionId。可以暂留为内部预留字段；调用方无需设置它。recording id 也只在内部区分不同录制会话，不要求用户维护。

### 2.3 身份与生命周期是两件事

`DeviceId` 表示物理设备选择；`ContextId` 表示实际打开的 runtime 实例。所有派生对象带 ContextId。同一物理设备被打开两次，不代表两次得到的资源可以混用。第一版同设备操作也必须同 ContextId，否则返回 `ForeignContext`。多设备访问以后通过独立扩展表达。

`StreamId` 在 ContextId 内唯一，不复用；event 内部持有源 stream 的完成状态。`RegionId` 是分配身份，在 context 生命周期内不复用。不能用裸地址作身份：地址被释放后可能被另一块分配复用。

建议第一版 Region 不支持原地重新预留地址。因此 `generation` 固定为分配时的版本；重建得到新 RegionId。绑定指纹包含 RegionId，可以直接阻止地址复用导致的 ABA。将来如果增加重新预留操作，再定义 generation 的递增。

`Arc` 只保证主机句柄存在，不能自动证明设备已完成。规则如下：

- BufferSlice、GraphPool、Graph/GraphExec 的元数据保留 Region 的强引用。
- 提交后仍需存活的 Module、命令描述、原生库对象等保留到完成边界。graph launch 的内部保活不依赖调用方保留返回的 Event。
- runtime 不自动推导用户 buffer 的最后一次读写，也不解决读写冲突。调用方必须按 event 管理复用、关闭和映射变更。
- 对能验证边界的 slice 构造、指纹比较、query 等提供安全接口；不能验证设备生命周期与别名的异步提交、主机内存访问和映射变更使用 `unsafe` 并写清前置条件。不能把裸地址异步写入包装成看似安全的 Rust API。

## 3. 内存：先补齐可用的资源接口

```rust
pub struct RegionDesc {
    pub len: u64,
    pub alignment: u64,
    pub placement: Placement,
    pub mode: RegionMode, // Committed 或 Reserved；Reserved 要求 vmm
}
pub struct BufferSlice { /* Region 强引用 + offset + len */ }
impl Region {
    pub fn id(&self) -> RegionId;
    pub fn context(&self) -> ContextId;
    pub fn len(&self) -> u64;
    pub fn slice(&self, offset: u64, len: u64) -> Result<BufferSlice>;
    pub unsafe fn map(&self, range: ByteRange, placement: Placement) -> Result<()>;
    pub unsafe fn unmap(&self, range: ByteRange) -> Result<()>;
    pub unsafe fn close_after(&self, after: &[Event]) -> Result<()>;
}
impl BufferSlice {
    pub fn subslice(&self, offset: u64, len: u64) -> Result<Self>;
    pub fn address(&self) -> DeviceAddress;
    pub unsafe fn host_address(&self) -> Result<NonNull<u8>>;
}
```

`DeviceAddress` 保留当前 `DevicePtr` 的“后端 base + byte_offset”思想，不把所有后端锁死为可直接相加的 u64。身份和边界以 BufferSlice 为准。主机锁页内存明确区分 host address 与 device address，禁止默认认为两者数值相等。`hal_api` 的 tensor 视图可以保留紧凑地址，但建立视图时必须关联一个已验证的 slice；录制元数据保存其 owner。

`close_after` 是显式关闭，不是“丢一个 Arc 就释放”。调用前必须没有未包含在 after 中的访问，也没有可能继续使用该 Region 的 graph/调用方。关闭操作校验 after 的类型和 context，原子地将 Region 标记 Closing，禁止新提交和新切片；已有访问完成后释放物理内存及地址，状态变为 Closed。已有 slice 仍可存在，但不能再提交。错误发生在关闭被接受前则状态不变；接受后异步释放失败记入 context 错误状态。

不显式关闭时，最后一个 owner 的 Drop 走冷路径保守回收：等待该 context 已提交工作完成，或将资源交给 context 的延迟销毁队列；不能直接 free，也不能在 Drop 内把失败伪装成成功。DeviceLost 时采用后端允许的资源清理方式。Drop 可以阻塞，因此生产退出应显式 drain/close。

map/unmap 校验 checked arithmetic、对齐、映射状态与 placement 支持。挂载位置改变不触发地址 Stale，但调用方必须重新写入必要内容；依赖物理 placement 或驻留内容的库派生状态不由地址稳定性保证。

第一版 copy 仅支持同 context 可访问的 Device/HostPinned/HostCoherent slice。两端等长、范围不重叠；零长度合法且不提交。fill 先只提供字节填充 `fill_u8`，避免 pattern:u32 的长度、对齐与尾部含义不明确。张量 fill 继续属于算子层。

## 4. Stream/Event 的可实施契约

```rust
impl Device {
    pub fn create_stream(&self, desc: StreamDesc) -> Result<Stream>;
    pub fn create_region(&self, desc: RegionDesc) -> Result<Region>;
}
impl Stream {
    pub fn id(&self) -> StreamId;
    pub fn context(&self) -> ContextId;
    pub unsafe fn copy(&self, dst: &BufferSlice, src: &BufferSlice) -> Result<()>;
    pub unsafe fn fill_u8(&self, dst: &BufferSlice, value: u8) -> Result<()>;
    pub unsafe fn launch(&self, f: &Function, cfg: LaunchCfg, args: &KernelArgs)
        -> Result<()>;
    pub fn record(&self) -> Result<Event>;
    pub fn record_timed(&self) -> Result<TimedEvent>;
    pub fn wait(&self, event: &Event) -> Result<()>;
}
impl Event {
    pub fn query(&self) -> Result<bool>;
    pub fn synchronize(&self, timeout: Option<Duration>) -> Result<()>;
    pub fn seq(&self) -> Option<u64>;
}
```

同 stream 提交线性化：不重叠调用保持程序顺序；并发调用在提交锁内确定一个总序，返回先后不能定义重叠调用的顺序。一次 graph launch、其完成 event 和池使用登记在同一个提交事务内，别的线程不能插入其间。锁顺序必须统一；提交等待源 event 时需要保护源资源与回收，不能拿多个 stream 锁形成循环等待。

Event 资源回池需要分别处理“原生 wait 已成功提交”和“源完成已被观察到”，避免复用竞态；TimedEvent 即使所有主机句柄丢弃，也必须等它的记录操作和相关后端使用安全结束才能复用。seq 溢出返回错误，不能绕回。

主机完成观察只保证可由主机访问的内存可见。读取设备显存仍需 D2H；coherent host 也必须避免与设备同时读写产生数据竞争。跨 stream wait 建立后续设备访问的可见性。

核心允许同步完成的后端，但软件录制必须先拦截命令再执行，CPU 在录制时不能运行算子。压力测试需可延迟完成的测试队列；纯内联 CPU 不足以证明异步生命周期正确。

## 5. GraphPool：把“共享”定义成存储覆盖

GraphPool 是一个 backing slice 和一个执行串行域。它不提供热路径分配器，也不解析张量生命周期。

每次录制创建自己的 bump cursor，从池 offset 0 开始；alloc 在该录制内只递增，不回收。不同图的分配可以覆盖相同地址；每张图保存自己的布局和峰值。池容量必须容纳所有图中最大的峰值，而非所有图峰值之和。重新录制同一个池的图不会改变旧图自己的布局。

录制期间独占该池的录制权，禁止该池 launch；若仍有旧的 in-flight launch，begin_record 返回 Busy，调用方等待后重试。这既简化分配元数据，也避免第三方库在准备阶段写 workspace。第一版不实现图内 liveness 复用；需要精细复用时，上层规划器提供明确的静态切片方案，另行设计接口。

```rust
impl Device {
    pub fn create_graph_pool(&self, backing: BufferSlice, launch_stream: &Stream)
        -> Result<GraphPool>;
}
impl GraphPool {
    pub fn capacity(&self) -> u64;
    pub fn launch_stream(&self) -> StreamId;
}
```

池创建时绑定 launch stream，避免“首次成功 launch 决定归属”的多线程竞态。绑定不能在旧图存活期间更改。录制起始 stream 第一版也使用该 stream；辅助 stream 可加入图内并行。

GraphOwned 输出没有跨 launch 的所有权保证。上层必须把消费命令排在下一次同池 launch 前：同 stream 的 consumer 直接串接，其他 stream 的 consumer 要 record，池 stream wait 后才能再次 launch。主机拿到一个输出地址不构成消费完成。eager 共用 backing 的同步仍由上层负责；建议通过同一 stream 保证顺序。

### 5.1 为什么同池的图固定在一条 stream 上 launch

假设 decode 图 A 与 prefill 图 B 共享池 P，两张图都把 offset 0 开始的空间当 workspace。它们的含义和布局可以不同，物理存储却是同一段。

```text
池 P 的地址： [0........................................容量]
图 A 的布局： [workspace A][output A].......................
图 B 的布局： [workspace B................][output B].......
               ↑ 两个布局可以重叠
```

若在 S1 launch A、在 S2 launch B，没有依赖的两条 stream 可以同时执行。B 就可能在 A 读 workspace 时覆盖它。因此共享池首先要求整张图的执行区间互不重叠，而不是只要求两次 host launch 调用没有重叠。launch 返回只是入队，GPU 此时可能还没开始。

本提案让 P 在创建时绑定 S1，两张图都只能在 S1 launch：

```text
S1：── A 完整执行 ── A 完成点 ── B 完整执行 ── B 完成点 ──>
S2：── 在这里 launch 使用 P 的 B → 立即报错，不提交
```

不需要主机等 A 完成才提交 B；可以提前把 B 排到 S1 后面。第一版要求图内部辅助分支在图的完成边界前全部汇合，因而 S1 上下一张图不会越过上一张图的辅助工作。

**固定 launch stream 是本提案采用的保守策略，不是 graph 的普遍硬件限制。** 理论上也可以允许在 S2 launch B，只要 S2 先 wait A 的完成点；那需要定义池的跨流接力、并发 launch 竞争和错误恢复。本版先不支持：即便用户已经插入 wait，同池换流 launch 仍会被拒绝。以后若有真实需求，可增加显式的池执行权转移接口。

### 5.2 图内部用多条 stream，与两张图分别 launch 是不同层次

图 A 可以录制 S1 与辅助流 S2 的工作，它们在同一次回放中并行，但结束前汇合：

```mermaid
flowchart LR
    L[在 S1 launch 图 A] --> F[图内分叉]
    F --> X[S1 录制的分支工作]
    F --> Y[S2 录制的分支工作]
    X --> J[图内汇合]
    Y --> J
    J --> E[A 的完成 Event]
    E --> B[在 S1 launch 同池图 B]
```

这里 S1/S2 指录制时表达的逻辑队列与依赖；原生后端可以自行安排图节点的实际执行，不能把图理解成“回放时重做一次 host 多流提交”。图内并行分支访问哪些池切片仍需由调用方正确规划。

要让 A 与 B 真正同时执行，应使用互不重叠 backing slice 的两个池，分别绑定 S1、S2；可以切自同一个大 Region，但不能重叠。它们共享的 External 权重可以只读；可写输入、输出与其他外部资源仍需独立空间或同步。两个 GraphPool 对象若包住同一片地址，不会自动获得安全并发。

### 5.3 在另一条 stream 消费输出，需要双向依赖

假设 A 在池流 S1 执行，S2 要把 A 的 GraphOwned 输出拷走。只做 `S2.wait(A_done)` 解决了“输出尚未产生”的问题，仍没有解决“下一张图覆盖输出”的问题。需要再让 S1 等待 S2 消费完成：

```mermaid
sequenceDiagram
    participant S1 as S1：池的 launch stream
    participant S2 as S2：输出消费 stream
    S1->>S1: launch A；record A_done
    S1-->>S2: S2.wait(A_done)：等输出写好
    S2->>S2: copy 输出到独立 buffer；record consume_done
    S2-->>S1: S1.wait(consume_done)：等输出读完
    S1->>S1: launch B；现在可以覆盖池 P
```

上述箭头表示依赖，不表示 host 在两步之间必须阻塞。调用方可以顺序提交这些命令，由设备等待 event。关键是 S1 的 wait 必须排在 B 前面；B 已经提交后再追加 wait 无法修补顺序。

如果 consumer 直接在 S1 上执行，则只需 `A → consumer → B`。如果输出分配在独立 External buffer 中，同池 B 不会仅因复用 GraphOwned 空间而覆盖它；是否仍需等 consumer，要看 B 是否也写这块 External buffer。

## 6. 录制状态机与失败行为

```text
Idle → Recording → Ended(Graph)
           ├→ Aborted
           └→ Invalidated → abort/Drop 清理 → Idle
Graph → instantiate → GraphExec → 多次 launch
```

GraphRecording 第一版不实现 Send/Sync，所有录制提交限定在创建它的线程；参与 stream 在 context 内登记 recording id。一个 stream 只能属于一次录制，禁止嵌套、禁止交叉录制。

```rust
impl Stream {
    pub fn begin_record(&self, pool: &GraphPool) -> Result<GraphRecording>;
}
impl GraphRecording {
    pub fn alloc(&mut self, len: u64, align: u64) -> Result<BufferSlice>;
    pub fn declare_external(&mut self, binding: ExternalBinding) -> Result<()>;
    pub fn abort(self) -> Result<()>;
    pub fn end(self) -> Result<Graph>;
}
impl Graph {
    pub fn instantiate(&self) -> Result<GraphExec>;
    pub fn dump_dot(&self) -> Result<String>;
}
impl GraphExec {
    pub unsafe fn launch(&self, stream: &Stream, bindings: &[ExternalBinding])
        -> Result<Event>;
}
```

录制中首次错误使 recording Invalidated；后续提交失败，end 返回原始错误并清理。abort 与 Drop 必须解除所有参与 stream 的录制状态和池占用。GraphOwned slice 若逃逸，在录制 abort 后也禁止独立提交；它是布局借用，不拥有池中数据。

辅助 stream 通过 wait 本次 recorded event 加入。end 以依赖 DAG 检查所有参与 stream 的末尾都可到达 root 的终点；只检查“曾经 wait 过某个 event”不够，wait 之后辅助 stream 还可能继续提交。导出 DOT 使用 runtime 可见节点；不承诺能展开第三方库内部节点。

第一版录制期间禁止该 context 的 host query/synchronize、创建/关闭 Region 与 map/unmap；范围是该 context，不是进程所有设备。录制资源创建和库 warmup 提前完成。检查必须在 runtime 和 interop 入口生效。

## 7. 外部绑定、参数与派生状态

```rust
pub struct ExternalBinding {
    pub key: BindingKey,          // 由调用方预注册的唯一键，不要求静态字符串
    pub buffer: BufferSlice,
    pub layout: LayoutToken,     // 不透明、可比较；语义由算子层定义
}
pub struct KernelArgs { /* 拥有 scalar 字节、ABI 布局、指针 slice 元数据 */ }
impl KernelArgsBuilder {
    pub fn scalar<T: KernelScalar>(&mut self, value: T) -> Result<()>;
    pub fn buffer(&mut self, value: &BufferSlice) -> Result<()>;
    pub fn finish(self) -> Result<KernelArgs>;
}
```

Fingerprint = key、ContextId、RegionId、generation、offset、len、layout。地址由 Region 派生，不让调用方手填 generation 或伪造地址来源。重复 key 在录制与 launch 时都报 InvalidArgument；缺失、增加或指纹改变返回 Stale，错误附原因。

KernelArgs 在录制时拥有参数字节和布局，不能保存调用栈上 PackedArgs 的借用。scalar 值录制后固定；每步变化的值通过稳定 buffer 的内容传入。ABI 校验 offset/size/alignment、越界与重叠，拒绝未注册的 scalar 类型和把 Rust struct 的 padding 直接当参数。

指针白名单检查已声明 slice 的完整访问范围，而非仅看起始地址；任意 kernel 实际读写超出声明范围仍属调用方违反契约，runtime 无法解析 kernel。null 或无访问的可选指针需要显式参数种类，不能误判为白名单地址。

layout token 最好采用调用方 intern 后的精确身份；若用 u64 哈希，则碰撞风险由调用方承担，不能称为无歧义的完整校验。

地址稳定只保证地址派生关系稳定，不保证派生内容永久有效。TMA 的 shape/stride/设备能力、库算法状态、pointer table 内容分别由算子层的 prepared object 保存依赖并校验。更改指针表元素不会自动触发 Stale；所有间接目标必须由算子层声明并保活，runtime 不遍历显存指针表。

## 8. 软件图与第三方库：决定是否真能降级

仅录制 Stream::launch/copy/fill 不能覆盖当前 Kernels：CPU 算子直接计算，CUDA 算子也常直接调用厂商 FFI。因此必须统一一个后端提交入口，禁止在录制态绕过它。

后端内部提供拥有数据的 `ReplayCommand`：包含已选择的算子实现、完整参数元数据、prepared object、buffer 引用；提交时先进入 stream 的状态机。eager 态调用该命令的后端执行逻辑，软件录制态保存它，native capture 态在受保护的原生提交作用域内调用它。回放不再调用模型 Executor、host hooks 或重新选择变体。

这是一项必要的后端改造，不是把现有函数指针装进 Vec 即可。不能保存 TensorRef 的栈借用或任意闭包捕获的临时引用。算子层还需提供 capture readiness：是否已 warmup、prepared object 是否 capture-compatible、workspace 是否符合白名单。

原生集成采用 `unsafe with_native_submission(...)` 作用域，内部持有该 stream 的提交锁，校验 context/recording，并登记声明的 buffer 与 keepalive。库必须使用传入 stream，不能私自使用默认 stream、分配 workspace 或发起主机同步。

软件图只保证经过 runtime 命令入口或已提供 ReplayCommand 适配器的库操作能够回放。只有原生句柄且没有适配器的提交在软件录制中返回 `UnsupportedCapture`。因此 native_graph 的性能降级承诺限定于可录制命令集，不能覆盖任意逃生口代码。

## 9. Launch 的失败不是都可回滚

launch 分为两段：

1. 持锁做 bindings、context、池归属、资源状态、命令能力等预检。Stale 或参数错误在此返回，零提交。
2. 提交图或命令列表，追加完成 marker，登记保活和池使用。

软件回放中第 N 条失败可能已有前 N-1 条提交；原生图提交成功而完成 marker 失败也不能称为零提交。错误需要携带 `SubmissionProgress::{None, Partial, Unknown}`。后两者不能直接重试或立刻复用池；runtime 保留内部保活，将池标记 NeedsDrain，调用方通过 context drain 恢复到可复用状态。设备不可恢复错误转 DeviceLost。

GraphExec 与 GraphPool 可以跨线程共享，但 launch 由固定 stream 的锁串行化。GraphExec/Graph 在 Drop 后，in-flight 所需资源必须继续存在到完成；instantiate 不提交执行，失败不破坏原 Graph。

## 10. 第一版范围与扩展接缝

第一版实现单 context、静态 Region、不可变 Event、同 stream 与多 stream DAG 录制、软件 graph、外部绑定检查、共享池、Module 和受约束 interop。CPU 参考路径先证明语义，CUDA 再映射驱动资源。

条件节点和设备更新保留在能力结构中，第一版均为 false。不要先承诺 begin_if 的最终签名：条件 handle 的写入 ABI、更新范围、子图所有权、循环内同步与工作区生命周期须一并设计。以后以独立 `graph::control` 扩展提供 typed handle 与子图 builder，避免把后端私有 descriptor 塞进核心 Event。

分区建议用同 Device 下的 `ComputePartition` 资源，在 StreamDesc 中传入它；partition 绑定 ContextId，stream 持有它。不创建另一个物理 DeviceId。具体切分、取整和共享语义作为扩展再确定。

跨设备 wait、P2P、IPC 单独提供扩展，第一版明确拒绝跨 context 的核心操作。超时表示本次主机等待未完成，不取消工作也不表示 DeviceLost。

## 11. 从现有代码迁移

| 当前位置 | 目标处理 |
| --- | --- |
| `hal_api/base/device.rs` | 拆出 runtime 身份/属性/能力，保留 dtype、op group、layout 能力 |
| `hal_api/base/tensor.rs` | 保留 tensor 描述，引入 runtime 地址/slice 的视图桥接 |
| `hal_api/memory.rs` | allocator/VMM 迁入 runtime；Workspace 留在算子层并增加 owner |
| `hal_api/stream.rs` | Stream/Event/Graph/Partition 迁出；LaunchCtx/LaunchInfo 留在 hal_api |
| `hal_api/backend.rs` | DeviceContext 组合 RuntimeDevice + Kernels；删除必备默认 stream |
| `hal_api/registry.rs` | 保留算子后端选择；runtime Platform 只枚举，不加载 Kernels |
| `hal_api/executor/` | 保留转发/hook；录制时 hook 只观察 host 录制，不成为回放节点 |
| CPU `stream.rs` / `ops/` | 先接统一提交入口，再支持软件录制与 seq；可保留同步 eager |
| CUDA `stream.rs` / `context.rs` | 引入 context 身份、提交锁、event 池、失效状态和 capture 适配 |
| CUDA `alloc.rs` / `vmem.rs` | 合并成 Region 实现；统一地址保留与物理映射所有权 |
| CUDA 库 FFI | 经 native submission 作用域提交，prepared 状态/workspace 显式保活 |

分四个可验收步骤：

1. 增加 runtime crate 的身份、错误、Region 与 Stream/Event；hal_api 用重导出/适配保持现有算子测试可运行。
2. 改造 CPU 提交入口，落地软件图、GraphPool、bindings 和资源保活，添加 runtime conformance。
3. 改造 CUDA 的资源和库提交，接入 native capture；逐算子声明录制支持，不能把“后端有 graph”视为“所有库都可录制”。
4. 删除旧 GraphCapture/ExecutableGraph、裸 allocator 以及 default_stream 依赖；新增控制流等扩展。

不在本次文档评审中修改所有算子签名或添加只有空方法的 trait；先确认上面的生命周期与降级边界，再按步骤提交可执行实现。

## 12. 验收补充

- 关闭后现存 slice 提交被拒绝；after 未完成时资源不回收；丢弃 Event/GraphExec 不导致早释放。
- 相同裸地址、不同 RegionId 判 Stale；重复/缺失/额外 binding 被拒绝且零提交。
- 两张图复用同池起始地址，容量按最大峰值计算；abort 后旧图仍可使用，未完成 launch 时不能开始录制。
- graph 完成点覆盖所有辅助 stream；辅助 stream 在最后一次 join 后追加工作使 end 失败。
- 软件录制不执行 CPU 算子，不保留栈参数；多次 replay 读取新的输入内容、使用固化 scalar 与变体。
- 软件不支持的原生提交明确报 UnsupportedCapture，录制错误和 Drop 都解除状态。
- 故障注入覆盖命令列表部分提交与 marker 失败：池 NeedsDrain、资源保活、禁止直接重试。
- 并发非重叠提交保持顺序；重叠调用以实际线性化顺序验证，禁止按返回顺序推断。
- 主机可见性测试使用 HostPinned 输出或 D2H；数值算子按容差验证，逐位一致仅用于确定性命令。
- 可延迟测试后端覆盖 timeout、in-flight Drop、event 回池与 wait/query 竞争；能力相关用例按支持情况运行。
