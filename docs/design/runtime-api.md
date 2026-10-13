# Runtime 接口代码与接手指南

状态：第一阶段接口已定义，开始补充公共校验；尚无 CPU/CUDA runtime 实现。代码位于 `crates/velos_runtime`。

本阶段的交付是可编译的公共类型、方法、资源句柄、后端 trait 和契约说明，以及逐步实现的公共辅助逻辑。公共句柄只做类型擦除、转发与少量值操作；尚未接入完整录制协调、提交队列、event 池、capture、软件回放或延迟销毁。方法没有 `todo!()` 或默认成功占位：执行方法必须由遵守契约的实现提供。

2026-10-12 增量：已实现共享的外部绑定元数据校验、静态图内存布局规划、录制生命周期转换、池协调元数据、录制依赖汇合与访问白名单检查，见 §5–10。GraphExec::launch 与 GraphRecording 的操作当前仍转发给实现契约，尚未接入公共执行引擎。

## 1. 文档与代码的对应关系

按以下顺序阅读：

1. [runtime-semantics.md](runtime-semantics.md) §13：修订后的行为约束。
2. [runtime-architecture.md](runtime-architecture.md)：模块边界、身份关系、GraphPool 的 stream 时序。
3. 本文：签名收敛与下一阶段责任划分。
4. `velos_runtime` 的 rustdoc，尤其各 `unsafe` 方法和 `backend` trait 的 Safety 部分。

代码是本阶段最终签名；本文的签名收敛优先于前两份文档中的旧接口草图。前两份文档描述的执行保证是实现目标，不能理解为当前代码已经提供这些保证。

| 模块 | 用户入口 | 后端契约 |
| --- | --- | --- |
| `identity` | BackendId、DeviceId、ContextId、StreamId、RegionId | 工厂保证身份稳定且不复用；ContextId 进程内唯一 |
| `device` | Platform、Device、Properties、Capabilities | DeviceBackend |
| `memory` | Region、BufferSlice、Placement、RegionState | RegionBackend |
| `stream` | Stream、StreamDesc、Priority | StreamBackend |
| `event` | Event、TimedEvent、EventPosition | EventBackend、TimedEventBackend |
| `graph` | GraphPool、GraphRecording、Graph、GraphExec、ExternalBinding | 对应四个 resource Backend trait |
| `module` | Module、Function、KernelArgs、ScalarArg | ModuleBackend、FunctionBackend |
| `interop` | ReplayCommand、CommandResources、CommandEncoder | 算子适配器实现 ReplayCommand；执行引擎实现 CommandEncoder |
| `error` | Error、ErrorKind、SubmissionProgress | 每个操作准确报告错误和提交进度 |

所有 `*Backend` trait 都是 dyn-compatible。它们声明完整的资源行为；后续应由公共执行引擎实现这些契约，再调用厂商的细粒度驱动操作。此轮不预先冻结驱动私有的 event 池、capture token 或内存映射对象。

## 2. 已收敛的签名选择

### 2.1 具体句柄与 trait

用户持有具体、可克隆的 Device、Stream、Region、Event 等，内部是 `Arc<dyn ...Backend>`。克隆不生成新身份。GraphRecording 独占 `Box<dyn RecordingBackend>`，不可克隆，也不实现 Send/Sync，避免把录制 guard 交给另一线程。

后端通过 `from_backend` 工厂包装实现。trait 使用 `unsafe trait`，因为虚假的完成观察、过早 free 或卸载模块可能破坏调用方即使正确遵守 unsafe 前置条件时的内存安全。实现者必须阅读并满足模块与具体 trait 的全部契约，不能只让方法编译。

需要解析厂商资源时，先检查 ContextId，再用 `backend_object()` 向下转型；类型相同不代表 context 相同。该入口服务于后端资源解析，不提供绕过 Stream 提交门的执行许可。

### 2.2 身份与 generation

Region 不原地重新预留地址，所以本版省略 generation：指纹为 BindingKey、RegionId（包含 ContextId）、offset、len、LayoutToken。重建一定换 RegionId；map/unmap 保持身份。以后若允许原地重建，需要同时修改语义、身份与指纹，不能悄悄复用当前规则。

BindingKey 使用拥有的 `Arc<str>`。LayoutToken 由算子层 intern，保证不同布局不会复用同一 token。ContextId 和局部 ID 的具体生成算法留给执行引擎，但身份唯一性是不可放宽的契约。

### 2.3 KernelArgs 替代 PackedArgs

采用拥有数据的有序参数列表，每项为 Scalar、Buffer 或 NullPointer。初版 scalar 支持 i32/u32/i64/u64/f32/f64；后端编码 native ABI 和对齐，不让调用方手工填写字节 offset，也不接受带 padding 的任意 Rust struct。

本版不提供文档草图里的 KernelArgsBuilder/KernelScalar。参数种类以后按真实 kernel ABI 增加；不能把一个 U64 标量误当作合法的 Buffer 指针。kernel ABI 是否匹配、实际访问是否超过声明，仍属于 unsafe launch 的调用方责任。TMA 等描述符可通过声明的 buffer 或拥有 prepared state 的 ReplayCommand 使用，runtime 不解析其内部内容。

### 2.4 Region 关闭与 drain

`close_after` 接受关闭时进入 Closing，返回并不表示已释放。`Region::state()` 可以观察 Closing/Closed；`Device::drain(timeout)` 等待上下文全部已接受工作并完成待释放资源。

关闭的前置条件是 after 覆盖所有使用，并排除未来访问；同时仍有可重放的 graph 使用该 Region 时不能关闭。现存 slice/Arc 可以继续存在，但后续提交必须返回 ResourceClosed。

drain 调用时必须由上层排除新的并发提交，避免“排空期间不断有新工作”的歧义。Timeout 不取消工作；Partial/Unknown 提交失败后内部保活必须持续到成功 drain，或 DeviceLost 的后端清理路径。

### 2.5 GraphPool 与录制

池创建时绑定 launch stream，不允许用 event 等待来绕过换流限制。不同图在该 stream 上可以连续排队，无需 host 等待；begin_record 要求同池之前的工作已经完成。

录制 alloc 每次从池 offset 0 独立 bump 分配，返回携带 RecordingId 的 slice。abort 后该 session 的分配不能独立提交；同 backing 的旧图布局仍有效。slice 的 subslice 保留来源标签；执行引擎需检查标签所属 session/graph 的有效期。用户通过 Region 构造普通 slice 不会自动获得 graph 分配身份，原始 Region 访问仍需遵守 unsafe 的池别名条件。

录制发生错误后保留首次错误；end/abort 和 guard Drop 在每种退出路径都清理所有 stream 与池占用。这个 Drop 由 RecordingBackend 实现负责，公共 guard 当前只是拥有并丢弃它。

### 2.6 原生库与软件回放

`Stream::submit(Arc<dyn ReplayCommand>)` 是算子进入执行/录制的统一门。ReplayCommand 拥有参数、已选择的变体、完整资源声明与 prepared state，分别报告 software/native capture support。

- eager：在锁内 encode，保活到完成。
- software record：仅保存 command，不能调用 encode；回放时才调用。
- native record：在 capture 中 encode，同时保留声明资源。

encode 接收 `&mut dyn CommandEncoder`，这是已经持提交锁的目标。它提供不重新进入 recording gate 的 copy/fill/launch 和原生提交作用域，避免 adapter 回调 Stream API 导致重复录制或锁死。

一次性的 `Stream::with_native_submission` 接收资源声明和回调。software record 在执行回调前返回 UnsupportedCapture；native record 可以 capture 该回调提交的工作。需要软件降级时必须写 ReplayCommand，而不能假定保存任意原生句柄就能回放。

CommandResources 保存所有直接/间接 buffer 访问和额外 keepalive。keepalive 只防止 Drop，不防止描述符内容被修改；prepared state 的不变性与并发使用仍由调用方/适配器保证。原生句柄不能逃出回调，不能再调用提交、同步、分配或库初始化；回调错误必须如实携带提交进度。

### 2.7 第一版能力边界

核心处理单 context，不提供跨设备 wait/P2P/IPC/partition 方法。Platform::link 仅查询拓扑，不授予访问权限。条件节点和设备侧更新保留描述字段，但在扩展接口和实现落地前必须报告 false。

支持 timestamp 的后端需有 TimedEvent；同 context、端点已完成且 start 先于 end 才能计算 elapsed。同 stream 或显式依赖可以提供顺序；无依赖的不同 stream 不承诺有效的起止关系。

DeviceLost 使执行、状态查询、内存访问等 fallible 操作失败；身份、名称和不可变属性的读取仍然可用，便于诊断。DeviceProperties::launch_limits=None 表示不支持本版 raw launch 模型；算子仍可经 ReplayCommand 适配，不能猜测原生 block/grid 含义。

## 3. 执行引擎必须实现的规则

| 规则 | 下一阶段落实位置 | 不能省略的失败行为 |
| --- | --- | --- |
| ContextId 一致性与资源状态 | 所有资源入口、CommandEncoder | ForeignContext/ResourceClosed，预检零提交 |
| 同流线性化、graph+marker 原子提交 | 公共 submission gate | 并发调用不可按返回顺序定义执行顺序 |
| 不可变 event、completed_seq、资源复用 | Event/Stream 状态及驱动适配 | wait 不推进完成；回池不改变已有 wait |
| Region 关闭与最后 owner 销毁 | Region 生命周期及延迟销毁队列 | 不能仅依据 Arc 数量立即释放设备仍使用的资源 |
| 录制参与 stream、白名单、最终 join | 公共 recording 状态机 | 首次错误失效；所有退出路径清理 |
| 每图独立 bump 布局与池固定流 | Pool/Recording 协调 | 有未完成 launch 时录制 Busy；错流 launch 拒绝 |
| External 指纹和重复 key | Graph launch 预检 | Stale/InvalidArgument 零提交，不自动重新录制 |
| 软件回放保有命令 | 命令列表执行器 | 录制时不能执行 CPU 算子，不能保留栈借用 |
| 部分提交与私有保活 | graph/interop 提交事务 | Partial/Unknown → NeedsDrain，不自动重试 |
| sticky 错误 | context 健康状态 | DeviceLost，不能隐式恢复 |

实现时按 `runtime-architecture.md` 的验收补充加入 conformance。本轮只验证签名、dyn compatibility、线程边界、rustdoc 和编译；这些检查不证明异步语义已经实现。

## 4. 现有 hal_api 的接入约束

本轮不修改现有 DeviceContext/Stream/Event，也不让 `hal_api` 依赖一个尚无后端实现的 runtime。两套接口暂时并存；类型名称相同不代表可以互换。

后续迁移时：

- `DeviceContext` 组合 RuntimeDevice 与 Kernels，算子能力继续放 hal_api。
- Tensor/Workspace 增加 Region owner 与声明范围的桥接；现有 DevicePtr 只能在验证来源后转换。
- LaunchCtx 引用新 Stream，后端算子经 submit/CommandEncoder 提交。
- 库 prepared object 和 workspace 经 CommandResources 声明与保活。
- 现有 Executor 的 pre/post hooks 只观察 host 录制或 eager 提交，不成为 graph replay 的执行逻辑。

不能直接把旧默认 stream 或旧 GraphCapture 包装进新接口，就声称满足新语义。先完成一个 CPU 参考执行引擎与生命周期测试，再逐个接入 CUDA 库适配。

## 5. 已实现的公共绑定校验

`graph::validate_external_bindings(recorded, supplied)` 直接接收已录制指纹和拥有 Region 的 ExternalBinding 列表。`graph::validate_binding_fingerprints` 接收两组纯元数据快照，复用相同的检查规则；它不能把调用方手填的快照变成有效资源。

| 情况 | 结果 |
| --- | --- |
| 空集合匹配，或同一集合顺序不同 | 成功 |
| 任一侧出现重复 key | InvalidArgument |
| 缺少 key / 增加 key | Stale(Missing / Unexpected) |
| RegionId、ContextId、offset 或 len 改变 | Stale(StorageChanged) |
| 存储相同但 LayoutToken 改变 | Stale(LayoutChanged) |
| 不同 key 指向同一段存储 | 允许；别名访问同步是另一项责任 |

函数无执行副作用，所有错误的 SubmissionProgress 都是 None。先检查重复 key，再按录制顺序报告第一个缺失或变化的绑定，最后按输入顺序报告额外绑定。未读取 buffer 内容，因此每步更新 input ids/positions 的内容不会改变身份校验结果。

执行引擎在设备健康和 context 检查后、任何提交前调用此函数。完整的 context 检查可以提前返回 ForeignContext；这里的纯指纹比较只描述身份变化。映射状态、Region 生命周期、RecordingId、池固定 stream 与 NeedsDrain 状态仍需在提交门内校验。公共 GraphExec::launch 当前不自动调用此函数，避免在尚未实现健康检查和提交门时改变错误优先级。

当前算法接受无序切片、成功时不分配内存，时间复杂度 O(n²)。这是小规模集合的基础实现；大量权重绑定的执行引擎可在冷路径建立索引，后续优化必须保留相同的集合与错误语义。错误路径可为诊断分配字符串。

测试覆盖集合顺序、重复名称、名称增删/改名、各存储身份字段、布局、别名与错误提交进度。它们验证的是元数据规则，不是 graph 执行或异步生命周期。

## 6. 已实现的静态图内存布局规划

`graph::GraphMemoryPlanner::new(capacity, alignment_origin)` 为一次录制建立独立 bump 游标。`alloc(len, align)` 返回相对池 backing slice 的 ByteRange，不创建 Region、不挂载物理页、不生成 BufferSlice；成功时也不分配主机内存。

`alignment_origin` 是池起点用于对齐的坐标。指针后端传入实际设备起始地址；句柄式后端传入相对于已知满足请求对齐的 native buffer base 的偏移，并另行验证 base 的对齐保证。不能把不透明 handle 当作地址做算术。

例如池起点为 `0x1003`，请求 3 字节、8 字节对齐时，返回 offset 5：实际起点为 `0x1008`，消耗 5 字节 padding 加 3 字节数据。下一次请求会从已用范围之后继续规划，不覆盖本图的已有分配。

- 每张图创建自己的 planner，从 offset 0 开始。不同图可以得到重叠的范围，执行串行化仍由 GraphPool 保证。
- used 包含对齐 padding，也是该布局的峰值；共享池按各图 used 的最大值定容量。
- 长度必须为正，alignment 必须是非零 2 的幂；否则 InvalidArgument。
- 容量不足（包括对齐 padding）、offset/end 溢出返回 OutOfMemory。构造时起点加容量溢出返回 InvalidArgument。
- 失败不会推进 planner 游标，错误提交进度都是 None。planner 不处理 recording 状态；RecordingBackend 在规划或切片失败时仍必须按契约使整次录制失效，不能据此重试录制分配。
- 没有 free/reset；需要另一张图的布局就创建另一个 planner。

接入 GraphRecording 时，实现者先建立合法的 pool/recording 所有权，再用 planner 分配范围，调用 backing.subslice 得到视图，最后由公共 GraphRecording::alloc 附加 RecordingId。发生切片失败后即使 planner 已推进，录制也被丢弃，因此不能继续使用该布局。池占用、映射状态、底层地址保证与录制退出清理尚待执行引擎实现。

测试覆盖非对齐池起点、图间独立布局、池容量按最大峰值计算、恰好用满、padding 导致耗尽、非法请求、64 位溢出和失败游标保持。这些是静态布局测试，不验证真实设备分配或图执行。

## 7. 已实现的录制生命周期转换

`graph::RecordingLifecycle` 保存一次录制的阶段、首次操作错误与独立的清理错误。每个 recording session 使用同一份状态；参与 stream 和 RecordingBackend 的操作都必须经过它，不能各自保存互不相通的错误状态。

```mermaid
stateDiagram-v2
    [*] --> Recording
    Recording --> Invalidated: 操作失败 / invalidate
    Recording --> Ended: end 的 finalize 成功
    Recording --> Aborted: abort 清理成功
    Invalidated --> Aborted: end 或 abort 清理成功
    Recording --> Invalidated: end 的 finalize 失败
    Recording --> CleanupFailed: abort 清理失败
    Invalidated --> CleanupFailed: end 或 abort 清理失败
```

- `apply(operation, action)` 只在 Recording 时执行 action，成功保留阶段，失败保存原始 Error 并进入 Invalidated。后续 apply 返回零提交的 RecordingInvalidated，不调用 action。
- `invalidate(error)` 接收参与 stream 等其他入口检测到的失败。后续错误不会覆盖首次错误。
- `end(finalize, cleanup)` 在 Recording 时调用 finalize；成功进入 Ended，不调用 abort cleanup。若已经失效或 finalize 失败，执行 cleanup，并返回首次错误。
- `abort(cleanup)` 在 Recording/Invalidated 时执行 cleanup，返回清理结果；已有首次错误仍保留作诊断。
- 清理成功进入 Aborted；失败进入 CleanupFailed，并保留 cleanup_error。Ended/Aborted/CleanupFailed 都是终态，拒绝再次提交、end/abort 或 invalidate，不隐式重试清理。

状态机提供的是转换和回调控制，不包含原生资源。finalize 负责检查最终 join、生成 Graph，并在成功时释放参与 stream 与池的录制占用、转移保活资源。cleanup 负责 abort 所有参与者、失效 session 分配、恢复正常 stream 状态及释放占用。回调失败时，状态机不能验证哪些资源已经释放。

end 保留首次错误，即使清理又失败。实现者必须同时检查 cleanup_error；清理不可恢复时，在回调中将 context 标记 DeviceLost，不能因 end 返回了早先的 UnsupportedCapture/OOM 而遗漏设备失效。显式 abort 返回清理错误，便于调用方识别退出失败。

RecordingLifecycle 本身不拥有资源，因此 Drop 不执行 abort；资源 guard 的 Drop 仍须覆盖遗忘 end/abort 和 panic/unwind 的清理。在正常返回的 end/abort 中 cleanup 最多调用一次；若回调 panic，资源 guard 仍要依据自身资源状态完成未结束的清理，防止重复销毁已释放的资源。

元数据类型可以放在执行引擎的同步容器中，但不自行实现线程策略；创建它不会授予其他线程录制提交权限。公开 GraphRecording 仍为 !Send/!Sync，公开 RecordingState 只描述 guard 尚存时的 Recording/Invalidated 两个阶段；更完整的 RecordingPhase 用于实现侧结束与清理流程。

测试覆盖成功结束、首次错误保留、后续回调被拒绝、外部入口失效、最终 join 失败的清理、清理失败诊断、显式 abort、终态拒绝重复操作，以及原始 SubmissionProgress 的保留。这些测试不证明参与 stream 或原生资源已经清理。

## 8. 已实现的 GraphPool 录制与回放协调

`graph::GraphPoolCoordinator<Completion>` 为同一个池的所有 Graph/GraphExec 保存固定 launch stream、录制所有者、最新成功回放的完成边界和 NeedsDrain 标记。真实执行引擎通常使用 Event 作为 Completion；测试用可控 token，避免假装实现原生异步执行。

| 阶段 | launch | begin_recording | drain |
| --- | --- | --- | --- |
| Idle | 固定 stream 上允许 | 允许 | 允许 |
| Pending | 固定 stream 上继续排队 | 查询最新边界，完成才允许，否则 Busy | 成功后变 Idle，超时保持 Pending |
| Recording | Busy | Busy | IllegalDuringRecord |
| NeedsDrain | NeedsDrain | NeedsDrain，不查询旧边界 | 成功后变 Idle，失败保持 NeedsDrain |

Pending 表示完成尚未被观察，不声称设备仍在执行。连续回放只保留最新边界用于池可用性判断，因为固定同一 stream 且每张图的完成点覆盖所有汇合分支。先前每次 launch 的 module/命令/library owner 等仍需由执行引擎独立保活；不能丢掉旧边界就立即释放这些资源。

`submit_launch(stream, callback)` 在固定流与池阶段检查后，执行完整的“提交图 + marker + 保活登记”事务。callback 返回有效完成 token。零提交错误保持原有 Pending/Idle；Partial/Unknown 错误保持旧边界但进入 NeedsDrain。旧边界即使已经完成，也不能证明后一次失败提交的工作已结束。回调或 token clone 在提交后 panic 也保守留下 NeedsDrain，执行引擎须在 unwind 中保留可能仍被使用的资源。

`begin_recording(id, poll)` 先检查 context 与占用；存在最新边界时最多 poll 一次。poll 返回 false 则 Busy，错误原样返回并保留边界，true 才消除边界并登记 recording id。错误不会授予录制所有权。录制退出必须在所有参与 stream 和资源已成功完成清理后，再调用 `release_recording(id)`；错误的 session 或 context 不能释放占用。清理失败不释放 pool claim；后端在不可恢复时标记 DeviceLost。

`drain(callback)` 调用覆盖整个 context 已接受工作的等待与清理，成功才消除旧边界和 NeedsDrain。调用方必须排除整个 context 的并发新提交，不仅是该池；超时不取消工作、不清除不确定状态。普通 Pending 的 drain 超时也不会凭空把正常队列变成 NeedsDrain。

本类型自身不持锁、不查真实设备，也不拥有 backing Region。所有方法必须在实现者统一的 pool/stream gate 下串行化；回调不能重入已持有的提交门。设备健康检查优先于本 helper，跨池重叠、eager 共用空间和外部 stream 消费输出仍由上层同步或独立校验解决。

测试覆盖固定流、跨 context、正常多次排队、只按最新边界判断录制、录制占用及退出、查询失败、零提交与不确定提交、drain 超时/成功、回调 unwind 和旧边界 owner 保留，并组合 RecordingLifecycle 验证清理成功才释放池。公开 GraphPool/GraphExec/GraphRecording 句柄尚未自动使用这些协调逻辑。

## 9. 已实现的录制依赖与最终汇合检查

`graph::RecordingDependencies::new(recording, root)` 为一次录制创建 runtime 可见的依赖 DAG。初始只有 root；`append(stream)` 为已参与的 stream 追加命令或 marker，返回不可变的 RecordingPoint；`wait(stream, &point)` 添加源位置与目标流先前末尾两条依赖，尚未参与的空闲流因此加入。未知流不能直接 append。参与者按加入顺序保存，供实现者清理时枚举；这个列表本身不会恢复原生 stream。

RecordingPoint 是实现侧记录的逻辑位置，包含私有节点身份。两个来自同一 stream 的 recorded event 必须保存各自的 point，不能只存 EventPosition 中的 recording/stream。公开 EventPosition 的签名不变，后端 Event 实现私下保留 point；point 不拥有实际 Event、命令或原生资源。它不能由调用方手填，另一个 DAG 的 point 即使具有相同 RecordingId 也被拒绝。

`validate_final_join()` 从 root 的当前末尾逆向遍历，检查每个参与流的最新末尾都在其祖先中，否则返回零提交的 UnjoinedStream。检查支持经第三条流的间接汇合，也接受同流等待与重复等待；所有依赖都指向已存在的节点，不会形成环。

例如，下面的 R2 已等待 A1，但 A 随后又追加 A2：

```mermaid
flowchart LR
    R1["root：R1 / fork"] --> R2["root：R2 / wait A1"]
    R1 --> A1["辅助流：A1 / recorded event"]
    A1 --> R2
    A1 --> A2["辅助流：A2 / 新工作"]
    R2 --> R3["root：R3 / wait A2"]
    A2 --> R3
```

结束在 R2 时，A 的最终节点 A2 无法到达 R2，因此失败；结束在 R3 才成功。再次等待 A1 的 clone 仍只覆盖 A1，不能代替 wait A2。反过来，若 A 的最终节点先汇合到 B，B 再汇合到 root，就不需要 root 单独等待 A。

执行引擎接入时，所有被接受的录制命令、marker 和 wait 都必须同步更新这份 DAG；native capture 的依赖与软件命令列表也必须与它一致。先检查设备健康、session 生命周期、创建线程及目标 stream 的归属，再添加节点；闲置目标流的原生加入与 context 中的登记需要在同一录制 gate 下协调。录制操作返回错误时通过 RecordingLifecycle::apply/invalidate 保留首次错误；这些纯元数据方法的拒绝不自行改变生命周期。

最终检查放在 RecordingLifecycle::end 的 finalize 回调中，成功后再构建 Graph 和释放录制占用；UnjoinedStream 触发整次录制的 abort 清理，不允许通过重新调用 end 来补救。end/abort 后丢弃 tracker；旧 point 留存不代表 session 仍有效。创建新 tracker 不会复活旧 point。

本轮没有接入公共 Stream::record/wait 或 GraphRecording::end，也没有验证原生库内部节点、内存访问冲突或真实设备完成。测试覆盖直接/间接汇合、独立分支、join 后追加、旧事件重复等待、同流等待、跨 context/session/DAG 拒绝、与生命周期清理的组合，以及长链的非递归遍历。

## 10. 已实现的录制访问白名单检查

`graph::RecordingAddressSpace` 保存一次录制允许访问的 GraphOwned 分配及 External 声明。`RecordingRange` 是 RegionId、region-relative ByteRange 与可选 RecordingId 的纯元数据快照，`from_buffer(&BufferSlice)` 从真实切片提取它；手填快照用于元数据测试，不构成合法资源或可提交凭据。

`new(recording, backing)` 要求 backing 与 session 同 context、长度为正、末尾无溢出且不携带图分配标签。`register_allocation(range)` 要求分配携带本次 RecordingId，完整落在同 Region 的 pool backing 内，并且不与已登记分配重叠，符合独立 bump 布局。注意 planner 返回 pool-relative offset，而本类型使用 region-relative offset：实现者必须加上 backing 在 Region 内的 offset，不能直接登记 planner 的相对坐标。公共 GraphRecording::alloc 在 backend 返回后附加标签；RecordingBackend 在登记时已知 session id，应构造正确的 tagged 快照。

`declare_external(key, range)` 要求唯一 key 和普通、无 recording 标签的范围。不同 key 的 External 可以重叠；调用方负责冲突顺序。GraphOwned 切片即使来自本次录制，也不能声明为 External。登记失败不扩展白名单，也不消耗 key；但执行引擎仍需按录制错误规则使 session 失效。

`validate(range)` / `validate_buffer(&BufferSlice)` 检查完整范围，所有错误均为零提交：

| 访问来源 | 授权条件 |
| --- | --- |
| 本次 RecordingId 的切片 | 同 Region，完整包含于一次已登记图分配 |
| 其他 RecordingId 的切片 | UnboundAddress，不能借用本次图或 External 的许可 |
| 普通无标签切片 | 同 Region，完整包含于一个已声明 External 范围 |
| 跨 context / offset + len 溢出 | ForeignContext / InvalidArgument |

例如，External 声明是 Region R 的 `[100, 200)`：访问 `[120, 180)` 允许，访问 `[180, 220)` 拒绝，虽然后者的起始位置在声明内。第一版不把多个声明拼成更大的授权范围；`[100, 150)` 与 `[150, 200)` 不能共同授权一次 `[120, 180)` 访问，需要显式声明完整父范围。这也防止一个访问跨越两个独立的图分配。

零长度切片仍按身份和来源检查，允许处于已授权范围的末尾，不因“没有字节”允许任意 Region。零长度 External 可以声明，但只授权同位置的零长度访问；图 alloc 仍要求正长度。NullPointer 是显式无 buffer 访问的参数，不进入这项检查。

执行引擎需要在记录/原生提交任何命令前，对 copy/fill、KernelArg::Buffer、CommandResources.accesses 中所有直接及间接目标执行检查；空指针与 scalar 使用各自的参数类别。用 RecordingLifecycle::apply/invalidate 保留首次校验错误，随后 end/abort 清理；不能在校验失败后继续编码。实际 ExternalBinding/BufferSlice owner、layout 指纹及 prepared state 由录制实现另行保活，本 helper 不保留它们。

这项检查不查询 RegionState 或映射，也不解析 kernel 实际访问、显存指针表或 AccessMode 冲突。普通 Region::slice 不携带图身份；调用方仍可构造 pool backing 的原始别名，执行引擎和调用方必须遵守已有 unsafe 的池别名与同步契约。标签匹配不证明 session 仍有效，end/abort 后应丢弃此元数据。

测试覆盖完整范围、非零 backing offset、登记边界/重叠、重复 key、不合并相邻声明、空范围、算术极值、RegionId 更换、跨 context/session、GraphOwned 冒充 External，以及校验失败触发生命周期清理。公共 Stream 与 RecordingBackend 尚未自动使用这些检查。
