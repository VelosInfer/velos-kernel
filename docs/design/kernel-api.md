# Velos Kernel 抽象层设计

状态：**草案，待评审**
版本：v0.0.1
适用范围：`hal_api` crate（纯接口，不含任何实现）

---

## 1. 这一层要解决什么

推理服务里有两类代码，它们的变更节奏完全不同：

- **engine**：请求批处理、调度、KV cache 策略、模型结构、采样策略。随业务和算法演进，改动频繁。
- **kernel**：每种硬件各写一遍的算子、内存管理、流同步。随硬件供应商演进，改动昂贵。

`hal_api` 就是这两者之间的那一条线。它的唯一职责是：**让 engine 完整表达一次前向计算，而全程不出现任何厂商 API 的名字**。

```
        engine：批处理 / 调度 / KV cache 策略 / 模型图 / 采样
 ─────────────────────────────────────────────────────────────  hal_api（本 crate）
        backend：CPU 参考实现 / CUDA / ROCm / Metal / NPU ...
```

依赖方向是单向的：backend 依赖本 crate，engine 依赖本 crate，engine 与 backend 之间**没有编译期依赖**。engine 只在启动时按名字或按优先级拿到一个 `dyn KernelBackend`。

### 目标

1. engine 侧代码零硬件感知：不出现 `#[cfg(feature = "cuda")]`，不出现 device kind 的 match。
2. 新增一种硬件 = 新增一个 crate + 一次注册调用，不改 engine，不改本 crate。
3. 抽象不牺牲性能：不引入额外的内存拷贝、不引入额外的同步点、不阻止厂商的融合算子被用上。
4. 能力差异**显式**：engine 在启动时就知道后端缺什么，而不是在第一次前向时踩到。

### 非目标（明确不做）

| 不做 | 理由 |
| --- | --- |
| 自动微分 / 训练 | 推理服务用不到，会污染整个张量抽象 |
| 计算图 IR / 图优化 / 算子编译 | 这是 kernel 之上或之下的独立层；本层只做**派发** |
| 张量容器（owned Tensor 类型） | 内存归 engine 管，见 §3.2 |
| 内存池 / arena / KV block 分配器 | 是策略，归 engine，见 §3.2 |
| 模型加载、权重格式解析、tokenizer | 归 engine |
| 批处理与调度策略 | 归 engine |
| 分布式编排（集合通信的**策略**） | 本层只提供集合通信**原语** |

---

## 2. 分层与句柄链

```
Registry                 进程级：这台机器上有哪些后端可用
  └─ KernelBackend       一个厂商 runtime：它能驱动哪些设备
       └─ DeviceContext  一张卡：持有 allocator / stream / kernels
            └─ Kernels   算子面：engine 真正调用的东西
```

刻意分成三层而不是两层，是为了**张量并行**：一个 `KernelBackend` 可以交出 N 个互相独立的 `DeviceContext`，各自有独立的 stream 和 allocator，engine 用 N 个 worker 线程驱动它们，之间没有共享可变状态。如果把 device 状态塞进 backend，多卡就必然要在 backend 内部加锁。

`DeviceContext` 是 engine 平时传递的那个对象。它之上再无厂商概念。

---

## 3. 关键设计决策

每条都是取舍，评审时请重点看这一节。

### 3.1 用 trait object 动态派发，不用泛型 backend

```rust
// 采用
fn forward(ctx: &dyn DeviceContext) { ... }

// 不采用
fn forward<B: Backend>(ctx: &B::Context) { ... }
```

泛型方案（burn 风格）是零开销的，但代价是 backend 类型参数会病毒式传染到 engine 的每一个结构体和函数签名上，并且要求编译期就确定后端集合。

选动态派发的理由：一次 kernel launch 的量级是微秒，vtable 间接调用是纳秒，**开销比噪声还小**；换来的是运行时选择后端、同进程混用多种后端（比如 GPU 计算 + CPU 采样）、以及后端可以做成独立编译单元。

`Kernels` 是一个聚合 trait（见 §4.7），engine 全程持有 `&dyn Kernels`。

### 3.2 内存归 engine，本层只给裸 allocator

`DeviceAllocator` 只有 `allocate` / `deallocate`，返回的 `Allocation` 是纯数据、**没有 `Drop`**。

池化、arena、碎片整理、KV block 的分配与驱逐，全部在 engine。理由有三条：

1. 这些是**策略**，需要按部署形态调参，也需要被 engine 观测（显存水位是准入控制的输入）。
2. 每个后端各写一遍池化，必然实现分歧、行为不一致。
3. engine 的 KV cache 本来就需要按 block 精确掌控物理页，后端再套一层池化只会打架。

`Allocation` 不带 `Drop` 是有意的：释放时机由 engine 的池决定，隐式释放会与之冲突。代价是泄漏一个 `Allocation` 就泄漏显存——这个代价换来了确定性。

### 3.3 没有张量容器，只有借用视图

本层没有 owned 的 `Tensor` 类型。算子接收的是 `TensorRef<'a>` / `TensorMut<'a>`，本质就是 `(指针, dtype, shape, layout, device)`。

这样做的收益：engine 可以把自己的任意内存（arena 的一段、KV cache 的若干 block、pinned 的 staging buffer）直接描述给 kernel，不需要转换、不需要拷贝、不需要引用计数。同一块显存可以同时被描述成多个不同 shape 的视图，这是 paged attention 和 tensor 并行切分都要用到的。

代价：构造视图是 `unsafe` 的（见 `tensor.rs` 里的不变量清单），生命周期只能表达"分配器还活着"，**表达不了"异步任务还没跑完"**。后者由 §3.4 的契约兜住。

### 3.4 异步契约：所有算子只入队，不执行

所有算子都是"提交即返回"。返回 `Ok(())` 表示**已接受**，不表示**已完成**。由此推出三条规则，写在 `stream.rs` 的模块文档里：

1. 操作数必须活到入队的工作真正完成为止。借用检查器管不了这件事，engine 必须自己管——通常是把 buffer 复用绑到一个 `Event` 上。
2. 设备侧错误（非法地址、数值陷阱）在下一次 `synchronize` 或下一次入队时才浮现。**参数校验错误仍然立即返回**，这条区分很重要：前者是异步的，后者必须是同步的，否则 engine 无法定位是哪次调用传错了。
3. 同一 stream 内按提交顺序执行；不同 stream 之间无序，需要 `Event` 显式串联。

`Stream::synchronize_timeout` 是刻意加的：线上服务必须能发现"卡死的设备"，而不是让一个 worker 永久阻塞。

### 3.5 workspace 显式传入，不在算子内部分配

需要临时空间的算子（split-K GEMM、attention 的分块中间结果、排序缓冲）**不自己分配**。它们通过 `LaunchCtx::workspace` 拿到一块借用的 scratch，不够就返回 `WorkspaceTooSmall`；同时提供 `*_workspace_size()` 查询。

理由：推理服务的显存预算必须是启动时能算出来的静态值。如果算子内部隐式分配，峰值显存就取决于"运行时挑中了哪个 kernel 变体"，既不可预测也不可复现。

**新算子落地清单：按 scratch / 预计算需求选档，不要各搞一套接口。**

| 档 | 何时 | 在基础上加的方法 |
|---|---|---|
| 1 无 scratch、无预计算 | rms_norm、rope、elementwise | — |
| 2 需 scratch、无预计算 | split-K GEMM、topk | `<op>_workspace_size(shape)` |
| 3 有可复用的主机预计算 | paged attention | `prepare_<op>[_workspace_size]` + `<op>(prepared)` |

三条不变量把"不同档"约束成"同一套词汇"：所有算子最后一个参数都是 `&LaunchCtx`（§3.6）；命名前缀固定（`_workspace_size` 查询、`prepare_` 预计算），看方法集就能判断档位；宽签名（>5 操作数，如 attention、sampling）把操作数收进一个 args/shape struct（见 frontend 的 growth rule）。**不要给低档算子硬套高档的空 `prepare`**——那是空仪式；曾经统一的 `plan_*` + `OpPlan` 句柄机制正是因此被移除（见开放问题）。

### 3.6 每个算子都收 `LaunchCtx`，不是裸 `&dyn Stream`

```rust
pub struct LaunchCtx<'a> {
    pub stream: &'a dyn Stream,
    pub workspace: Workspace<'a>,
}
```

传一个 context 结构体而不是裸 stream，是为了以后往里加东西（profiling scope、确定性模式开关、graph capture 提示）时，**不用去改本 crate 里每一个算子的签名**。这类改动在算子数量到几十个之后代价很高。

### 3.7 能力协商：启动时问清楚，不靠试错

`DeviceContext::capabilities()` 返回一次性查询、由 engine 缓存的 `Capabilities`。engine 根据它**特化执行计划**，而不是发一次 launch 看会不会失败。

后端必须如实上报：谎报一个能力，会把一个"启动期配置错误"变成"推理中途失败"。

能力粒度是**按算子组**而不是按单个算子（见 §5）。原因很实际：只实现了半个组的后端在工程上是不可用的；而逐算子的能力矩阵大到没人会维护到真。

对应地，`KernelError::Unsupported` 在正常运行中**不应该出现**——它出现就意味着能力上报和实现对不上，是后端的 bug。

### 3.8 算子粒度：粗粒度 + 少量融合，不做表达式融合

本层的算子是"算子级"的（`rms_norm`、`paged_attention`），不是"表达式级"的（elementwise 图 + 自动融合）。

理由：厂商的价值恰恰在于他们手写/自动调优的**融合大算子**（flash attention、fused MoE、量化 GEMM epilogue）。抽象层如果拆得太细，这些库根本用不上，性能会掉一个数量级。

只保留少量确实值得的融合，判据是"不融合就要多读写一遍最宽的张量"：

- 残差 add（`axpby`）
- gated linear unit（SwiGLU 的 `act(gate) * up`）
- GEMM epilogue（bias / 激活 / gate）
- `fused_add_rms_norm`（残差 + 归一化）

**任意融合明确不做。** 需要更激进的融合，属于另开一层编译器的范畴。

### 3.9 量化不是一种 dtype

`DType` 里只有字节对齐的类型。int4 / nf4 / mxfp4 这类亚字节格式**不出现在 `DType` 里**，只能通过 `QuantizedTensorRef` 访问：

```rust
pub struct QuantizedTensorRef<'a> {
    pub packed: TensorRef<'a>,
    pub scales: TensorRef<'a>,
    pub zero_points: Option<TensorRef<'a>>,
    pub group_bias: Option<TensorRef<'a>>,
    pub scheme: QuantScheme,
    pub pack: PackFormat,
    pub logical_shape: Shape,
}
```

因为一个量化张量**离开它的 scale / zero point 就没有意义**。做成 `DType::Int4` 会让调用方能构造出无法解释的张量。

`PackFormat` 是单独一个字段而不是揉进 `QuantScheme`：两个后端可以都声称支持 `Int4 { PerGroup { 128 } }`，却在位交织方式上不兼容。把这个分歧显式化，engine 才能在加载权重时就选对格式，而不是静默算出垃圾结果。

同理，block scale 的**物理摆放**（`ScaleLayout`）也是操作数契约的一部分，而不是能从 shape 或 arch 猜出来的东西：FP8 SM90 路径要求逐 token 激活 scale（`sfa`，`rows == 1`）是 MN-major、TMA 对齐的，而 `128×128` 权重 scale（`sfb`）是 row-major。因此后端不是只上报 `QuantScheme`，而是上报 `QuantSchemeSupport { scheme, scale_layout }`——每个接受的格式都**绑定**它要读的 scale 布局，两者无法各走各的：

```rust
pub struct QuantSchemeSupport {
    pub scheme: QuantScheme,
    pub scale_layout: ScaleLayout,
}
```

engine 据此**产**出后端量化 GEMM 会读的那种摆放，而不是把布局约定硬编码在自己那侧。（CPU 参考后端严格镜像了 SM90 的操作数契约，所以两个后端上报的布局一致，engine 产一份即可。）

### 3.10 布局：默认 row-major contiguous，strided 是可选能力

`Layout::Contiguous` 是唯一强制所有后端支持的布局。`Layout::Strided` 由 `Capabilities::strided_operands` 声明。

不需要搬数据的视图变换——contiguous 张量的 reshape、slice、squeeze、broadcast expand——**不是算子**，是 engine 对 `TensorDesc` 做的纯描述符运算，不经过后端。

`LayoutRequirement` 让后端声明"这个算子组要求操作数连续"，engine 就只在真正需要的地方插入一次 `contiguous` 拷贝，而不是到处防御性拷贝。

### 3.11 shape 是定容值类型，launch 路径不分配

```rust
pub const MAX_RANK: usize = 8;
pub struct Shape { pub rank: u8, pub dims: [usize; MAX_RANK] }
```

Transformer 推理最高用到 rank 5（paged KV cache）。用 `Vec<usize>` 会让每次描述一个张量都堆分配一次，而 decode 阶段每步有几百次 launch，这个开销是可测量的。

### 3.12 错误模型：不 panic 跨界，错误带上下文

后端不允许 panic 或 unwind 穿过本层边界。`KernelError` 的每个变体都带 `op: &'static str`（逻辑算子名），这样 engine 可以记录和路由失败，而不需要知道是哪个后端产生的。

`DeviceLost` 单独一个变体：它表示整个 context 必须拆掉重建，engine 对它的处理和"这次请求失败了"完全不同。

### 3.13 后端注册：插件式，不硬编码

`BackendPlugin` 把"探测可用性"和"实例化"分开：

- `is_available()` 必须便宜、不 panic、**不能把驱动初始化留下来**——它会在每台机器上对每个已注册插件调用一次。仅仅编译进了 CUDA 后端，不应该导致在无 GPU 的机器上初始化 CUDA。
- `instantiate()` 只在 `is_available()` 为真时调用。
- `priority()` 决定 `select_best()` 的选择顺序，CPU 参考后端排最低，天然成为 fallback。

注册表本身不碰厂商 API，所以具体实现就放在本 crate 里，并且**只有一个实现、一个进程单例** `Registry::global()`——注册是启动期动作，没有天然的持有者，套一层 trait 再留出"换个注册表实现"的口子属于没有需求的抽象。它落在 `frontend/registry.rs`（`RwLock<Vec<Arc<dyn BackendPlugin>>>`，同名注册原地替换）而不是 `backend.rs`：后者只放后端必须实现的 trait，而"选哪个后端"是调用方的动作，和 `Executor` 同属调用方一侧。插件代码一律在锁外调用，插件里再回查注册表也不会死锁。

"不能把驱动初始化留下来"这条约束决定了 CUDA 插件的探测方式：不能调 `cuInit`，于是退化成驱动**存在性**探测——Linux 上查 `/dev/nvidiactl`（内核模块已加载）与 `/dev/nvidia0`（本 namespace 至少暴露了一张卡，容器只分到 0 张卡时这条才判得对）；feature 关闭时直接返回 `false`；其他平台没有同等便宜的探测，交由 `devices()` / `open()` 定论。

### 3.14 graph capture 从第一天就在抽象里

decode 阶段每步都发出相同的几百次 launch，提交开销占单步耗时的可观比例。把这个序列录一次然后重放，能把它压成一次提交。

这件事**必须在抽象层第一版就留好位置**：它对 engine 有反向要求（batch 要 padding 到桶大小、操作数地址要跨重放稳定），事后再加会推翻 engine 的内存复用逻辑。所以 `GraphCapture` / `ExecutableGraph` 现在就定义，由 `FeatureSet::graph_capture` 声明是否可用。

### 3.15 虚拟内存：把"地址"和"物理页"拆开

`DeviceAllocator::allocate` 里地址由驱动挑、大小一次定终身。KV cache 想长大只有两条路：一开始就按最坏情况占满物理显存，或者重新分配再搬数据——后者会改变张量地址，把已经录好的 graph 全部作废。

`VirtualMemory`（`memory.rs`）把两件事拆开：`reserve` 只占地址空间（不花显存，可以远超显存总量），`allocate_physical` + `map` 按需往里填页。**张量地址从此不动**，graph 保持有效，物理占用随负载增长。这不是多加一个 `MemoryKind` 能表达的，因为它反转了"谁决定地址"。

`map` 顺带把 `cuMemSetAccess` 一起做了：只映射不授权的页在 launch 时才炸成非法地址，分两步只是给调用方留了个必踩的坑。所有改映射的方法都是 `unsafe`——驱动不会拦你 unmap 掉正在被 in-flight kernel 读的页。

粒度由 `granularity()` 报，取驱动的 **MINIMUM** 而非 RECOMMENDED：这个值是契约（"所有 size 和 offset 都必须是它的整数倍"），报大了会禁掉驱动本来接受的映射。

### 3.16 计算单元切分：prefill 与 decode 共存

`StreamPriority` 解决不了共存问题。优先级影响的是**派发顺序**，它不会把已经占满全部 SM、还要跑几毫秒的 prefill GEMM 赶下来，所以同卡的 decode 步延迟仍然跟着 prefill 抖。

`ComputePartition`（`stream.rs`）把这件事变成硬保证：`split_off` 切出互不相交的分区，各自 `create_stream`，两边拿到的是不同的硬件，尾延迟解耦——代价是谁都不能再爆发式吃满整卡。这层只提供切分，"哪个分区跑 prefill"是 engine 的策略。

命名刻意不叫 green context：NVIDIA 是 green context，HIP 是 CU mask，Level Zero 是 sub-device，三者做的是同一件事（把 stream 限制在一组计算单元上），所以接口命名的是**效果**而不是任一厂商的叫法。

`ComputePartition::compute_units()` 报的是**下界**（申请值），驱动可能向上取整到它的 SM 粒度。取下界是安全方向：grid 开小了只是浪费，开大了会踩驱动约束。递归切分时误差只会**向下累积**，方向仍然安全。

切分只有**一个 trait、一个原语**。`DeviceContext::root_partition()` 交出的就是"整卡这个分区"，再往下全靠 `split_off(units) -> (切出的, 余下的)` 递归——20/30/50 就是切两刀。根不是特殊类型，所以取整、算 grid、再切在任何深度写法都一样。

这里删过两样东西，理由记下来免得被加回去：

- **"切成 N 个相等分区"的 `split`**（对应驱动 `cuDevSmResourceSplitByCount` 的 `minCount` 语义，份数由驱动定）。并置的两个负载很少配得上相等份额，常见形态是"延迟敏感的拿一小片、吞吐导向的拿其余全部"，等分写不出这个比例；而 `split_off` 切两次就覆盖了等分。
- **`ComputePartitioning` trait**。合并 `split_off` 到分区上之后它成了 `ComputePartition` 的真子集，而且 `min_partition_units()` 只挂在根上是个实际缺陷：调用方必须把申请值向下取整到粒度才不会超预算，从嵌套分区出发却拿不到那个数。粒度是设备属性、每层都一样，所以搬到 `ComputePartition` 上，两个 trait 随之合一。

实现上非对称切分靠的是把驱动的 `remaining` 出参接出来，递归靠的是把每个分区自己的 `CUdevResource` 存下来（否则要走 `cuGreenCtxGetDevResource` 再读回）。根分区**不建 green context**——它拥有全部 SM，没有要约束的东西，`create_stream()` 直接给普通 stream。

一条 stream 属于且只属于一个分区，绑定在创建时定死；同一个分区可以开多条 stream。"让一条 stream 覆盖多个分区"这个诉求在驱动层的正确表达是先构造一个更大的分区（`cuDevResourceGenerateDesc` 接受资源**数组**），当前实现把长度硬编码成 1，暂不支持——递归切分能覆盖大部分同类需求，所以没有优先做。

---

## 4. 接口说明

以下是本步已落地的声明。全部只有签名，**没有任何实现**。

### 4.1 `error` —— 跨界错误

```rust
pub type Result<T, E = KernelError> = core::result::Result<T, E>;

pub enum KernelError {
    Unsupported        { op, backend },            // 整个算子没实现
    UnsupportedConfig  { op, detail },             // 算子在，但这组 dtype/layout/shape 不支持
    InvalidArgument    { op, detail },
    ShapeMismatch      { op, expected, actual },
    DTypeMismatch      { op, expected, actual },
    DeviceMismatch     { op, expected, actual },   // 操作数不在本 context 的设备上
    OutOfMemory        { device, requested, available },
    WorkspaceTooSmall  { op, required, provided },
    DeviceUnavailable(DeviceId),
    BackendUnavailable(String),
    ForeignHandle      { op, backend },            // stream/event 来自别的后端
    Driver             { op, code, message },      // 厂商库返回的错误
    Timeout            { op, millis },
    DeviceLost         { device, detail },         // context 必须重建
    Internal(String),                              // 后端 bug，调用方无法处理
}
```

`Unsupported` 与 `UnsupportedConfig` 分开：前者应该被能力查询提前排除，出现即 bug；后者是正常的、engine 需要处理的回退分支。

### 4.2 `dtype` —— 元素类型

```rust
pub enum DType { F64, F32, Tf32, F16, Bf16, F8E4M3, F8E5M2,
                 I64, I32, I16, I8, U64, U32, U16, U8, Bool }

pub enum DTypeClass { Float, SignedInt, UnsignedInt, Bool }

pub enum AccumDType { Same, F32, F64, I32 }
```

`AccumDType` 是**请求**而非提示：后端做不到就返回 `UnsupportedConfig`，绝不允许静默降精度累加。数值行为不能在 engine 背后发生变化，否则线上精度回归无法定位。

### 4.3 `shape` —— 形状与布局

```rust
pub const MAX_RANK: usize = 8;

pub struct Shape   { pub rank: u8, pub dims: [usize; MAX_RANK] }
pub struct Strides { pub rank: u8, pub strides: [isize; MAX_RANK] }

pub enum Layout { Contiguous, Strided(Strides) }

pub enum LayoutRequirement { Any, Contiguous, InnermostContiguous }

pub struct DimRange { pub start: usize, pub end: usize }
```

`Strides` 以**元素**为单位而不是字节，这样同一份 strides 对任何 dtype 都适用。签名为 `isize` 以允许反向视图，但绝大多数算子会拒绝负 stride。

### 4.4 `tensor` —— 设备内存视图

```rust
pub struct DevicePtr { pub base: u64, pub byte_offset: usize }

pub struct TensorDesc { pub dtype: DType, pub shape: Shape, pub layout: Layout }

pub struct TensorRef<'a> { pub ptr, pub desc, pub device, pub lifetime: PhantomData<&'a u8> }
pub struct TensorMut<'a> { pub ptr, pub desc, pub device, pub lifetime: PhantomData<&'a mut u8> }
```

`DevicePtr` 拆成 `base + byte_offset` 是为了同时容纳两类后端：

- **指针可寻址**的（CPU / CUDA / ROCm / 统一内存）：`base` 放虚拟地址。
- **句柄式**的（Metal / Vulkan / OpenCL / 部分 NPU runtime），指针算术无意义：`base` 放不透明 buffer id，切片只改 `byte_offset`。

调用方必须把 `base` 当作不透明值，只允许调整 `byte_offset`。如果只用裸指针，句柄式后端就得在内部维护一张"地址 → buffer"的映射表，那是纯粹的浪费。

`TensorMut` 刻意**不实现 `Copy`**，这样把同一个输出同时传给两个操作数至少在调用点是可见的。

视图的不变量（内存活着、驻留在 `device` 上、layout 描述的索引都在分配范围内、`'a` 期间无人写入）写在 `tensor.rs` 里；构造视图因此是 `unsafe` 的，构造函数和校验器与第一个后端实现一起落地。

### 4.5 `memory` —— 裸分配

```rust
pub enum MemoryKind { Device, HostPinned, HostPageable, Unified }

pub struct Allocation { pub ptr, pub size, pub align, pub kind, pub device }
pub struct MemoryInfo { pub available: u64, pub total: u64, pub allocated_by_us: u64 }
pub struct Workspace<'a> { pub ptr: DevicePtr, pub size: usize, pub lifetime }

pub trait DeviceAllocator: Send + Sync {
    fn device(&self) -> DeviceId;
    fn allocate(&self, size: usize, align: usize, kind: MemoryKind) -> Result<Allocation>;
    unsafe fn deallocate(&self, alloc: Allocation) -> Result<()>;
    fn preferred_alignment(&self) -> usize;
    fn allocation_granularity(&self, kind: MemoryKind) -> usize;
    fn memory_info(&self) -> Result<MemoryInfo>;
}

// §3.15 —— 可选，由 FeatureSet::virtual_memory 声明
pub struct VirtualRange  { pub ptr: DevicePtr, pub size: usize, pub device: DeviceId }
pub struct PhysicalBlock { pub handle: u64,    pub size: usize, pub device: DeviceId }

pub trait VirtualMemory: Send + Sync {
    fn device(&self) -> DeviceId;
    fn granularity(&self) -> usize;                       // MINIMUM，不是 RECOMMENDED
    fn reserve(&self, size: usize, align: usize) -> Result<VirtualRange>;
    unsafe fn release(&self, range: VirtualRange) -> Result<()>;
    fn allocate_physical(&self, size: usize) -> Result<PhysicalBlock>;
    unsafe fn free_physical(&self, block: PhysicalBlock) -> Result<()>;
    unsafe fn map(&self, range: VirtualRange, offset: usize, block: PhysicalBlock) -> Result<()>;
    unsafe fn unmap(&self, range: VirtualRange, offset: usize, size: usize) -> Result<()>;
}
```

`allocation_granularity` 暴露出来，是为了 engine 的池能对齐到同一个粒度，避免内部碎片。

### 4.6 `stream` —— 异步执行

```rust
pub enum StreamPriority { Low, Normal, High }

pub trait Stream: Send + Sync {
    fn device(&self) -> DeviceId;
    fn priority(&self) -> StreamPriority;
    fn synchronize(&self) -> Result<()>;
    fn synchronize_timeout(&self, timeout: Duration) -> Result<()>;
    fn is_complete(&self) -> Result<bool>;
    fn record_event(&self) -> Result<Box<dyn Event>>;
    fn wait_event(&self, event: &dyn Event) -> Result<()>;
    fn enqueue_host_callback(&self, cb: Box<dyn FnOnce() + Send + 'static>) -> Result<()>;
    // 流序主机↔设备拷贝：两端都是 DevicePtr，主机侧应为 HostPinned
    fn copy_h2d(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()>;
    fn copy_d2h(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()>;
    // 流序设备内拷贝：两端都是本流设备上的 DevicePtr，无需 pinned，不得重叠
    fn copy_d2d(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()>;
    fn as_any(&self) -> &dyn Any;
}

pub trait Event: Send + Sync {
    fn device(&self) -> DeviceId;
    fn synchronize(&self) -> Result<()>;
    fn is_complete(&self) -> Result<bool>;
    fn elapsed_since(&self, start: &dyn Event) -> Result<Duration>;
    fn as_any(&self) -> &dyn Any;
}

pub trait GraphCapture: Send + Sync {
    fn begin_capture(&self, stream: &dyn Stream) -> Result<()>;
    fn end_capture(&self, stream: &dyn Stream) -> Result<Box<dyn ExecutableGraph>>;
    fn abort_capture(&self, stream: &dyn Stream) -> Result<()>;
}

pub trait ExecutableGraph: Send + Sync {
    fn launch(&self, stream: &dyn Stream) -> Result<()>;
    fn node_count(&self) -> usize;
    fn as_any(&self) -> &dyn Any;
}

// §3.16 —— 可选，由 FeatureSet::compute_partitioning 声明
// 只有一个 trait：整卡就是根分区，根不是特殊类型
pub trait ComputePartition: Send + Sync {
    fn device(&self) -> DeviceId;
    fn compute_units(&self) -> u32;         // 下界：驱动可能向上取整
    fn min_partition_units(&self) -> u32;   // 设备粒度，每层都一样，所以每层都能拿到
    fn create_stream(&self, priority: StreamPriority) -> Result<Arc<dyn Stream>>;
    // 唯一的切分原语，可递归：(切出的, 余下的)
    fn split_off(&self, units: u32)
        -> Result<(Arc<dyn ComputePartition>, Arc<dyn ComputePartition>)>;
    fn as_any(&self) -> &dyn Any;
}
```

几点说明：

- `record_event` 返回新句柄而不是填充调用方给的对象：event 的分配方式各后端差别很大（很多会池化），交给后端决定。
- `wait_event` 收到别的后端产的 event 时返回 `ForeignHandle`，实现上靠 `as_any` 向下转型。
- `enqueue_host_callback` 的回调跑在后端自己的线程上，**不得阻塞、不得回头操作这个 stream**。它的用途只有"释放 engine 侧资源"（归还一个 KV block、完成一个请求 future）。
- `copy_h2d` / `copy_d2h` 把主机↔设备拷贝也收进本层，engine 因此不必点名任何厂商 memcpy。两端都用 `DevicePtr`（主机侧应指向 `HostPinned` 分配），拷贝按字节、**流序**入队：与其它入队一样"提交即返回"，源/目标缓冲要活到之后的 `synchronize`（或事后记录的 `Event`）完成为止。同流拷贝与核函数天然串行，无需额外事件。`copy_d2d` 是设备内版本（两端都在本流设备上、不得重叠、无需 pinned），用于给"即将被原地覆写"的缓冲留快照（如滚动 KV ring），不必绕主机。
- `as_any` 是逃生口：把裸 `cudaStream_t` 交给本层没有封装的厂商库。它的存在是承认抽象不可能完备，但用它的代码就绑定了具体后端。

### 4.7 `backend` —— 发现与句柄链

```rust
pub trait KernelBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn devices(&self) -> Result<Vec<DeviceId>>;
    fn device_properties(&self, device: DeviceId) -> Result<DeviceProperties>;
    fn open(&self, device: DeviceId) -> Result<Arc<dyn DeviceContext>>;
}

pub trait DeviceContext: Send + Sync {
    fn device(&self) -> DeviceId;
    fn backend_name(&self) -> &'static str;
    fn properties(&self) -> &DeviceProperties;
    fn capabilities(&self) -> &Capabilities;
    fn allocator(&self) -> &dyn DeviceAllocator;
    fn create_stream(&self, priority: StreamPriority) -> Result<Arc<dyn Stream>>;
    fn default_stream(&self) -> &Arc<dyn Stream>;
    fn graph_capture(&self) -> Option<&dyn GraphCapture>;
    fn virtual_memory(&self) -> Option<&dyn VirtualMemory>;            // §3.15
    fn root_partition(&self) -> Option<&dyn ComputePartition>;          // §3.16
    fn kernels(&self) -> &dyn Kernels;
    fn as_any(&self) -> &dyn Any;
}

/// 算子面的聚合点。目前是空的：聚合这件事属于架构，组的内容还没定。
pub trait Kernels: Send + Sync {
    fn backend_name(&self) -> &'static str;
}

pub trait BackendPlugin: Send + Sync {
    fn name(&self) -> &'static str;
    fn priority(&self) -> i32;
    fn is_available(&self) -> bool;
    fn instantiate(&self) -> Result<Arc<dyn KernelBackend>>;
}

/// 唯一实现 + 进程单例，落在 `frontend/registry.rs`（见 §3.13）：调用方一侧，不是后端契约。
pub struct Registry { /* RwLock<Vec<Arc<dyn BackendPlugin>>> */ }

impl Registry {
    pub fn global() -> &'static Registry;
    pub fn new() -> Self;                 // 仅供测试隔离
    pub fn register(&self, plugin: Arc<dyn BackendPlugin>);   // 无可失败之处
    pub fn registered(&self) -> Vec<&'static str>;
    pub fn available(&self) -> Vec<&'static str>;
    pub fn get(&self, name: &str) -> Result<Arc<dyn KernelBackend>>;
    pub fn select_best(&self) -> Result<Arc<dyn KernelBackend>>;
}
```

`Kernels` 现在只有一个方法，是刻意的占位：**它会随着 §5 的每个算子组逐步长出一个 supertrait**。

选择"聚合 supertrait"而不是"`Option<&dyn XxxOps>` 访问器"，是为了让 engine 的调用点不带 unwrap。缺少某组的后端仍然要实现那组的方法、返回 `Unsupported`；engine 应该早在 launch 之前就通过 `capabilities()` 排除掉这条路径。

### 4.8 `device` —— 设备属性与能力

```rust
pub enum DeviceKind { Cpu, Cuda, Rocm, Metal, Xpu, Ascend, Other(u16) }
pub struct DeviceId { pub kind: DeviceKind, pub index: u32 }

pub struct DeviceProperties {
    pub id, pub name, pub vendor, pub arch,
    pub total_memory: u64,
    pub compute_units: u32,
    pub simd_width: u32,                        // warp / wavefront，CPU 为 1
    pub shared_memory_per_unit: u32,
    pub memory_bandwidth_gbps: Option<f32>,
    pub peak_fp16_tflops: Option<f32>,
    pub peer_devices: Vec<DeviceId>,
}

pub struct Capabilities {
    pub storage_dtypes: Vec<DType>,
    pub compute_dtypes: Vec<DType>,
    pub quant_schemes: Vec<QuantSchemeSupport>,
    pub max_rank: u8,
    pub strided_operands: bool,
    pub broadcasting: bool,
    pub op_groups: Vec<OpGroup>,
    pub features: FeatureSet,
    pub layout_requirements: Vec<(OpGroup, LayoutRequirement)>,
}

pub struct FeatureSet {
    pub concurrent_streams: bool,
    pub graph_capture: bool,
    pub pinned_host_memory: bool,
    pub unified_memory: bool,
    pub virtual_memory: bool,        // 虚拟预留 + 按需落物理页，用于 KV cache 增长
    pub compute_partitioning: bool,  // 计算单元硬切分，用于 prefill/decode 共存
    pub peer_access: bool,
    pub deterministic: bool,         // engine 的逐位复现模式依赖它
}
```

`DeviceProperties` 与 `Capabilities` 严格分工：**前者是描述性的**，engine 用它做规划（怎么切张量并行、KV block 多大、某个 shape 是算力瓶颈还是带宽瓶颈）；**后者是契约性的**，是唯一可以用来判断"某个算子能不能调"的依据。绝不允许用 `arch == "sm90a"` 之类的判断去猜能力。

`DeviceKind::Other(u16)` 让第三方硬件不必修改本 crate。

---

## 5. 算子分组目录

这是**待评审的清单**，本步只在 `OpGroup` 枚举里落地了名字，trait 尚未声明。

分组即能力上报粒度，也即未来 `Kernels` 的 supertrait 列表。

| 组 | 是否必需 | 职责 | 为什么在这一层 |
| --- | --- | --- | --- |
| `Transfer` | 必需 | H2D / D2H / D2D / peer 拷贝、memset、strided 张量拷贝 | 每种 runtime 的拷贝语义和 pinned 要求都不同 |
| `Transform` | 必需 | contiguous 物化、dtype cast、concat / split、gather / scatter、index_select、repeat_interleave | 访存模式与硬件强相关 |
| `Elementwise` | 必需 | 一元 / 二元 / 比较、`axpby`、`glu`、clamp、fill、select | 带宽瓶颈算子，向量化方式各硬件不同 |
| `Reduce` | 必需 | reduce、argmax/argmin、softmax、log_softmax、sort、top_k | 归约的并行策略是硬件特有的 |
| `Matmul` | 必需 | GEMM / batched / grouped（`gemm` / `quant_gemm`，`grouped_gemm` / `quant_grouped_gemm`，分组方式由 `GroupedForm` 描述），带 epilogue 融合 | 这是厂商库价值最大的地方 |
| `Norm` | 推荐 | RMSNorm、LayerNorm 及其 fused residual add 形式 | 融合形式能省一遍最宽张量的读写 |
| `Position` | 推荐 | RoPE（含 NeoX / GPT-J 两种排布、各种 scaling）、cos/sin 表构建 | 排布差异细碎，放 engine 会导致每后端都要适配 |
| `Attention` | 推荐 | 融合 attention（prefill varlen + paged decode）、KV cache 写入、block 拷贝/换出 | 性能核心；cache 写入与 attention 共享 layout，必须同组 |
| `Sampling` | 推荐 | 惩罚项、温度、top-k / top-p / min-p、argmax、多项式采样、logprobs | 放 CPU 会引入一次 D2H 同步，吃掉整个 decode 步的收益 |
| `Quant` | 可选 | quantize / dequantize、量化 GEMM（w4a16 / w8a8 / fp8） | 打包格式与硬件指令强绑定 |
| `Moe` | 可选（下一波） | 路由 topk（`moe_topk_softmax`）、`moe_permute` / `moe_unpermute`；专家 GEMM 不在本组，由 `Matmul` 组的 `grouped_gemm`（`GroupedForm::Offsets`）承担 | 需要与 `grouped_gemm` 协同设计 |
| `Collective` | 可选（下一波） | all-reduce / all-gather / reduce-scatter / broadcast / barrier | 只提供原语，并行策略在 engine |

分组原则：

- `Attention` 与 KV cache 写入放在同一组，因为它们共享 `KvCacheLayout`。分开会让两个后端各自选一种 layout 而无法互操作。
- `Sampling` 属于 kernel 层而非 engine：如果在 CPU 上采样，每个 decode 步都要把 logits 拷回主机并同步一次，这个同步点会抹掉 graph capture 和多流重叠的全部收益。
- embedding lookup **不单独设一个组**，它就是 `dim == 0` 的 `index_select`。
- 不需要搬数据的视图变换（reshape / slice / squeeze / expand）**不是算子**，见 §3.10。

---

## 6. engine 侧调用形态（示意）

下面是伪代码，用来检验接口形状是否顺手；算子名是 §5 的规划名，尚未声明。

```rust
// 启动期：注册后端、选后端、开设备、按能力特化计划
Registry::global().register(Arc::new(CudaPlugin));
Registry::global().register(Arc::new(CpuPlugin));   // priority 最低，兜底
let backend = Registry::global().select_best()?;
let ctx = backend.open(DeviceId { kind: DeviceKind::Cuda, index: 0 })?;

let caps = ctx.capabilities();
let plan = ExecutionPlan::specialize(&model_config, caps)?;  // 这里做一次性的能力协商

let stream = ctx.create_stream(StreamPriority::High)?;
let ws = pool.alloc_workspace(plan.max_workspace_bytes)?;   // 由 *_workspace_size 汇总得出

// 稳态：一层 decoder，全程不出现任何厂商概念
let k = ctx.kernels();
let lc = LaunchCtx { stream: &*stream, workspace: ws.view() };

k.fused_add_rms_norm(hidden.as_mut(), residual.as_mut(), norm_w.as_ref(), eps, &lc)?;
k.matmul(qkv.as_mut(), hidden.as_ref(), wqkv.as_ref(), None, &plan.qkv_gemm, &lc)?;
k.apply_rope(q.as_mut(), Some(k_new.as_mut()), positions.as_ref(), &plan.rope, &lc)?;
k.store_kv(store_args)?;
k.paged_attention(attn_args, &plan.attn, &lc)?;
k.matmul(attn_out.as_mut(), ctx_states.as_ref(), wo.as_ref(), None, &plan.o_gemm, &lc)?;
```

要看的点：engine 只持有 `&dyn Kernels` 和 `&LaunchCtx`；后端选择、workspace 预算、能力特化全部收敛在启动期，稳态循环里没有任何分支。

---

## 7. 一致性与测试策略

抽象层最大的风险不是编不过，而是**两个后端对同一个签名的理解不一致**。对策：

1. **CPU 参考后端即规范。** 它优先追求可读和正确，是所有语义争议的裁判。
2. **一致性测试套件（conformance suite）放在本 crate 之外的独立 crate**，对任意 `dyn KernelBackend` 运行。新后端接入 = 跑通这套测试。
3. **数值容差按算子组声明**，写进测试套件而不是文档，避免"文档说 1e-3 但没人验证"。
4. **能力自洽性测试**：对每个 `op_groups` 里没有的组，调用其任一入口必须返回 `Unsupported`；对声明支持的组，不允许返回 `Unsupported`。这条直接检查 §3.7 的契约。
5. **`Debug` 断言校验视图不变量**，release 构建下关掉。

---

## 8. 版本与演进

- 现在用 **Rust 原生 trait**，不是 C ABI。后端与 engine 必须同版本编译。这是刻意的：C ABI 会立刻带来 repr 稳定性、错误传递、生命周期表达三重代价，而目前没有"二进制分发第三方后端"的需求。真的需要时，再在本层之下加一层 C shim，engine 不受影响。
- 所有面向未来扩展的枚举都标了 `#[non_exhaustive]`，新增变体不构成 breaking change。
- 算子组按 §5 的顺序逐组落地，每组一个 PR：先 trait 声明 → 再 CPU 参考实现 → 再一致性测试 → 再加速后端。

---

## 9. 待确认的开放问题

评审时希望你重点拍板这几条：

1. **`Kernels` 聚合 supertrait vs 分组访问器**（§4.7）。聚合让调用点干净，但实现一个新后端要一次性面对全部方法；访问器反过来。当前选了聚合。
2. **`Sampling` 是否留在 kernel 层**（§5）。留下能省掉 decode 每步一次 D2H 同步，代价是每个后端都要写采样 kernel。
3. **`MAX_RANK = 8`** 是否合适（§3.11）。降到 6 能让 `Shape` 从 72 字节降到 56。
4. **`workspace` 显式传入 vs 由 context 提供 scratch allocator**（§3.5）。当前选显式，换来可预测的峰值显存，代价是签名更长、engine 要做一次 workspace 预算汇总。
5. **`Moe` / `Collective` 是否需要提到第一波**（§5）。如果首个目标模型是 MoE，或首日就要张量并行，就得提前。
6. **量化 `PackFormat` 的粒度**（§3.9）。当前用 `Interleaved { variant: u16 }` 这种后端自定义标识，是否要改成显式枚举 AWQ / GPTQ / Marlin 等具体格式。
7. **文档语言约定**：设计文档中文，代码 rustdoc 英文。是否统一成中文。
8. **算子级变体选择与执行绑定层**：变体选择走 launch 期 `VariantSet` 查表（键为每个算子自定义的小 struct），engine 经由 `Executor` 获得无上下文的调用点。启动期 `plan_*` + `OpPlan` 句柄方案已评审后移除，理由见 `exec-layer.md` 顶部的决策变更说明。
9. **宽签名算子的参数形态**：操作数超过约 5 个的算子（attention、sampling）用 args 结构体，必填字段直填、可缺省项聚合进带 `Default` 的 `#[non_exhaustive]` opts 子结构；窄签名算子维持位置参数。影响 §5 各组 trait 与 `Executor` 配对方法的签名，见 `exec-layer.md` §3.6/§4.3。

（历史记录：曾设计过进程级 facade 与 sgl-kernel 风格的逐算子注册表两个便利层方案，均已评审后移除；后者的 trace 与数值 bisect 机制保留为 `exec-layer.md` 的开放问题。）

---

## 10. 下一步

按你确认的结论，下一步只做一件事：**声明 §5 表格里必需的五个组（`Transfer` / `Transform` / `Elementwise` / `Reduce` / `Matmul`）的 trait，仍然不写实现**，并把它们挂到 `Kernels` 上。确认后再往下推进 `Norm` / `Position` / `Attention`。

（进展注记：`Norm` 组的 `rms_norm` 已提前落地为端到端探路者——`ops::norm::NormOps` 挂上 `Kernels`、`exec::Executor` 长出配对转发方法，算子实现归厂商后端所有：`crates/backends/cpu`（参考实现，标量 + NEON 变体、内联执行）与 `crates/backends/cuda`（结构骨架，kernel 本体随 FFI 落地）。变体选择政策已定：**一律 launch 期查表分发**，键为每个算子自定义的小 struct（永不启发式、永不实测）；启动期 `plan_*` + `OpPlan` 句柄机制已移除，理由见 `exec-layer.md` 顶部的决策变更说明。可运行示例 `cargo run -p hal_api_cpu --example end_to_end` 验证整条链路。后端 crate 的文件布局即模板：`src/ops/` 每组一个文件，`context.rs` 的能力上报与 `ops/` 的实现同一次变更内保持一致。同功能多实现（变体）的注册与 launch 期分发骨架是跨厂商公共机制，提供在 `hal_api::variant`（`VariantSet`，可选用）；主机侧计算的 dtype 泛型辅助提供在 `hal_api::element`（`Element` trait + `half` 重导出，candle `Map1`/`UnaryOpT` 同款模式）——CPU 后端的 `ops/norm.rs` 同时是两者的用例：一份泛型标量实现按 `(dtype, hidden)` 键注册 f32/f16/bf16 三个单态化 + NEON 快路径。）
