# Velos Kernel 算子计划与执行绑定层设计

状态：**plan 模块已移除；exec 模块保留，并于 2026-08-28 更名为 `frontend`**
版本：v0.0.1
适用范围：`hal_api` crate 的 `frontend` 模块（调用方一侧，`backend` 的对偶，`src/frontend/` 文件夹）。原名 `exec`，改名是为了让文件夹名字自己说明方向——`frontend` 摆在 `backend.rs` 旁边不需要解释。同时把 `Registry` 从 `base/` 挪了进来："选哪个后端"是调用方的动作。
前置阅读：`kernel-api.md`（本文档假定你已了解其 §3.4 异步契约、§3.5 workspace、§3.7 能力协商、§3.14 graph capture）

> **决策变更（2026-08-27）：`plan` 模块连同 `OpPlan` / `PlanId` / `PlanStore` / `Plans` 已从代码中删除。**
>
> 下文 §1、§3.1–3.3、§4.1 以及 §5 示例中涉及 `plan_*` / `OpPlan` / `PlanId` 的部分**不再反映代码现状**，保留为设计论证的历史记录。§3.4 的**禁全局 / TLS 红线**与 §3.6（宽签名 args struct）仍然有效；§3.4 的"瞬时借用"生命周期已被 2026-09-14 变更取代（见文首第二个 callout）。
>
> **理由**：本项目要在这一层选择的候选是**库级别**的——DeepGEMM、FlashInfer、FlashMLA、手搓 kernel。它们按**能力**划分适用域（arch、dtype、模型是否 MLA、KV 是否 paged），而不是按预测性能排序竞争同一块地。按 `(arch, dtype, 模型架构特征)` 过滤后通常只剩一个候选，没有需要 rank 的东西。更关键的是选择键里**不含 shape 分量**，而 arch / dtype 在进程生命周期内是常量——于是"查询时假设的变体 ≠ launch 时实跑的变体"这个 plan 唯一硬论证要防的漂移状态本身无法构造，§3.5 的 workspace 论证随之失效。
>
> 附带两条实证。一，cuBLASLt 式的 tile × stages × split-K 代价模型选型不在本项目路线内，那是 plan 机制真正的适用场景。二，FlashInfer 自身的 `plan()` 是 **per-batch** 的（收 `qo_indptr` / `paged_kv_indptr` / `paged_kv_indices`，batch 布局一变就要重算），与 `OpPlan` 要求的"句柄不可变、生命周期覆盖整个 `DeviceContext`"根本不兼容，即便想包装也做不到。
>
> **现行做法**：变体选择走 `hal_api::variant` 的 `VariantSet`——键是每个算子自定义的小 struct，候选按人工优先级 best-first 排列，最后一项 `usable` 恒真作兜底。落地样例见 `backends/cpu/src/ops/norm.rs`（键 `RmsNormKey { dtype, hidden }`）。workspace 预算改由各算子的 shape 函数查询给出，或按 vLLM 的做法给一个足够大的固定预算。

> **决策变更（2026-09-14）：attention 族改两段式 `prepare`/`execute`（能力中立），`Executor` 升级为 per-stream 长生命周期执行器。**
>
> 本次变更取代下文 §3.4 的"瞬时借用"生命周期表述、以及 §4.3 attention 的 `paged_attention(args, PlanId)` 形态；§3.4 的"禁全局 / TLS"红线仍然有效。
>
> **1. 两段式、能力中立。** 带 per-batch 预备的算子族（attention 首个）对外是 `prepare(shape) -> Prepared` + `execute(data, Option<&Prepared>)`。"有没有 plan"是实现细节：有 plan 的实现 `prepare` 干活（跑调度、填 workspace），无 plan 的实现走**默认空实现**（`prepare` 返回空句柄、size 返回 0）。engine 只看到统一生命周期，不感知 plan 能力的不对称。命名用 `Prepared`/`prepare` 而非 `plan`，与已删除的启动期变体句柄 `OpPlan`/`PlanId`（per-context 不可变、按 arch/dtype 选变体）区分：这里的 `Prepared` 是 **per-batch**、寿命随 batch 形状。
>
> **2. `execute` 只接受强制句柄（无 `None` 重算路径）。** 曾计划让 `execute` 收 `Option<&Prepared>`：传 `None` 时 `Executor` 用自有 scratch 现场 `prepare` + 执行一次，对不关心复用的调用方彻底隐藏 plan。**已于 2026-09-14 同日放弃。** 理由：该便利路径是 `Executor` 需要持有 attention scratch（+ allocator）的**唯一**理由，而它零调用方、零测试，还是"每个算子往 `Executor` 挂一个 `Option<XxxScratch>` 字段"这类泛滥的第一块多米诺骨牌。调用方（engine）本就持有 allocator，自己分配 ws、握住 `Prepared` 跨 launch 复用即可——这正是 `Some` 路径要做的事，`None` 只替它省了"持有 ws"这一件它完全有能力做的事，且不省 `prepare` 开销。故最终形态 `execute(data, &Prepared)`：句柄强制，`Executor` 对 attention **无状态**，`execute` 为 `&self`。真出现重算便利需求时再加回，成本即这段被删代码。
>
> **3. 句柄是调度的权威来源，`execute` 携带形状用于寻址与 fingerprint 校验。** 旧 args 把 ragged 结构携带了两遍（`prepare` 收 host 数组做调度、`execute` 收 device 指针做寻址），两份不一致 = 无检查的静默错值或非法访存（UB）。改为：调度只从形状（`qo_indptr` / page 表 + shape 标量）派生一次，存进 `Prepared`。`execute` 入参把**形状/ragged**与**数据**（`q/k/v/out/strides/sm_scale`）分开两组：形状/ragged 那组是启动本身所需（后端 FFI 要 device 指针 + shape 标量寻址），且 `execute` 以 O(1) fingerprint（`total_qo_rows`/`batch`/page 数）`debug_assert` 校验传入形状与句柄一致，把"陈旧句柄配错形状"从静默 UB 变成可捕获的断言（release 可关）。
>
> **4. `Executor` 生命周期：per-stream 长生命周期。** 从"每次前向栈上现搭、用完即弃"改为"每条 stream 一个、worker 持有、寿命≈stream（≈进程）"。理由：纯透传太薄、价值有限；让它成为持有真实状态的执行上下文——绑定 stream + 自有 per-launch scratch + trace（allocator 经 `ctx` 可得，但去掉 `None` 路径后 attention 已不再用它持有 scratch）。**红线不变**：仍禁全局 / TLS 的隐式 current stream。per-stream 显式持有、single-owner 不是 ambient 状态。多 stream = 多 `Executor`（计算流一个、搬运流一个）。所有权：长命对象持 stream/kernels 需从 `&dyn` 改为 `Arc<dyn Stream>` / `Arc<dyn DeviceContext>`，被借对象须比 `Executor` 活得久。（去掉 `None` 后 attention 路径无自有可变 scratch，`execute` 为 `&self`。）
>
> **5. 不变的边界。** plan 复用的粒度（何时重 `prepare`）仍由 engine 掌握——它知道 batch 形状变没变。`Executor` **不做**隐式 keyed plan cache（那会引入每调用 hash + 淘汰策略 + 错误后移，见 §1 三行表"后端隐式缓存"行）。engine 主动放弃复用时，自己每次重 `prepare` 即可，无需 `Executor` 背着它缓存。

---

## 1. 这一层要解决什么

两个问题，一个来自后端，一个来自 engine：

**后端侧：算子变体选择需要一个落点。** 同一个后端里，一个 `matmul` 通常有多个实现变体（tensor core 路径、split-K 路径、朴素兜底），选哪个取决于运行时才知道的事实：实际 arch、模型的 dtype 与 shape 桶、操作数对齐。这个选择必须做，问题是**何时做、结果放哪**。

**engine 侧：稳态调用点不想携带上下文。** decode 循环每步几百次 launch，stream、workspace、plan 在一次前向内从不变化，让每个调用点都传一遍是纯噪声。

两个问题的答案互相咬合：变体选择在**启动期**做一次，结果固化为**后端签发的不透明句柄**（`OpPlan`）；句柄连同 stream / workspace 一起绑进一个**瞬时执行对象**（`Executor`），稳态代码只对着它调用。

### 核心论证：状态不会消失，只能选择由谁持有

"启动期的选型结果"必须由某个载体携带到"每次 launch"，这条信息流客观存在。备选载体有三个：

| 载体 | 一致性保证 | 代价 |
| --- | --- | --- |
| engine 持显式句柄（**采用**） | workspace / capture 稳定性 / 启动期报错，全部由结构保证 | 调用点多一个参数（由 `Executor` 吸收） |
| launch 时从参数重建 key 查后端内部表 | 靠"prepare 与 launch 两条路径对齐"的约定 | 热路径 hash + 跨 worker 锁 |
| 后端完全隐式缓存 | 全部退化为约定 | 首调用毛刺、错误后移到推理中途 |

厂商自己走过这条路：cuBLAS 经典 API 隐式选型，workspace 不可控、复现性差；cuBLASLt 与 cuDNN v8 都改成了显式 heuristic 查询 + execution plan 句柄。本设计与后者同构。

### 非目标

| 不做 | 理由 |
| --- | --- |
| 变体注册表 / dispatch table 框架 | 后端内部私事；愿意手写 if/else 也行，将来若有共性可另立辅助 crate |
| autotune 机制 | 属于 `plan_*` 的**实现**，对本层接口不可见；仅要求确定性模式下禁用实测 |
| 模型语义方法（`qkv_proj` 之类） | engine 策略。本层方法与算子面一一对应，不知道"这是第几个 GEMM" |
| 隐式环境（全局 / TLS 的 current stream） | 会摧毁多流多卡的可推理性与一致性测试，见 §3.4 |

---

## 2. 分层位置

```
engine 模型代码       exec.matmul(out, a, b, None, id)      ← 调用点无上下文
─────────────────────────────────────────────────────────
hal_api::frontend  Executor + PlanStore：绑定与存放（本文档）
hal_api::plan    OpPlan：后端签发的变体句柄（本文档）
─────────────────────────────────────────────────────────
Kernels 裸算子面      k.matmul(out, a, b, bias, &plan, &lc)  ← 全显式，无隐藏状态
backend               变体候选集、选择启发式、kernel 本体
```

**归属切分**：`OpPlan` 是后端契约的一部分（后端实现它、`plan_*` 签发它），放 `plan` 模块；`Executor`/`PlanStore` 是调用方一侧的零计算、零厂商代码、零策略转发骨架，放 `frontend` 模块（`src/frontend/` 文件夹）。两者同居 `hal_api` crate，但边界是方向性的：后端只实现 `frontend` 之外各模块声明的 trait，永不引用 `frontend`；只有 engine（和测试/示例调用方）使用它。放在同一 crate 共享同一套绑定惯例，所有 engine 不必各自发明；`frontend` 模块自身仍是纯转发声明 + 存储，不含计算，不破坏 crate 的纯接口定位。

对应地，"哪些东西放厂商 backend、哪些放 kernel 侧"的完整论证：**契约（trait 签名与语义）、存放与预算（`PlanStore`/`max_workspace_size`）必须全厂商一致，在 kernel 仓库**；**变体候选集与选择逻辑只有厂商自己看得见**（tile 配置、occupancy、厂商库自带的 heuristic 如 cuBLASLt algo），集中到 kernel 侧就得发明跨厂商性能模型 + 公共变体注册表，两者都已被否——所以选择逻辑在各厂商 backend 的 `plan_*` 实现里。

裸算子面**不因本层的存在而改变**：`Kernels` 上的方法始终全显式，conformance suite 直接对着裸面测试，不经过 `Executor`。

---

## 3. 关键设计决策

### 3.1 plan 是后端签发的句柄，选择时机是三段式

| 时间点 | 确定什么 | 形式 |
| --- | --- | --- |
| 后端编译期 | 候选集：二进制里有哪些变体 | 模板实例化、多 arch fatbin，可用后端自己的 feature 裁剪 |
| 启动期 | 选中哪个：按 arch + dtype + shape 桶 | `plan_*` 返回 `Box<dyn XxxPlan>` |
| launch | 什么都不选，只执行 | 算子收 `&dyn XxxPlan`，纯派发 |

句柄固化换来三条**结构性**保证（对照 `kernel-api.md` 的既有约束）：

1. **workspace 预算不漂移**（§3.5）：尺寸从选中的变体本身读出（`OpPlan::workspace_size`），预算和执行绑定在同一个对象上，"查询假设的变体 ≠ 实际跑的变体"这个状态无法构造。
2. **graph capture 重放稳定**（§3.14）：选择发生在录制之前，重放之间没有任何重选路径。
3. **配置错误在启动期浮现**（§3.7）：`UnsupportedConfig` 由 `plan_*` 返回，engine 在启动期走回退（换 dtype / 换 layout），推理中途不会遇到。

`plan_*` 允许昂贵（跑启发式，将来甚至实测）；收 plan 的 launch 方法必须零选择逻辑。

### 3.2 哪些算子组带 plan

判据："有没有值得选的变体、配置是否复杂"。

| 带 plan | 不带 plan |
| --- | --- |
| `Matmul`、`Attention`、`Quant`（量化 GEMM）、将来 `Moe` | `Transfer`、`Transform`、`Elementwise`、`Reduce`、`Norm`、`Position`、`Sampling` |

不带 plan 的组，行为由参数完全决定，后端内部即便有微选择（向量化宽度）也便宜到可以 launch 时现判；给它们加 plan 只会让签名和启动期逻辑变重。带 plan 的组，其原本的 `*_workspace_size()` 自由函数查询**取消**，由 `OpPlan::workspace_size` 替代（消灭两条路径）。

对算子组 trait 的影响：每个带 plan 的组声明两样东西——一个空的句柄子 trait 和一个签发方法：

```rust
pub trait MatmulPlan: OpPlan {}

pub trait MatmulOps {
    fn plan_matmul(&self, cfg: &MatmulConfig) -> Result<Box<dyn MatmulPlan>>;
    fn matmul(&self, out: TensorMut, a: TensorRef, b: TensorRef,
              bias: Option<TensorRef>, plan: &dyn MatmulPlan, lc: &LaunchCtx) -> Result<()>;
}
```

空子 trait 的作用是让句柄在编译期不能跨算子种类误用。

### 3.3 engine 侧存 `PlanId`（类型化索引），不存裸 `Box`

`Box<dyn MatmulPlan>` 集中放进 `PlanStore`，engine 的每层结构体里只存 `PlanId<dyn MatmulPlan>`——4 字节、`Copy`、带类型参数。收益：

- **类型安全**：`PlanId<dyn MatmulPlan>` 传不进 attention 的位置，编译期拦截，弥补了"句柄进 `LaunchCtx`"方案会丢的那块安全性。
- **集中汇总**：`Plans::max_workspace_size()` 一处算出 workspace 预算；同一 stream 上 launch 串行执行，一块最大尺寸的 workspace 服务所有 plan。
- **capture 期不可变由借用保证**：`Plans` 启动期填完后只读，`Executor` 持 `&Plans`，录制期间没有任何可变路径。

代价：跨 store 用错 id 只能运行时 panic（视为 engine bug，等同越界索引）。

### 3.4 `Executor` 是 per-stream 长生命周期执行器，禁止全局 / TLS

> 生命周期模型于 2026-09-14 变更（见文首第二个 callout）：由"每次前向栈上现搭"改为"每条 stream 一个、worker 持有、寿命≈stream"。下文已反映新模型；"禁全局 / TLS"红线不变。

```rust
pub struct Executor {
    ctx:     Arc<dyn DeviceContext>,    // kernels() + allocator()，寿命≈进程
    stream:  Arc<dyn Stream>,           // 绑定的 stream，寿命≈进程
    scratch: Workspace,                 // 自有 per-launch scratch
}
```

- 每条 stream 一个，由 worker 在建流后构造并持有到进程收尾；构造成本一次性，稳态调用点零上下文参数。
- 一张卡可以同时存在多个（计算 stream 一个、KV 搬运 stream 一个）；张量并行时 N 个 worker 各建各的，互不共享——延续 `kernel-api.md` §2 "无共享可变状态"的结构。single-owner 让任何未来的内部可变缓存用 `&mut self` 即可、无需锁；attention 去掉 `None` 重算后已无自有可变 scratch，`execute` 为 `&self`。
- **单设备不变量**：stream、scratch、allocator 必须同设备，违反由底层算子以 `DeviceMismatch` 报错。
- 明确拒绝 PyTorch 式的 "current stream" TLS：隐式环境会让 graph capture、跨流依赖、多线程提交的正确性无法局部推理，也让一致性测试需要枚举状态序列。per-stream 显式持有**不是** ambient 状态——它是被 worker 显式构造、显式传递的对象，只是寿命拉长到 stream 而非一次前向。

### 3.5 方法成长规则：与 `Kernels` 一一配对

每个算子组落地到 `Kernels` 时，`Executor` 同步长出配对方法：**同名、同操作数列表，去掉 `LaunchCtx` 参数，`&dyn XxxPlan` 换成 `PlanId<dyn XxxPlan>`**，方法体是纯转发：

```rust
impl Executor<'_> {
    pub fn matmul(&self, out: TensorMut, a: TensorRef, b: TensorRef,
                  bias: Option<TensorRef>, plan: PlanId<dyn MatmulPlan>) -> Result<()> {
        self.kernels.matmul(out, a, b, bias,
                            self.plans.matmul.get(plan), &self.launch_ctx())
    }
}
```

同时 `Plans` 长出一个公开字段 `pub matmul: PlanStore<dyn MatmulPlan>`。这条规则机械可查，评审每个组的 PR 时按规则核对即可。

### 3.6 宽签名算子用 args 结构体，可选项聚合进带 `Default` 的 opts

Rust 没有默认参数和关键字参数。操作数超过约 5 个的算子（attention、sampling 是典型）不用长位置参数列表，改收一个 args 结构体：**必填字段（张量、plan 之外的核心参数）直填，可缺省项聚合进一个实现了 `Default` 的 opts 子结构**，调用点用 `..Default::default()` 语义只写偏离默认的项：

```rust
exec.paged_attention(PagedAttnArgs {
    out, q, kv_cache, block_table, seq_lens,
    scale: rsqrt_head_dim,
    opts: AttnOpts { window: Some(4096), ..Default::default() },
}, attn_id)?;
```

收益：字段名自带文档、新增可选项不 break 调用点（opts 标 `#[non_exhaustive]`）、避免同型参数错位（两个 `TensorRef` 传反了编译器看不出来，字段名看得出来）。窄签名算子（`rms_norm` 这类 ≤5 参数）维持位置参数，不强行结构体化。

---

## 4. 接口说明

### 4.1 `plan` —— 后端契约（后端实现）

```rust
pub trait OpPlan: Send + Sync {
    fn op(&self) -> &'static str;            // 逻辑算子名，错误归因与 profiling
    fn backend_name(&self) -> &'static str;
    fn device(&self) -> DeviceId;
    fn workspace_size(&self) -> usize;       // 选中变体的每次 launch scratch 需求
    fn as_any(&self) -> &dyn Any;            // 签发方后端取回具体类型
}
```

契约要点：句柄不可变（后端不得在句柄背后换变体）；生命周期不超过签发它的 `DeviceContext`；跨后端传递返回 `ForeignHandle`、跨设备返回 `DeviceMismatch`（与 `Event` 的规则一致）。

### 4.2 `frontend` —— 调用方一侧的骨架（本 crate 提供，零策略）

```rust
pub struct PlanId<P: ?Sized> { /* index: u32 */ }        // Copy + Eq + Hash + Debug

pub struct PlanStore<P: ?Sized + OpPlan> { /* Vec<Box<P>> */ }
impl PlanStore<P> {
    pub fn insert(&mut self, plan: Box<P>) -> PlanId<P>;  // 唯一的 id 铸造点
    pub fn get(&self, id: PlanId<P>) -> &P;               // 错 store 即 panic
    pub fn len(&self) -> usize;
    pub fn is_empty(&self) -> bool;
    pub fn max_workspace_size(&self) -> usize;
}

#[non_exhaustive]
pub struct Plans { /* 每个带 plan 的组一个 PlanStore 字段，随组落地增长 */ }
impl Plans {
    pub fn max_workspace_size(&self) -> usize;            // 全表最大值，喂给启动期 workspace 分配
}

pub struct Executor<'a> {
    pub kernels: &'a dyn Kernels,
    pub stream: &'a dyn Stream,
    pub workspace: Workspace<'a>,
    pub plans: &'a Plans,
}
impl Executor<'a> {
    pub fn launch_ctx(&self) -> LaunchCtx<'a>;
    // 算子转发方法随各组落地，按 §3.5 规则生长，见 §4.3
}
```

### 4.3 随算子组生长的完整 API（规划签名，随 §5 各组评审落地）

`Executor` 的最终形态。每个方法都是裸 `Kernels` 面同名方法的纯转发（去 `LaunchCtx`、`&dyn XxxPlan` 换 `PlanId`），按 §3.2 的划分决定是否带 plan、按 §3.6 决定是否用 args 结构体。

其中 `rms_norm` 已作为端到端探路者落地：`hal_api::ops::norm::NormOps` 定义契约并挂上 `Kernels`，`Executor::rms_norm` 纯转发，算子实现在厂商后端 `crates/backends/cpu/src/ops/norm.rs`（CUDA 骨架对应文件已占位）。可运行示例见 `crates/backends/cpu/examples/end_to_end.rs`（`cargo run -p hal_api_cpu --example end_to_end`）。

**变体选择政策（已定）**：默认无 plan——后端在 launch 期做**类型/形状键的查表分发**（键如 `(dtype, quant scheme, hidden)`，纯查表，永不启发式、永不实测），成本是一次静态表谓词扫描，对任何算子都付得起。一个组要进入带 plan 名单必须给出证据：选择本身贵（要查设备属性、求值厂商启发式、比较多候选）或选错代价大（GEMM tile 选型量级）。即便进了带 plan 名单，`plan_*` 内部也优先复用厂商库自带启发式（cuBLASLt algo、cuDNN plan），不自建实测调优。（Norm 曾短暂改为带 plan 作为机制教学样例，已按此政策回归无 plan；plan 机制本身保留、当前休眠，随 Matmul/Attention 启用。）

**变体选择政策（已定）**：默认无 plan——后端在 launch 期做**类型/形状键的查表分发**（键如 `(dtype, quant scheme, hidden)`，纯查表，永不启发式、永不实测），成本是一次静态表谓词扫描，对任何算子都付得起。一个组要进入带 plan 名单必须给出证据：选择本身贵（要查设备属性、求值厂商启发式、比较多候选）或选错代价大（GEMM tile 选型量级）。即便进了带 plan 名单，`plan_*` 内部也优先复用厂商库自带启发式（cuBLASLt algo、cuDNN plan），不自建实测调优。（Norm 曾短暂改为带 plan 作为机制教学样例，已按此政策回归无 plan；plan 机制本身保留、当前休眠，随 Matmul/Attention 启用。）其余方法仍为规划签名：

```rust
impl Executor<'_> {
    // ── Transfer（无 plan）─────────────────────────────────────
    /// 方向由两端指针的 MemoryKind 决定：H2D / D2H / D2D
    pub fn copy(&self, dst: TensorMut, src: TensorRef) -> Result<()>;
    pub fn fill(&self, dst: TensorMut, value: Scalar) -> Result<()>;

    // ── Shape（无 plan）────────────────────────────────────────
    pub fn contiguous(&self, out: TensorMut, input: TensorRef) -> Result<()>;
    pub fn cast(&self, out: TensorMut, input: TensorRef) -> Result<()>;
    pub fn index_select(&self, out: TensorMut, input: TensorRef,
                        indices: TensorRef, dim: usize) -> Result<()>;

    // ── Elementwise（无 plan）──────────────────────────────────
    /// y = alpha * x + beta * y（残差 add）
    pub fn axpby(&self, y: TensorMut, x: TensorRef, alpha: f32, beta: f32) -> Result<()>;
    /// out = act(gate) * up（SwiGLU 等）
    pub fn glu(&self, out: TensorMut, gate: TensorRef, up: TensorRef,
               act: Activation) -> Result<()>;

    // ── Reduce（无 plan）───────────────────────────────────────
    pub fn softmax(&self, out: TensorMut, input: TensorRef, dim: usize) -> Result<()>;
    pub fn top_k(&self, values: TensorMut, indices: TensorMut,
                 input: TensorRef, k: usize) -> Result<()>;

    // ── Norm（无 plan）─────────────────────────────────────────
    pub fn rms_norm(&self, out: TensorMut, input: TensorRef,
                    weight: TensorRef, eps: f32) -> Result<()>;
    /// residual += hidden; hidden = rms_norm(residual)，两者原地更新
    pub fn fused_add_rms_norm(&self, hidden: TensorMut, residual: TensorMut,
                              weight: TensorRef, eps: f32) -> Result<()>;

    // ── Position（无 plan）─────────────────────────────────────
    pub fn apply_rope(&self, q: TensorMut, k: Option<TensorMut>,
                      positions: TensorRef, cfg: &RopeConfig) -> Result<()>;

    // ── Matmul（带 plan）───────────────────────────────────────
    pub fn matmul(&self, out: TensorMut, a: TensorRef, b: TensorRef,
                  bias: Option<TensorRef>, plan: PlanId<dyn MatmulPlan>) -> Result<()>;

    // ── Attention（带 plan；宽签名走 args 结构体）──────────────
    pub fn store_kv(&self, args: StoreKvArgs<'_>) -> Result<()>;
    pub fn paged_attention(&self, args: PagedAttnArgs<'_>,
                           plan: PlanId<dyn AttentionPlan>) -> Result<()>;

    // ── Quant（带 plan）────────────────────────────────────────
    pub fn quant_matmul(&self, out: TensorMut, a: TensorRef,
                        b: QuantizedTensorRef, bias: Option<TensorRef>,
                        plan: PlanId<dyn QuantMatmulPlan>) -> Result<()>;

    // ── Sampling（无 plan；宽签名走 args 结构体）───────────────
    pub fn sample(&self, args: SampleArgs<'_>) -> Result<()>;
}
```

`Plans` 聚合表同步长成：

```rust
#[non_exhaustive]
pub struct Plans {
    pub matmul: PlanStore<dyn MatmulPlan>,
    pub attention: PlanStore<dyn AttentionPlan>,
    pub quant: PlanStore<dyn QuantMatmulPlan>,
}
```

args 结构体的形态（以 attention 为例，§3.6 的模式）：

```rust
pub struct PagedAttnArgs<'a> {
    // 必填：操作数
    pub out: TensorMut<'a>,
    pub q: TensorRef<'a>,
    pub kv_cache: TensorRef<'a>,
    pub block_table: TensorRef<'a>,
    pub seq_lens: TensorRef<'a>,
    pub scale: f32,
    // 可缺省项聚合，#[non_exhaustive] + Default，新增字段不 break 调用点
    pub opts: AttnOpts<'a>,
}

#[derive(Default)]
#[non_exhaustive]
pub struct AttnOpts<'a> {
    pub window: Option<usize>,               // 滑窗，None = 全长
    pub alibi_slopes: Option<TensorRef<'a>>,
    pub logits_soft_cap: Option<f32>,
}
```

### 4.4 带 per-batch 预备的算子族接口（2026-09-14；attention 首个）

契约（后端实现）与调用面（`Executor`）的目标形态，取代 §4.3 的 `paged_attention(args, PlanId)`。核心是**能力中立**：无 plan 后端用默认体，engine 看到同一套生命周期。

```rust
// 能力中立的预备句柄。有 plan 的实现装调度元数据 + 持久 workspace；
// 无 plan 的实现用空实现。fingerprint 让 execute 校验句柄是否配错形状；
// as_any 让 execute 把它下转回后端自己的具体句柄类型。
pub trait AttentionPrepared: Send + Sync {
    fn fingerprint(&self) -> ShapeFingerprint;   // total_qo_rows / batch / page 数
    fn as_any(&self) -> &dyn Any;
}

pub trait AttentionOps {
    fn prepare_paged_prefill_workspace_size(&self, shape: &PagedPrefillShape,
        ragged: &PagedRagged) -> Result<PagedAttnWorkspaceSizes>;   // 无 plan 后端返回全 0
    // 只看形状上限、不看长度：任意不超过 limits 的 batch 的 scratch 上界（见 PagedPrefillLimits）。
    // 调度器的 scratch 对 batch 大小不单调（最大的 batch 反而不切 KV），所以上界由后端给，
    // 调用方不再自己枚举形状。无 plan 后端返回全 0。
    fn paged_prefill_workspace_bound(&self, limits: &PagedPrefillLimits) -> Result<PagedAttnWorkspaceSizes>;
    fn prepare_paged_prefill(&self, shape: &PagedPrefillShape, ragged: &PagedRagged,
                             ws: PagedAttnWorkspace,
                             lc: &LaunchCtx) -> Result<(Box<dyn AttentionPrepared>, LaunchInfo)>;
    // 执行：形状/ragged 一组 + 数据一组 + 强制句柄。
    //   句柄的既定调度即权威来源，debug 下 fingerprint 校验句柄配对的形状。
    //   （曾设计的 None 现场重算路径已放弃，见文首第二个 callout 第 2 点。）
    fn paged_prefill(&self, shape: &PagedPrefillShape, ragged: &PagedRagged,
                     data: &PagedPrefillData, prepared: &dyn AttentionPrepared,
                     ws: PagedAttnWorkspace, lc: &LaunchCtx) -> Result<LaunchInfo>;
}
```

`Executor` 侧镜像（engine 永不写 `plan`；`ws` 折进 `PreparedAttn` 句柄，调用点不出现）：

```rust
impl Executor {
    pub fn prepare_paged_prefill(&self, shape: &PagedPrefillShape,
                                 ragged: &PagedRagged,
                                 ws: PagedAttnWorkspace) -> Result<(PreparedAttn, LaunchInfo)>;
    pub fn paged_prefill(&self, shape: &PagedPrefillShape, ragged: &PagedRagged,
                         data: &PagedPrefillData,
                         prepared: &PreparedAttn) -> Result<LaunchInfo>;
}
```

- `PagedRagged`：host `qo_indptr`/`kv_page_indptr` 数组（调度用）+ device `qo_indptr` / page 表（`page_indices`/`page_indptr`/`last_page_len`，KV 寻址用）+ `page_size` + `layout`。FlashInfer 调度器跑在 host 数组上，kernel 解引用 device 指针，而 HAL 无 D2H 拷贝，故两种形式都随 ragged 携带。
- `PagedPrefillData`：纯数据 —— `q/k/v/out`、strides、`sm_scale`、`lse`。
- 后端 `paged_prefill` 收**非可选**句柄 + 显式 `ws`（后端无状态、无 allocator）；`ws` 的持有与句柄配对由 `Executor` 的 `PreparedAttn` 负责，故 `execute` 为 `&self`。

---

算子名与配置类型是规划名（§4.3），随各组落地才会声明；`PlanId`/`PlanStore`/`Plans`/`Executor` 是已落地的真实接口。

### 5.1 启动期：建链路、签发 plan、汇总 workspace（每设备一次）

```rust
use hal_api::*;

// 1. 注册后端、发现设备、打开（既有 backend 链）
Registry::global().register(Arc::new(CudaPlugin));
let backend = Registry::global().select_best()?;
let ctx = backend.open(DeviceId { kind: DeviceKind::Cuda, index: 0 })?;
let k = ctx.kernels();
let caps = ctx.capabilities();   // 能力协商：决定走哪些配置，略

// 2. 签发 plan：每个 (算子, 配置, shape 桶) 一次，回退分支只出现在这里
let mut plans = Plans::default();

let qkv_cfg = MatmulConfig {
    m: MAX_BATCH_TOKENS,          // shape 桶上界（batch padding 的目标值）
    n: model.qkv_out_dim, k: model.hidden_size,
    dtype: DType::Bf16, accum: AccumDType::F32, epilogue: Epilogue::None,
};
let qkv_gemm = plans.matmul.insert(match k.plan_matmul(&qkv_cfg) {
    Err(KernelError::UnsupportedConfig { .. }) =>      // bf16 不行就降 f16
        k.plan_matmul(&qkv_cfg.with_dtype(DType::F16))?,
    other => other?,
});
let o_gemm  = plans.matmul.insert(k.plan_matmul(&o_cfg)?);
let attn    = plans.attention.insert(k.plan_paged_attention(&attn_cfg)?);

// 3. engine 的层结构体只存 4 字节、可 Copy 的 id
struct LayerPlan { qkv_gemm: PlanId<dyn MatmulPlan>,
                   o_gemm:   PlanId<dyn MatmulPlan>,
                   attn:     PlanId<dyn AttentionPlan> }
let layer = LayerPlan { qkv_gemm, o_gemm, attn };

// 4. workspace 预算：从 plan 表读出，静态、与实选变体绑定
let ws = pool.alloc_workspace(plans.max_workspace_size())?;

// 5. 流：按硬件引擎种类配置，不按任务数
let compute  = ctx.create_stream(StreamPriority::High)?;
let transfer = ctx.create_stream(StreamPriority::Low)?;
```

### 5.2 稳态：每 worker 每次前向，栈上绑定一次

```rust
// 绑定：几个指针的成本，用完即弃；上下文自此隐身于 exec
let exec = Executor { kernels: k, stream: &*compute,
                      workspace: ws.view(), plans: &plans };

for (weights, lp) in model.layers.iter().zip(&layer_plans) {
    // 窄签名算子：位置参数（无 plan）
    exec.fused_add_rms_norm(hidden.as_mut(), residual.as_mut(),
                            weights.norm_w.as_ref(), model.eps)?;

    // 带 plan 算子：最后一个参数是 Copy 的 id
    exec.matmul(qkv.as_mut(), hidden.as_ref(), weights.wqkv.as_ref(),
                None, lp.qkv_gemm)?;

    exec.apply_rope(q.as_mut(), Some(k_new.as_mut()),
                    positions.as_ref(), &model.rope)?;

    // 宽签名算子：args 结构体 + opts 缺省
    exec.store_kv(StoreKvArgs {
        k: k_new.as_ref(), v: v_new.as_ref(),
        kv_cache: kv_cache.as_mut(),
        slot_mapping: slots.as_ref(),
    })?;
    exec.paged_attention(PagedAttnArgs {
        out: attn_out.as_mut(), q: q.as_ref(),
        kv_cache: kv_cache.as_ref(),
        block_table: block_table.as_ref(), seq_lens: seq_lens.as_ref(),
        scale: model.rsqrt_head_dim,
        opts: AttnOpts::default(),
    }, lp.attn)?;

    exec.matmul(hidden.as_mut(), attn_out.as_ref(), weights.wo.as_ref(),
                None, lp.o_gemm)?;
    // ... MLP：matmul + glu + matmul，同型 ...
}

exec.sample(SampleArgs { out: tokens.as_mut(), logits: logits.as_ref(),
                         temperature: temps.as_ref(), ..Default::default() })?;
```

### 5.3 跨流依赖：第二个 Executor + Event 显式串联

```rust
// KV 换出走低优先级搬运流：同一设备、另一份绑定
let xfer = Executor { kernels: k, stream: &*transfer,
                      workspace: Workspace::empty(), plans: &plans };

let done = compute.record_event()?;      // 计算流：KV 写入已入队
transfer.wait_event(&*done)?;            // 搬运流：等它，而不是等整条计算流
xfer.copy(host_staging.as_mut(), evicted_blocks.as_ref())?;   // D2H

// 拷完自动归还 block，engine 不阻塞任何线程
transfer.enqueue_host_callback(Box::new(move || pool.release(block_ids)))?;
```

### 5.4 收尾与要点

```rust
compute.synchronize_timeout(Duration::from_secs(5))?;   // 设备侧错误在此浮现
```

- 稳态循环里**没有一个分支、没有一次分配、没有一处上下文参数**——上下文全部隐身于 `exec` 的 `&self`。
- shape 桶：`MatmulConfig::m` 填桶上界，实际尺寸由 launch 时张量 shape 携带；每个桶一个 plan，plan 表大小有界。
- 多卡：每设备一份 `Plans` + 各 worker 自建 `Executor`，`PlanId` 不跨设备。
- graph capture：录制包住 §5.2 的循环即可，plan 已固化、`Plans` 只读，重放天然稳定。

---

## 6. 与既有设计的交互

- **`LaunchCtx` 不变**：`Executor::launch_ctx()` 现场铸造，未来 `LaunchCtx` 加字段（profiling scope、确定性开关）时，`Executor` 是天然的注入点，算子签名依旧不动（`kernel-api.md` §3.6 的初衷）。
- **能力协商不变**：`capabilities()` 仍是"能不能调"的唯一依据；`plan_*` 返回 `UnsupportedConfig` 是能力粒度之下的正常回退分支，返回 `Unsupported` 仍视为后端 bug。
- **一致性测试**：conformance suite 直接测裸 `Kernels` 面 + `plan_*` 契约（同配置重复 plan 的 `workspace_size` 必须稳定；声明支持的配置 `plan_*` 不得失败）。`Executor` 是纯转发，不需要独立的一致性测试。
- **确定性模式**（`FeatureSet::deterministic`）：开启时 `plan_*` 内部不得依赖实测调优等不确定输入，同配置必须选出同一变体。

---

## 7. 待确认的开放问题

1. ~~`exec` 模块留在本 crate 还是拆独立 crate~~ **已定**：留在 `hal_api` 内、以 `src/frontend/` 文件夹模块隔离（§2；模块 2026-08-28 由 `exec` 更名为 `frontend`）。曾短暂拆为独立的 `velos-exec` crate，因功能单薄（两个存储类型 + 一个转发结构体）不值一个发布单元而收回；"后端不依赖调用方一侧"的约束由评审惯例维持，若未来违例增多再重新拆 crate。
2. **带 plan 的组的清单**（§3.2）。`Reduce`（sort / top_k 有变体空间）要不要加入？当前判断是其变体选择便宜、不值得句柄化。
3. **`PlanId` 错 store 误用 panic vs 返回 `Result`**（§3.3）。当前选 panic（engine bug 不是可恢复错误），代价是 `Executor` 方法内有一次隐式 panic 路径。
4. **plan 缓存的持久化**。将来 `plan_*` 引入实测调优后，"按 (backend, arch, 配置) 缓存到磁盘"放后端内部还是 engine 侧？影响 `plan_*` 是否需要接收缓存目录之类的环境信息。
5. **`Plans` 聚合结构 vs engine 自组**。当前 `Plans` 由 `frontend` 模块定义并随组增长，好处是 `max_workspace_size` 与 `Executor` 转发有统一挂点；坏处是多了一个随组演进的类型。
6. **trace 机制**（借鉴 sglang.kernels 的 `enable_fused_op_trace`）：每次 launch 记录 (op, 选中变体, device, 操作数描述符)，真实负载跑一遍即得 benchmark 该覆盖的 shape/dtype 全集。挂点在 `LaunchCtx` 未来的 profiling scope，开关放 `Executor` 还是 `LaunchCtx` 待定。
7. **数值 bisect 开关**（借鉴 `set_fused_op_backend`）：强制 `plan_*` 选参考变体（整体或按组），定位"同一后端内选错变体"引入的数值回归——CPU 参考后端只能对拍跨后端，对不出这种。形态可能是 `plan_*` 的配置项或环境变量，归后端实现、由 conformance suite 约定语义。
8. **新算子的霰弹修改收敛**（首批组落地时执行）：a) `Executor` 转发方法改由 `forward_ops!` 声明宏生成——声明处写一次签名，宏补 `launch_ctx` 和 `PlanId` 查表，结构性保证转发体零逻辑；调用点仍是普通方法，不引入调用点宏。b) "能力上报与 `ops/` 实现同步"从评审约定升级为 conformance 测试：对上报的每个 op group 逐入口调用、断言不返回 `Unsupported`。不做的路线（已否）：trait 默认体返 `Unsupported`（拆掉编译期强制）、proc-macro 单源生成（挤压契约散文）、运行时注册表（丢静态分发）。
