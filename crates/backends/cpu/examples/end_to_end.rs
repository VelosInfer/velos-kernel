//! End-to-end call chain against the real CPU reference backend:
//!
//! ```text
//! main()                              engine 侧（本文件只有 engine 代码）
//!   Registry::global().register(CpuPlugin)  后端注册：唯一点名后端 crate 的地方
//!   registry.select_best()            按 priority 选出可用后端
//!   backend.open(device)              打开设备（KernelBackend 链）
//!   ctx.capabilities()                启动期能力检查
//!   ctx.allocator().allocate()        裸分配（内存归 engine 管）
//!   TensorRef / TensorMut             描述视图（不搬数据）
//!   Executor { .. }                   绑定 kernels/stream/workspace
//!   exec.rms_norm(out, x, w, eps)     ← 调用点：只有操作数
//!     └ Kernels::rms_norm(.., &lc)    Executor 纯转发，补上 LaunchCtx
//!         └ backends/cpu/src/ops/norm.rs   厂商代码：校验 → 类型键查表 → 计算
//!   stream.synchronize()              异步契约收口
//! ```
//!
//! Run with:
//!
//! ```text
//! cargo run -p hal_api_cpu --example end_to_end
//! ```

use std::marker::PhantomData;
use std::sync::Arc;

use hal_api::device::OpGroup;
use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::frontend::{Executor, Registry};
use hal_api::memory::{MemoryKind, Workspace};
use hal_api::shape::{Layout, Shape, MAX_RANK};
use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};
use hal_api_cpu::CpuPlugin;

fn shape_of(dims: &[usize]) -> Shape {
    let mut s = Shape {
        rank: dims.len() as u8,
        dims: [0; MAX_RANK],
    };
    s.dims[..dims.len()].copy_from_slice(dims);
    s
}

fn main() -> Result<()> {
    const ROWS: usize = 4;
    const HIDDEN: usize = 8;
    const EPS: f32 = 1e-6;

    // 1. 后端注册 → 选型 → 打开设备（标准发现路径）
    //    注册是整条链上唯一需要点名具体后端 crate 的地方；真实 engine 会在这里
    //    把 CudaPlugin 等一并注册进去，CpuPlugin 的 priority 最低，天然做兜底。
    let registry = Registry::global();
    registry.register(Arc::new(CpuPlugin));

    let backend = registry.select_best()?;
    let device = backend.devices()?[0];
    let ctx = backend.open(device)?;

    // 2. 启动期能力检查：Norm 组在不在（§3.7 不靠试错）
    assert!(ctx.capabilities().op_groups.contains(&OpGroup::Norm));

    // 3. 裸分配 + engine 侧填数据（内存归 engine 管，§3.2）
    //    CPU 后端 DevicePtr::base 即虚拟地址（指针可寻址后端的约定）
    let alloc = ctx.allocator();
    let elem = size_of::<f32>();
    let in_buf = alloc.allocate(ROWS * HIDDEN * elem, 64, MemoryKind::Device)?;
    let w_buf = alloc.allocate(HIDDEN * elem, 64, MemoryKind::Device)?;
    let out_buf = alloc.allocate(ROWS * HIDDEN * elem, 64, MemoryKind::Device)?;

    let input_host: Vec<f32> = (0..ROWS * HIDDEN).map(|i| (i as f32).sin() * 3.0).collect();
    let weight_host: Vec<f32> = (0..HIDDEN).map(|i| 1.0 + i as f32 * 0.1).collect();
    unsafe {
        std::ptr::copy_nonoverlapping(input_host.as_ptr(), in_buf.ptr.base as *mut f32, ROWS * HIDDEN);
        std::ptr::copy_nonoverlapping(weight_host.as_ptr(), w_buf.ptr.base as *mut f32, HIDDEN);
    }

    // 4. 描述视图：(指针, dtype, shape, layout, device)，不搬数据（§3.3）
    //    构造视图即断言不变量成立——正式的 unsafe 构造函数随首个后端落地
    let desc = |dims: &[usize]| TensorDesc {
        dtype: DType::F32,
        shape: shape_of(dims),
        layout: Layout::Contiguous,
    };
    let input = TensorRef {
        ptr: in_buf.ptr,
        desc: desc(&[ROWS, HIDDEN]),
        device,
        lifetime: PhantomData,
    };
    let weight = TensorRef {
        ptr: w_buf.ptr,
        desc: desc(&[HIDDEN]),
        device,
        lifetime: PhantomData,
    };
    let out = TensorMut {
        ptr: out_buf.ptr,
        desc: desc(&[ROWS, HIDDEN]),
        device,
        lifetime: PhantomData,
    };

    // 5. 绑定 Executor：Norm 组不需要 workspace，给零尺寸即可
    //    （变体选择在后端 launch 期按 (dtype, hidden) 键查表，见 ops/norm.rs）
    let stream = ctx.default_stream();
    let exec = Executor {
        kernels: ctx.kernels(),
        stream: &**stream,
        workspace: Workspace {
            ptr: DevicePtr { base: 0, byte_offset: 0 },
            size: 0,
            lifetime: PhantomData,
        },
    };

    // 6. 调用点：只有操作数 —— 上下文全部隐身于 exec
    exec.rms_norm(out, input, weight, EPS)?;

    // 7. 异步契约收口：结果在 synchronize 之后可读
    stream.synchronize()?;

    // 8. 对拍：与 engine 侧的纯 Rust 参考实现比较
    let device_out =
        unsafe { std::slice::from_raw_parts(out_buf.ptr.base as *const f32, ROWS * HIDDEN) };
    let mut max_abs_diff = 0.0f32;
    for r in 0..ROWS {
        let row = &input_host[r * HIDDEN..(r + 1) * HIDDEN];
        let inv_rms =
            1.0 / (row.iter().map(|v| v * v).sum::<f32>() / HIDDEN as f32 + EPS).sqrt();
        for i in 0..HIDDEN {
            let expected = row[i] * inv_rms * weight_host[i];
            max_abs_diff = max_abs_diff.max((device_out[r * HIDDEN + i] - expected).abs());
        }
    }
    println!("registered     : {:?}", registry.registered());
    println!("available      : {:?}", registry.available());
    println!("backend        : {}", ctx.backend_name());
    println!("device         : {:?} ({})", ctx.device(), ctx.properties().name);
    println!("op             : rms_norm [{ROWS}x{HIDDEN}] f32, eps={EPS}");
    println!("out[0][..4]    : {:?}", &device_out[..4]);
    println!("max |diff|     : {max_abs_diff:e}");
    assert!(max_abs_diff < 1e-6, "cpu backend disagrees with reference");
    println!("end-to-end OK  : engine -> Executor -> Kernels -> {}", ctx.backend_name());

    // 9. 释放（Allocation 无 Drop，释放时机归 engine，§3.2）
    unsafe {
        alloc.deallocate(in_buf)?;
        alloc.deallocate(w_buf)?;
        alloc.deallocate(out_buf)?;
    }
    Ok(())
}
