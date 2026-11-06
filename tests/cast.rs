//! Operator test for `cast`: bf16/f16 → f32 widening and f32 → bf16/f16
//! narrowing through the public `Executor` call chain. The CPU reference is
//! checked against a host oracle; under `velos_kernels` with a visible GPU the
//! CUDA backend must match the CPU output bit for bit.

use std::marker::PhantomData;
use std::sync::Arc;

use half::{bf16, f16};
use hal_api::Executor;
use hal_api::backend::{DeviceContext, KernelBackend};
use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::memory::MemoryKind;
use hal_api::shape::{Layout, MAX_RANK, Shape};
use hal_api::tensor::{TensorDesc, TensorMut, TensorRef};
use hal_api_cpu::CpuBackend;

fn desc(dtype: DType, n: usize) -> TensorDesc {
    let mut shape = Shape { rank: 1, dims: [0; MAX_RANK] };
    shape.dims[0] = n;
    TensorDesc { dtype, shape, layout: Layout::Contiguous }
}

fn width(dtype: DType) -> usize {
    match dtype {
        DType::F32 => 4,
        _ => 2,
    }
}

/// Encodes `vals` as `dtype` bytes (round-to-nearest-even for the narrow types).
fn encode(dtype: DType, vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for &v in vals {
        match dtype {
            DType::F32 => out.extend_from_slice(&v.to_le_bytes()),
            DType::F16 => out.extend_from_slice(&f16::from_f32(v).to_le_bytes()),
            DType::Bf16 => out.extend_from_slice(&bf16::from_f32(v).to_le_bytes()),
            _ => unreachable!(),
        }
    }
    out
}

fn decode(dtype: DType, bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks(width(dtype))
        .map(|c| match dtype {
            DType::F32 => f32::from_le_bytes(c.try_into().unwrap()),
            DType::F16 => f16::from_le_bytes(c.try_into().unwrap()).to_f32(),
            DType::Bf16 => bf16::from_le_bytes(c.try_into().unwrap()).to_f32(),
            _ => unreachable!(),
        })
        .collect()
}

/// Casts `src_bytes` (`src_dt`) to `dst_dt` on `ctx`; returns the raw output bytes.
fn execute(
    ctx: &Arc<dyn DeviceContext>,
    src_dt: DType,
    dst_dt: DType,
    src_bytes: &[u8],
    n: usize,
) -> Result<Vec<u8>> {
    let device = ctx.device();
    let stream = Arc::clone(ctx.default_stream());
    let exec = Executor::new(Arc::clone(ctx), Arc::clone(&stream));
    let alloc = ctx.allocator();
    let out_bytes = n * width(dst_dt);

    let stage = alloc.allocate(src_bytes.len().max(1), 256, MemoryKind::HostPinned)?;
    // SAFETY: pinned allocation of at least `src_bytes.len()` bytes.
    unsafe { std::ptr::copy_nonoverlapping(src_bytes.as_ptr(), stage.ptr.base as *mut u8, src_bytes.len()) };
    let src = alloc.allocate(src_bytes.len().max(1), 256, MemoryKind::Device)?;
    let out = alloc.allocate(out_bytes.max(1), 256, MemoryKind::Device)?;
    let host = alloc.allocate(out_bytes.max(1), 256, MemoryKind::HostPinned)?;

    stream.copy_h2d(src.ptr, stage.ptr, src_bytes.len())?;
    exec.cast(
        TensorMut { ptr: out.ptr, desc: desc(dst_dt, n), device, lifetime: PhantomData },
        TensorRef { ptr: src.ptr, desc: desc(src_dt, n), device, lifetime: PhantomData },
    )?;
    stream.copy_d2h(host.ptr, out.ptr, out_bytes)?;
    stream.synchronize()?;
    // SAFETY: pinned allocation holding `out_bytes` bytes just copied from the device.
    let got = unsafe { std::slice::from_raw_parts(host.ptr.base as *const u8, out_bytes).to_vec() };
    unsafe {
        for a in [stage, src, out, host] {
            let _ = alloc.deallocate(a);
        }
    }
    Ok(got)
}

fn values(n: usize) -> Vec<f32> {
    let mut v: Vec<f32> = (0..n)
        .map(|i| {
            let x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
            (x as f32 / 16_777_216.0 - 0.5) * 40.0
        })
        .collect();
    v[0] = 0.0;
    v[1] = -0.0;
    v[2] = 65504.0;
    v[3] = 1e-6;
    v
}

fn run_pair(src_dt: DType, dst_dt: DType) -> Result<()> {
    const N: usize = 1000; // not a multiple of any vector width
    let src_bytes = encode(src_dt, &values(N));
    // Oracle: widen the stored source value, then round to the destination dtype.
    let want = encode(dst_dt, &decode(src_dt, &src_bytes));

    let cpu = CpuBackend;
    let device = *cpu.devices()?.first().expect("cpu backend always has a device");
    let cpu_ctx = cpu.open(device)?;
    let cpu_out = execute(&cpu_ctx, src_dt, dst_dt, &src_bytes, N)?;
    assert_eq!(cpu_out, want, "[cpu:{src_dt:?}->{dst_dt:?}] != host oracle");

    #[cfg(feature = "velos_kernels")]
    {
        use hal_api_cuda::CudaBackend;
        let backend = CudaBackend;
        if let Some(&device) = backend.devices()?.first() {
            let ctx = backend.open(device)?;
            let got = execute(&ctx, src_dt, dst_dt, &src_bytes, N)?;
            assert_eq!(got, cpu_out, "[cuda-vs-cpu:{src_dt:?}->{dst_dt:?}] mismatch");
        }
    }
    Ok(())
}

#[test]
fn cast_bf16_to_f32() -> Result<()> {
    run_pair(DType::Bf16, DType::F32)
}

#[test]
fn cast_f16_to_f32() -> Result<()> {
    run_pair(DType::F16, DType::F32)
}

#[test]
fn cast_f32_to_bf16() -> Result<()> {
    run_pair(DType::F32, DType::Bf16)
}

#[test]
fn cast_f32_to_f16() -> Result<()> {
    run_pair(DType::F32, DType::F16)
}

#[test]
fn cast_same_dtype_copies() -> Result<()> {
    run_pair(DType::Bf16, DType::Bf16)
}
