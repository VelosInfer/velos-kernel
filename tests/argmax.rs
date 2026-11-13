//! Deterministic greedy selection through the public executor on each backend.
use std::{marker::PhantomData, sync::Arc};
use hal_api::{DType, Executor, Layout, MemoryKind, Result, Shape, TensorDesc, TensorMut, TensorRef};
use hal_api::backend::{DeviceContext, KernelBackend};

fn desc(dtype: DType, dims: &[usize]) -> TensorDesc {
    let mut shape = Shape { rank: dims.len() as u8, dims: [0; 8] };
    shape.dims[..dims.len()].copy_from_slice(dims);
    TensorDesc { dtype, shape, layout: Layout::Contiguous }
}

fn check(ctx: Arc<dyn DeviceContext>) -> Result<()> {
    let stream = ctx.default_stream();
    let exec = Executor::new(ctx.clone(), stream.clone());
    for vocab in [1, 3, 257, 1025] {
        let rows = 5;
        let mut values = vec![-2.0f32; rows * vocab];
        values[vocab - 1] = 2.0;
        values[0] = 2.0;
        values[2 * vocab - 1] = 4.0;
        values[2 * vocab] = f32::NAN;
        values[3 * vocab] = f32::INFINITY;
        values[4 * vocab..].fill(f32::NEG_INFINITY);
        let bytes = values.len() * 4;
        let a = ctx.allocator();
        let input = a.allocate(bytes, 256, MemoryKind::Device)?;
        let output = a.allocate(rows * 4, 256, MemoryKind::Device)?;
        let upload = exec.pinned_scratch(bytes)?;
        let download = exec.pinned_scratch(rows * 4)?;
        // SAFETY: exclusive pinned allocation sized for the full input.
        unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), upload.workspace().ptr.base as *mut f32, values.len()); }
        let result = (|| {
            stream.copy_h2d(input.ptr, upload.workspace().ptr, bytes)?;
            exec.argmax(
                TensorMut { ptr: output.ptr, desc: desc(DType::I32, &[rows]), device: ctx.device(), lifetime: PhantomData },
                TensorRef { ptr: input.ptr, desc: desc(DType::F32, &[rows, vocab]), device: ctx.device(), lifetime: PhantomData },
            )?;
            stream.copy_d2h(download.workspace().ptr, output.ptr, rows * 4)?;
            Ok(())
        })();
        // Even a failed enqueue must drain before freeing device buffers.
        stream.synchronize()?;
        if result.is_ok() {
            let got = unsafe { std::slice::from_raw_parts(download.workspace().ptr.base as *const i32, rows) };
            assert_eq!(got, [0, vocab as i32 - 1, -1, -1, -1]);
        }
        unsafe { a.deallocate(input)?; a.deallocate(output)?; }
        result?;
    }
    Ok(())
}

#[test]
fn argmax_preserves_ties_tail_rows_and_invalid_markers() -> Result<()> {
    let cpu = hal_api_cpu::CpuBackend;
    check(cpu.open(cpu.devices()?[0])?)?;
    #[cfg(feature = "velos_kernels")]
    {
        let cuda = hal_api_cuda::CudaBackend;
        for device in cuda.devices()? { check(cuda.open(device)?)?; }
    }
    Ok(())
}
