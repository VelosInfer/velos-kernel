//! Centralized operator test for `embedding` (the `Transform` group): the device
//! row gather behind the engine's token embedding.
//!
//! The CPU reference backend runs on every host; with the `velos_kernels` feature
//! and a visible GPU the CUDA backend runs the same operands and must produce
//! the same bytes. The op moves bytes, so the check is exact, not a tolerance.

use std::marker::PhantomData;
use std::sync::Arc;

use hal_api::Executor;
use hal_api::backend::{DeviceContext, KernelBackend};
use hal_api::dtype::DType;
use hal_api::error::{KernelError, Result};
use hal_api::memory::{Allocation, MemoryKind};
use hal_api::shape::{Layout, MAX_RANK, Shape};
use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};

fn desc(dtype: DType, dims: &[usize]) -> TensorDesc {
    let mut shape = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
    shape.dims[..dims.len()].copy_from_slice(dims);
    TensorDesc { dtype, shape, layout: Layout::Contiguous }
}

/// Owns the allocations of one scenario and frees them on drop.
struct Mem {
    ctx: Arc<dyn DeviceContext>,
    live: Vec<Allocation>,
}

impl Mem {
    fn alloc(&mut self, bytes: usize, kind: MemoryKind) -> DevicePtr {
        let a = self.ctx.allocator().allocate(bytes.max(1), 256, kind).unwrap();
        self.live.push(a);
        a.ptr
    }

    fn upload(&mut self, bytes: &[u8]) -> DevicePtr {
        let stage = self.alloc(bytes.len(), MemoryKind::HostPinned);
        // SAFETY: a fresh pinned allocation of `bytes.len()` bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), stage.base as *mut u8, bytes.len()) };
        let dev = self.alloc(bytes.len(), MemoryKind::Device);
        let stream = self.ctx.default_stream();
        stream.copy_h2d(dev, stage, bytes.len()).unwrap();
        stream.synchronize().unwrap();
        dev
    }

    fn read(&mut self, src: DevicePtr, len: usize) -> Vec<u8> {
        let stage = self.alloc(len, MemoryKind::HostPinned);
        let stream = self.ctx.default_stream();
        stream.copy_d2h(stage, src, len).unwrap();
        stream.synchronize().unwrap();
        // SAFETY: the copy completed; `stage` holds `len` bytes.
        unsafe { std::slice::from_raw_parts(stage.base as *const u8, len).to_vec() }
    }
}

impl Drop for Mem {
    fn drop(&mut self) {
        for a in self.live.drain(..) {
            // SAFETY: allocated from this allocator; the stream has drained.
            let _ = unsafe { self.ctx.allocator().deallocate(a) };
        }
    }
}

/// Byte pattern that differs per (row, byte), so a wrong row or offset shows.
fn table_bytes(rows: usize, row_bytes: usize) -> Vec<u8> {
    (0..rows * row_bytes).map(|i| ((i / row_bytes) * 31 + (i % row_bytes) * 7 + 1) as u8 | 1).collect()
}

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// What the op must produce, computed on the host.
fn expected(table: &[u8], rows: usize, row_bytes: usize, ids: &[i32], vocab_start: u32) -> Vec<u8> {
    let mut out = Vec::new();
    for &id in ids {
        let r = i64::from(id) - i64::from(vocab_start);
        if (0..rows as i64).contains(&r) {
            out.extend_from_slice(&table[r as usize * row_bytes..][..row_bytes]);
        } else {
            out.extend(std::iter::repeat_n(0, row_bytes));
        }
    }
    out
}

/// Runs `embedding` on `ctx` and returns the output bytes.
fn run(ctx: &Arc<dyn DeviceContext>, dtype: DType, rows: usize, width: usize, ids: &[i32], vocab_start: u32) -> Result<Vec<u8>> {
    let device = ctx.device();
    let row_bytes = width * dtype.size_bytes();
    let table = table_bytes(rows, row_bytes);
    let mut mem = Mem { ctx: ctx.clone(), live: Vec::new() };
    let t = mem.upload(&table);
    let i = mem.upload(&i32_bytes(ids));
    // Poison the output so a row the op fails to write cannot pass for a zero row.
    let o = mem.upload(&vec![0xA5; ids.len() * row_bytes]);
    let exec = Executor::new(ctx.clone(), ctx.default_stream().clone());
    exec.embedding(
        TensorMut { ptr: o, desc: desc(dtype, &[ids.len(), width]), device, lifetime: PhantomData },
        TensorRef { ptr: t, desc: desc(dtype, &[rows, width]), device, lifetime: PhantomData },
        TensorRef { ptr: i, desc: desc(DType::I32, &[ids.len()]), device, lifetime: PhantomData },
        vocab_start,
    )?;
    exec.synchronize()?;
    let got = mem.read(o, ids.len() * row_bytes);
    assert_eq!(got, expected(&table, rows, row_bytes, ids, vocab_start), "{dtype:?} rows={rows} width={width} start={vocab_start}");
    Ok(got)
}

fn contexts() -> Vec<Arc<dyn DeviceContext>> {
    let cpu = hal_api_cpu::CpuBackend;
    #[cfg_attr(not(feature = "velos_kernels"), allow(unused_mut))]
    let mut all = vec![cpu.open(cpu.devices().unwrap()[0]).unwrap()];
    #[cfg(feature = "velos_kernels")]
    {
        let cuda = hal_api_cuda::CudaBackend;
        if let Some(&d) = cuda.devices().ok().as_ref().and_then(|v| v.first()) {
            all.push(cuda.open(d).unwrap());
            eprintln!("[embedding] running on the CUDA backend too");
        }
    }
    all
}

/// The whole table on one rank, ids in range, rows of every alignment class:
/// 16-byte vectors (bf16 width 256), 4-byte (width 6) and single bytes (width 3).
#[test]
fn gathers_rows_for_every_alignment() -> Result<()> {
    let ids = [5, 0, 63, 5, 17, 40, 1, 2, 62, 31];
    for ctx in contexts() {
        for (dtype, width) in [(DType::Bf16, 256), (DType::Bf16, 6), (DType::Bf16, 3), (DType::F32, 129)] {
            run(&ctx, dtype, 64, width, &ids, 0)?;
        }
    }
    Ok(())
}

/// A tensor-parallel rank's slice of the vocabulary: ids outside it come back as
/// zero rows, ids inside are rebased by `vocab_start`.
#[test]
fn ids_outside_the_slice_are_zero_rows() -> Result<()> {
    let ids = [0, 31, 32, 33, 63, 64, 100, -1, 40];
    for ctx in contexts() {
        run(&ctx, DType::Bf16, 32, 64, &ids, 32)?; // owns ids 32..64
        run(&ctx, DType::Bf16, 32, 64, &ids, 0)?; // owns ids 0..32
    }
    Ok(())
}

#[test]
fn zero_tokens_is_a_no_op() -> Result<()> {
    for ctx in contexts() {
        run(&ctx, DType::Bf16, 8, 16, &[], 0)?;
    }
    Ok(())
}

/// Bad operands are rejected up front, identically on every backend.
#[test]
fn rejects_malformed_operands() {
    for ctx in contexts() {
        let device = ctx.device();
        let mut mem = Mem { ctx: ctx.clone(), live: Vec::new() };
        let t = mem.upload(&table_bytes(8, 32));
        let i = mem.upload(&i32_bytes(&[1, 2, 3]));
        let o = mem.upload(&[0u8; 3 * 32]);
        let exec = Executor::new(ctx.clone(), ctx.default_stream().clone());
        let call = |out: TensorDesc, table: TensorDesc, ids: TensorDesc| {
            exec.embedding(
                TensorMut { ptr: o, desc: out, device, lifetime: PhantomData },
                TensorRef { ptr: t, desc: table, device, lifetime: PhantomData },
                TensorRef { ptr: i, desc: ids, device, lifetime: PhantomData },
                0,
            )
        };
        let ok = (desc(DType::Bf16, &[3, 16]), desc(DType::Bf16, &[8, 16]), desc(DType::I32, &[3]));
        assert!(call(ok.0, ok.1, ok.2).is_ok());
        assert!(matches!(
            call(desc(DType::F32, &[3, 16]), ok.1, ok.2),
            Err(KernelError::DTypeMismatch { .. })
        ));
        assert!(matches!(
            call(ok.0, ok.1, desc(DType::U64, &[3])),
            Err(KernelError::DTypeMismatch { .. })
        ));
        assert!(matches!(
            call(desc(DType::Bf16, &[3, 8]), ok.1, ok.2),
            Err(KernelError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            call(desc(DType::Bf16, &[2, 16]), ok.1, ok.2),
            Err(KernelError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            call(ok.0, desc(DType::Bf16, &[8]), ok.2),
            Err(KernelError::ShapeMismatch { .. })
        ));
    }
}
