//! Centralized operator test for `argmax` (the `Sampling` group): the greedy choice
//! behind temperature-0 sampling.
//!
//! The CPU reference backend runs on every host; with the `velos_kernels` feature
//! and a visible GPU the CUDA backend runs the same operands and must return the
//! same ids. Both pick the lowest index among equal maxima, so the check is exact.

use std::marker::PhantomData;
use std::sync::Arc;

use half::{bf16, f16};
use hal_api::Executor;
use hal_api::backend::{DeviceContext, KernelBackend};
use hal_api::dtype::DType;
use hal_api::error::{KernelError, Result};
use hal_api::memory::{Allocation, MemoryKind};
use hal_api::ops::sampling::ArgmaxArgs;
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

fn contexts() -> Vec<Arc<dyn DeviceContext>> {
    let cpu = hal_api_cpu::CpuBackend;
    #[cfg_attr(not(feature = "velos_kernels"), allow(unused_mut))]
    let mut all = vec![cpu.open(cpu.devices().unwrap()[0]).unwrap()];
    #[cfg(feature = "velos_kernels")]
    {
        let cuda = hal_api_cuda::CudaBackend;
        if let Some(&d) = cuda.devices().ok().as_ref().and_then(|v| v.first()) {
            all.push(cuda.open(d).unwrap());
            eprintln!("[argmax] running on the CUDA backend too");
        }
    }
    all
}

/// `x` stored as `dtype`, and the values the op will read back (the rounding to
/// F16/Bf16 included), which the host reference works from.
fn encode(dtype: DType, x: &[f32]) -> (Vec<u8>, Vec<f32>) {
    match dtype {
        DType::F32 => (x.iter().flat_map(|v| v.to_le_bytes()).collect(), x.to_vec()),
        DType::F16 => {
            let h: Vec<f16> = x.iter().map(|&v| f16::from_f32(v)).collect();
            (h.iter().flat_map(|v| v.to_le_bytes()).collect(), h.iter().map(|v| v.to_f32()).collect())
        }
        _ => {
            let h: Vec<bf16> = x.iter().map(|&v| bf16::from_f32(v)).collect();
            (h.iter().flat_map(|v| v.to_le_bytes()).collect(), h.iter().map(|v| v.to_f32()).collect())
        }
    }
}

/// What the op must return for one row, computed on the host: the lowest index
/// of the largest value (0 when nothing exceeds `-inf`; NaN never wins), and
/// whether that value is finite.
fn expected_row(row: &[f32]) -> (i32, bool) {
    let (mut index, mut max) = (0, f32::NEG_INFINITY);
    for (j, &v) in row.iter().enumerate() {
        if v > max {
            (index, max) = (j as i32, v);
        }
    }
    (index, max.is_finite())
}

/// The ids and validity the op must produce for `samples`, each a row of `seen`
/// (`[rows * vocab]` widened values) or, when out of range, `(0, false)`.
fn expected(seen: &[f32], rows: usize, vocab: usize, samples: &[i32]) -> Vec<(i32, bool)> {
    samples
        .iter()
        .map(|&r| match usize::try_from(r) {
            Ok(r) if r < rows => expected_row(&seen[r * vocab..][..vocab]),
            _ => (0, false),
        })
        .collect()
}

/// Runs `argmax` over the `[rows, vocab]` matrix `x` (stored as `dtype`) on `ctx`,
/// for the rows `indices` names (every row when `None`), and checks the ids and
/// their validity against the host reference.
fn run(ctx: &Arc<dyn DeviceContext>, dtype: DType, x: &[f32], rows: usize, vocab: usize, indices: Option<&[i32]>) -> Result<Vec<(i32, bool)>> {
    let device = ctx.device();
    let (bytes, seen) = encode(dtype, x);
    let all: Vec<i32> = (0..rows as i32).collect();
    let samples = indices.unwrap_or(&all);
    let n = samples.len();
    let mut mem = Mem { ctx: ctx.clone(), live: Vec::new() };
    let input = mem.upload(&bytes);
    let index = indices.map(|v| mem.upload(&v.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>()));
    // Poison the outputs so a sample the op fails to write cannot pass.
    let out = mem.upload(&vec![0x5A; n * 4]);
    let valid = mem.upload(&vec![0xAA; n]);
    let exec = Executor::new(ctx.clone(), ctx.default_stream().clone());
    exec.argmax(ArgmaxArgs {
        out: TensorMut { ptr: out, desc: desc(DType::I32, &[n]), device, lifetime: PhantomData },
        valid: TensorMut { ptr: valid, desc: desc(DType::Bool, &[n]), device, lifetime: PhantomData },
        input: TensorRef { ptr: input, desc: desc(dtype, &[rows, vocab]), device, lifetime: PhantomData },
        indices: index.map(|ptr| TensorRef { ptr, desc: desc(DType::I32, &[n]), device, lifetime: PhantomData }),
    })?;
    exec.synchronize()?;
    let ids = mem.read(out, n * 4).chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<_>>();
    let flags = mem.read(valid, n);
    let got: Vec<(i32, bool)> = ids
        .into_iter()
        .zip(flags)
        .map(|(id, f)| {
            assert!(f <= 1, "valid flag {f} is not a bool");
            (id, f == 1)
        })
        .collect();
    assert_eq!(got, expected(&seen, rows, vocab, samples), "{dtype:?} rows={rows} vocab={vocab}");
    Ok(got)
}

/// Equal maxima resolve to the lowest index, in every dtype, on the 16-byte vector
/// path (vocab 5000) and the scalar path (5001).
#[test]
fn the_lowest_index_wins_among_equal_maxima() -> Result<()> {
    for ctx in contexts() {
        for dtype in [DType::F32, DType::F16, DType::Bf16] {
            for vocab in [5000usize, 5001] {
                let mut x: Vec<f32> = (0..3 * vocab).map(|i| ((i * 7919) % 1013) as f32 * 0.01).collect();
                x[vocab / 2] = 50.0; // row 0: unique maximum
                for j in [17, 900, 4000] {
                    x[vocab + j] = 60.0; // row 1: three-way tie
                }
                for j in [0, vocab - 1] {
                    x[2 * vocab + j] = 70.0; // row 2: tie at both ends
                }
                let got = run(&ctx, dtype, &x, 3, vocab, None)?;
                assert_eq!(got, [(vocab as i32 / 2, true), (17, true), (0, true)], "{dtype:?} vocab {vocab}");
            }
        }
    }
    Ok(())
}

/// `indices` pick the rows (a row may repeat); a row of only `-inf`, one that
/// peaks at `+inf` and an index outside the matrix are flagged invalid; NaN never
/// wins.
#[test]
fn indices_pick_rows_and_unusable_rows_are_flagged() -> Result<()> {
    const V: usize = 64;
    let mut x: Vec<f32> = (0..4 * V).map(|i| ((i * 37) % 29) as f32 * 0.1 - 1.0).collect();
    x[10] = 3.0; // row 0: maximum at 10
    x[V..2 * V].fill(f32::NEG_INFINITY); // row 1: nothing above -inf
    x[2 * V + 5] = f32::NAN; // row 2: NaN is passed over...
    x[2 * V + 7] = 2.0; // ...for the maximum at 7
    x[3 * V + 9] = f32::INFINITY; // row 3: +inf wins, and is not finite
    x[3 * V + 12] = f32::INFINITY;
    let samples = [3, 1, 2, 0, 0, -1, 4, 2];
    for ctx in contexts() {
        for dtype in [DType::F32, DType::F16, DType::Bf16] {
            let got = run(&ctx, dtype, &x, 4, V, Some(&samples))?;
            let want = [(9, false), (0, false), (7, true), (10, true), (10, true), (0, false), (0, false), (7, true)];
            assert_eq!(got, want, "{dtype:?}");
        }
    }
    Ok(())
}

/// A real vocabulary width, on both load paths, with and without `indices`; random
/// values in Bf16 tie often, so the lowest-index rule is exercised on dense data.
#[test]
fn matches_the_host_on_a_full_vocabulary() -> Result<()> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32 * 20.0 - 10.0
    };
    for ctx in contexts() {
        for vocab in [248_320usize, 248_323] {
            let x: Vec<f32> = (0..5 * vocab).map(|_| next()).collect();
            for dtype in [DType::F32, DType::Bf16] {
                run(&ctx, dtype, &x, 5, vocab, None)?;
                run(&ctx, dtype, &x, 5, vocab, Some(&[4, 4, 0, 2]))?;
            }
        }
    }
    Ok(())
}

/// Bad operands are rejected up front, identically on every backend.
#[test]
fn rejects_malformed_operands() {
    for ctx in contexts() {
        let device = ctx.device();
        let mut mem = Mem { ctx: ctx.clone(), live: Vec::new() };
        let x = mem.upload(&[0u8; 3 * 16 * 4]);
        let o = mem.upload(&[0u8; 3 * 4]);
        let v = mem.upload(&[0u8; 3]);
        let exec = Executor::new(ctx.clone(), ctx.default_stream().clone());
        let call = |input: TensorDesc, out: TensorDesc, valid: TensorDesc| {
            exec.argmax(ArgmaxArgs {
                out: TensorMut { ptr: o, desc: out, device, lifetime: PhantomData },
                valid: TensorMut { ptr: v, desc: valid, device, lifetime: PhantomData },
                input: TensorRef { ptr: x, desc: input, device, lifetime: PhantomData },
                indices: None,
            })
        };
        let ok = (desc(DType::F32, &[3, 16]), desc(DType::I32, &[3]), desc(DType::Bool, &[3]));
        assert!(call(ok.0, ok.1, ok.2).is_ok());
        let integer = call(desc(DType::I32, &[3, 16]), ok.1, ok.2);
        assert!(matches!(integer, Err(KernelError::UnsupportedConfig { .. })));
        let wide_out = call(ok.0, desc(DType::F32, &[3]), ok.2);
        assert!(matches!(wide_out, Err(KernelError::DTypeMismatch { .. })));
        let int_valid = call(ok.0, ok.1, desc(DType::I32, &[3]));
        assert!(matches!(int_valid, Err(KernelError::DTypeMismatch { .. })));
        let two = call(ok.0, desc(DType::I32, &[2]), desc(DType::Bool, &[2]));
        assert!(matches!(two, Err(KernelError::InvalidArgument { .. })), "samples must equal rows without indices");
        let flat = call(desc(DType::F32, &[48]), ok.1, ok.2);
        assert!(matches!(flat, Err(KernelError::InvalidArgument { .. })));
    }
}
