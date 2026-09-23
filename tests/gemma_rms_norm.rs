//! Centralized operator test for RMSNorm and GemmaRMSNorm, comparing backends.
//!
//! Same shape as [`attention_paged_prefill`](attention_paged_prefill): drives
//! the op through the public call chain the engine uses
//! ([`hal_api::Executor`] → `Kernels` → the backend op), staging every operand
//! through `Device` memory exactly as a real launch does.
//!
//! The **CPU reference backend runs on every host** and produces the reference
//! output; its own correctness is covered by the unit tests in `hal_api_cpu`
//! (`ops/norm.rs`). With the `flashinfer` feature (which links FlashInfer's
//! RMSNorm, selecting the Gemma `1 + weight` form via a bias flag) and a visible
//! GPU the **CUDA backend** runs the same operands and must match. Pure
//! CPU-vs-CUDA cross-check (inputs rounded f32 → bf16; both accumulate in f32,
//! agreement within ~2e-2).

use std::marker::PhantomData;
use std::sync::Arc;

use half::bf16;
use hal_api::Executor;
use hal_api::backend::{DeviceContext, KernelBackend};
use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::memory::{Allocation, DeviceAllocator, MemoryKind};
use hal_api::shape::{Layout, MAX_RANK, Shape};
use hal_api::stream::Stream;
use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};
use hal_api_cpu::CpuBackend;

/// Absolute+relative tolerance for the CUDA bf16 output vs the CPU reference.
#[cfg_attr(not(feature = "flashinfer"), allow(dead_code))]
const TOL: f32 = 2e-2;
/// Variance epsilon shared by both backends (the value transformer configs use).
const EPS: f32 = 1e-6;

fn sample(seed: usize) -> f32 {
    let mut x = (seed as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    ((x & 0xFFFF) as f32 / 65535.0) - 0.5
}

fn desc(dims: &[usize]) -> TensorDesc {
    let mut shape = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
    shape.dims[..dims.len()].copy_from_slice(dims);
    TensorDesc { dtype: DType::Bf16, shape, layout: Layout::Contiguous }
}

struct Arena<'a> {
    allocator: &'a dyn DeviceAllocator,
    live: Vec<Allocation>,
}

impl<'a> Arena<'a> {
    fn new(ctx: &'a dyn DeviceContext) -> Self {
        Self { allocator: ctx.allocator(), live: Vec::new() }
    }

    fn alloc(&mut self, bytes: usize, kind: MemoryKind) -> Result<DevicePtr> {
        let a = self.allocator.allocate(bytes.max(1), 256, kind)?;
        let ptr = a.ptr;
        self.live.push(a);
        Ok(ptr)
    }

    fn upload_bf16(&mut self, stream: &dyn Stream, data: &[f32]) -> Result<DevicePtr> {
        let bytes = data.len() * size_of::<bf16>();
        let stage = self.alloc(bytes, MemoryKind::HostPinned)?;
        // SAFETY: just-allocated pinned buffer of exactly `data.len()` bf16s.
        unsafe {
            let dst = stage.base as *mut bf16;
            for (i, &v) in data.iter().enumerate() {
                *dst.add(i) = bf16::from_f32(v);
            }
        }
        let dev = self.alloc(bytes, MemoryKind::Device)?;
        stream.copy_h2d(dev, stage, bytes)?;
        Ok(dev)
    }

    fn device_bf16(&mut self, n: usize) -> Result<DevicePtr> {
        self.alloc(n * size_of::<bf16>(), MemoryKind::Device)
    }

    fn pinned_bf16(&mut self, n: usize) -> Result<DevicePtr> {
        self.alloc(n * size_of::<bf16>(), MemoryKind::HostPinned)
    }
}

impl Drop for Arena<'_> {
    fn drop(&mut self) {
        for a in self.live.drain(..) {
            // SAFETY: each `a` came from this allocator; the caller synchronises
            // the stream before the arena drops, so no launch still reads it.
            unsafe {
                let _ = self.allocator.deallocate(a);
            }
        }
    }
}

fn read_bf16(ptr: DevicePtr, n: usize) -> Vec<f32> {
    // SAFETY: `ptr` is a pinned host buffer of at least `n` bf16s, and the
    // stream has been synchronised so the kernel's writes are visible.
    unsafe {
        let src = ptr.base as *const bf16;
        (0..n).map(|i| (*src.add(i)).to_f32()).collect()
    }
}

/// Which norm form to launch — the two share operands and differ only by the
/// `1 + weight` bias FlashInfer applies for Gemma.
#[derive(Clone, Copy)]
enum Form {
    Rms,
    Gemma,
}

/// Runs the chosen norm over `rows × hidden` on `ctx` and returns the output.
fn execute(
    ctx: &Arc<dyn DeviceContext>,
    form: Form,
    rows: usize,
    hidden: usize,
    x: &[f32],
    w: &[f32],
) -> Result<Vec<f32>> {
    let device = ctx.device();
    let n = rows * hidden;

    let stream = Arc::clone(ctx.default_stream());
    let exec = Executor::new(Arc::clone(ctx), Arc::clone(&stream));

    let mut arena = Arena::new(&**ctx);
    let x_ptr = arena.upload_bf16(&*stream, x)?;
    let w_ptr = arena.upload_bf16(&*stream, w)?;
    let out_ptr = arena.device_bf16(n)?;

    let out = TensorMut { ptr: out_ptr, desc: desc(&[rows, hidden]), device, lifetime: PhantomData };
    let input = TensorRef { ptr: x_ptr, desc: desc(&[rows, hidden]), device, lifetime: PhantomData };
    let weight = TensorRef { ptr: w_ptr, desc: desc(&[hidden]), device, lifetime: PhantomData };
    match form {
        Form::Rms => exec.rms_norm(out, input, weight, EPS)?,
        Form::Gemma => exec.gemma_rms_norm(out, input, weight, EPS)?,
    };

    let out_host = arena.pinned_bf16(n)?;
    stream.copy_d2h(out_host, out_ptr, n * size_of::<bf16>())?;
    stream.synchronize()?;
    Ok(read_bf16(out_host, n))
}

#[cfg_attr(not(feature = "flashinfer"), allow(dead_code))]
fn assert_close(label: &str, got: &[f32], want: &[f32], tol: f32) -> f32 {
    assert_eq!(got.len(), want.len(), "[{label}] length mismatch");
    let mut max_err = 0.0f32;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let err = (g - w).abs();
        max_err = max_err.max(err);
        assert!(
            err <= tol + tol * w.abs(),
            "[{label}] mismatch at flat index {i}: got {g}, want {w} (|err| {err})",
        );
    }
    max_err
}

/// Builds operands for `rows × hidden`, runs the chosen norm on the CPU
/// reference (always) and — with `flashinfer` and a visible GPU — on CUDA,
/// asserting CUDA matches the CPU reference.
fn run_case(name: &str, form: Form, rows: usize, hidden: usize) -> Result<()> {
    let round = |v: f32| bf16::from_f32(v).to_f32();
    let x: Vec<f32> = (0..rows * hidden).map(|i| round(sample(i))).collect();
    // Weights near 0 so the Gemma `1 + w` factor stays near 1 and the bf16
    // rounding of both the weight and the product stays tight.
    let w: Vec<f32> = (0..hidden).map(|i| round(sample(1_000_000 + i) * 0.2)).collect();

    let cpu = CpuBackend;
    let device = *cpu.devices()?.first().expect("cpu backend always has a device");
    let cpu_ctx = cpu.open(device)?;
    let cpu_out = execute(&cpu_ctx, form, rows, hidden, &x, &w)?;
    eprintln!("[cpu:{name}] produced {rows}x{hidden}");

    #[cfg(feature = "flashinfer")]
    {
        use hal_api_cuda::CudaBackend;
        let backend = CudaBackend;
        if let Some(&device) = backend.devices()?.first() {
            let cuda_ctx = backend.open(device)?;
            let cuda_out = execute(&cuda_ctx, form, rows, hidden, &x, &w)?;
            let err = assert_close(&format!("cuda-vs-cpu:{name}"), &cuda_out, &cpu_out, TOL);
            eprintln!("[cuda:{name}] ok — matches cpu within {err:.2e}");
        } else {
            eprintln!("[cuda:{name}] no CUDA device visible — skipping");
        }
    }
    #[cfg(not(feature = "flashinfer"))]
    let _ = &cpu_out;
    Ok(())
}

/// Plain RMSNorm over a single hidden-sized row.
#[test]
fn rms_norm_single_row() -> Result<()> {
    run_case("rms_norm_single_row", Form::Rms, 1, 2048)
}

/// Plain RMSNorm over a batch of rows.
#[test]
fn rms_norm_batch() -> Result<()> {
    run_case("rms_norm_batch", Form::Rms, 8, 4096)
}

/// GemmaRMSNorm (`x * rsqrt(mean(x²)+eps) * (1 + w)`) over a single row.
#[test]
fn gemma_rms_norm_single_row() -> Result<()> {
    run_case("gemma_rms_norm_single_row", Form::Gemma, 1, 2048)
}

/// GemmaRMSNorm over a batch of rows.
#[test]
fn gemma_rms_norm_batch() -> Result<()> {
    run_case("gemma_rms_norm_batch", Form::Gemma, 8, 4096)
}
