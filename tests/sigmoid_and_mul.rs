//! Centralized operator test for the fused `sigmoid_and_mul`, comparing
//! backends.
//!
//! Same shape as [`elementwise_add`](elementwise_add): drives the op through the
//! public call chain the engine uses ([`hal_api::Executor`] → `Kernels` → the
//! backend op), staging every operand through `Device` memory exactly as a real
//! launch does. Lives at the workspace root (`tests/`) so every operator's tests
//! sit together.
//!
//! The **CPU reference backend runs on every host** and produces the reference
//! output; its own correctness is covered by the unit tests in `hal_api_cpu`
//! (`ops/elementwise.rs`). With the `velos_kernels` feature (which links our
//! hand-written vectorised bf16 kernel) and a visible GPU the **CUDA backend**
//! runs the same operands and must match. This file makes no independent numeric
//! claim: it is a pure CPU-vs-CUDA cross-check (inputs rounded f32 → bf16; both
//! compute `sigmoid(gate) * x` in f32, so agreement is within a ~2e-2
//! tolerance).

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
#[cfg_attr(not(feature = "velos_kernels"), allow(dead_code))]
const TOL: f32 = 2e-2;

/// Deterministic pseudo-random value in roughly [-0.5, 0.5] from an integer
/// seed — reproducible operands without a data file (matches the `add` test's
/// sampler).
fn sample(seed: usize) -> f32 {
    let mut x = (seed as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    ((x & 0xFFFF) as f32 / 65535.0) - 0.5
}

/// A bf16 + contiguous `TensorDesc` over `dims`.
fn desc(dims: &[usize]) -> TensorDesc {
    let mut shape = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
    shape.dims[..dims.len()].copy_from_slice(dims);
    TensorDesc { dtype: DType::Bf16, shape, layout: Layout::Contiguous }
}

/// Owns every allocation for one run and frees them together on drop, so a
/// failing assertion still releases device + pinned memory.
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

    /// Stages `data` (cast to bf16) into pinned host memory and copies it up to a
    /// fresh `Device` buffer on `stream`. Staging stays alive until the caller
    /// synchronises, as the async copy requires.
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

/// Reads `n` bf16 values back from a (pinned, host-addressable) pointer.
fn read_bf16(ptr: DevicePtr, n: usize) -> Vec<f32> {
    // SAFETY: `ptr` is a pinned host buffer of at least `n` bf16s, and the
    // stream has been synchronised so the kernel's writes are visible.
    unsafe {
        let src = ptr.base as *const bf16;
        (0..n).map(|i| (*src.add(i)).to_f32()).collect()
    }
}

/// Runs `sigmoid_and_mul` for `dims` on `ctx` and returns the output as f32.
/// Backend-agnostic: the CPU reference uses heap "device" memory and memcpy
/// copies, the CUDA backend real device memory and DMA.
fn execute(
    ctx: &Arc<dyn DeviceContext>,
    dims: &[usize],
    gate: &[f32],
    x: &[f32],
) -> Result<Vec<f32>> {
    let device = ctx.device();
    let n: usize = dims.iter().product();

    let stream = Arc::clone(ctx.default_stream());
    let exec = Executor::new(Arc::clone(ctx), Arc::clone(&stream));

    let mut arena = Arena::new(&**ctx);
    let gate_ptr = arena.upload_bf16(&*stream, gate)?;
    let x_ptr = arena.upload_bf16(&*stream, x)?;
    let out_ptr = arena.device_bf16(n)?;

    exec.sigmoid_and_mul(
        TensorMut { ptr: out_ptr, desc: desc(dims), device, lifetime: PhantomData },
        TensorRef { ptr: gate_ptr, desc: desc(dims), device, lifetime: PhantomData },
        TensorRef { ptr: x_ptr, desc: desc(dims), device, lifetime: PhantomData },
    )?;

    let out_host = arena.pinned_bf16(n)?;
    stream.copy_d2h(out_host, out_ptr, n * size_of::<bf16>())?;
    stream.synchronize()?;
    Ok(read_bf16(out_host, n))
}

/// Same op, run **in place**: `out` and `x` are the exact same buffer, so
/// `x = sigmoid(gate) * x`. Exercises the aliasing the contract permits
/// (`out == x`, element `i` read before written). Returns the gated `x`.
fn execute_inplace(
    ctx: &Arc<dyn DeviceContext>,
    dims: &[usize],
    gate: &[f32],
    x: &[f32],
) -> Result<Vec<f32>> {
    let device = ctx.device();
    let n: usize = dims.iter().product();

    let stream = Arc::clone(ctx.default_stream());
    let exec = Executor::new(Arc::clone(ctx), Arc::clone(&stream));

    let mut arena = Arena::new(&**ctx);
    let gate_ptr = arena.upload_bf16(&*stream, gate)?;
    let x_ptr = arena.upload_bf16(&*stream, x)?;

    // `out` and `x` are the same pointer + descriptor: in-place gating.
    exec.sigmoid_and_mul(
        TensorMut { ptr: x_ptr, desc: desc(dims), device, lifetime: PhantomData },
        TensorRef { ptr: gate_ptr, desc: desc(dims), device, lifetime: PhantomData },
        TensorRef { ptr: x_ptr, desc: desc(dims), device, lifetime: PhantomData },
    )?;

    let out_host = arena.pinned_bf16(n)?;
    stream.copy_d2h(out_host, x_ptr, n * size_of::<bf16>())?;
    stream.synchronize()?;
    Ok(read_bf16(out_host, n))
}

/// Asserts `got` matches `want` within `tol` (absolute + relative), returning
/// the max absolute error for a status line. Only used under the CUDA leg.
#[cfg_attr(not(feature = "velos_kernels"), allow(dead_code))]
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

/// Builds operands for `dims`, runs `sigmoid_and_mul` on the CPU reference
/// (always) and — with the `velos_kernels` feature and a visible GPU — on the
/// CUDA backend, asserting CUDA matches the CPU reference.
fn run_case(name: &str, dims: &[usize]) -> Result<()> {
    let n: usize = dims.iter().product();
    let round = |x: f32| bf16::from_f32(x).to_f32();
    // Scale the gate wider than [-0.5, 0.5] so sigmoid spans a useful range.
    let gate: Vec<f32> = (0..n).map(|i| round(sample(i) * 8.0)).collect();
    let x: Vec<f32> = (0..n).map(|i| round(sample(1_000_000 + i))).collect();

    let cpu = CpuBackend;
    let device = *cpu.devices()?.first().expect("cpu backend always has a device");
    let cpu_ctx = cpu.open(device)?;
    let cpu_out = execute(&cpu_ctx, dims, &gate, &x)?;
    eprintln!("[cpu:{name}] produced {n} elements");

    #[cfg(feature = "velos_kernels")]
    {
        use hal_api_cuda::CudaBackend;
        let backend = CudaBackend;
        if let Some(&device) = backend.devices()?.first() {
            let cuda_ctx = backend.open(device)?;
            let cuda_out = execute(&cuda_ctx, dims, &gate, &x)?;
            let err = assert_close(&format!("cuda-vs-cpu:{name}"), &cuda_out, &cpu_out, TOL);
            eprintln!("[cuda:{name}] ok — matches cpu within {err:.2e}");
        } else {
            eprintln!("[cuda:{name}] no CUDA device visible — skipping");
        }
    }
    #[cfg(not(feature = "velos_kernels"))]
    let _ = &cpu_out;
    Ok(())
}

/// A single hidden-sized row — the gated-attention output shape a block gates.
#[test]
fn sigmoid_and_mul_single_row() -> Result<()> {
    run_case("sigmoid_and_mul_single_row", &[1, 2048])
}

/// A batch of rows, exercising the vectorised path over many elements.
#[test]
fn sigmoid_and_mul_batch_rows() -> Result<()> {
    run_case("sigmoid_and_mul_batch_rows", &[8, 4096])
}

/// A length that is not a multiple of the kernel's 16-byte vector width, so the
/// scalar tail is covered.
#[test]
fn sigmoid_and_mul_ragged_tail() -> Result<()> {
    run_case("sigmoid_and_mul_ragged_tail", &[3, 1023])
}

/// In-place gating (`out == x`): `x = sigmoid(gate) * x`. On each backend the
/// in-place result must equal the out-of-place result **bit-for-bit** — the
/// same kernel over the same operands, just aliasing `out` onto `x` — so the
/// aliasing changes nothing. Covers both the vectorised body and the ragged
/// tail; and under `velos_kernels`, the CUDA leg too.
#[test]
fn sigmoid_and_mul_in_place_matches_out_of_place() -> Result<()> {
    for dims in [&[8, 4096][..], &[3, 1023][..]] {
        let n: usize = dims.iter().product();
        let round = |x: f32| bf16::from_f32(x).to_f32();
        let gate: Vec<f32> = (0..n).map(|i| round(sample(i) * 8.0)).collect();
        let x: Vec<f32> = (0..n).map(|i| round(sample(1_000_000 + i))).collect();

        let cpu = CpuBackend;
        let device = *cpu.devices()?.first().expect("cpu backend always has a device");
        let cpu_ctx = cpu.open(device)?;
        let out_of_place = execute(&cpu_ctx, dims, &gate, &x)?;
        let in_place = execute_inplace(&cpu_ctx, dims, &gate, &x)?;
        assert_eq!(in_place, out_of_place, "[cpu:{dims:?}] in-place != out-of-place");
        eprintln!("[cpu:{dims:?}] in-place matches out-of-place ({n} elements)");

        #[cfg(feature = "velos_kernels")]
        {
            use hal_api_cuda::CudaBackend;
            let backend = CudaBackend;
            if let Some(&device) = backend.devices()?.first() {
                let cuda_ctx = backend.open(device)?;
                let out_of_place = execute(&cuda_ctx, dims, &gate, &x)?;
                let in_place = execute_inplace(&cuda_ctx, dims, &gate, &x)?;
                assert_eq!(in_place, out_of_place, "[cuda:{dims:?}] in-place != out-of-place");
                eprintln!("[cuda:{dims:?}] in-place matches out-of-place ({n} elements)");
            } else {
                eprintln!("[cuda:{dims:?}] no CUDA device visible — skipping");
            }
        }
    }
    Ok(())
}
