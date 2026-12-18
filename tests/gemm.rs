//! Centralized operator test for the float dense `gemm`, comparing backends.
//!
//! Like [`elementwise_add`](elementwise_add), it drives the op through the
//! public call chain the engine uses ([`hal_api::Executor`] → `Kernels` → the
//! backend op), staging every operand through `Device` memory exactly as a real
//! launch does, and lives at the workspace root so every operator's tests sit
//! together.
//!
//! `gemm` is the **non-quantized** dense GEMM `out[m,n] = a[m,k] · b[n,k]ᵀ` over
//! plain bf16 `TensorRef` operands (f32 accumulation). The **CPU reference
//! backend runs on every host** and produces the reference output (its own
//! correctness is covered by the `hal_api_cpu` unit test `gemm_matches_reference`).
//! With the `cuda` feature and a visible GPU the **CUDA backend** — cuBLAS,
//! which is dlopen'd and so needs no offline archive or H20 rebuild, unlike the
//! FP8 DeepGEMM paths — runs the same operands and must match. That cross-check
//! is what pins the row-major→column-major transpose recipe in
//! `crate::ffi::cublas`, the one easy-to-get-wrong spot.
//!
//! A second test asserts the eager dtype-mismatch rejection, which is
//! backend-agnostic (it fires before any kernel) and so runs on the CPU
//! reference without needing a GPU.

use std::marker::PhantomData;
use std::sync::Arc;

use half::bf16;
use hal_api::Executor;
use hal_api::backend::{DeviceContext, KernelBackend};
use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::memory::{Allocation, DeviceAllocator, MemoryKind, Workspace};
use hal_api::shape::{Layout, MAX_RANK, Shape};
use hal_api::stream::Stream;
use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};
use hal_api_cpu::CpuBackend;

/// Absolute+relative tolerance for the CUDA bf16 output vs the CPU reference.
/// A K-length dot in bf16 (both sides accumulate in f32) drifts a little more
/// than an elementwise add, so this is looser than that test's 2e-2.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const TOL: f32 = 5e-2;

/// Deterministic pseudo-random value in roughly [-0.5, 0.5] from an integer
/// seed — reproducible operands without a data file.
fn sample(seed: usize) -> f32 {
    let mut x = (seed as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    ((x & 0xFFFF) as f32 / 65535.0) - 0.5
}

/// A contiguous `TensorDesc` of `dtype` over `dims`.
fn desc(dtype: DType, dims: &[usize]) -> TensorDesc {
    let mut shape = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
    shape.dims[..dims.len()].copy_from_slice(dims);
    TensorDesc { dtype, shape, layout: Layout::Contiguous }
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

/// Runs `gemm` for `a [m,k]`, `b [n,k]` on `ctx` and returns `out [m,n]` as f32,
/// once per launch. Backend-agnostic: the CPU reference uses heap "device" memory
/// and memcpy copies, the CUDA backend real device memory and cuBLAS.
///
/// With `scratch` the launch gets a `gemm_workspace_size()` region: it runs twice
/// on it and then once with an empty workspace, so all three outputs must agree.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn execute(
    ctx: &Arc<dyn DeviceContext>,
    stream: Arc<dyn Stream>,
    (m, n, k): (usize, usize, usize),
    a: &[f32],
    b: &[f32],
    scratch: bool,
) -> Result<Vec<Vec<f32>>> {
    let device = ctx.device();

    let exec = Executor::new(Arc::clone(ctx), Arc::clone(&stream));

    let mut arena = Arena::new(&**ctx);
    let a_ptr = arena.upload_bf16(&*stream, a)?;
    let b_ptr = arena.upload_bf16(&*stream, b)?;
    let out_ptr = arena.device_bf16(m * n)?;
    let out_host = arena.pinned_bf16(m * n)?;

    let launch = |ws: Workspace<'_>| -> Result<Vec<f32>> {
        exec.gemm(
            TensorMut { ptr: out_ptr, desc: desc(DType::Bf16, &[m, n]), device, lifetime: PhantomData },
            TensorRef { ptr: a_ptr, desc: desc(DType::Bf16, &[m, k]), device, lifetime: PhantomData },
            TensorRef { ptr: b_ptr, desc: desc(DType::Bf16, &[n, k]), device, lifetime: PhantomData },
            ws,
        )?;
        stream.copy_d2h(out_host, out_ptr, m * n * size_of::<bf16>())?;
        stream.synchronize()?;
        Ok(read_bf16(out_host, m * n))
    };

    let none = Workspace { ptr: DevicePtr { base: 0, byte_offset: 0 }, size: 0, lifetime: PhantomData };
    if !scratch {
        return Ok(vec![launch(none)?]);
    }
    let bytes = exec.gemm_workspace_size();
    let ptr = arena.alloc(bytes, MemoryKind::Device)?;
    let ws = Workspace { ptr, size: bytes, lifetime: PhantomData };
    Ok(vec![launch(ws)?, launch(ws)?, launch(none)?])
}

/// Asserts `got` matches `want` within `tol` (absolute + relative), returning
/// the max absolute error for a status line. Only used under the CUDA leg.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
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

/// Independent f32 oracle: `out[r,ni] = Σ_c a[r,c] · b[ni,c]`, the bf16 inputs
/// rounded exactly as the device sees them.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn reference(m: usize, n: usize, k: usize, a: &[f32], b: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        for ni in 0..n {
            let mut acc = 0.0f32;
            for c in 0..k {
                acc += a[r * k + c] * b[ni * k + c];
            }
            out[r * n + ni] = bf16::from_f32(acc).to_f32();
        }
    }
    out
}

/// Builds operands for `[m,k]·[n,k]ᵀ` and — with the `cuda` feature and a
/// visible GPU — runs `gemm` on the CUDA backend, asserting it matches an
/// independent f32 reference (which is itself what the CPU backend computes).
#[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
fn run_case(name: &str, m: usize, n: usize, k: usize) -> Result<()> {
    let round = |x: f32| bf16::from_f32(x).to_f32();
    let a: Vec<f32> = (0..m * k).map(|i| round(sample(i))).collect();
    let b: Vec<f32> = (0..n * k).map(|i| round(sample(1_000_000 + i))).collect();

    #[cfg(feature = "cuda")]
    {
        use hal_api_cuda::CudaBackend;
        let backend = CudaBackend;
        if let Some(&device) = backend.devices()?.first() {
            let cuda_ctx = backend.open(device)?;
            let want = reference(m, n, k, &a, &b);
            for scratch in [false, true] {
                let stream = Arc::clone(cuda_ctx.default_stream());
                let outputs = execute(&cuda_ctx, stream, (m, n, k), &a, &b, scratch)?;
                for (i, out) in outputs.iter().enumerate() {
                    let label = format!("cuda:{name}:scratch={scratch}:{i}");
                    let err = assert_close(&label, out, &want, TOL);
                    eprintln!("[{label}] ok — matches f32 reference within {err:.2e}");
                }
            }
        } else {
            eprintln!("[cuda:{name}] no CUDA device visible — skipping");
        }
    }
    Ok(())
}

/// Exercise both halves of the same split with independent lazy cuBLAS handles.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device with Green Context support"]
fn green_gemm_matches_reference() -> Result<()> {
    use hal_api::stream::StreamPriority;
    use hal_api_cuda::CudaBackend;

    let device = CudaBackend.devices()?[0];
    let ctx = CudaBackend.open(device)?;
    let root = ctx.root_partition().expect("requires Green Contexts");
    let (small, large) = root.split_off(1)?;
    let (m, n, k) = (257, 256, 256);
    let input = |start: usize, len: usize| {
        (start..start + len).map(|i| bf16::from_f32(sample(i)).to_f32()).collect::<Vec<_>>()
    };
    let a = input(0, m * k);
    let b = input(m * k, n * k);
    let want = reference(m, n, k, &a, &b);
    for part in [large, small] {
        let stream = part.create_stream(StreamPriority::Normal)?;
        let label = format!("green:{} SM", part.compute_units());
        for out in execute(&ctx, stream, (m, n, k), &a, &b, true)? {
            let err = assert_close(&label, &out, &want, TOL);
            eprintln!("[{label}] max abs error {err:.2e}");
        }
    }
    Ok(())
}

/// A small non-128-aligned shape: `gemm` places no alignment requirement on
/// M/N/K (unlike the FP8 contiguous form), so an odd K exercises that.
#[test]
fn gemm_small_matches_reference() -> Result<()> {
    run_case("small", 4, 32, 64)
}

/// A wider, ragged shape to move past a single tile in every dimension.
#[test]
fn gemm_wide_matches_reference() -> Result<()> {
    run_case("wide", 17, 96, 129)
}

/// The eager dtype-mismatch check fires before any kernel, so it holds on the
/// CPU reference backend with no GPU: an F32-typed `a` against a bf16 `b`/`out`
/// must be rejected rather than silently reinterpreting bytes.
#[test]
fn gemm_rejects_dtype_mismatch() -> Result<()> {
    const M: usize = 4;
    const N: usize = 8;
    const K: usize = 16;

    let cpu = CpuBackend;
    let device = *cpu.devices()?.first().expect("cpu backend always has a device");
    let ctx = cpu.open(device)?;
    let stream = Arc::clone(ctx.default_stream());
    let exec = Executor::new(Arc::clone(&ctx), Arc::clone(&stream));

    let mut arena = Arena::new(&*ctx);
    // Backing store sized for the larger F32 `a`; contents are irrelevant since
    // validation returns before any read.
    let a_ptr = arena.alloc(M * K * size_of::<f32>(), MemoryKind::Device)?;
    let b_ptr = arena.alloc(N * K * size_of::<bf16>(), MemoryKind::Device)?;
    let out_ptr = arena.alloc(M * N * size_of::<bf16>(), MemoryKind::Device)?;

    let result = exec.gemm(
        TensorMut { ptr: out_ptr, desc: desc(DType::Bf16, &[M, N]), device, lifetime: PhantomData },
        TensorRef { ptr: a_ptr, desc: desc(DType::F32, &[M, K]), device, lifetime: PhantomData },
        TensorRef { ptr: b_ptr, desc: desc(DType::Bf16, &[N, K]), device, lifetime: PhantomData },
        Workspace { ptr: a_ptr, size: 0, lifetime: PhantomData },
    );
    assert!(result.is_err(), "an `a` dtype differing from `b`/`out` must be rejected");

    stream.synchronize()?;
    Ok(())
}
