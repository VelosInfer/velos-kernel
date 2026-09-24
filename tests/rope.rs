//! Centralized operator test for RoPE (rotary position embedding), comparing
//! backends.
//!
//! Same shape as [`gemma_rms_norm`](gemma_rms_norm): drives the op through the
//! public call chain the engine uses ([`hal_api::Executor`] → `Kernels` → the
//! backend op), staging every operand through `Device` memory exactly as a real
//! launch does.
//!
//! The **CPU reference backend runs on every host** and produces the reference
//! output; its own correctness is covered by the unit tests in `hal_api_cpu`
//! (`ops/position.rs`). With the `flashinfer` feature (which links FlashInfer's
//! `BatchQKApplyRotaryPosIds`) and a visible GPU the **CUDA backend** runs the
//! same operands and must match. Pure CPU-vs-CUDA cross-check (Q/K rounded
//! f32 → bf16; both rotate in f32, agreement within ~2e-2). The language-only
//! Qwen3.5-MoE config: `head_dim = 256`, `rotary_dim = 64`, `rope_theta = 1e7`,
//! NeoX (non-interleaved); the cases below also cover full rotary and the
//! interleaved layout.

use std::marker::PhantomData;
use std::sync::Arc;

use half::bf16;
use hal_api::Executor;
use hal_api::backend::{DeviceContext, KernelBackend};
use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::memory::{Allocation, DeviceAllocator, MemoryKind};
use hal_api::ops::position::RopeParams;
use hal_api::shape::{Layout, MAX_RANK, Shape};
use hal_api::stream::Stream;
use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};
use hal_api_cpu::CpuBackend;

/// Absolute+relative tolerance for the CUDA bf16 output vs the CPU reference.
#[cfg_attr(not(feature = "flashinfer"), allow(dead_code))]
const TOL: f32 = 2e-2;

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

/// `pos_ids` descriptor: `[num_tokens]` of i32, contiguous.
fn desc_i32(num_tokens: usize) -> TensorDesc {
    let mut shape = Shape { rank: 1, dims: [0; MAX_RANK] };
    shape.dims[0] = num_tokens;
    TensorDesc { dtype: DType::I32, shape, layout: Layout::Contiguous }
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

    fn upload_i32(&mut self, stream: &dyn Stream, data: &[i32]) -> Result<DevicePtr> {
        let bytes = data.len() * size_of::<i32>();
        let stage = self.alloc(bytes, MemoryKind::HostPinned)?;
        // SAFETY: just-allocated pinned buffer of exactly `data.len()` i32s.
        unsafe {
            let dst = stage.base as *mut i32;
            for (i, &v) in data.iter().enumerate() {
                *dst.add(i) = v;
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

/// Runs RoPE over `num_tokens` tokens on `ctx` and returns `(q_out, k_out)`.
/// Out-of-place: fresh output buffers, inputs left untouched.
#[allow(clippy::too_many_arguments)]
fn execute(
    ctx: &Arc<dyn DeviceContext>,
    num_qo_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    q: &[f32],
    k: &[f32],
    pos_ids: &[i32],
    params: RopeParams,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let device = ctx.device();
    let num_tokens = pos_ids.len();
    let qn = num_tokens * num_qo_heads * head_dim;
    let kn = num_tokens * num_kv_heads * head_dim;

    let stream = Arc::clone(ctx.default_stream());
    let exec = Executor::new(Arc::clone(ctx), Arc::clone(&stream));

    let mut arena = Arena::new(&**ctx);
    let q_ptr = arena.upload_bf16(&*stream, q)?;
    let k_ptr = arena.upload_bf16(&*stream, k)?;
    let pos_ptr = arena.upload_i32(&*stream, pos_ids)?;
    let q_out_ptr = arena.device_bf16(qn)?;
    let k_out_ptr = arena.device_bf16(kn)?;

    let q_shape = [num_tokens, num_qo_heads, head_dim];
    let k_shape = [num_tokens, num_kv_heads, head_dim];
    let q_out = TensorMut { ptr: q_out_ptr, desc: desc(&q_shape), device, lifetime: PhantomData };
    let k_out = TensorMut { ptr: k_out_ptr, desc: desc(&k_shape), device, lifetime: PhantomData };
    let q_in = TensorRef { ptr: q_ptr, desc: desc(&q_shape), device, lifetime: PhantomData };
    let k_in = TensorRef { ptr: k_ptr, desc: desc(&k_shape), device, lifetime: PhantomData };
    let pos = TensorRef { ptr: pos_ptr, desc: desc_i32(num_tokens), device, lifetime: PhantomData };
    exec.rope(q_out, k_out, q_in, k_in, pos, params)?;

    let q_host = arena.pinned_bf16(qn)?;
    let k_host = arena.pinned_bf16(kn)?;
    stream.copy_d2h(q_host, q_out_ptr, qn * size_of::<bf16>())?;
    stream.copy_d2h(k_host, k_out_ptr, kn * size_of::<bf16>())?;
    stream.synchronize()?;
    Ok((read_bf16(q_host, qn), read_bf16(k_host, kn)))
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

/// Builds Q/K/pos_ids for `num_tokens` tokens, runs RoPE on the CPU reference
/// (always) and — with `flashinfer` and a visible GPU — on CUDA, asserting CUDA
/// matches the CPU reference for both Q and K.
fn run_case(
    name: &str,
    num_tokens: usize,
    num_qo_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    params: RopeParams,
) -> Result<()> {
    let round = |v: f32| bf16::from_f32(v).to_f32();
    let qn = num_tokens * num_qo_heads * head_dim;
    let kn = num_tokens * num_kv_heads * head_dim;
    let q: Vec<f32> = (0..qn).map(|i| round(sample(i))).collect();
    let k: Vec<f32> = (0..kn).map(|i| round(sample(2_000_000 + i))).collect();
    // Positions with a gap so the angles differ across tokens.
    let pos_ids: Vec<i32> = (0..num_tokens as i32).map(|t| t * 7 + 1).collect();

    let cpu = CpuBackend;
    let device = *cpu.devices()?.first().expect("cpu backend always has a device");
    let cpu_ctx = cpu.open(device)?;
    let (cpu_q, cpu_k) =
        execute(&cpu_ctx, num_qo_heads, num_kv_heads, head_dim, &q, &k, &pos_ids, params)?;
    eprintln!("[cpu:{name}] produced {num_tokens} tokens");

    #[cfg(feature = "flashinfer")]
    {
        use hal_api_cuda::CudaBackend;
        let backend = CudaBackend;
        if let Some(&device) = backend.devices()?.first() {
            let cuda_ctx = backend.open(device)?;
            let (cuda_q, cuda_k) =
                execute(&cuda_ctx, num_qo_heads, num_kv_heads, head_dim, &q, &k, &pos_ids, params)?;
            let eq = assert_close(&format!("cuda-vs-cpu:{name}:q"), &cuda_q, &cpu_q, TOL);
            let ek = assert_close(&format!("cuda-vs-cpu:{name}:k"), &cuda_k, &cpu_k, TOL);
            eprintln!("[cuda:{name}] ok — q within {eq:.2e}, k within {ek:.2e}");
        } else {
            eprintln!("[cuda:{name}] no CUDA device visible — skipping");
        }
    }
    #[cfg(not(feature = "flashinfer"))]
    {
        let _ = (&cpu_q, &cpu_k);
    }
    Ok(())
}

/// The language-only Qwen3.5-MoE config: head_dim 256, partial rotary_dim 64,
/// theta 1e7, NeoX. GQA (32 query heads, 8 kv heads).
#[test]
fn rope_qwen_language_only() -> Result<()> {
    run_case(
        "rope_qwen_language_only",
        6,
        32,
        8,
        256,
        RopeParams { rotary_dim: 64, rope_theta: 1e7, rope_scale: 1.0, interleave: false },
    )
}

/// Full rotary (rotary_dim == head_dim), NeoX, head_dim 128.
#[test]
fn rope_full_rotary() -> Result<()> {
    run_case(
        "rope_full_rotary",
        4,
        8,
        8,
        128,
        RopeParams { rotary_dim: 128, rope_theta: 1e4, rope_scale: 1.0, interleave: false },
    )
}

/// Interleaved (GPT-J) layout, partial rotary, head_dim 64.
#[test]
fn rope_interleaved() -> Result<()> {
    run_case(
        "rope_interleaved",
        5,
        4,
        2,
        64,
        RopeParams { rotary_dim: 32, rope_theta: 1e7, rope_scale: 1.0, interleave: true },
    )
}

/// A single token (decode step), partial rotary, head_dim 256.
#[test]
fn rope_single_token() -> Result<()> {
    run_case(
        "rope_single_token",
        1,
        16,
        4,
        256,
        RopeParams { rotary_dim: 64, rope_theta: 1e7, rope_scale: 1.0, interleave: false },
    )
}



