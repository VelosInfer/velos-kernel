//! Centralized operator test for the dynamic activation `quantize`, and the FP8
//! QKV-projection pipeline it completes.
//!
//! Drives `quantize` through the public call chain the engine uses
//! ([`hal_api::Executor`] → `Kernels` → the backend op), staging every operand
//! through `Device` memory exactly as a real launch does. Lives at the workspace
//! root (`tests/`) so every operator's tests sit together.
//!
//! Two things run on **every** host (CPU reference):
//!   * **operator self-proof** — quantizing a bf16 `x[m,k]` per-token (`1×cols`)
//!     produces `scale == amax/448` in the row-major `[m, ⌈k/cols⌉]` layout
//!     `quant_gemm` reads back, and dequant reconstructs each element within the
//!     e4m3 block tolerance;
//!   * **FP8 QKV projection** — the reason the op exists: quantize a bf16 `x[m,k]`
//!     to the per-token activation operand, quantize a bf16 weight `W[n,k]` to the
//!     `128×128` weight operand (in a real pipeline the weight arrives
//!     pre-quantized offline; here the same reference op stands in, which also
//!     exercises the square weight-tile block shape), then `quant_gemm` them and
//!     compare against the true f32 `x·Wᵀ` within the FP8 error bound.
//!
//! With the `velos_kernels` feature (which links our hand-written
//! `velos_quantize_fp8`) and a visible GPU the **CUDA backend** quantizes the same
//! operands and must match the CPU output bit-for-bit — the encoder replicates
//! CUDA's `__nv_fp8_e4m3` RNE + `__NV_SATFINITE` semantics, so scales are exact
//! and packed bytes identical.

use std::marker::PhantomData;
use std::sync::Arc;

use half::bf16;
use hal_api::backend::{DeviceContext, KernelBackend};
use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::memory::{Allocation, DeviceAllocator, MemoryKind};
use hal_api::quant::{
    PackFormat, QuantGranularity, QuantScheme, QuantizedTensorMut, QuantizedTensorRef, ScaleLayout,
};
use hal_api::shape::{Layout, Shape, MAX_RANK};
use hal_api::stream::Stream;
use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};
use hal_api::Executor;
use hal_api_cpu::CpuBackend;

/// Deterministic pseudo-random value in roughly [-0.5, 0.5] from an integer
/// seed — reproducible operands without a data file.
fn sample(seed: usize) -> f32 {
    let mut x = (seed as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    ((x & 0xFFFF) as f32 / 65535.0) - 0.5
}

/// Row-major contiguous [`Shape`] from a dims slice.
fn shape(dims: &[usize]) -> Shape {
    let mut s = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
    s.dims[..dims.len()].copy_from_slice(dims);
    s
}

/// Contiguous descriptor of `dtype` over `dims`.
fn desc(dtype: DType, dims: &[usize]) -> TensorDesc {
    TensorDesc { dtype, shape: shape(dims), layout: Layout::Contiguous }
}

/// Decodes one OCP e4m3 byte to f32 — a small local twin of the CPU backend's
/// (crate-private) decoder, so this integration test stays self-contained. No
/// infinities: `S.1111.111` is the sole NaN, everything else is finite.
fn fp8_e4m3_to_f32(byte: u8) -> f32 {
    let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = ((byte >> 3) & 0x0F) as i32;
    let mant = (byte & 0x07) as f32;
    let mag = if exp == 0 {
        (mant / 8.0) * 2.0f32.powi(-6) // subnormal, step 2⁻⁹
    } else if exp == 0x0F && (byte & 0x07) == 0x07 {
        f32::NAN
    } else {
        (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    };
    sign * mag
}

/// Owns every allocation for one launch and frees them together on drop, so a
/// test body reads like the operand list without manual cleanup (mirrors the
/// other root `tests/`).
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
    fn device_bytes(&mut self, bytes: usize) -> Result<DevicePtr> {
        self.alloc(bytes, MemoryKind::Device)
    }
    fn pinned_bytes(&mut self, bytes: usize) -> Result<DevicePtr> {
        self.alloc(bytes, MemoryKind::HostPinned)
    }
    /// Stages `data` (cast to bf16) into pinned host memory and copies it up to
    /// a fresh `Device` buffer on `stream`. Staging stays alive (owned by the
    /// arena) until the caller synchronises, as the async copy requires.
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

/// Reads `n` bytes back from a (pinned, host-addressable) pointer — the packed
/// e4m3 store.
fn read_u8(ptr: DevicePtr, n: usize) -> Vec<u8> {
    // SAFETY: `ptr` is a pinned host buffer of at least `n` bytes; the stream
    // was synchronised, so the kernel's writes are visible.
    unsafe {
        let src = ptr.base as *const u8;
        (0..n).map(|i| *src.add(i)).collect()
    }
}

/// Reads `n` f32 values back from a (pinned, host-addressable) pointer — the
/// block scales.
fn read_f32(ptr: DevicePtr, n: usize) -> Vec<f32> {
    // SAFETY: pinned host buffer of at least `n` f32s, stream synchronised.
    unsafe {
        let src = ptr.base as *const f32;
        (0..n).map(|i| *src.add(i)).collect()
    }
}

/// Reads `n` bf16 values back from a (pinned, host-addressable) pointer — the
/// `quant_gemm` output.
fn read_bf16(ptr: DevicePtr, n: usize) -> Vec<f32> {
    // SAFETY: pinned host buffer of at least `n` bf16s, stream synchronised.
    unsafe {
        let src = ptr.base as *const bf16;
        (0..n).map(|i| (*src.add(i)).to_f32()).collect()
    }
}

/// The FP8 e4m3 block-scale scheme with the given block dims.
fn fp8_block(rows: usize, cols: usize) -> QuantScheme {
    QuantScheme::Fp8E4M3 { granularity: QuantGranularity::Block { rows, cols } }
}

/// Quantizes `x[m,k]` (bf16-rounded f32) on `ctx` through `exec.quantize` with a
/// `rows×cols` block scale, then reads the packed e4m3 bytes and f32 scales back
/// to the host. Backend-agnostic: the CPU reference stages through heap "device"
/// memory, the CUDA backend real device memory + DMA.
fn quantize_on(
    ctx: &Arc<dyn DeviceContext>,
    x: &[f32],
    m: usize,
    k: usize,
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<f32>)> {
    let device = ctx.device();
    let stream = Arc::clone(ctx.default_stream());
    let exec = Executor::new(Arc::clone(ctx), Arc::clone(&stream));
    let mut arena = Arena::new(&**ctx);

    let nscale = m.div_ceil(rows) * k.div_ceil(cols);
    let src = arena.upload_bf16(&*stream, x)?;
    let packed = arena.device_bytes(m * k)?; // e4m3: 1 byte per element
    let scales = arena.device_bytes(nscale * size_of::<f32>())?;

    exec.quantize(
        QuantizedTensorMut {
            packed: TensorMut { ptr: packed, desc: desc(DType::F8E4M3, &[m, k]), device, lifetime: PhantomData },
            scales: TensorMut { ptr: scales, desc: desc(DType::F32, &[nscale]), device, lifetime: PhantomData },
            zero_points: None,
            scheme: fp8_block(rows, cols),
            pack: PackFormat::Linear,
            scale_layout: ScaleLayout::RowMajor,
            logical_shape: shape(&[m, k]),
        },
        TensorRef { ptr: src, desc: desc(DType::Bf16, &[m, k]), device, lifetime: PhantomData },
    )?;

    let packed_host = arena.pinned_bytes(m * k)?;
    let scales_host = arena.pinned_bytes(nscale * size_of::<f32>())?;
    stream.copy_d2h(packed_host, packed, m * k)?;
    stream.copy_d2h(scales_host, scales, nscale * size_of::<f32>())?;
    stream.synchronize()?;
    Ok((read_u8(packed_host, m * k), read_f32(scales_host, nscale)))
}

/// The FP8 QKV projection: quantize the bf16 activation `x[m,k]` (per-token
/// `1×act_cols`) and the bf16 weight `w[n,k]` (`128×128`) with `exec.quantize`,
/// then `exec.quant_gemm` them into `out[m,n] = a @ bᵀ` (bf16), read back as f32.
/// Both operands are produced on-device and stay there between the two ops, as a
/// real launch does. In production the weight arrives pre-quantized offline; here
/// the same op stands in, which also exercises the square weight-tile shape.
///
/// `act_layout` selects the activation (`sfa`) scale layout: the CPU reference
/// `quant_gemm` reads [`RowMajor`](ScaleLayout::RowMajor); DeepGEMM's SM90 kernel
/// reads [`MnMajorTmaAligned`](ScaleLayout::MnMajorTmaAligned) — the same op
/// produces whichever the consumer requires. The weight (`sfb`) is always
/// `RowMajor`.
fn qkv_proj_on(
    ctx: &Arc<dyn DeviceContext>,
    x: &[f32],
    w: &[f32],
    m: usize,
    n: usize,
    k: usize,
    act_cols: usize,
    act_layout: ScaleLayout,
) -> Result<Vec<f32>> {
    const WT: usize = 128; // 128×128 weight block, per config.json's weight_block_size
    let device = ctx.device();
    let stream = Arc::clone(ctx.default_stream());
    let exec = Executor::new(Arc::clone(ctx), Arc::clone(&stream));
    let mut arena = Arena::new(&**ctx);

    // Activation: per-token 1×act_cols. Row-major scales are `[m, ⌈k/act_cols⌉]`;
    // the MN-major layout transposes and pads them to the TMA granule.
    let a_nscale = act_layout.num_scales(m, k.div_ceil(act_cols));
    let x_src = arena.upload_bf16(&*stream, x)?;
    let a_packed = arena.device_bytes(m * k)?;
    let a_scales = arena.device_bytes(a_nscale * size_of::<f32>())?;
    exec.quantize(
        QuantizedTensorMut {
            packed: TensorMut { ptr: a_packed, desc: desc(DType::F8E4M3, &[m, k]), device, lifetime: PhantomData },
            scales: TensorMut { ptr: a_scales, desc: desc(DType::F32, &[a_nscale]), device, lifetime: PhantomData },
            zero_points: None,
            scheme: fp8_block(1, act_cols),
            pack: PackFormat::Linear,
            scale_layout: act_layout,
            logical_shape: shape(&[m, k]),
        },
        TensorRef { ptr: x_src, desc: desc(DType::Bf16, &[m, k]), device, lifetime: PhantomData },
    )?;

    // Weight: 128×128 → scales laid out row-major `[⌈n/128⌉, ⌈k/128⌉]` (`sfb`).
    let b_nscale = n.div_ceil(WT) * k.div_ceil(WT);
    let w_src = arena.upload_bf16(&*stream, w)?;
    let b_packed = arena.device_bytes(n * k)?;
    let b_scales = arena.device_bytes(b_nscale * size_of::<f32>())?;
    exec.quantize(
        QuantizedTensorMut {
            packed: TensorMut { ptr: b_packed, desc: desc(DType::F8E4M3, &[n, k]), device, lifetime: PhantomData },
            scales: TensorMut { ptr: b_scales, desc: desc(DType::F32, &[b_nscale]), device, lifetime: PhantomData },
            zero_points: None,
            scheme: fp8_block(WT, WT),
            pack: PackFormat::Linear,
            scale_layout: ScaleLayout::RowMajor,
            logical_shape: shape(&[n, k]),
        },
        TensorRef { ptr: w_src, desc: desc(DType::Bf16, &[n, k]), device, lifetime: PhantomData },
    )?;

    // GEMM: out[m,n] = a[m,k] · b[n,k]ᵀ, the layout `quant_gemm` reads back.
    let out_ptr = arena.device_bytes(m * n * size_of::<bf16>())?;
    let a_ref = QuantizedTensorRef {
        packed: TensorRef { ptr: a_packed, desc: desc(DType::F8E4M3, &[m, k]), device, lifetime: PhantomData },
        scales: TensorRef { ptr: a_scales, desc: desc(DType::F32, &[a_nscale]), device, lifetime: PhantomData },
        zero_points: None,
        group_bias: None,
        scheme: fp8_block(1, act_cols),
        pack: PackFormat::Linear,
        scale_layout: act_layout,
        logical_shape: shape(&[m, k]),
    };
    let b_ref = QuantizedTensorRef {
        packed: TensorRef { ptr: b_packed, desc: desc(DType::F8E4M3, &[n, k]), device, lifetime: PhantomData },
        scales: TensorRef { ptr: b_scales, desc: desc(DType::F32, &[b_nscale]), device, lifetime: PhantomData },
        zero_points: None,
        group_bias: None,
        scheme: fp8_block(WT, WT),
        pack: PackFormat::Linear,
        scale_layout: ScaleLayout::RowMajor,
        logical_shape: shape(&[n, k]),
    };
    exec.quant_gemm(
        TensorMut { ptr: out_ptr, desc: desc(DType::Bf16, &[m, n]), device, lifetime: PhantomData },
        a_ref,
        b_ref,
    )?;

    let out_host = arena.pinned_bytes(m * n * size_of::<bf16>())?;
    stream.copy_d2h(out_host, out_ptr, m * n * size_of::<bf16>())?;
    stream.synchronize()?;
    Ok(read_bf16(out_host, m * n))
}

/// Operator self-proof (every host): quantizing a bf16 `x[m,k]` per-token
/// (`1×COLS`) yields `scale == amax/448` in the row-major `[m, ⌈k/COLS⌉]` layout
/// `quant_gemm` reads, and `dequant(packed)·scale` reconstructs each element
/// within the e4m3 block tolerance. Under `velos_kernels` with a visible GPU the
/// CUDA backend must produce byte-identical packed data and bit-identical scales.
#[test]
fn quantize_per_token_self_proof() -> Result<()> {
    const M: usize = 3;
    const K: usize = 8;
    const ROWS: usize = 1;
    const COLS: usize = 4;
    let kblocks = K.div_ceil(COLS);
    let round = |v: f32| bf16::from_f32(v).to_f32();
    // A spread of magnitudes per row so block amax is meaningful, not uniform.
    let x: Vec<f32> = (0..M * K).map(|i| round(sample(i) * (1 + i % 5) as f32)).collect();

    let cpu = CpuBackend;
    let device = *cpu.devices()?.first().expect("cpu backend always has a device");
    let ctx = cpu.open(device)?;
    let (packed, scales) = quantize_on(&ctx, &x, M, K, ROWS, COLS)?;

    // scale == amax/448 per block, row-major over the [m, kblocks] grid.
    for r in 0..M {
        for bc in 0..kblocks {
            let amax = (bc * COLS..((bc + 1) * COLS).min(K))
                .map(|c| x[r * K + c].abs())
                .fold(0f32, f32::max);
            let want = if amax == 0.0 { 1.0 } else { amax / 448.0 };
            assert_eq!(scales[r * kblocks + bc], want, "[cpu] scale[{r},{bc}]");
        }
    }
    // dequant reconstructs each element: e4m3 keeps 3 mantissa bits, so the
    // relative error is ≤ 1/16, plus the block's subnormal floor (scale·2⁻⁹).
    for r in 0..M {
        for c in 0..K {
            let s = scales[r * kblocks + c / COLS];
            let recon = fp8_e4m3_to_f32(packed[r * K + c]) * s;
            let v = x[r * K + c];
            let tol = v.abs() / 16.0 + s * 2f32.powi(-9) + 1e-6;
            assert!((recon - v).abs() <= tol, "[cpu] recon {recon} vs {v} (tol {tol})");
        }
    }
    eprintln!("[cpu] quantize self-proof ok — {} elements", M * K);

    #[cfg(feature = "velos_kernels")]
    {
        use hal_api_cuda::CudaBackend;
        let backend = CudaBackend;
        if let Some(&device) = backend.devices()?.first() {
            let cuda_ctx = backend.open(device)?;
            let (cpacked, cscales) = quantize_on(&cuda_ctx, &x, M, K, ROWS, COLS)?;
            assert_eq!(cscales, scales, "[cuda-vs-cpu] scales must match bit-for-bit");
            assert_eq!(cpacked, packed, "[cuda-vs-cpu] packed bytes must match bit-for-bit");
            eprintln!("[cuda] quantize matches cpu bit-for-bit");
        } else {
            eprintln!("[cuda] no CUDA device visible — skipping");
        }
    }
    Ok(())
}

/// End-to-end FP8 QKV projection (every host): the reason the op exists. Quantize
/// a bf16 `x[m,k]` to the per-token activation operand and a bf16 `W[n,k]` to the
/// `128×128` weight operand, `quant_gemm` them, and check the result against the
/// true f32 `x·Wᵀ`. Each dequantized element differs from the original by at most
/// `|v|/16`, so the dot-product error is bounded by `⅛·Σ|xᵢwᵢ|` (plus bf16 output
/// rounding) — a rigorous, non-flaky tolerance rather than a fixed epsilon.
#[test]
fn fp8_qkv_projection_matches_reference() -> Result<()> {
    const M: usize = 4; // tokens
    const N: usize = 256; // qkv output features (2 weight row-blocks)
    const K: usize = 256; // hidden (2 blocks of 128)
    const ACT_COLS: usize = 128;
    let round = |v: f32| bf16::from_f32(v).to_f32();
    // Operands are bf16-valued up front, so the reference sees exactly what the
    // op quantizes (no hidden bf16 rounding between reference and device path).
    let x: Vec<f32> = (0..M * K).map(|i| round(sample(i))).collect();
    let w: Vec<f32> = (0..N * K).map(|i| round(sample(i + 777))).collect();

    let cpu = CpuBackend;
    let device = *cpu.devices()?.first().expect("cpu backend always has a device");
    let ctx = cpu.open(device)?;
    let out = qkv_proj_on(&ctx, &x, &w, M, N, K, ACT_COLS, ScaleLayout::RowMajor)?;

    let mut worst = 0f32;
    for r in 0..M {
        for ni in 0..N {
            let mut acc = 0f32;
            let mut absacc = 0f32;
            for c in 0..K {
                let p = x[r * K + c] * w[ni * K + c];
                acc += p;
                absacc += p.abs();
            }
            let got = out[r * N + ni];
            let tol = 0.15 * absacc + 0.01 * acc.abs() + 1e-3;
            worst = worst.max((got - acc).abs());
            assert!((got - acc).abs() <= tol, "[cpu] qkv r{r} n{ni}: got {got} vs {acc} (tol {tol})");
        }
    }
    eprintln!("[cpu] fp8 qkv proj ok — {M}×{N} within fp8 tolerance (worst abs err {worst:.4})");
    Ok(())
}

/// End-to-end FP8 QKV projection on the **CUDA** backend, checked against the CPU
/// reference (the acceptance case: quantize, then run DeepGEMM, compare with CPU).
/// CUDA `quantize` emits the activation scale in the DeepGEMM SM90 `sfa` layout
/// ([`MnMajorTmaAligned`](ScaleLayout::MnMajorTmaAligned)); the CPU path emits
/// [`RowMajor`](ScaleLayout::RowMajor) and runs the reference `quant_gemm`. Both
/// quantizers encode identical FP8 bytes and scale *values* (only the activation
/// scale's placement differs), so the two GEMM outputs must agree up to
/// accumulation order and bf16 output rounding.
///
/// Uses the fused-QKV dense shape `n=5120, k=2048` that
/// `scripts/build_deepgemm.sh`'s default dense problems compile a launcher for;
/// needs an sm90 GPU with both the `velos_kernels` and `deepgemm` archives
/// rebuilt, and no-ops when no CUDA device is visible.
#[cfg(all(feature = "velos_kernels", feature = "deepgemm"))]
#[test]
fn fp8_qkv_projection_cuda_matches_cpu() -> Result<()> {
    use hal_api_cuda::CudaBackend;
    const M: usize = 16; // tokens (routes to the smallest compiled m-bucket)
    const N: usize = 5120; // fused QKV output features (4096 q + 512 k + 512 v)
    const K: usize = 2048; // hidden
    const ACT_COLS: usize = 128;
    let round = |v: f32| bf16::from_f32(v).to_f32();
    let x: Vec<f32> = (0..M * K).map(|i| round(sample(i))).collect();
    let w: Vec<f32> = (0..N * K).map(|i| round(sample(i + 777))).collect();

    let backend = CudaBackend;
    let Some(&device) = backend.devices()?.first() else {
        eprintln!("[cuda] no CUDA device visible — skipping");
        return Ok(());
    };
    let cuda_ctx = backend.open(device)?;
    let cuda_out = qkv_proj_on(&cuda_ctx, &x, &w, M, N, K, ACT_COLS, ScaleLayout::MnMajorTmaAligned)?;

    // CPU reference through the same op chain (row-major activation scale).
    let cpu = CpuBackend;
    let cpu_device = *cpu.devices()?.first().expect("cpu backend always has a device");
    let cpu_ctx = cpu.open(cpu_device)?;
    let cpu_out = qkv_proj_on(&cpu_ctx, &x, &w, M, N, K, ACT_COLS, ScaleLayout::RowMajor)?;

    // Identical quantized inputs → the two outputs differ only by GEMM
    // accumulation order and bf16 output rounding, bounded relative to Σ|xᵢwᵢ|.
    let mut worst = 0f32;
    for r in 0..M {
        for ni in 0..N {
            let absacc: f32 = (0..K).map(|c| (x[r * K + c] * w[ni * K + c]).abs()).sum();
            let (g, cpu_v) = (cuda_out[r * N + ni], cpu_out[r * N + ni]);
            let tol = 2e-3 * absacc + 1e-2;
            worst = worst.max((g - cpu_v).abs());
            assert!((g - cpu_v).abs() <= tol, "[cuda-vs-cpu] r{r} n{ni}: cuda {g} vs cpu {cpu_v} (tol {tol})");
        }
    }
    eprintln!("[cuda-vs-cpu] fp8 qkv proj (deepgemm) agrees with cpu — worst abs err {worst:.4}");
    Ok(())
}





