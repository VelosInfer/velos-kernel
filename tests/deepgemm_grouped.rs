//! DeepGEMM SM90 m-grouped FP8 GEMM integration, over the real CUDA backend.
//!
//! Centralized operator UT: like `attention_paged_prefill.rs`, it lives at the
//! workspace root (`tests/`) so every operator's tests sit together, and drives
//! the op through the public call chain the engine uses (`hal_api::Executor` ->
//! `Kernels` -> the backend op) rather than poking the backend surface directly.
//!
//! Compiled only under the root crate's `deepgemm` feature (which forwards into
//! `hal_api_cuda/deepgemm`, the only build that links the offline
//! `libdeepgemm_ffi.a`) and skipped wholesale when the host has no CUDA device,
//! so a checkout on a GPU-less box still runs the suite — these tests just
//! no-op there.
//!
//! # What runs here vs. on a real box
//!
//! Two things are checkable without launching a compiled kernel, and this file
//! covers them:
//!   * **capability contract** — with the feature on, the backend advertises
//!     `OpGroup::Matmul` and the FP8 e4m3 block-scale scheme it accepts;
//!   * **validation + routing contract** — the eager operand checks and the
//!     `select_variant` table lookup reject a bad dtype, an unaligned M, and a
//!     shape family that was never compiled *before* any FFI launcher is
//!     reached, so they are deterministic and need no real kernel.
//!
//! End-to-end **numerics** (a grouped FP8 GEMM compared against a bf16
//! dequant-and-matmul reference, both forms) require an sm90 GPU *and* the
//! DeepGEMM archive built by `scripts/build_deepgemm.sh` — the frozen routing
//! table only carries the model's `num_groups=256`, `(n,k)∈{(1024,2048),
//! (2048,512)}` families, so a runnable case is a full-width one. That is the
//! plan's documented verification step on such a box, not something this
//! environment can execute; it is intentionally not asserted here rather than
//! shipped as unrunnable, unverifiable numeric code.

#![cfg(feature = "deepgemm")]

use std::marker::PhantomData;
use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::device::{DeviceId, OpGroup};
use hal_api::dtype::DType;
use hal_api::memory::{Allocation, MemoryKind};
use hal_api::quant::{
    PackFormat, QuantGranularity, QuantScheme, QuantizedTensorRef, ScaleLayout,
};
use hal_api::shape::{Layout, Shape, MAX_RANK};
use hal_api::tensor::{TensorDesc, TensorMut, TensorRef};
use hal_api::{Executor, GroupedForm, Registry};
use hal_api_cuda::CudaPlugin;

/// A shape from a dimension slice.
fn shape(dims: &[usize]) -> Shape {
    let mut s = Shape {
        rank: dims.len() as u8,
        dims: [0; MAX_RANK],
    };
    s.dims[..dims.len()].copy_from_slice(dims);
    s
}

/// A contiguous descriptor of `dtype` over `dims`.
fn desc(dtype: DType, dims: &[usize]) -> TensorDesc {
    TensorDesc {
        dtype,
        shape: shape(dims),
        layout: Layout::Contiguous,
    }
}

/// Opens the CUDA backend, or returns `None` when no device is present so the
/// caller can skip. Registration is per-test: it must not leak across tests.
fn open() -> Option<(DeviceId, Arc<dyn DeviceContext>)> {
    let registry = Registry::new();
    registry.register(Arc::new(CudaPlugin));
    let backend = registry.select_best().ok()?;
    let device = *backend.devices().ok()?.first()?;
    let ctx = backend.open(device).ok()?;
    Some((device, ctx))
}

/// A device allocation of `bytes`, 256-aligned (enough for any operand here).
fn dev(ctx: &Arc<dyn DeviceContext>, bytes: usize) -> Allocation {
    ctx.allocator()
        .allocate(bytes.max(1), 256, MemoryKind::Device)
        .expect("device allocation")
}

/// A read-only view over `alloc` with descriptor `d`.
fn view(alloc: &Allocation, d: TensorDesc, device: DeviceId) -> TensorRef<'static> {
    TensorRef {
        ptr: alloc.ptr,
        desc: d,
        device,
        lifetime: PhantomData,
    }
}

/// A writable view over `alloc` with descriptor `d`.
fn view_mut(alloc: &Allocation, d: TensorDesc, device: DeviceId) -> TensorMut<'static> {
    TensorMut {
        ptr: alloc.ptr,
        desc: d,
        device,
        lifetime: PhantomData,
    }
}

/// Assembles an FP8 e4m3 quantized view with the given block-scale granularity.
///
/// The scale layout follows the SM90 kernel's split: the per-token activation
/// (`sfa`, `rows == 1`) is [`MnMajorTmaAligned`](ScaleLayout::MnMajorTmaAligned),
/// the `128×128` weight (`sfb`) stays [`RowMajor`](ScaleLayout::RowMajor).
fn fp8(
    packed: &Allocation,
    scales: &Allocation,
    logical: &[usize],
    packed_dims: &[usize],
    granularity: QuantGranularity,
    device: DeviceId,
) -> QuantizedTensorRef<'static> {
    let scale_layout = match granularity {
        QuantGranularity::Block { rows: 1, .. } => ScaleLayout::MnMajorTmaAligned,
        _ => ScaleLayout::RowMajor,
    };
    QuantizedTensorRef {
        packed: view(packed, desc(DType::F8E4M3, packed_dims), device),
        scales: view(scales, desc(DType::F32, &[scales.size / size_of::<f32>()]), device),
        zero_points: None,
        group_bias: None,
        scheme: QuantScheme::Fp8E4M3 { granularity },
        pack: PackFormat::Linear,
        scale_layout,
        logical_shape: shape(logical),
    }
}

const ACT_SCALE: QuantGranularity = QuantGranularity::Block { rows: 1, cols: 128 };
const WT_SCALE: QuantGranularity = QuantGranularity::Block { rows: 128, cols: 128 };

/// With the feature on, the backend must advertise the grouped-GEMM group and
/// the FP8 e4m3 block-scale scheme it accepts — the engine matches against this
/// at model-load time, so a missing entry is a silent no-route at runtime.
#[test]
fn capabilities_advertise_matmul_and_fp8() {
    let Some((_device, ctx)) = open() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let caps = ctx.capabilities();

    assert!(
        caps.op_groups.contains(&OpGroup::Matmul),
        "deepgemm feature must advertise OpGroup::Matmul, got {:?}",
        caps.op_groups
    );
    assert!(
        caps.storage_dtypes.contains(&DType::F8E4M3),
        "FP8 e4m3 must be a storage dtype under the feature"
    );
    assert!(
        caps.quant_schemes.iter().any(|s| matches!(
            s.scheme,
            QuantScheme::Fp8E4M3 {
                granularity: QuantGranularity::Block { .. }
            }
        )),
        "an FP8 e4m3 block-scale scheme must be advertised, got {:?}",
        caps.quant_schemes
    );
}

/// The eager validation + routing path rejects malformed launches before any
/// FFI launcher is reached, so these hold with or without a compiled kernel.
///
/// Each case allocates just enough backing store to build legal views, then
/// perturbs exactly one property so a single check fires.
#[test]
fn validation_and_routing_reject_bad_launches() {
    let Some((device, ctx)) = open() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let stream = ctx.default_stream();
    let exec = Executor::new(Arc::clone(&ctx), Arc::clone(stream));

    // A modest full-width `down` GEMM footprint (n=2048, k=512), M one tile.
    const M: usize = 128;
    const N: usize = 2048;
    const K: usize = 512;
    const G: usize = 256;

    // Backing allocations, sized generously; exact contents are irrelevant to
    // the checks under test (they all return before the kernel runs).
    let a_pack = dev(&ctx, M * K);
    let a_scale = dev(&ctx, M * (K / 128) * size_of::<f32>());
    let b_pack = dev(&ctx, G * N * K);
    let b_scale = dev(&ctx, G * (N / 128) * (K / 128) * size_of::<f32>());
    let out = dev(&ctx, M * N * size_of::<u16>()); // bf16
    let mi = dev(&ctx, M * size_of::<i32>());

    let a = |dims: &[usize]| fp8(&a_pack, &a_scale, &[M, K], dims, ACT_SCALE, device);
    let b = fp8(&b_pack, &b_scale, &[G, N, K], &[G, N, K], WT_SCALE, device);
    let out_view = || view_mut(&out, desc(DType::Bf16, &[M, N]), device);
    let m_indices = || view(&mi, desc(DType::I32, &[M]), device);

    // 1. Wrong `a` dtype (F32 packed, not F8E4M3) — check_fp8 rejects it.
    let a_bad_dtype = QuantizedTensorRef {
        packed: view(&a_pack, desc(DType::F32, &[M, K]), device),
        ..a(&[M, K])
    };
    assert!(
        exec.quant_grouped_gemm(
            out_view(),
            a_bad_dtype,
            b,
            GroupedForm::Contiguous { m_indices: m_indices() }
        )
        .is_err(),
        "a non-FP8 `a` operand must be rejected"
    );

    // 2. M not a multiple of 128 — the contiguous form requires 128-alignment.
    //    A [200, K] `a`/out with a matching m_indices trips the alignment guard.
    let out200 = dev(&ctx, 200 * N * size_of::<u16>());
    let mi200 = dev(&ctx, 200 * size_of::<i32>());
    let a200 = fp8(&a_pack, &a_scale, &[200, K], &[200, K], ACT_SCALE, device);
    assert!(
        exec.quant_grouped_gemm(
            view_mut(&out200, desc(DType::Bf16, &[200, N]), device),
            a200,
            b,
            GroupedForm::Contiguous {
                m_indices: view(&mi200, desc(DType::I32, &[200]), device)
            },
        )
        .is_err(),
        "an M that is not a multiple of 128 must be rejected"
    );

    // 3. A shape family never compiled into the table (n=999) — select_variant
    //    returns None, surfaced as UnsupportedConfig, again before any FFI call.
    let b_unknown = fp8(&b_pack, &b_scale, &[G, 999, K], &[G, 999, K], WT_SCALE, device);
    assert!(
        exec.quant_grouped_gemm(
            view_mut(&out, desc(DType::Bf16, &[M, 999]), device),
            a(&[M, K]),
            b_unknown,
            GroupedForm::Contiguous { m_indices: m_indices() },
        )
        .is_err(),
        "an (n,k,num_groups) family absent from the routing table must be rejected"
    );

    stream.synchronize().expect("stream drains");

    // Release backing store (the pool owns lifetime; no implicit Drop).
    let alloc = ctx.allocator();
    for a in [a_pack, a_scale, b_pack, b_scale, out, mi, out200, mi200] {
        unsafe { alloc.deallocate(a).expect("deallocate") };
    }
}

/// Dense `quant_gemm` shares the eager validation + routing path. `b` is 2-D
/// `[n, k]` (no group dim) and M need not be 128-aligned, so the malformed
/// cases here are a wrong `a` dtype and an (n, k) family absent from the table.
#[test]
fn dense_validation_and_routing_reject_bad_launches() {
    let Some((device, ctx)) = open() else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let stream = ctx.default_stream();
    let exec = Executor::new(Arc::clone(&ctx), Arc::clone(stream));

    // A dense `o_proj` footprint (n=2048, k=4096), M one tile.
    const M: usize = 128;
    const N: usize = 2048;
    const K: usize = 4096;

    let a_pack = dev(&ctx, M * K);
    let a_scale = dev(&ctx, M * (K / 128) * size_of::<f32>());
    let b_pack = dev(&ctx, N * K);
    let b_scale = dev(&ctx, (N / 128) * (K / 128) * size_of::<f32>());
    let out = dev(&ctx, M * N * size_of::<u16>()); // bf16

    let a = |dims: &[usize]| fp8(&a_pack, &a_scale, &[M, K], dims, ACT_SCALE, device);
    let out_view = || view_mut(&out, desc(DType::Bf16, &[M, N]), device);

    // 1. Wrong `a` dtype (F32 packed, not F8E4M3) — check_fp8 rejects it.
    let a_bad_dtype = QuantizedTensorRef {
        packed: view(&a_pack, desc(DType::F32, &[M, K]), device),
        ..a(&[M, K])
    };
    let b = fp8(&b_pack, &b_scale, &[N, K], &[N, K], WT_SCALE, device);
    assert!(
        exec.quant_gemm(out_view(), a_bad_dtype, b).is_err(),
        "a non-FP8 `a` operand must be rejected"
    );

    // 2. A shape family never compiled into the table (n=999) — select_variant
    //    returns None, surfaced as UnsupportedConfig, before any FFI call.
    let b_unknown = fp8(&b_pack, &b_scale, &[999, K], &[999, K], WT_SCALE, device);
    assert!(
        exec.quant_gemm(
            view_mut(&out, desc(DType::Bf16, &[M, 999]), device),
            a(&[M, K]),
            b_unknown,
        )
        .is_err(),
        "an (n, k) family absent from the routing table must be rejected"
    );

    stream.synchronize().expect("stream drains");

    let alloc = ctx.allocator();
    for a in [a_pack, a_scale, b_pack, b_scale, out] {
        unsafe { alloc.deallocate(a).expect("deallocate") };
    }
}
