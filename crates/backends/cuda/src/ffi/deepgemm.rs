//! Rust side of the DeepGEMM FFI — the two C symbols in
//! `csrc/deepgemm_ffi.cu` plus thin, `Result`-returning wrappers, and the
//! offline-captured routing table that turns a runtime `(shape, m)` into a
//! precompiled-launcher variant id.
//!
//! Compiled only under the `deepgemm` feature, which is exactly when `build.rs`
//! links the offline-compiled `libdeepgemm_ffi.a` that provides these symbols
//! and exports `DEEPGEMM_VARIANTS_RS` (the generated routing table this module
//! `include!`s). Everything here is the SM90 (Hopper) m-grouped FP8 GEMM: FP8
//! e4m3 inputs with block scales (per-token `1×128` activation, `128×128`
//! weight), bf16 output. See the `.cu` header for the operator's scope.
//!
//! # Why the routing is a table lookup
//!
//! DeepGEMM's real SM90 heuristic (`get_best_config<SM90ArchSpec>`) runs
//! **offline**, once per `(form, n, k, num_groups, m-bucket)`, inside
//! `scripts/deepgemm_codegen.py`. Its per-bucket decisions are frozen into
//! [`DEEPGEMM_VARIANTS`]; at run time `n`, `k` and `num_groups` are fixed by the
//! model, only `m` varies, so selection collapses to a step-function lookup over
//! 128-aligned M buckets — no heuristic, and above all no runtime compilation.
//!
//! The C ABI returns a `cudaError_t` as `int`, with two negative sentinels the
//! wrapper turns into typed errors: `-1` (no compiled launcher for the variant
//! id), `-2` (a problem shape the launcher rejects). Any positive value is a
//! driver error.

use core::ffi::c_void;

use cudarc::driver::sys;
use hal_api::device::DeviceId;
use hal_api::dtype::DType;
use hal_api::error::{KernelError, Result};
use hal_api::quant::{QuantGranularity, QuantScheme, QuantizedTensorRef, ScaleLayout};
use hal_api::shape::{Layout, Shape};
use hal_api::tensor::{DevicePtr, TensorMut, TensorRef};

unsafe extern "C" {
    fn deepgemm_grouped_contiguous_run(
        variant_id: i32,
        a: *const c_void,
        sfa: *const f32,
        b: *const c_void,
        sfb: *const f32,
        d: *mut c_void,
        m_indices: *const i32,
        m: u32,
        n: u32,
        k: u32,
        num_groups: u32,
        stream: *mut c_void,
    ) -> i32;
}

unsafe extern "C" {
    fn deepgemm_grouped_masked_run(
        variant_id: i32,
        a: *const c_void,
        sfa: *const f32,
        b: *const c_void,
        sfb: *const f32,
        d: *mut c_void,
        masked_m: *const i32,
        expected_m: u32,
        m: u32,
        n: u32,
        k: u32,
        num_groups: u32,
        stream: *mut c_void,
    ) -> i32;
}

unsafe extern "C" {
    fn deepgemm_dense_run(
        variant_id: i32,
        a: *const c_void,
        sfa: *const f32,
        b: *const c_void,
        sfb: *const f32,
        d: *mut c_void,
        m: u32,
        n: u32,
        k: u32,
        stream: *mut c_void,
    ) -> i32;
}

/// Which grouped form a routing entry describes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Form {
    Contiguous,
    Masked,
    /// Plain dense GEMM (`GemmType::Normal`, `num_groups == 1`).
    Dense,
}

/// One row of the offline-captured routing table: for a fixed problem
/// (`form`, `n`, `k`, `num_groups`) and the 128-aligned M bucket starting at
/// `m_bucket`, DeepGEMM's SM90 heuristic picked the precompiled launcher
/// `variant_id`. Generated into `deepgemm_variants.rs`; see the codegen script.
struct VariantEntry {
    form: Form,
    n: u32,
    k: u32,
    num_groups: u32,
    m_bucket: u32,
    variant_id: i32,
}

// The generated table: `static DEEPGEMM_VARIANTS: &[VariantEntry] = &[...];`.
// `build.rs` exports the path (per target arch) as `DEEPGEMM_VARIANTS_RS` and
// panics with an actionable message if the offline build has not produced it,
// so this `include!` only ever runs once the artifact exists.
include!(env!("DEEPGEMM_VARIANTS_RS"));

/// Picks the precompiled variant for `(form, n, k, num_groups)` at runtime `m`.
///
/// Step function over 128-aligned buckets: the entry with the greatest
/// `m_bucket <= m`. Below the smallest bucket we fall back to it (nearest-bucket)
/// — a correct-but-untuned launch is better than none. `None` means the shape
/// family itself was never compiled, which the caller reports as
/// `UnsupportedConfig`.
fn select_variant(form: Form, n: u32, k: u32, num_groups: u32, m: u32) -> Option<i32> {
    let matches = DEEPGEMM_VARIANTS
        .iter()
        .filter(|e| e.form == form && e.n == n && e.k == k && e.num_groups == num_groups);

    let mut best: Option<&VariantEntry> = None;
    let mut smallest: Option<&VariantEntry> = None;
    for e in matches {
        if smallest.is_none_or(|s| e.m_bucket < s.m_bucket) {
            smallest = Some(e);
        }
        if e.m_bucket <= m && best.is_none_or(|b| e.m_bucket > b.m_bucket) {
            best = Some(e);
        }
    }
    best.or(smallest).map(|e| e.variant_id)
}

/// Absolute device address behind a [`DevicePtr`]. Valid because this backend
/// stores raw addresses in `base` (`alloc.rs`).
fn addr(p: DevicePtr) -> u64 {
    p.base + p.byte_offset as u64
}

/// Maps the C ABI's `int` status onto a [`KernelError`].
fn check_ffi(op: &'static str, status: i32) -> Result<()> {
    match status {
        0 => Ok(()),
        -1 => Err(KernelError::UnsupportedConfig {
            op,
            detail: "no DeepGEMM launcher compiled for the selected variant id".into(),
        }),
        -2 => Err(KernelError::InvalidArgument {
            op,
            detail: "DeepGEMM launcher rejected the problem shape".into(),
        }),
        code => Err(KernelError::Driver {
            op,
            code: code as i64,
            message: "deepgemm kernel returned a non-zero cudaError_t".into(),
        }),
    }
}

// ── operand validation (kernel-api.md §3.4: argument errors reported eagerly) ─

/// Reads a shape as exactly `N` dimensions, most-significant first.
fn dims<const N: usize>(op: &'static str, name: &str, shape: &Shape) -> Result<[usize; N]> {
    if shape.rank as usize != N {
        return Err(KernelError::InvalidArgument {
            op,
            detail: format!("{name} must be rank {N}, got rank {}", shape.rank),
        });
    }
    let mut out = [0usize; N];
    out.copy_from_slice(&shape.dims[..N]);
    Ok(out)
}

/// Every operand must live on the opened device.
fn check_device(op: &'static str, expected: DeviceId, operands: &[DeviceId]) -> Result<()> {
    for &actual in operands {
        if actual != expected {
            return Err(KernelError::DeviceMismatch {
                op,
                expected,
                actual,
            });
        }
    }
    Ok(())
}

/// An `a`/`b` operand must be FP8 e4m3 with the expected block-scale shape, a
/// K-major (row-major contiguous) packed payload, and its scales in the layout
/// the SM90 kernel reads them from: the activation `a` (`sfa`) in
/// [`MnMajorTmaAligned`](ScaleLayout::MnMajorTmaAligned) — the
/// `get_mn_major_tma_aligned_tensor` layout our CUDA `quantize` emits directly —
/// and the weight `b` (`sfb`) in [`RowMajor`](ScaleLayout::RowMajor) over the
/// block grid. The scales are consumed verbatim (no transform on this path), so a
/// mismatched layout is rejected rather than silently transposed.
fn check_fp8(
    op: &'static str,
    name: &str,
    q: &QuantizedTensorRef<'_>,
    granularity: QuantGranularity,
    scale_layout: ScaleLayout,
) -> Result<()> {
    match q.scheme {
        QuantScheme::Fp8E4M3 { granularity: g } if g == granularity => {}
        _ => {
            return Err(KernelError::UnsupportedConfig {
                op,
                detail: format!("{name} must be FP8 e4m3 with a {granularity:?} block scale"),
            });
        }
    }
    if q.packed.desc.dtype != DType::F8E4M3 {
        return Err(KernelError::DTypeMismatch {
            op,
            expected: DType::F8E4M3,
            actual: q.packed.desc.dtype,
        });
    }
    if q.packed.desc.layout != Layout::Contiguous {
        return Err(KernelError::UnsupportedConfig {
            op,
            detail: format!("{name} must be K-major (row-major contiguous)"),
        });
    }
    if q.scale_layout != scale_layout {
        return Err(KernelError::UnsupportedConfig {
            op,
            detail: format!(
                "{name} scales must be {scale_layout:?} for the SM90 kernel, got {:?}",
                q.scale_layout
            ),
        });
    }
    Ok(())
}

/// Guards a derived-shape invariant, reported as an argument error.
fn require(op: &'static str, cond: bool, detail: impl Into<String>) -> Result<()> {
    if cond {
        Ok(())
    } else {
        Err(KernelError::InvalidArgument {
            op,
            detail: detail.into(),
        })
    }
}

/// bf16, row-major-contiguous output check, shared by both forms.
fn check_bf16_out(op: &'static str, out: &TensorMut<'_>) -> Result<()> {
    if out.desc.dtype != DType::Bf16 {
        return Err(KernelError::DTypeMismatch {
            op,
            expected: DType::Bf16,
            actual: out.desc.dtype,
        });
    }
    if out.desc.layout != Layout::Contiguous {
        return Err(KernelError::UnsupportedConfig {
            op,
            detail: "out must be row-major contiguous".into(),
        });
    }
    Ok(())
}

/// `i32` group-metadata operand check (`m_indices` / `masked_m`).
fn check_i32(op: &'static str, name: &str, t: &TensorRef<'_>) -> Result<()> {
    if t.desc.dtype != DType::I32 {
        return Err(KernelError::DTypeMismatch {
            op,
            expected: DType::I32,
            actual: t.desc.dtype,
        });
    }
    let _ = name;
    Ok(())
}

/// Contiguous m-grouped FP8 GEMM: `a[m,k] @ b[g,n,k]ᵀ` split by `m_indices[m]`.
pub(crate) fn grouped_contiguous(
    op: &'static str,
    device: DeviceId,
    out: TensorMut<'_>,
    a: QuantizedTensorRef<'_>,
    b: QuantizedTensorRef<'_>,
    m_indices: TensorRef<'_>,
    stream: sys::CUstream,
) -> Result<()> {
    let [m, n] = dims::<2>(op, "out", &out.desc.shape)?;
    let [num_groups, n_b, k] = dims::<3>(op, "b", &b.packed.desc.shape)?;
    let [a_m, a_k] = dims::<2>(op, "a", &a.packed.desc.shape)?;
    let [mi_len] = dims::<1>(op, "m_indices", &m_indices.desc.shape)?;

    check_device(
        op,
        device,
        &[
            out.device,
            a.packed.device,
            a.scales.device,
            b.packed.device,
            b.scales.device,
            m_indices.device,
        ],
    )?;
    check_fp8(op, "a", &a, QuantGranularity::Block { rows: 1, cols: 128 }, ScaleLayout::MnMajorTmaAligned)?;
    check_fp8(op, "b", &b, QuantGranularity::Block { rows: 128, cols: 128 }, ScaleLayout::RowMajor)?;
    check_bf16_out(op, &out)?;
    check_i32(op, "m_indices", &m_indices)?;

    require(op, a_m == m, format!("a rows {a_m} must equal out rows {m}"))?;
    require(op, a_k == k, format!("a K {a_k} must equal b K {k}"))?;
    require(op, n == n_b, format!("out N {n} must equal b N {n_b}"))?;
    require(op, mi_len == m, format!("m_indices length {mi_len} must equal M {m}"))?;
    require(op, m % 128 == 0, format!("contiguous M {m} must be a multiple of 128"))?;

    let variant = select_variant(Form::Contiguous, n as u32, k as u32, num_groups as u32, m as u32)
        .ok_or_else(|| KernelError::UnsupportedConfig {
            op,
            detail: "no DeepGEMM variant compiled for this (n, k, num_groups); \
                     rerun scripts/build_deepgemm.sh with these shapes"
                .into(),
        })?;

    let status = unsafe {
        deepgemm_grouped_contiguous_run(
            variant,
            addr(a.packed.ptr) as *const c_void,
            addr(a.scales.ptr) as *const f32,
            addr(b.packed.ptr) as *const c_void,
            addr(b.scales.ptr) as *const f32,
            addr(out.ptr) as *mut c_void,
            addr(m_indices.ptr) as *const i32,
            m as u32,
            n as u32,
            k as u32,
            num_groups as u32,
            stream as *mut c_void,
        )
    };
    check_ffi(op, status)
}

/// Masked m-grouped FP8 GEMM: per group `out[g] = a[g] @ b[g]ᵀ`, using only the
/// first `masked_m[g]` rows of each `[m, k]` block. `expected_m` (the average
/// valid M) is the scheduling hint the offline heuristic bucketed on, so it is
/// what routes here.
#[expect(clippy::too_many_arguments, reason = "one raw operand per GEMM input")]
pub(crate) fn grouped_masked(
    op: &'static str,
    device: DeviceId,
    out: TensorMut<'_>,
    a: QuantizedTensorRef<'_>,
    b: QuantizedTensorRef<'_>,
    masked_m: TensorRef<'_>,
    expected_m: usize,
    stream: sys::CUstream,
) -> Result<()> {
    let [ng_out, m, n] = dims::<3>(op, "out", &out.desc.shape)?;
    let [num_groups, n_b, k] = dims::<3>(op, "b", &b.packed.desc.shape)?;
    let [ng_a, a_m, a_k] = dims::<3>(op, "a", &a.packed.desc.shape)?;
    let [mm_len] = dims::<1>(op, "masked_m", &masked_m.desc.shape)?;

    check_device(
        op,
        device,
        &[
            out.device,
            a.packed.device,
            a.scales.device,
            b.packed.device,
            b.scales.device,
            masked_m.device,
        ],
    )?;
    check_fp8(op, "a", &a, QuantGranularity::Block { rows: 1, cols: 128 }, ScaleLayout::MnMajorTmaAligned)?;
    check_fp8(op, "b", &b, QuantGranularity::Block { rows: 128, cols: 128 }, ScaleLayout::RowMajor)?;
    check_bf16_out(op, &out)?;
    check_i32(op, "masked_m", &masked_m)?;

    require(op, ng_out == num_groups, format!("out groups {ng_out} must equal b groups {num_groups}"))?;
    require(op, ng_a == num_groups, format!("a groups {ng_a} must equal b groups {num_groups}"))?;
    require(op, mm_len == num_groups, format!("masked_m length {mm_len} must equal num_groups {num_groups}"))?;
    require(op, a_m == m, format!("a rows {a_m} must equal out rows {m}"))?;
    require(op, a_k == k, format!("a K {a_k} must equal b K {k}"))?;
    require(op, n == n_b, format!("out N {n} must equal b N {n_b}"))?;
    require(op, expected_m > 0, "expected_m must be positive")?;

    let variant = select_variant(Form::Masked, n as u32, k as u32, num_groups as u32, expected_m as u32)
        .ok_or_else(|| KernelError::UnsupportedConfig {
            op,
            detail: "no DeepGEMM variant compiled for this (n, k, num_groups); \
                     rerun scripts/build_deepgemm.sh with these shapes"
                .into(),
        })?;

    let status = unsafe {
        deepgemm_grouped_masked_run(
            variant,
            addr(a.packed.ptr) as *const c_void,
            addr(a.scales.ptr) as *const f32,
            addr(b.packed.ptr) as *const c_void,
            addr(b.scales.ptr) as *const f32,
            addr(out.ptr) as *mut c_void,
            addr(masked_m.ptr) as *const i32,
            expected_m as u32,
            m as u32,
            n as u32,
            k as u32,
            num_groups as u32,
            stream as *mut c_void,
        )
    };
    check_ffi(op, status)
}

/// Dense FP8 GEMM: `out[m,n] = a[m,k] @ b[n,k]ᵀ` over a single group
/// (`GemmType::Normal`). No grouping metadata; unlike the contiguous form, `M`
/// need not be 128-aligned — the dense kernel handles a partial final tile.
pub(crate) fn dense(
    op: &'static str,
    device: DeviceId,
    out: TensorMut<'_>,
    a: QuantizedTensorRef<'_>,
    b: QuantizedTensorRef<'_>,
    stream: sys::CUstream,
) -> Result<()> {
    let [m, n] = dims::<2>(op, "out", &out.desc.shape)?;
    let [n_b, k] = dims::<2>(op, "b", &b.packed.desc.shape)?;
    let [a_m, a_k] = dims::<2>(op, "a", &a.packed.desc.shape)?;

    check_device(
        op,
        device,
        &[
            out.device,
            a.packed.device,
            a.scales.device,
            b.packed.device,
            b.scales.device,
        ],
    )?;
    check_fp8(op, "a", &a, QuantGranularity::Block { rows: 1, cols: 128 }, ScaleLayout::MnMajorTmaAligned)?;
    check_fp8(op, "b", &b, QuantGranularity::Block { rows: 128, cols: 128 }, ScaleLayout::RowMajor)?;
    check_bf16_out(op, &out)?;

    require(op, a_m == m, format!("a rows {a_m} must equal out rows {m}"))?;
    require(op, a_k == k, format!("a K {a_k} must equal b K {k}"))?;
    require(op, n == n_b, format!("out N {n} must equal b N {n_b}"))?;

    let variant = select_variant(Form::Dense, n as u32, k as u32, 1, m as u32).ok_or_else(|| {
        KernelError::UnsupportedConfig {
            op,
            detail: "no DeepGEMM variant compiled for this (n, k); \
                     rerun scripts/build_deepgemm.sh with these shapes"
                .into(),
        }
    })?;

    let status = unsafe {
        deepgemm_dense_run(
            variant,
            addr(a.packed.ptr) as *const c_void,
            addr(a.scales.ptr) as *const f32,
            addr(b.packed.ptr) as *const c_void,
            addr(b.scales.ptr) as *const f32,
            addr(out.ptr) as *mut c_void,
            m as u32,
            n as u32,
            k as u32,
            stream as *mut c_void,
        )
    };
    check_ffi(op, status)
}
