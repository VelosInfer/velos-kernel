//! `Norm` group: dtype-generic reference implementation plus fast variants.
//!
//! Two shared mechanisms meet here:
//!
//! - **`Element` (dtype genericity)**: [`rms_norm_scalar`] is written once,
//!   generic over [`Element`], accumulating in f32 per the op contract.
//!   Each supported dtype registers one monomorphisation — adding a dtype
//!   is one `scalar_variant::<T>()` line plus a capability entry.
//! - **`VariantSet` (dispatch)**: the selection key is `(dtype, hidden)`,
//!   pure table lookup at launch time (never heuristics, never
//!   measurement). Fast paths gate on both fields (NEON: f32 and at least
//!   one vector width); an unsupported dtype matches no candidate and
//!   surfaces as `UnsupportedConfig`.
//!
//! Every variant must satisfy the *same contract* (`NormOps::rms_norm` docs:
//! f32 accumulation, exact-aliasing allowed). A "variant" that changes
//! numerics beyond the op's tolerance is a different op, not a variant; the
//! unit tests below hold every variant to the scalar oracle.

use hal_api::device::DeviceId;
use hal_api::dtype::DType;
use hal_api::element::Element;
use hal_api::error::{KernelError, Result};
use hal_api::ops::norm::NormOps;
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::{TensorMut, TensorRef};
use hal_api::variant::{Variant, VariantSet};

use super::{check_operands, host_ptr, CpuKernels, Operand};

/// Selection key: element type plus innermost extent.
struct RmsNormKey {
    dtype: DType,
    hidden: usize,
}

/// Type-erased signature shared by every `rms_norm` variant. Pointers are
/// byte-typed; the variant casts to its element type (guaranteed by its
/// `usable` predicate matching the key's dtype). Operands are pre-validated
/// and honour the same aliasing rules as the public entry point.
type RmsNormFn = unsafe fn(y: *mut u8, x: *const u8, w: *const u8, rows: usize, hidden: usize, eps: f32);

/// Registration point. Best first: fast paths above, one generic-scalar
/// monomorphisation per supported dtype closing the table.
static RMS_NORM: VariantSet<RmsNormKey, RmsNormFn> = VariantSet {
    op: "rms_norm",
    #[cfg(target_arch = "aarch64")]
    candidates: &[
        NEON_F32,
        scalar_variant::<f32>("scalar_f32"),
        scalar_variant::<hal_api::element::f16>("scalar_f16"),
        scalar_variant::<hal_api::element::bf16>("scalar_bf16"),
    ],
    #[cfg(not(target_arch = "aarch64"))]
    candidates: &[
        scalar_variant::<f32>("scalar_f32"),
        scalar_variant::<hal_api::element::f16>("scalar_f16"),
        scalar_variant::<hal_api::element::bf16>("scalar_bf16"),
    ],
};

/// One generic-scalar registration for element type `E`.
const fn scalar_variant<E: Element>(name: &'static str) -> Variant<RmsNormKey, RmsNormFn> {
    fn usable<E: Element>(k: &RmsNormKey) -> bool {
        k.dtype == E::DTYPE
    }
    Variant {
        name,
        usable: usable::<E>,
        kernel: rms_norm_scalar::<E>,
    }
}

#[cfg(target_arch = "aarch64")]
const NEON_F32: Variant<RmsNormKey, RmsNormFn> = Variant {
    name: "neon_f32x4",
    // f32 only; below one vector width the strip-mined loop is pure overhead.
    usable: |k| k.dtype == DType::F32 && k.hidden >= 4,
    kernel: rms_norm_neon,
};

/// Gemma-style variants: same key and signature, scalar-only (the CPU backend
/// is the reference oracle, so the fast NEON path is not duplicated here).
static GEMMA_RMS_NORM: VariantSet<RmsNormKey, RmsNormFn> = VariantSet {
    op: "gemma_rms_norm",
    candidates: &[
        gemma_scalar_variant::<f32>("scalar_f32"),
        gemma_scalar_variant::<hal_api::element::f16>("scalar_f16"),
        gemma_scalar_variant::<hal_api::element::bf16>("scalar_bf16"),
    ],
};

/// One generic-scalar Gemma registration for element type `E`.
const fn gemma_scalar_variant<E: Element>(name: &'static str) -> Variant<RmsNormKey, RmsNormFn> {
    fn usable<E: Element>(k: &RmsNormKey) -> bool {
        k.dtype == E::DTYPE
    }
    Variant {
        name,
        usable: usable::<E>,
        kernel: gemma_rms_norm_scalar::<E>,
    }
}

/// Shared operand validation for the norm family. Returns `(rows, hidden)` on
/// success. Both `rms_norm` and `gemma_rms_norm` have the identical operand
/// contract (`input`/`out` same shape, `weight` == `[hidden]`, one dtype,
/// contiguous, same device), so the checks live here once.
fn validate_norm(
    op: &'static str,
    device: DeviceId,
    out: &TensorMut<'_>,
    input: &TensorRef<'_>,
    weight: &TensorRef<'_>,
) -> Result<(usize, usize)> {
    check_operands(
        op,
        device,
        &[
            Operand { desc: &input.desc, device: input.device },
            Operand { desc: &out.desc, device: out.device },
            Operand { desc: &weight.desc, device: weight.device },
        ],
    )?;
    let rank = input.desc.shape.rank as usize;
    if rank == 0 {
        return Err(KernelError::InvalidArgument {
            op,
            detail: "input must have rank >= 1".into(),
        });
    }
    let hidden = input.desc.shape.dims[rank - 1];
    if weight.desc.shape.rank != 1 || weight.desc.shape.dims[0] != hidden {
        return Err(KernelError::ShapeMismatch {
            op,
            expected: format!("weight [{hidden}]"),
            actual: format!("{:?}", &weight.desc.shape.dims[..weight.desc.shape.rank as usize]),
        });
    }
    if out.desc.shape != input.desc.shape {
        return Err(KernelError::ShapeMismatch {
            op,
            expected: format!("{:?}", &input.desc.shape.dims[..rank]),
            actual: format!("{:?}", &out.desc.shape.dims[..out.desc.shape.rank as usize]),
        });
    }
    let rows: usize = input.desc.shape.dims[..rank - 1]
        .iter()
        .product::<usize>()
        .max(1);
    Ok((rows, hidden))
}

impl NormOps for CpuKernels {
    fn rms_norm(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        weight: TensorRef<'_>,
        eps: f32,
        _lc: &LaunchCtx<'_>, // inline execution: stream ordering is trivial, no workspace needed
    ) -> Result<LaunchInfo> {
        const OP: &str = "rms_norm";

        let (rows, hidden) = validate_norm(OP, self.device, &out, &input, &weight)?;
        // (dtype, hidden)-keyed table lookup; the winner runs immediately.
        let key = RmsNormKey {
            dtype: input.desc.dtype,
            hidden,
        };
        let variant = RMS_NORM.select(&key)?;
        unsafe {
            (variant.kernel)(
                host_ptr(out.ptr),
                host_ptr(input.ptr),
                host_ptr(weight.ptr),
                rows,
                hidden,
                eps,
            )
        }
        Ok(LaunchInfo::with_variant(variant.name))
    }

    fn gemma_rms_norm(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        weight: TensorRef<'_>,
        eps: f32,
        _lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "gemma_rms_norm";

        let (rows, hidden) = validate_norm(OP, self.device, &out, &input, &weight)?;
        let key = RmsNormKey {
            dtype: input.desc.dtype,
            hidden,
        };
        let variant = GEMMA_RMS_NORM.select(&key)?;
        unsafe {
            (variant.kernel)(
                host_ptr(out.ptr),
                host_ptr(input.ptr),
                host_ptr(weight.ptr),
                rows,
                hidden,
                eps,
            )
        }
        Ok(LaunchInfo::with_variant(variant.name))
    }
}

// ── variants ────────────────────────────────────────────────────────────────

/// Reference variant, written once for every [`Element`]: plain scalar
/// loops, f32 accumulation, storage-dtype rounding only at the final store.
/// The semantics oracle every fast variant is compared against.
///
/// Exact aliasing (`y == x`) is allowed by the contract; the loop is safe
/// under it because element `i` is read before it is written.
unsafe fn rms_norm_scalar<E: Element>(y: *mut u8, x: *const u8, w: *const u8, rows: usize, hidden: usize, eps: f32) {
    unsafe {
        let x = x as *const E;
        let w = w as *const E;
        let y = y as *mut E;
        for r in 0..rows {
            let row_in = x.add(r * hidden);
            let row_out = y.add(r * hidden);
            let mut sum_sq = 0.0f32; // f32 accumulation is part of the op contract
            for i in 0..hidden {
                let v = (*row_in.add(i)).to_f32();
                sum_sq += v * v;
            }
            let inv_rms = 1.0 / (sum_sq / hidden as f32 + eps).sqrt();
            for i in 0..hidden {
                let v = (*row_in.add(i)).to_f32() * inv_rms * (*w.add(i)).to_f32();
                *row_out.add(i) = E::from_f32(v);
            }
        }
    }
}

/// Gemma-style reference variant: identical to [`rms_norm_scalar`] but with the
/// zero-centred weight `(1 + w)`, formed in f32 before the multiply
/// (`Qwen3NextRMSNorm` / Gemma). Same f32-accumulation and exact-aliasing
/// contract; the semantics oracle for the CUDA `gemma_rms_norm`.
unsafe fn gemma_rms_norm_scalar<E: Element>(y: *mut u8, x: *const u8, w: *const u8, rows: usize, hidden: usize, eps: f32) {
    unsafe {
        let x = x as *const E;
        let w = w as *const E;
        let y = y as *mut E;
        for r in 0..rows {
            let row_in = x.add(r * hidden);
            let row_out = y.add(r * hidden);
            let mut sum_sq = 0.0f32; // f32 accumulation is part of the op contract
            for i in 0..hidden {
                let v = (*row_in.add(i)).to_f32();
                sum_sq += v * v;
            }
            let inv_rms = 1.0 / (sum_sq / hidden as f32 + eps).sqrt();
            for i in 0..hidden {
                let v = (*row_in.add(i)).to_f32() * inv_rms * (1.0 + (*w.add(i)).to_f32());
                *row_out.add(i) = E::from_f32(v);
            }
        }
    }
}

/// NEON f32 variant: 4-lane strips with a scalar tail. Same contract as the
/// scalar oracle — f32 accumulation (lane sums are still f32), aliasing-safe
/// for the exact-overlap case.
#[cfg(target_arch = "aarch64")]
unsafe fn rms_norm_neon(y: *mut u8, x: *const u8, w: *const u8, rows: usize, hidden: usize, eps: f32) {
    use core::arch::aarch64::*;
    unsafe {
        let x = x as *const f32;
        let w = w as *const f32;
        let y = y as *mut f32;
        for r in 0..rows {
            let row_in = x.add(r * hidden);
            let row_out = y.add(r * hidden);

            let mut acc = vdupq_n_f32(0.0);
            let mut i = 0;
            while i + 4 <= hidden {
                let v = vld1q_f32(row_in.add(i));
                acc = vfmaq_f32(acc, v, v);
                i += 4;
            }
            let mut sum_sq = vaddvq_f32(acc);
            while i < hidden {
                let v = *row_in.add(i);
                sum_sq += v * v;
                i += 1;
            }

            let inv_rms = 1.0 / (sum_sq / hidden as f32 + eps).sqrt();
            let v_inv = vdupq_n_f32(inv_rms);
            let mut i = 0;
            while i + 4 <= hidden {
                let v = vld1q_f32(row_in.add(i));
                let wv = vld1q_f32(w.add(i));
                vst1q_f32(row_out.add(i), vmulq_f32(vmulq_f32(v, v_inv), wv));
                i += 4;
            }
            while i < hidden {
                *row_out.add(i) = *row_in.add(i) * inv_rms * *w.add(i);
                i += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use hal_api::element::{bf16, f16};

    use super::*;

    fn select_name(dtype: DType, hidden: usize) -> Result<&'static str> {
        RMS_NORM.select(&RmsNormKey { dtype, hidden }).map(|v| v.name)
    }

    #[test]
    fn dispatch_is_keyed_by_dtype_and_shape() {
        if cfg!(target_arch = "aarch64") {
            assert_eq!(select_name(DType::F32, 64).unwrap(), "neon_f32x4");
            assert_eq!(select_name(DType::F32, 7).unwrap(), "neon_f32x4"); // strip + tail
        } else {
            assert_eq!(select_name(DType::F32, 64).unwrap(), "scalar_f32");
        }
        // Below every fast variant's precondition, the fallback catches it.
        assert_eq!(select_name(DType::F32, 3).unwrap(), "scalar_f32");
        // Non-f32 dtypes go to their generic-scalar monomorphisation.
        assert_eq!(select_name(DType::F16, 64).unwrap(), "scalar_f16");
        assert_eq!(select_name(DType::Bf16, 64).unwrap(), "scalar_bf16");
        // Unsupported dtype: no candidate matches, uniform error.
        assert!(matches!(
            RMS_NORM.select(&RmsNormKey { dtype: DType::F64, hidden: 64 }),
            Err(KernelError::UnsupportedConfig { .. })
        ));
    }

    /// Plain-Rust reference doing exactly the contract's arithmetic: widen
    /// to f32, accumulate in f32, round to storage dtype at the final store.
    fn reference<E: Element>(x: &[E], w: &[E], rows: usize, hidden: usize, eps: f32) -> Vec<E> {
        let mut out = Vec::with_capacity(rows * hidden);
        for r in 0..rows {
            let row = &x[r * hidden..(r + 1) * hidden];
            let sum_sq: f32 = row.iter().map(|v| v.to_f32() * v.to_f32()).sum();
            let inv_rms = 1.0 / (sum_sq / hidden as f32 + eps).sqrt();
            for i in 0..hidden {
                out.push(E::from_f32(row[i].to_f32() * inv_rms * w[i].to_f32()));
            }
        }
        out
    }

    /// Runs every registered variant usable for `E` against the reference.
    /// The scalar monomorphisation must match bit-for-bit (same operations,
    /// same order); fast variants (different reduction order/fma) must stay
    /// within `tol` of it.
    fn check_dtype<E: Element + PartialEq + std::fmt::Debug>(tol: f32) {
        const ROWS: usize = 3;
        for hidden in [1usize, 3, 4, 7, 8, 64, 100] {
            let x: Vec<E> = (0..ROWS * hidden)
                .map(|i| E::from_f32((i as f32 * 0.7).sin() * 2.0))
                .collect();
            let w: Vec<E> = (0..hidden)
                .map(|i| E::from_f32(1.0 + i as f32 * 0.01))
                .collect();
            let expected = reference::<E>(&x, &w, ROWS, hidden, 1e-6);

            let key = RmsNormKey { dtype: E::DTYPE, hidden };
            for v in RMS_NORM.candidates.iter().filter(|v| (v.usable)(&key)) {
                let mut got = vec![E::from_f32(0.0); ROWS * hidden];
                unsafe {
                    (v.kernel)(
                        got.as_mut_ptr() as *mut u8,
                        x.as_ptr() as *const u8,
                        w.as_ptr() as *const u8,
                        ROWS,
                        hidden,
                        1e-6,
                    );
                }
                for (a, b) in got.iter().zip(&expected) {
                    let diff = (a.to_f32() - b.to_f32()).abs();
                    assert!(
                        diff <= tol,
                        "variant `{}` deviates from {:?} oracle at hidden={hidden}: {a:?} vs {b:?}",
                        v.name,
                        E::DTYPE,
                    );
                }
            }
        }
    }

    #[test]
    fn variants_agree_with_oracle_per_dtype() {
        check_dtype::<f32>(1e-6); // scalar exact; neon within fma/reduction-order noise
        check_dtype::<f16>(0.0); // single scalar variant: bit-exact vs reference
        check_dtype::<bf16>(0.0);
    }

    /// Gemma reference: RMSNorm with the zero-centred `(1 + w)` weight.
    fn gemma_reference<E: Element>(x: &[E], w: &[E], rows: usize, hidden: usize, eps: f32) -> Vec<E> {
        let mut out = Vec::with_capacity(rows * hidden);
        for r in 0..rows {
            let row = &x[r * hidden..(r + 1) * hidden];
            let sum_sq: f32 = row.iter().map(|v| v.to_f32() * v.to_f32()).sum();
            let inv_rms = 1.0 / (sum_sq / hidden as f32 + eps).sqrt();
            for i in 0..hidden {
                out.push(E::from_f32(row[i].to_f32() * inv_rms * (1.0 + w[i].to_f32())));
            }
        }
        out
    }

    fn check_gemma_dtype<E: Element + PartialEq + std::fmt::Debug>(tol: f32) {
        const ROWS: usize = 3;
        for hidden in [1usize, 3, 4, 7, 8, 64, 100] {
            let x: Vec<E> = (0..ROWS * hidden)
                .map(|i| E::from_f32((i as f32 * 0.7).sin() * 2.0))
                .collect();
            // Small weights so `1 + w` stays near 1, the Gemma-trained regime.
            let w: Vec<E> = (0..hidden)
                .map(|i| E::from_f32(i as f32 * 0.01 - 0.3))
                .collect();
            let expected = gemma_reference::<E>(&x, &w, ROWS, hidden, 1e-6);

            let key = RmsNormKey { dtype: E::DTYPE, hidden };
            for v in GEMMA_RMS_NORM.candidates.iter().filter(|v| (v.usable)(&key)) {
                let mut got = vec![E::from_f32(0.0); ROWS * hidden];
                unsafe {
                    (v.kernel)(
                        got.as_mut_ptr() as *mut u8,
                        x.as_ptr() as *const u8,
                        w.as_ptr() as *const u8,
                        ROWS,
                        hidden,
                        1e-6,
                    );
                }
                for (a, b) in got.iter().zip(&expected) {
                    let diff = (a.to_f32() - b.to_f32()).abs();
                    assert!(
                        diff <= tol,
                        "gemma variant `{}` deviates from {:?} oracle at hidden={hidden}: {a:?} vs {b:?}",
                        v.name,
                        E::DTYPE,
                    );
                }
            }
        }
    }

    #[test]
    fn gemma_variants_agree_with_oracle_per_dtype() {
        check_gemma_dtype::<f32>(0.0);
        check_gemma_dtype::<f16>(0.0);
        check_gemma_dtype::<bf16>(0.0);
    }
}
