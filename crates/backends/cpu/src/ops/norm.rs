//! `Norm` group: dtype-generic reference implementation plus fast variants.
//!
//! Two shared mechanisms meet here:
//!
//! - **`Element` (dtype genericity)**: [`rms_norm_scalar`] is written once,
//!   generic over [`Element`], accumulating in f32 per the op contract.
//!   Each supported dtype registers one monomorphisation — adding a dtype
//!   is one `scalar_variant::<T>()` line plus a capability entry.
//! - **`VariantSet` (dispatch)**: the selection key is `dtype`, a pure
//!   table lookup at launch time (never heuristics, never measurement).
//!   An unsupported dtype matches no candidate and surfaces as
//!   `UnsupportedConfig`.
//!
//! Every variant must satisfy the *same contract* (`NormOps::rms_norm` docs:
//! f32 accumulation, exact-aliasing allowed). A "variant" that changes
//! numerics beyond the op's tolerance is a different op, not a variant; the
//! unit tests below hold every variant to the scalar oracle.

use hal_api::device::DeviceId;
use hal_api::dtype::DType;
use hal_api::element::Element;
use hal_api::error::{KernelError, Result};
use hal_api::ops::norm::{GateActivation, NormOps};
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::{TensorMut, TensorRef};
use hal_api::variant::{Variant, VariantSet};

use super::{check_operands, check_operands_rows, host_ptr, CpuKernels, Operand};

/// Selection key: element type.
struct RmsNormKey {
    dtype: DType,
}

/// Type-erased signature shared by every `rms_norm` variant. Pointers are
/// byte-typed; the variant casts to its element type (guaranteed by its
/// `usable` predicate matching the key's dtype). Operands are pre-validated
/// and honour the same aliasing rules as the public entry point.
type RmsNormFn = unsafe fn(y: *mut u8, x: *const u8, w: *const u8, rows: usize, hidden: usize, eps: f32);

/// Registration point: one generic-scalar monomorphisation per supported dtype.
static RMS_NORM: VariantSet<RmsNormKey, RmsNormFn> = VariantSet {
    op: "rms_norm",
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

/// Gemma-style variants: same key and signature, one generic-scalar
/// monomorphisation per supported dtype (the CPU backend is the reference oracle).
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

/// `l2_norm` has no weight but a post-scale, so its own signature.
type L2NormFn = unsafe fn(y: *mut u8, x: *const u8, rows: usize, hidden: usize, eps: f32, scale: f32);

static L2_NORM: VariantSet<RmsNormKey, L2NormFn> = VariantSet {
    op: "l2_norm",
    candidates: &[
        l2_scalar_variant::<f32>("scalar_f32"),
        l2_scalar_variant::<hal_api::element::f16>("scalar_f16"),
        l2_scalar_variant::<hal_api::element::bf16>("scalar_bf16"),
    ],
};

const fn l2_scalar_variant<E: Element>(name: &'static str) -> Variant<RmsNormKey, L2NormFn> {
    fn usable<E: Element>(k: &RmsNormKey) -> bool {
        k.dtype == E::DTYPE
    }
    Variant {
        name,
        usable: usable::<E>,
        kernel: l2_norm_scalar::<E>,
    }
}

/// Grouped Gemma-style variants: `group_size` splits the innermost axis.
type GemmaGroupedFn = unsafe fn(
    y: *mut u8,
    x: *const u8,
    w: *const u8,
    rows: usize,
    hidden: usize,
    group_size: usize,
    eps: f32,
);

static GEMMA_RMS_NORM_GROUPED: VariantSet<RmsNormKey, GemmaGroupedFn> = VariantSet {
    op: "gemma_rms_norm_grouped",
    candidates: &[
        gemma_grouped_variant::<f32>("scalar_f32"),
        gemma_grouped_variant::<hal_api::element::f16>("scalar_f16"),
        gemma_grouped_variant::<hal_api::element::bf16>("scalar_bf16"),
    ],
};

const fn gemma_grouped_variant<E: Element>(
    name: &'static str,
) -> Variant<RmsNormKey, GemmaGroupedFn> {
    fn usable<E: Element>(k: &RmsNormKey) -> bool {
        k.dtype == E::DTYPE
    }
    Variant {
        name,
        usable: usable::<E>,
        kernel: gemma_rms_norm_grouped_scalar::<E>,
    }
}

/// `rms_norm_gated` adds the gate operand to the [`RmsNormFn`] signature, and the
/// layout of that operand: the rows come in groups of `heads` (the per-head rows
/// of one token), a group starts `gate_stride` elements after the previous one, and
/// the rows of a group are packed `hidden` apart.
type RmsNormGatedFn = unsafe fn(
    y: *mut u8,
    x: *const u8,
    z: *const u8,
    w: *const u8,
    rows: usize,
    hidden: usize,
    heads: usize,
    gate_stride: usize,
    eps: f32,
    use_sigmoid: bool,
);

static RMS_NORM_GATED: VariantSet<RmsNormKey, RmsNormGatedFn> = VariantSet {
    op: "rms_norm_gated",
    candidates: &[
        gated_scalar_variant::<f32>("scalar_f32"),
        gated_scalar_variant::<hal_api::element::f16>("scalar_f16"),
        gated_scalar_variant::<hal_api::element::bf16>("scalar_bf16"),
    ],
};

const fn gated_scalar_variant<E: Element>(name: &'static str) -> Variant<RmsNormKey, RmsNormGatedFn> {
    fn usable<E: Element>(k: &RmsNormKey) -> bool {
        k.dtype == E::DTYPE
    }
    Variant {
        name,
        usable: usable::<E>,
        kernel: rms_norm_gated_scalar::<E>,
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

/// Operand validation for `l2_norm`: [`validate_norm`] without the weight.
fn validate_l2(
    op: &'static str,
    device: DeviceId,
    out: &TensorMut<'_>,
    input: &TensorRef<'_>,
) -> Result<(usize, usize)> {
    check_operands(
        op,
        device,
        &[
            Operand { desc: &input.desc, device: input.device },
            Operand { desc: &out.desc, device: out.device },
        ],
    )?;
    let rank = input.desc.shape.rank as usize;
    if rank == 0 {
        return Err(KernelError::InvalidArgument {
            op,
            detail: "input must have rank >= 1".into(),
        });
    }
    if out.desc.shape != input.desc.shape {
        return Err(KernelError::ShapeMismatch {
            op,
            expected: format!("{:?}", &input.desc.shape.dims[..rank]),
            actual: format!("{:?}", &out.desc.shape.dims[..out.desc.shape.rank as usize]),
        });
    }
    let hidden = input.desc.shape.dims[rank - 1];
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

    fn l2_norm(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        eps: f32,
        scale: f32,
        _lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "l2_norm";

        let (rows, hidden) = validate_l2(OP, self.device, &out, &input)?;
        let key = RmsNormKey {
            dtype: input.desc.dtype,
        };
        let variant = L2_NORM.select(&key)?;
        unsafe { (variant.kernel)(host_ptr(out.ptr), host_ptr(input.ptr), rows, hidden, eps, scale) }
        Ok(LaunchInfo::with_variant(variant.name))
    }

    fn rms_norm_gated(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        gate: TensorRef<'_>,
        weight: TensorRef<'_>,
        eps: f32,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        self.rms_norm_gated_inner("rms_norm_gated", out, input, gate, weight, eps, GateActivation::Silu, lc)
    }

    fn gemma_rms_norm_grouped(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        weight: TensorRef<'_>,
        group_size: usize,
        eps: f32,
        _lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "gemma_rms_norm_grouped";

        let (rows, hidden) = validate_norm(OP, self.device, &out, &input, &weight)?;
        if hidden == 0 || group_size == 0 || hidden % group_size != 0 {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!("last dim ({hidden}) must be > 0 and divisible by group_size ({group_size})"),
            });
        }
        let key = RmsNormKey { dtype: input.desc.dtype };
        let variant = GEMMA_RMS_NORM_GROUPED.select(&key)?;
        unsafe {
            (variant.kernel)(
                host_ptr(out.ptr),
                host_ptr(input.ptr),
                host_ptr(weight.ptr),
                rows,
                hidden,
                group_size,
                eps,
            )
        }
        Ok(LaunchInfo::with_variant(variant.name))
    }

    fn rms_norm_gated_with_act(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        gate: TensorRef<'_>,
        weight: TensorRef<'_>,
        eps: f32,
        act: GateActivation,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        self.rms_norm_gated_inner("rms_norm_gated_with_act", out, input, gate, weight, eps, act, lc)
    }
}

impl CpuKernels {
    fn rms_norm_gated_inner(
        &self,
        op: &'static str,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        gate: TensorRef<'_>,
        weight: TensorRef<'_>,
        eps: f32,
        act: GateActivation,
        _lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        let (rows, hidden) = validate_norm(op, self.device, &out, &input, &weight)?;
        // The gate may be a row-strided window (the `z` columns of a fused projection).
        check_operands_rows(
            op,
            self.device,
            &[
                Operand { desc: &input.desc, device: input.device },
                Operand { desc: &gate.desc, device: gate.device },
            ],
        )?;
        if gate.desc.shape != input.desc.shape {
            return Err(KernelError::ShapeMismatch {
                op,
                expected: format!("gate {:?}", &input.desc.shape.dims[..input.desc.shape.rank as usize]),
                actual: format!("{:?}", &gate.desc.shape.dims[..gate.desc.shape.rank as usize]),
            });
        }
        let key = RmsNormKey { dtype: input.desc.dtype };
        let variant = RMS_NORM_GATED.select(&key)?;
        // Rows are (token, head...) groups: the gate's outermost axis steps by its row
        // stride, everything inside is packed, so a row `r` sits at group `r / heads`.
        let heads = (rows / input.desc.shape.dims[0].max(1)).max(1);
        let gate_stride = gate.desc.row_stride().unwrap_or(heads * hidden);
        let use_sigmoid = matches!(act, GateActivation::Sigmoid);
        unsafe {
            (variant.kernel)(
                host_ptr(out.ptr),
                host_ptr(input.ptr),
                host_ptr(gate.ptr),
                host_ptr(weight.ptr),
                rows,
                hidden,
                heads,
                gate_stride,
                eps,
                use_sigmoid,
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

/// L2 reference variant: like [`rms_norm_scalar`] but with the **sum** of
/// squares (no mean), no weight, and a uniform post-scale. Same f32
/// accumulation and exact-aliasing contract.
unsafe fn l2_norm_scalar<E: Element>(y: *mut u8, x: *const u8, rows: usize, hidden: usize, eps: f32, scale: f32) {
    unsafe {
        let x = x as *const E;
        let y = y as *mut E;
        for r in 0..rows {
            let row_in = x.add(r * hidden);
            let row_out = y.add(r * hidden);
            let mut sum_sq = 0.0f32;
            for i in 0..hidden {
                let v = (*row_in.add(i)).to_f32();
                sum_sq += v * v;
            }
            let inv = scale / (sum_sq + eps).sqrt();
            for i in 0..hidden {
                *row_out.add(i) = E::from_f32((*row_in.add(i)).to_f32() * inv);
            }
        }
    }
}

/// Grouped Gemma-style reference variant: normalises each `group_size` slice of
/// every row independently with zero-centred `(1 + w)` gain in f32. Exact
/// aliasing (`y == x`) is safe because each group's sum-of-squares finishes
/// before that group's outputs are written.
unsafe fn gemma_rms_norm_grouped_scalar<E: Element>(
    y: *mut u8,
    x: *const u8,
    w: *const u8,
    rows: usize,
    hidden: usize,
    group_size: usize,
    eps: f32,
) {
    unsafe {
        let x = x as *const E;
        let w = w as *const E;
        let y = y as *mut E;
        let groups = hidden / group_size;
        for r in 0..rows {
            let row_in = x.add(r * hidden);
            let row_out = y.add(r * hidden);
            for g in 0..groups {
                let off = g * group_size;
                let mut sum_sq = 0.0f32;
                for d in 0..group_size {
                    let v = (*row_in.add(off + d)).to_f32();
                    sum_sq += v * v;
                }
                let inv_rms = 1.0 / (sum_sq / group_size as f32 + eps).sqrt();
                for d in 0..group_size {
                    let v = (*row_in.add(off + d)).to_f32()
                        * inv_rms
                        * (1.0 + (*w.add(off + d)).to_f32());
                    *row_out.add(off + d) = E::from_f32(v);
                }
            }
        }
    }
}

/// Gated reference variant: [`rms_norm_scalar`] times `silu(gate)` or
/// `sigmoid(gate)`, all in f32 with one rounding at the store. Exact aliasing
/// of `y` with `x` is safe because element `i` of `x` and `z` is read before
/// `y[i]` is written.
unsafe fn rms_norm_gated_scalar<E: Element>(
    y: *mut u8,
    x: *const u8,
    z: *const u8,
    w: *const u8,
    rows: usize,
    hidden: usize,
    heads: usize,
    gate_stride: usize,
    eps: f32,
    use_sigmoid: bool,
) {
    unsafe {
        let x = x as *const E;
        let z = z as *const E;
        let w = w as *const E;
        let y = y as *mut E;
        for r in 0..rows {
            let row_in = x.add(r * hidden);
            let row_gate = z.add((r / heads) * gate_stride + (r % heads) * hidden);
            let row_out = y.add(r * hidden);
            let mut sum_sq = 0.0f32;
            for i in 0..hidden {
                let v = (*row_in.add(i)).to_f32();
                sum_sq += v * v;
            }
            let inv_rms = 1.0 / (sum_sq / hidden as f32 + eps).sqrt();
            for i in 0..hidden {
                let g = (*row_gate.add(i)).to_f32();
                let sig = 1.0 / (1.0 + (-g).exp());
                let act = if use_sigmoid { sig } else { g * sig };
                let v = (*row_in.add(i)).to_f32() * inv_rms * (*w.add(i)).to_f32() * act;
                *row_out.add(i) = E::from_f32(v);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use hal_api::element::{bf16, f16};

    use super::*;

    fn select_name(dtype: DType) -> Result<&'static str> {
        RMS_NORM.select(&RmsNormKey { dtype }).map(|v| v.name)
    }

    #[test]
    fn dispatch_is_keyed_by_dtype() {
        assert_eq!(select_name(DType::F32).unwrap(), "scalar_f32");
        // Non-f32 dtypes go to their generic-scalar monomorphisation.
        assert_eq!(select_name(DType::F16).unwrap(), "scalar_f16");
        assert_eq!(select_name(DType::Bf16).unwrap(), "scalar_bf16");
        // Unsupported dtype: no candidate matches, uniform error.
        assert!(matches!(
            RMS_NORM.select(&RmsNormKey { dtype: DType::F64 }),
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

            let key = RmsNormKey { dtype: E::DTYPE };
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

            let key = RmsNormKey { dtype: E::DTYPE };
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

    /// Row inputs shared by the l2 / gated checks.
    fn sample_rows<E: Element>(rows: usize, hidden: usize, phase: f32) -> Vec<E> {
        (0..rows * hidden)
            .map(|i| E::from_f32((i as f32 * 0.7 + phase).sin() * 2.0))
            .collect()
    }

    fn check_l2_dtype<E: Element + std::fmt::Debug>(tol: f32) {
        const ROWS: usize = 3;
        let (eps, scale) = (1e-6, 0.25);
        for hidden in [1usize, 3, 4, 7, 8, 64, 100] {
            let x: Vec<E> = sample_rows(ROWS, hidden, 0.0);
            // Oracle in f64: sum of squares (not the mean), times `scale`.
            let expected: Vec<f64> = (0..ROWS)
                .flat_map(|r| {
                    let row = &x[r * hidden..(r + 1) * hidden];
                    let ss: f64 = row.iter().map(|v| (v.to_f32() as f64).powi(2)).sum();
                    let inv = scale as f64 / (ss + eps as f64).sqrt();
                    row.iter().map(move |v| v.to_f32() as f64 * inv).collect::<Vec<_>>()
                })
                .collect();

            let key = RmsNormKey { dtype: E::DTYPE };
            for v in L2_NORM.candidates.iter().filter(|v| (v.usable)(&key)) {
                // In place, exercising the exact-aliasing allowance.
                let mut got = x.clone();
                let p = got.as_mut_ptr() as *mut u8;
                unsafe { (v.kernel)(p, p, ROWS, hidden, eps, scale) };
                for (a, b) in got.iter().zip(&expected) {
                    let diff = (a.to_f32() as f64 - b).abs();
                    assert!(diff <= tol as f64, "l2 `{}` at hidden={hidden}: {a:?} vs {b}", v.name);
                }
            }
        }
    }

    #[test]
    fn l2_variants_agree_with_oracle_per_dtype() {
        check_l2_dtype::<f32>(1e-6);
        check_l2_dtype::<f16>(1e-3);
        check_l2_dtype::<bf16>(4e-3);
    }

    fn check_gated_dtype<E: Element + std::fmt::Debug>(tol: f32) {
        const ROWS: usize = 3;
        let eps = 1e-6;
        for hidden in [1usize, 3, 4, 7, 8, 64, 100] {
            let x: Vec<E> = sample_rows(ROWS, hidden, 0.0);
            let z: Vec<E> = sample_rows(ROWS, hidden, 1.3);
            let w: Vec<E> = (0..hidden).map(|i| E::from_f32(1.0 + i as f32 * 0.01)).collect();
            let expected: Vec<f64> = (0..ROWS)
                .flat_map(|r| {
                    let (row, gate) = (&x[r * hidden..(r + 1) * hidden], &z[r * hidden..(r + 1) * hidden]);
                    let ms: f64 = row.iter().map(|v| (v.to_f32() as f64).powi(2)).sum::<f64>() / hidden as f64;
                    let inv = 1.0 / (ms + eps as f64).sqrt();
                    (0..hidden)
                        .map(|i| {
                            let g = gate[i].to_f32() as f64;
                            row[i].to_f32() as f64 * inv * w[i].to_f32() as f64 * g / (1.0 + (-g).exp())
                        })
                        .collect::<Vec<_>>()
                })
                .collect();

            let key = RmsNormKey { dtype: E::DTYPE };
            for v in RMS_NORM_GATED.candidates.iter().filter(|v| (v.usable)(&key)) {
                let mut got = vec![E::from_f32(0.0); ROWS * hidden];
                unsafe {
                    (v.kernel)(
                        got.as_mut_ptr() as *mut u8,
                        x.as_ptr() as *const u8,
                        z.as_ptr() as *const u8,
                        w.as_ptr() as *const u8,
                        ROWS,
                        hidden,
                        1,
                        hidden,
                        eps,
                        false,
                    );
                }
                for (a, b) in got.iter().zip(&expected) {
                    let diff = (a.to_f32() as f64 - b).abs();
                    assert!(diff <= tol as f64, "gated `{}` at hidden={hidden}: {a:?} vs {b}", v.name);
                }
            }
        }
    }

    #[test]
    fn gated_variants_agree_with_oracle_per_dtype() {
        check_gated_dtype::<f32>(1e-5);
        check_gated_dtype::<f16>(1e-2);
        check_gated_dtype::<bf16>(4e-2);
    }
}
