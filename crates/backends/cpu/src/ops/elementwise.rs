//! `Elementwise` group: dtype-generic reference `add`, `sigmoid_and_mul` and
//! `silu_and_mul`.
//!
//! Same two mechanisms as [`norm`](super::norm): [`add_scalar`] is written
//! once, generic over [`Element`], accumulating in f32 per the op contract;
//! dispatch is a pure table lookup on the element type (`add` is a plain
//! element map, so the innermost extent is irrelevant to selection). Adding a
//! dtype is one `scalar_variant::<T>()` line.
//!
//! The single scalar variant per dtype is the semantics oracle for the fast
//! backends: f32 accumulation, storage-dtype rounding only at the final store,
//! exact aliasing (`out == a` or `out == b`) allowed by the contract.

use hal_api::dtype::DType;
use hal_api::element::Element;
use hal_api::error::{KernelError, Result};
use hal_api::ops::elementwise::ElementwiseOps;
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::{TensorMut, TensorRef};
use hal_api::variant::{Variant, VariantSet};

use super::{check_operands, host_ptr, CpuKernels, Operand};
use crate::stream::submit;

/// Selection key: element type only. `add` is a pure element-wise map, so the
/// element count never changes which variant is correct.
struct AddKey {
    dtype: DType,
}

/// Type-erased signature shared by every `add` variant. Byte-typed pointers;
/// the variant casts to its element type (guaranteed by its `usable`
/// predicate). Operands are pre-validated and honour the aliasing rules of the
/// public entry point.
type AddFn = unsafe fn(y: *mut u8, a: *const u8, b: *const u8, n: usize);

/// Registration point: one generic-scalar monomorphisation per supported dtype.
static ADD: VariantSet<AddKey, AddFn> = VariantSet {
    op: "add",
    candidates: &[
        scalar_variant::<f32>("scalar_f32"),
        scalar_variant::<hal_api::element::f16>("scalar_f16"),
        scalar_variant::<hal_api::element::bf16>("scalar_bf16"),
    ],
};

/// One generic-scalar registration for element type `E`.
const fn scalar_variant<E: Element>(name: &'static str) -> Variant<AddKey, AddFn> {
    fn usable<E: Element>(k: &AddKey) -> bool {
        k.dtype == E::DTYPE
    }
    Variant {
        name,
        usable: usable::<E>,
        kernel: add_scalar::<E>,
    }
}

/// Type-erased signature shared by every `sigmoid_and_mul` variant. Byte-typed
/// pointers cast to the element type; `out = sigmoid(gate) * x` element-wise.
type SigmoidMulFn = unsafe fn(out: *mut u8, gate: *const u8, x: *const u8, n: usize);

/// Registration point for `sigmoid_and_mul`: one monomorphisation per dtype.
static SIGMOID_AND_MUL: VariantSet<AddKey, SigmoidMulFn> = VariantSet {
    op: "sigmoid_and_mul",
    candidates: &[
        sigmoid_mul_variant::<f32>("scalar_f32"),
        sigmoid_mul_variant::<hal_api::element::f16>("scalar_f16"),
        sigmoid_mul_variant::<hal_api::element::bf16>("scalar_bf16"),
    ],
};

/// One generic-scalar `sigmoid_and_mul` registration for element type `E`.
const fn sigmoid_mul_variant<E: Element>(name: &'static str) -> Variant<AddKey, SigmoidMulFn> {
    fn usable<E: Element>(k: &AddKey) -> bool {
        k.dtype == E::DTYPE
    }
    Variant {
        name,
        usable: usable::<E>,
        kernel: sigmoid_mul_scalar::<E>,
    }
}

/// Type-erased signature shared by every `silu_and_mul` variant: `x` is
/// `[rows, 2d]`, `out` is `[rows, d]`.
type SiluMulFn = unsafe fn(out: *mut u8, x: *const u8, rows: usize, d: usize);

/// Registration point for `silu_and_mul`: one monomorphisation per dtype.
static SILU_AND_MUL: VariantSet<AddKey, SiluMulFn> = VariantSet {
    op: "silu_and_mul",
    candidates: &[
        silu_mul_variant::<f32>("scalar_f32"),
        silu_mul_variant::<hal_api::element::f16>("scalar_f16"),
        silu_mul_variant::<hal_api::element::bf16>("scalar_bf16"),
    ],
};

/// One generic-scalar `silu_and_mul` registration for element type `E`.
const fn silu_mul_variant<E: Element>(name: &'static str) -> Variant<AddKey, SiluMulFn> {
    fn usable<E: Element>(k: &AddKey) -> bool {
        k.dtype == E::DTYPE
    }
    Variant {
        name,
        usable: usable::<E>,
        kernel: silu_mul_scalar::<E>,
    }
}

/// Validates the `silu_and_mul` shapes and returns `(rows, d)`: `x` is
/// `[.., 2d]`, `out` the same leading dims with a last extent of `d`.
pub(crate) fn silu_mul_dims(op: &'static str, out: &TensorMut<'_>, x: &TensorRef<'_>) -> Result<(usize, usize)> {
    let xd = &x.desc.shape.dims[..x.desc.shape.rank as usize];
    let od = &out.desc.shape.dims[..out.desc.shape.rank as usize];
    let ok = !xd.is_empty()
        && xd.len() == od.len()
        && xd[..xd.len() - 1] == od[..od.len() - 1]
        && xd[xd.len() - 1] == 2 * od[od.len() - 1];
    if !ok {
        return Err(KernelError::ShapeMismatch {
            op,
            expected: format!("out = x[.., 2d] -> [.., d], x {xd:?}"),
            actual: format!("{od:?}"),
        });
    }
    let d = od[od.len() - 1];
    Ok((od[..od.len() - 1].iter().product(), d))
}

impl ElementwiseOps for CpuKernels {
    fn add(
        &self,
        out: TensorMut<'_>,
        a: TensorRef<'_>,
        b: TensorRef<'_>,
        lc: &LaunchCtx<'_>, // inline execution (or recorded): no workspace needed
    ) -> Result<LaunchInfo> {
        const OP: &str = "add";

        check_operands(
            OP,
            self.device,
            &[
                Operand { desc: &out.desc, device: out.device },
                Operand { desc: &a.desc, device: a.device },
                Operand { desc: &b.desc, device: b.device },
            ],
        )?;
        if a.desc.shape != b.desc.shape || out.desc.shape != a.desc.shape {
            return Err(KernelError::ShapeMismatch {
                op: OP,
                expected: format!("{:?}", &a.desc.shape.dims[..a.desc.shape.rank as usize]),
                actual: format!("{:?}", &b.desc.shape.dims[..b.desc.shape.rank as usize]),
            });
        }
        let n: usize = out.desc.shape.dims[..out.desc.shape.rank as usize]
            .iter()
            .product();

        let key = AddKey { dtype: out.desc.dtype };
        let variant = ADD.select(&key)?;
        let (kernel, y, a, b) = (variant.kernel, out.ptr, a.ptr, b.ptr);
        submit(lc, move || unsafe { kernel(host_ptr(y), host_ptr(a), host_ptr(b), n) });
        Ok(LaunchInfo::with_variant(variant.name))
    }

    fn sigmoid_and_mul(
        &self,
        out: TensorMut<'_>,
        gate: TensorRef<'_>,
        x: TensorRef<'_>,
        lc: &LaunchCtx<'_>, // inline execution (or recorded): no workspace needed
    ) -> Result<LaunchInfo> {
        const OP: &str = "sigmoid_and_mul";

        check_operands(
            OP,
            self.device,
            &[
                Operand { desc: &out.desc, device: out.device },
                Operand { desc: &gate.desc, device: gate.device },
                Operand { desc: &x.desc, device: x.device },
            ],
        )?;
        if gate.desc.shape != x.desc.shape || out.desc.shape != gate.desc.shape {
            return Err(KernelError::ShapeMismatch {
                op: OP,
                expected: format!("{:?}", &gate.desc.shape.dims[..gate.desc.shape.rank as usize]),
                actual: format!("{:?}", &x.desc.shape.dims[..x.desc.shape.rank as usize]),
            });
        }
        let n: usize = out.desc.shape.dims[..out.desc.shape.rank as usize]
            .iter()
            .product();

        let key = AddKey { dtype: out.desc.dtype };
        let variant = SIGMOID_AND_MUL.select(&key)?;
        let (kernel, y, gate, x) = (variant.kernel, out.ptr, gate.ptr, x.ptr);
        submit(lc, move || unsafe { kernel(host_ptr(y), host_ptr(gate), host_ptr(x), n) });
        Ok(LaunchInfo::with_variant(variant.name))
    }

    fn silu_and_mul(
        &self,
        out: TensorMut<'_>,
        x: TensorRef<'_>,
        _lc: &LaunchCtx<'_>, // inline execution: stream ordering is trivial, no workspace needed
    ) -> Result<LaunchInfo> {
        const OP: &str = "silu_and_mul";

        check_operands(
            OP,
            self.device,
            &[
                Operand { desc: &out.desc, device: out.device },
                Operand { desc: &x.desc, device: x.device },
            ],
        )?;
        let (rows, d) = silu_mul_dims(OP, &out, &x)?;
        let key = AddKey { dtype: out.desc.dtype };
        let variant = SILU_AND_MUL.select(&key)?;
        unsafe { (variant.kernel)(host_ptr(out.ptr), host_ptr(x.ptr), rows, d) }
        Ok(LaunchInfo::with_variant(variant.name))
    }
}

// ── variants ────────────────────────────────────────────────────────────────

/// Reference variant, written once for every [`Element`]: widen both operands
/// to f32, add, round to storage dtype at the store. The semantics oracle.
///
/// Exact aliasing (`y == a` or `y == b`) is allowed by the contract; element
/// `i` is read before it is written, so the in-place residual form is safe.
unsafe fn add_scalar<E: Element>(y: *mut u8, a: *const u8, b: *const u8, n: usize) {
    unsafe {
        let a = a as *const E;
        let b = b as *const E;
        let y = y as *mut E;
        for i in 0..n {
            let v = (*a.add(i)).to_f32() + (*b.add(i)).to_f32(); // f32 accumulation per the op contract
            *y.add(i) = E::from_f32(v);
        }
    }
}

/// Reference variant, written once for every [`Element`]: widen `gate` and `x`
/// to f32, form `sigmoid(gate) * x`, round to storage dtype at the store. The
/// semantics oracle.
///
/// Exact aliasing (`out == gate` or `out == x`) is allowed by the contract:
/// element `i` is read before it is written, so the in-place gating form is
/// safe.
unsafe fn sigmoid_mul_scalar<E: Element>(out: *mut u8, gate: *const u8, x: *const u8, n: usize) {
    unsafe {
        let gate = gate as *const E;
        let x = x as *const E;
        let out = out as *mut E;
        for i in 0..n {
            let g = (*gate.add(i)).to_f32();
            let sig = 1.0 / (1.0 + (-g).exp()); // f32 sigmoid per the op contract
            let v = sig * (*x.add(i)).to_f32();
            *out.add(i) = E::from_f32(v);
        }
    }
}

/// Reference variant, written once for every [`Element`]: widen the gate and
/// up halves of each row to f32, form `silu(gate) * up`, round to storage
/// dtype at the store. The semantics oracle.
unsafe fn silu_mul_scalar<E: Element>(out: *mut u8, x: *const u8, rows: usize, d: usize) {
    unsafe {
        let x = x as *const E;
        let out = out as *mut E;
        for r in 0..rows {
            for j in 0..d {
                let g = (*x.add(r * 2 * d + j)).to_f32();
                let u = (*x.add(r * 2 * d + d + j)).to_f32();
                let silu = g / (1.0 + (-g).exp()); // f32 silu per the op contract
                *out.add(r * d + j) = E::from_f32(silu * u);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use hal_api::element::{bf16, f16};

    use super::*;

    fn select_name(dtype: DType) -> Result<&'static str> {
        ADD.select(&AddKey { dtype }).map(|v| v.name)
    }

    #[test]
    fn dispatch_is_keyed_by_dtype() {
        assert_eq!(select_name(DType::F32).unwrap(), "scalar_f32");
        assert_eq!(select_name(DType::F16).unwrap(), "scalar_f16");
        assert_eq!(select_name(DType::Bf16).unwrap(), "scalar_bf16");
        // Unsupported dtype: no candidate matches, uniform error.
        assert!(matches!(
            ADD.select(&AddKey { dtype: DType::F64 }),
            Err(KernelError::UnsupportedConfig { .. })
        ));
    }

    /// Plain-Rust reference: widen to f32, add, round to storage dtype.
    fn reference<E: Element>(a: &[E], b: &[E]) -> Vec<E> {
        a.iter()
            .zip(b)
            .map(|(x, y)| E::from_f32(x.to_f32() + y.to_f32()))
            .collect()
    }

    /// Every registered variant usable for `E` must match the reference
    /// bit-for-bit (same operations, same order).
    fn check_dtype<E: Element + PartialEq + std::fmt::Debug>() {
        for n in [1usize, 3, 4, 7, 8, 64, 100] {
            let a: Vec<E> = (0..n).map(|i| E::from_f32((i as f32 * 0.7).sin() * 2.0)).collect();
            let b: Vec<E> = (0..n).map(|i| E::from_f32((i as f32 * 0.3).cos() * 1.5)).collect();
            let expected = reference::<E>(&a, &b);

            let key = AddKey { dtype: E::DTYPE };
            for v in ADD.candidates.iter().filter(|v| (v.usable)(&key)) {
                let mut got = vec![E::from_f32(0.0); n];
                unsafe {
                    (v.kernel)(
                        got.as_mut_ptr() as *mut u8,
                        a.as_ptr() as *const u8,
                        b.as_ptr() as *const u8,
                        n,
                    );
                }
                assert_eq!(got, expected, "variant `{}` deviates from {:?} oracle at n={n}", v.name, E::DTYPE);
            }
        }
    }

    #[test]
    fn variants_agree_with_oracle_per_dtype() {
        check_dtype::<f32>();
        check_dtype::<f16>();
        check_dtype::<bf16>();
    }

    /// Exact aliasing (`out == a`): the in-place residual form `a = a + b`.
    #[test]
    fn in_place_residual_is_correct() {
        const N: usize = 32;
        let mut a: Vec<f32> = (0..N).map(|i| i as f32 * 0.5).collect();
        let b: Vec<f32> = (0..N).map(|i| -(i as f32)).collect();
        let expected: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
        unsafe {
            add_scalar::<f32>(
                a.as_mut_ptr() as *mut u8,
                a.as_ptr() as *const u8,
                b.as_ptr() as *const u8,
                N,
            );
        }
        assert_eq!(a, expected);
    }

    // ── sigmoid_and_mul ──────────────────────────────────────────────────────

    fn sigmoid_mul_select_name(dtype: DType) -> Result<&'static str> {
        SIGMOID_AND_MUL.select(&AddKey { dtype }).map(|v| v.name)
    }

    #[test]
    fn sigmoid_mul_dispatch_is_keyed_by_dtype() {
        assert_eq!(sigmoid_mul_select_name(DType::F32).unwrap(), "scalar_f32");
        assert_eq!(sigmoid_mul_select_name(DType::F16).unwrap(), "scalar_f16");
        assert_eq!(sigmoid_mul_select_name(DType::Bf16).unwrap(), "scalar_bf16");
        assert!(matches!(
            SIGMOID_AND_MUL.select(&AddKey { dtype: DType::F64 }),
            Err(KernelError::UnsupportedConfig { .. })
        ));
    }

    /// Plain-Rust reference: widen to f32, `sigmoid(gate) * x`, round to storage.
    fn sigmoid_mul_reference<E: Element>(gate: &[E], x: &[E]) -> Vec<E> {
        gate.iter()
            .zip(x)
            .map(|(g, v)| {
                let s = 1.0 / (1.0 + (-g.to_f32()).exp());
                E::from_f32(s * v.to_f32())
            })
            .collect()
    }

    /// Every registered `sigmoid_and_mul` variant usable for `E` must match the
    /// reference bit-for-bit (same operations, same order).
    fn check_sigmoid_mul_dtype<E: Element + PartialEq + std::fmt::Debug>() {
        for n in [1usize, 3, 4, 7, 8, 64, 100] {
            let gate: Vec<E> = (0..n).map(|i| E::from_f32((i as f32 * 0.7).sin() * 3.0)).collect();
            let x: Vec<E> = (0..n).map(|i| E::from_f32((i as f32 * 0.3).cos() * 1.5)).collect();
            let expected = sigmoid_mul_reference::<E>(&gate, &x);

            let key = AddKey { dtype: E::DTYPE };
            for v in SIGMOID_AND_MUL.candidates.iter().filter(|v| (v.usable)(&key)) {
                let mut got = vec![E::from_f32(0.0); n];
                unsafe {
                    (v.kernel)(
                        got.as_mut_ptr() as *mut u8,
                        gate.as_ptr() as *const u8,
                        x.as_ptr() as *const u8,
                        n,
                    );
                }
                assert_eq!(got, expected, "variant `{}` deviates from {:?} oracle at n={n}", v.name, E::DTYPE);
            }
        }
    }

    #[test]
    fn sigmoid_mul_variants_agree_with_oracle_per_dtype() {
        check_sigmoid_mul_dtype::<f32>();
        check_sigmoid_mul_dtype::<f16>();
        check_sigmoid_mul_dtype::<bf16>();
    }

    /// Exact aliasing (`out == x`): gating an attention output in place.
    #[test]
    fn sigmoid_mul_in_place_matches_out_of_place() {
        const N: usize = 40;
        let gate: Vec<f32> = (0..N).map(|i| i as f32 * 0.21 - 4.0).collect();
        let mut x: Vec<f32> = (0..N).map(|i| (i as f32 * 0.13).sin()).collect();
        let expected = sigmoid_mul_reference::<f32>(&gate, &x);
        unsafe {
            sigmoid_mul_scalar::<f32>(
                x.as_mut_ptr() as *mut u8,
                gate.as_ptr() as *const u8,
                x.as_ptr() as *const u8,
                N,
            );
        }
        assert_eq!(x, expected);
    }

    // ── silu_and_mul ─────────────────────────────────────────────────────────

    #[test]
    fn silu_mul_dispatch_is_keyed_by_dtype() {
        let name = |dtype| SILU_AND_MUL.select(&AddKey { dtype }).map(|v| v.name);
        assert_eq!(name(DType::F32).unwrap(), "scalar_f32");
        assert_eq!(name(DType::F16).unwrap(), "scalar_f16");
        assert_eq!(name(DType::Bf16).unwrap(), "scalar_bf16");
        assert!(matches!(name(DType::F64), Err(KernelError::UnsupportedConfig { .. })));
    }

    /// Every registered `silu_and_mul` variant matches a plain-Rust reference
    /// that reads the gate from the first half of each row and up from the
    /// second.
    fn check_silu_mul_dtype<E: Element + PartialEq + std::fmt::Debug>() {
        for (rows, d) in [(1usize, 1usize), (3, 4), (2, 7), (5, 64)] {
            let x: Vec<E> = (0..rows * 2 * d).map(|i| E::from_f32((i as f32 * 0.37).sin() * 4.0)).collect();
            let expected: Vec<E> = (0..rows * d)
                .map(|i| {
                    let (r, j) = (i / d, i % d);
                    let g = x[r * 2 * d + j].to_f32();
                    let u = x[r * 2 * d + d + j].to_f32();
                    E::from_f32(g / (1.0 + (-g).exp()) * u)
                })
                .collect();
            let key = AddKey { dtype: E::DTYPE };
            for v in SILU_AND_MUL.candidates.iter().filter(|v| (v.usable)(&key)) {
                let mut got = vec![E::from_f32(0.0); rows * d];
                unsafe { (v.kernel)(got.as_mut_ptr() as *mut u8, x.as_ptr() as *const u8, rows, d) }
                assert_eq!(got, expected, "variant `{}` deviates at rows={rows} d={d}", v.name);
            }
        }
    }

    #[test]
    fn silu_mul_variants_agree_with_oracle_per_dtype() {
        check_silu_mul_dtype::<f32>();
        check_silu_mul_dtype::<f16>();
        check_silu_mul_dtype::<bf16>();
    }
}
