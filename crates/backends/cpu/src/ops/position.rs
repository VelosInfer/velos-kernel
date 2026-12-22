//! `Position` group: dtype-generic reference RoPE.
//!
//! The CPU backend is the semantics oracle for rotary embeddings. One
//! generic-scalar monomorphisation per supported dtype ([`Element`],
//! f32 math per the op contract), dispatched by a pure `dtype` table lookup
//! ([`VariantSet`]). An unsupported dtype matches no candidate and surfaces as
//! `UnsupportedConfig`. Every variant is held to the plain-Rust reference in the
//! unit tests below; the CUDA `rope` (FlashInfer `BatchQKApplyRotaryPosIds`) is
//! cross-checked against this backend in `tests/rope.rs`.

use hal_api::device::DeviceId;
use hal_api::dtype::DType;
use hal_api::element::Element;
use hal_api::error::{KernelError, Result};
use hal_api::ops::position::{PositionOps, RopeParams};
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::{TensorMut, TensorRef};
use hal_api::variant::{Variant, VariantSet};

use super::{check_operands, host_ptr, CpuKernels, Operand};

/// Selection key: element type.
struct RopeKey {
    dtype: DType,
}

/// Type-erased signature shared by every `rope` variant. Pointers are
/// byte-typed; the variant casts to its element type (guaranteed by its
/// `usable` predicate matching the key's dtype). `pos_ids` is always `i32`.
/// Q and K are laid out `[num_tokens, num_heads, head_dim]`, contiguous.
type RopeFn = unsafe fn(
    q_out: *mut u8,
    k_out: *mut u8,
    q: *const u8,
    k: *const u8,
    pos_ids: *const i32,
    num_tokens: usize,
    num_qo_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f32,
    rope_scale: f32,
    interleave: bool,
);

/// Registration point: one generic-scalar monomorphisation per supported dtype.
static ROPE: VariantSet<RopeKey, RopeFn> = VariantSet {
    op: "rope",
    candidates: &[
        scalar_variant::<f32>("scalar_f32"),
        scalar_variant::<hal_api::element::f16>("scalar_f16"),
        scalar_variant::<hal_api::element::bf16>("scalar_bf16"),
    ],
};

/// One generic-scalar registration for element type `E`.
const fn scalar_variant<E: Element>(name: &'static str) -> Variant<RopeKey, RopeFn> {
    fn usable<E: Element>(k: &RopeKey) -> bool {
        k.dtype == E::DTYPE
    }
    Variant {
        name,
        usable: usable::<E>,
        kernel: rope_scalar::<E>,
    }
}

type RopeSingleFn = unsafe fn(
    out: *mut u8,
    input: *const u8,
    pos_ids: *const i32,
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f32,
    rope_scale: f32,
    interleave: bool,
);

static ROPE_SINGLE: VariantSet<RopeKey, RopeSingleFn> = VariantSet {
    op: "rope_single",
    candidates: &[
        single_variant::<f32>("scalar_f32"),
        single_variant::<hal_api::element::f16>("scalar_f16"),
        single_variant::<hal_api::element::bf16>("scalar_bf16"),
    ],
};

const fn single_variant<E: Element>(name: &'static str) -> Variant<RopeKey, RopeSingleFn> {
    fn usable<E: Element>(k: &RopeKey) -> bool {
        k.dtype == E::DTYPE
    }
    Variant {
        name,
        usable: usable::<E>,
        kernel: rope_single_scalar::<E>,
    }
}

/// Shared operand validation. Returns `(num_tokens, num_qo_heads, num_kv_heads,
/// head_dim)` on success. Q/K/their outputs share one float dtype, are
/// contiguous rank-3 `[tokens, heads, head_dim]`, and live on `device`;
/// `pos_ids` is the sole non-float operand (`i32`, `[tokens]`), checked apart
/// from the shared-dtype rule the others obey.
fn validate_rope(
    op: &'static str,
    device: DeviceId,
    q_out: &TensorMut<'_>,
    k_out: &TensorMut<'_>,
    q: &TensorRef<'_>,
    k: &TensorRef<'_>,
    pos_ids: &TensorRef<'_>,
    params: &RopeParams,
) -> Result<(usize, usize, usize, usize)> {
    check_operands(
        op,
        device,
        &[
            Operand { desc: &q.desc, device: q.device },
            Operand { desc: &q_out.desc, device: q_out.device },
            Operand { desc: &k.desc, device: k.device },
            Operand { desc: &k_out.desc, device: k_out.device },
        ],
    )?;
    if q.desc.shape.rank != 3 || k.desc.shape.rank != 3 {
        return Err(KernelError::ShapeMismatch {
            op,
            expected: "q/k rank 3 [tokens, heads, head_dim]".into(),
            actual: format!("q rank {}, k rank {}", q.desc.shape.rank, k.desc.shape.rank),
        });
    }
    let num_tokens = q.desc.shape.dims[0];
    let num_qo_heads = q.desc.shape.dims[1];
    let head_dim = q.desc.shape.dims[2];
    let num_kv_heads = k.desc.shape.dims[1];
    if k.desc.shape.dims[0] != num_tokens || k.desc.shape.dims[2] != head_dim {
        return Err(KernelError::ShapeMismatch {
            op,
            expected: format!("k [{num_tokens}, num_kv_heads, {head_dim}]"),
            actual: format!("{:?}", &k.desc.shape.dims[..3]),
        });
    }
    if q_out.desc.shape != q.desc.shape || k_out.desc.shape != k.desc.shape {
        return Err(KernelError::ShapeMismatch {
            op,
            expected: "q_out == q, k_out == k".into(),
            actual: format!(
                "q_out {:?}, k_out {:?}",
                &q_out.desc.shape.dims[..q_out.desc.shape.rank as usize],
                &k_out.desc.shape.dims[..k_out.desc.shape.rank as usize],
            ),
        });
    }
    if pos_ids.device != device {
        return Err(KernelError::DeviceMismatch { op, expected: device, actual: pos_ids.device });
    }
    if pos_ids.desc.dtype != DType::I32 {
        return Err(KernelError::InvalidArgument {
            op,
            detail: format!("pos_ids must be i32, got {:?}", pos_ids.desc.dtype),
        });
    }
    if pos_ids.desc.shape.rank != 1 || pos_ids.desc.shape.dims[0] != num_tokens {
        return Err(KernelError::ShapeMismatch {
            op,
            expected: format!("pos_ids [{num_tokens}]"),
            actual: format!("{:?}", &pos_ids.desc.shape.dims[..pos_ids.desc.shape.rank as usize]),
        });
    }
    if params.rotary_dim % 2 != 0 || params.rotary_dim > head_dim {
        return Err(KernelError::InvalidArgument {
            op,
            detail: format!(
                "rotary_dim must be even and <= head_dim ({head_dim}), got {}",
                params.rotary_dim
            ),
        });
    }
    Ok((num_tokens, num_qo_heads, num_kv_heads, head_dim))
}

impl PositionOps for CpuKernels {
    fn rope(
        &self,
        q_out: TensorMut<'_>,
        k_out: TensorMut<'_>,
        q: TensorRef<'_>,
        k: TensorRef<'_>,
        pos_ids: TensorRef<'_>,
        params: RopeParams,
        _lc: &LaunchCtx<'_>, // inline execution: no stream ordering, no workspace
    ) -> Result<LaunchInfo> {
        const OP: &str = "rope";

        let (num_tokens, num_qo_heads, num_kv_heads, head_dim) =
            validate_rope(OP, self.device, &q_out, &k_out, &q, &k, &pos_ids, &params)?;
        let key = RopeKey { dtype: q.desc.dtype };
        let variant = ROPE.select(&key)?;
        unsafe {
            (variant.kernel)(
                host_ptr(q_out.ptr),
                host_ptr(k_out.ptr),
                host_ptr(q.ptr),
                host_ptr(k.ptr),
                host_ptr(pos_ids.ptr) as *const i32,
                num_tokens,
                num_qo_heads,
                num_kv_heads,
                head_dim,
                params.rotary_dim,
                params.rope_theta,
                params.rope_scale,
                params.interleave,
            )
        }
        Ok(LaunchInfo::with_variant(variant.name))
    }

    fn rope_single(
        &self,
        out: TensorMut<'_>,
        input: TensorRef<'_>,
        pos_ids: TensorRef<'_>,
        params: RopeParams,
        _lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "rope_single";

        check_operands(
            OP,
            self.device,
            &[
                Operand { desc: &input.desc, device: input.device },
                Operand { desc: &out.desc, device: out.device },
            ],
        )?;
        if input.desc.shape.rank != 3 {
            return Err(KernelError::ShapeMismatch {
                op: OP,
                expected: "input rank 3 [tokens, heads, head_dim]".into(),
                actual: format!("input rank {}", input.desc.shape.rank),
            });
        }
        if out.desc.shape != input.desc.shape {
            return Err(KernelError::ShapeMismatch {
                op: OP,
                expected: format!("out {:?}", &input.desc.shape.dims[..3]),
                actual: format!("{:?}", &out.desc.shape.dims[..out.desc.shape.rank as usize]),
            });
        }
        let num_tokens = input.desc.shape.dims[0];
        let num_heads = input.desc.shape.dims[1];
        let head_dim = input.desc.shape.dims[2];
        if pos_ids.device != self.device {
            return Err(KernelError::DeviceMismatch {
                op: OP,
                expected: self.device,
                actual: pos_ids.device,
            });
        }
        if pos_ids.desc.layout != hal_api::shape::Layout::Contiguous {
            return Err(KernelError::UnsupportedConfig {
                op: OP,
                detail: "rope_single requires contiguous pos_ids".into(),
            });
        }
        if pos_ids.desc.dtype != DType::I32 {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!("pos_ids must be i32, got {:?}", pos_ids.desc.dtype),
            });
        }
        if pos_ids.desc.shape.rank != 1 || pos_ids.desc.shape.dims[0] != num_tokens {
            return Err(KernelError::ShapeMismatch {
                op: OP,
                expected: format!("pos_ids [{num_tokens}]"),
                actual: format!("{:?}", &pos_ids.desc.shape.dims[..pos_ids.desc.shape.rank as usize]),
            });
        }
        if params.rotary_dim % 2 != 0 || params.rotary_dim > head_dim {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!(
                    "rotary_dim must be even and <= head_dim ({head_dim}), got {}",
                    params.rotary_dim
                ),
            });
        }
        if !params.rope_scale.is_finite() || params.rope_scale == 0.0 {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!("rope_scale must be finite and non-zero, got {}", params.rope_scale),
            });
        }
        let key = RopeKey { dtype: input.desc.dtype };
        let variant = ROPE_SINGLE.select(&key)?;
        unsafe {
            (variant.kernel)(
                host_ptr(out.ptr),
                host_ptr(input.ptr),
                host_ptr(pos_ids.ptr) as *const i32,
                num_tokens,
                num_heads,
                head_dim,
                params.rotary_dim,
                params.rope_theta,
                params.rope_scale,
                params.interleave,
            )
        }
        Ok(LaunchInfo::with_variant(variant.name))
    }
}

// ── variants ────────────────────────────────────────────────────────────────

/// Rotates the first `rotary_dim` lanes of one head vector by the RoPE angles
/// for absolute position `pos` (already scaled by `1/rope_scale`), copying the
/// `[rotary_dim..head_dim]` tail through. f32 trig and rotation regardless of
/// storage dtype, per the op contract. Safe under exact aliasing (`out == inp`):
/// each rotated pair is read fully before either lane is written.
pub(crate) unsafe fn rope_head<E: Element>(
    out: *mut E,
    inp: *const E,
    pos: f32,
    head_dim: usize,
    rotary_dim: usize,
    theta: f32,
    interleave: bool,
) {
    unsafe {
        let half = rotary_dim / 2;
        for j in 0..half {
            // inv_freq[j] = theta^(-2j / rotary_dim); angle = pos * inv_freq[j].
            let inv_freq = theta.powf(-2.0 * j as f32 / rotary_dim as f32);
            let (sin, cos) = (pos * inv_freq).sin_cos();
            // NeoX pairs lane j with j+half; interleaved pairs 2j with 2j+1.
            let (i0, i1) = if interleave { (2 * j, 2 * j + 1) } else { (j, j + half) };
            let x0 = (*inp.add(i0)).to_f32();
            let x1 = (*inp.add(i1)).to_f32();
            *out.add(i0) = E::from_f32(x0 * cos - x1 * sin);
            *out.add(i1) = E::from_f32(x1 * cos + x0 * sin);
        }
        // Untouched tail (partial rotary): a no-op store when out aliases inp.
        for i in rotary_dim..head_dim {
            *out.add(i) = *inp.add(i);
        }
    }
}

/// Reference RoPE, written once for every [`Element`]: rotate every Q and K head
/// of every token by its position's angles. The semantics oracle the CUDA
/// variant is compared against.
#[allow(clippy::too_many_arguments)]
unsafe fn rope_scalar<E: Element>(
    q_out: *mut u8,
    k_out: *mut u8,
    q: *const u8,
    k: *const u8,
    pos_ids: *const i32,
    num_tokens: usize,
    num_qo_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f32,
    rope_scale: f32,
    interleave: bool,
) {
    unsafe {
        let q = q as *const E;
        let k = k as *const E;
        let q_out = q_out as *mut E;
        let k_out = k_out as *mut E;
        let inv_scale = 1.0 / rope_scale;
        for t in 0..num_tokens {
            let pos = (*pos_ids.add(t)) as f32 * inv_scale;
            let q_base = t * num_qo_heads * head_dim;
            for h in 0..num_qo_heads {
                let off = q_base + h * head_dim;
                rope_head::<E>(q_out.add(off), q.add(off), pos, head_dim, rotary_dim, rope_theta, interleave);
            }
            let k_base = t * num_kv_heads * head_dim;
            for h in 0..num_kv_heads {
                let off = k_base + h * head_dim;
                rope_head::<E>(k_out.add(off), k.add(off), pos, head_dim, rotary_dim, rope_theta, interleave);
            }
        }
    }
}

unsafe fn rope_single_scalar<E: Element>(
    out: *mut u8,
    input: *const u8,
    pos_ids: *const i32,
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f32,
    rope_scale: f32,
    interleave: bool,
) {
    unsafe {
        let input = input as *const E;
        let out = out as *mut E;
        let inv_scale = 1.0 / rope_scale;
        for t in 0..num_tokens {
            let pos = (*pos_ids.add(t)) as f32 * inv_scale;
            let base = t * num_heads * head_dim;
            for h in 0..num_heads {
                let off = base + h * head_dim;
                rope_head::<E>(out.add(off), input.add(off), pos, head_dim, rotary_dim, rope_theta, interleave);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use hal_api::element::{bf16, f16};

    use super::*;

    fn select_name(dtype: DType) -> Result<&'static str> {
        ROPE.select(&RopeKey { dtype }).map(|v| v.name)
    }

    #[test]
    fn dispatch_is_keyed_by_dtype() {
        assert_eq!(select_name(DType::F32).unwrap(), "scalar_f32");
        assert_eq!(select_name(DType::F16).unwrap(), "scalar_f16");
        assert_eq!(select_name(DType::Bf16).unwrap(), "scalar_bf16");
        // Unsupported dtype: no candidate matches, uniform error.
        assert!(matches!(
            ROPE.select(&RopeKey { dtype: DType::F64 }),
            Err(KernelError::UnsupportedConfig { .. })
        ));
    }

    /// Plain-Rust reference doing exactly the contract's arithmetic: widen to
    /// f32, rotate in f32, round to storage dtype at the store. One head vector.
    fn ref_head<E: Element>(inp: &[E], pos: f32, rotary_dim: usize, theta: f32, interleave: bool) -> Vec<E> {
        let head_dim = inp.len();
        let mut out = vec![E::from_f32(0.0); head_dim];
        let half = rotary_dim / 2;
        for j in 0..half {
            let inv_freq = theta.powf(-2.0 * j as f32 / rotary_dim as f32);
            let (sin, cos) = (pos * inv_freq).sin_cos();
            let (i0, i1) = if interleave { (2 * j, 2 * j + 1) } else { (j, j + half) };
            let x0 = inp[i0].to_f32();
            let x1 = inp[i1].to_f32();
            out[i0] = E::from_f32(x0 * cos - x1 * sin);
            out[i1] = E::from_f32(x1 * cos + x0 * sin);
        }
        for i in rotary_dim..head_dim {
            out[i] = inp[i];
        }
        out
    }

    /// Runs the registered scalar variant for `E` over a small Q/K batch and
    /// checks it bit-for-bit against `ref_head` applied per head (same ops, same
    /// order — the scalar variant *is* the reference, so agreement is exact).
    fn check_dtype<E: Element + PartialEq + std::fmt::Debug>() {
        const THETA: f32 = 1e7;
        let num_tokens = 3;
        let num_qo_heads = 4;
        let num_kv_heads = 2;
        for &(head_dim, rotary_dim) in &[(8usize, 8usize), (16, 8), (64, 64), (256, 64)] {
            for &interleave in &[false, true] {
                let qn = num_tokens * num_qo_heads * head_dim;
                let kn = num_tokens * num_kv_heads * head_dim;
                let q: Vec<E> = (0..qn).map(|i| E::from_f32((i as f32 * 0.3).sin())).collect();
                let k: Vec<E> = (0..kn).map(|i| E::from_f32((i as f32 * 0.4).cos())).collect();
                let pos_ids: Vec<i32> = (0..num_tokens as i32).map(|t| t * 5 + 1).collect();

                let mut q_out = vec![E::from_f32(0.0); qn];
                let mut k_out = vec![E::from_f32(0.0); kn];
                let key = RopeKey { dtype: E::DTYPE };
                let v = ROPE.candidates.iter().find(|v| (v.usable)(&key)).unwrap();
                unsafe {
                    (v.kernel)(
                        q_out.as_mut_ptr() as *mut u8,
                        k_out.as_mut_ptr() as *mut u8,
                        q.as_ptr() as *const u8,
                        k.as_ptr() as *const u8,
                        pos_ids.as_ptr(),
                        num_tokens,
                        num_qo_heads,
                        num_kv_heads,
                        head_dim,
                        rotary_dim,
                        THETA,
                        1.0,
                        interleave,
                    );
                }
                // Expected: rotate each head with the plain reference.
                let check = |src: &[E], got: &[E], heads: usize| {
                    for t in 0..num_tokens {
                        let pos = pos_ids[t] as f32;
                        for h in 0..heads {
                            let off = (t * heads + h) * head_dim;
                            let want = ref_head::<E>(&src[off..off + head_dim], pos, rotary_dim, THETA, interleave);
                            assert_eq!(
                                &got[off..off + head_dim],
                                &want[..],
                                "{:?} head_dim={head_dim} rotary_dim={rotary_dim} interleave={interleave}",
                                E::DTYPE,
                            );
                        }
                    }
                };
                check(&q, &q_out, num_qo_heads);
                check(&k, &k_out, num_kv_heads);
            }
        }
    }

    #[test]
    fn variants_agree_with_reference_per_dtype() {
        check_dtype::<f32>();
        check_dtype::<f16>();
        check_dtype::<bf16>();
    }

    /// In-place (`q_out == q`) must match out-of-place: the rotated pair is read
    /// before it is written, so aliasing is sound.
    #[test]
    fn in_place_matches_out_of_place() {
        const THETA: f32 = 1e7;
        let (num_tokens, num_qo_heads, num_kv_heads, head_dim, rotary_dim) = (2usize, 2, 1, 16, 8);
        let qn = num_tokens * num_qo_heads * head_dim;
        let kn = num_tokens * num_kv_heads * head_dim;
        let q: Vec<f32> = (0..qn).map(|i| (i as f32 * 0.11).sin()).collect();
        let k: Vec<f32> = (0..kn).map(|i| (i as f32 * 0.13).cos()).collect();
        let pos_ids: Vec<i32> = (0..num_tokens as i32).collect();

        let run = |q: Vec<f32>, k: Vec<f32>, in_place: bool| -> (Vec<f32>, Vec<f32>) {
            if in_place {
                let mut q = q;
                let mut k = k;
                unsafe {
                    rope_scalar::<f32>(
                        q.as_mut_ptr() as *mut u8, k.as_mut_ptr() as *mut u8,
                        q.as_ptr() as *const u8, k.as_ptr() as *const u8, pos_ids.as_ptr(),
                        num_tokens, num_qo_heads, num_kv_heads, head_dim, rotary_dim, THETA, 1.0, false,
                    );
                }
                (q, k)
            } else {
                let mut oq = vec![0.0f32; qn];
                let mut ok = vec![0.0f32; kn];
                unsafe {
                    rope_scalar::<f32>(
                        oq.as_mut_ptr() as *mut u8, ok.as_mut_ptr() as *mut u8,
                        q.as_ptr() as *const u8, k.as_ptr() as *const u8, pos_ids.as_ptr(),
                        num_tokens, num_qo_heads, num_kv_heads, head_dim, rotary_dim, THETA, 1.0, false,
                    );
                }
                (oq, ok)
            }
        };
        let (q_ip, k_ip) = run(q.clone(), k.clone(), true);
        let (q_oop, k_oop) = run(q, k, false);
        assert_eq!(q_ip, q_oop);
        assert_eq!(k_ip, k_oop);
    }
}

