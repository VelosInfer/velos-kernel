//! `Transform` group: the CPU reference `materialize` — a rank-generic
//! strided→contiguous repack — and `cast`, an elementwise f32/f16/bf16
//! conversion. Both are numerical oracles for the CUDA kernels.
//!
//! This is the one op in the backend that **accepts a strided operand**, so it
//! deliberately does *not* route through [`check_operands`](super::check_operands)
//! (which rejects any non-contiguous layout). It runs its own validation: same
//! device, same dtype (this op moves bytes, it never casts), same shape, and a
//! **contiguous `out`** — a strided `out` is reserved for a future scatter form
//! and rejected today with `UnsupportedConfig`.
//!
//! Dispatch mirrors [`norm`](super::norm)/[`elementwise`](super::elementwise): a
//! [`DType`]-keyed [`VariantSet`] over a type-erased fn, one generic
//! monomorphisation per element type. The kernel is a pure byte move
//! (`*dst = *src`), so — unlike norm — it needs no f32 widening; [`Element`] is
//! used only for its per-dtype width.

use hal_api::dtype::DType;
use hal_api::element::Element;
use hal_api::error::{KernelError, Result};
use hal_api::ops::transform::{
    check_embedding, check_embedding_fp8, check_paged_kv_append, PagedKvAppend, TransformOps,
};
use hal_api::shape::{Layout, Strides, MAX_RANK};
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::{TensorMut, TensorRef};
use hal_api::variant::{Variant, VariantSet};

use super::{host_ptr, CpuKernels};

/// Selection key: element type. The repack is dtype-agnostic beyond element
/// width, so the dtype alone picks the monomorphisation.
struct MaterializeKey {
    dtype: DType,
}

/// Type-erased signature shared by every `materialize` variant. `out` is
/// written densely (row-major over `dims`); `src` is read through `src_strides`
/// (element strides, one per axis). Both pointers are byte-typed and cast to the
/// element type by the variant (guaranteed by its `usable` predicate). `out` and
/// `src` name disjoint memory.
type MaterializeFn =
    unsafe fn(out: *mut u8, src: *const u8, dims: &[usize], src_strides: &[isize]);

/// Registration point: one generic monomorphisation per supported dtype.
static MATERIALIZE: VariantSet<MaterializeKey, MaterializeFn> = VariantSet {
    op: "materialize",
    candidates: &[
        scalar_variant::<f32>("scalar_f32"),
        scalar_variant::<hal_api::element::f16>("scalar_f16"),
        scalar_variant::<hal_api::element::bf16>("scalar_bf16"),
    ],
};

/// One generic registration for element type `E`.
const fn scalar_variant<E: Element>(name: &'static str) -> Variant<MaterializeKey, MaterializeFn> {
    fn usable<E: Element>(k: &MaterializeKey) -> bool {
        k.dtype == E::DTYPE
    }
    Variant {
        name,
        usable: usable::<E>,
        kernel: run::<E>,
    }
}

impl TransformOps for CpuKernels {
    fn materialize(
        &self,
        out: TensorMut<'_>,
        src: TensorRef<'_>,
        _lc: &LaunchCtx<'_>, // inline execution: stream ordering is trivial, no workspace needed
    ) -> Result<LaunchInfo> {
        const OP: &str = "materialize";

        // Own validation — `check_operands` rejects strided operands, which is
        // exactly what this op exists to accept.
        if out.device != self.device {
            return Err(KernelError::DeviceMismatch { op: OP, expected: self.device, actual: out.device });
        }
        if src.device != self.device {
            return Err(KernelError::DeviceMismatch { op: OP, expected: self.device, actual: src.device });
        }
        // Moves bytes only; a dtype difference is a mismatch, never a cast.
        if out.desc.dtype != src.desc.dtype {
            return Err(KernelError::DTypeMismatch {
                op: OP,
                expected: src.desc.dtype,
                actual: out.desc.dtype,
            });
        }
        // A strided `out` is the reserved scatter form — not yet implemented.
        if out.desc.layout != Layout::Contiguous {
            return Err(KernelError::UnsupportedConfig {
                op: OP,
                detail: "materialize requires a contiguous `out` (strided out is reserved for scatter)".into(),
            });
        }
        if out.desc.shape != src.desc.shape {
            return Err(KernelError::ShapeMismatch {
                op: OP,
                expected: format!("{:?}", &src.desc.shape.dims[..src.desc.shape.rank as usize]),
                actual: format!("{:?}", &out.desc.shape.dims[..out.desc.shape.rank as usize]),
            });
        }

        let rank = src.desc.shape.rank as usize;
        // `src` strides made explicit: row-major for a contiguous source,
        // otherwise the given strides (whose rank must match the shape).
        let src_strides = match src.desc.layout {
            Layout::Contiguous => Strides::row_major(&src.desc.shape),
            Layout::Strided(s) => {
                if s.rank != src.desc.shape.rank {
                    return Err(KernelError::InvalidArgument {
                        op: OP,
                        detail: format!(
                            "src strides rank {} != shape rank {rank}",
                            s.rank
                        ),
                    });
                }
                s
            }
        };

        let dims = &src.desc.shape.dims[..rank];
        let strides = &src_strides.strides[..rank];
        let key = MaterializeKey { dtype: src.desc.dtype };
        let variant = MATERIALIZE.select(&key)?;
        // SAFETY: dtype-checked pointers, `dims`/`strides` describe indices the
        // caller has asserted live inside both allocations, `out` is contiguous
        // and disjoint from `src`.
        unsafe {
            (variant.kernel)(host_ptr(out.ptr), host_ptr(src.ptr), dims, strides);
        }
        Ok(LaunchInfo::with_variant(variant.name))
    }

    fn cast(
        &self,
        out: TensorMut<'_>,
        src: TensorRef<'_>,
        _lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "cast";
        if out.device != self.device {
            return Err(KernelError::DeviceMismatch { op: OP, expected: self.device, actual: out.device });
        }
        if src.device != self.device {
            return Err(KernelError::DeviceMismatch { op: OP, expected: self.device, actual: src.device });
        }
        if out.desc.layout != Layout::Contiguous || src.desc.layout != Layout::Contiguous {
            return Err(KernelError::UnsupportedConfig {
                op: OP,
                detail: "cast requires contiguous operands".into(),
            });
        }
        if out.desc.shape != src.desc.shape {
            return Err(KernelError::ShapeMismatch {
                op: OP,
                expected: format!("{:?}", &src.desc.shape.dims[..src.desc.shape.rank as usize]),
                actual: format!("{:?}", &out.desc.shape.dims[..out.desc.shape.rank as usize]),
            });
        }
        let n: usize = src.desc.shape.dims[..src.desc.shape.rank as usize].iter().product();
        let (o, s) = (host_ptr(out.ptr), host_ptr(src.ptr));
        // SAFETY: both operands are contiguous `n`-element buffers of the matched
        // dtypes, disjoint by contract.
        unsafe {
            use hal_api::element::{bf16, f16};
            match (src.desc.dtype, out.desc.dtype) {
                (DType::F32, DType::F32) => cast_run::<f32, f32>(o, s, n),
                (DType::F32, DType::F16) => cast_run::<f32, f16>(o, s, n),
                (DType::F32, DType::Bf16) => cast_run::<f32, bf16>(o, s, n),
                (DType::F16, DType::F32) => cast_run::<f16, f32>(o, s, n),
                (DType::F16, DType::F16) => cast_run::<f16, f16>(o, s, n),
                (DType::F16, DType::Bf16) => cast_run::<f16, bf16>(o, s, n),
                (DType::Bf16, DType::F32) => cast_run::<bf16, f32>(o, s, n),
                (DType::Bf16, DType::F16) => cast_run::<bf16, f16>(o, s, n),
                (DType::Bf16, DType::Bf16) => cast_run::<bf16, bf16>(o, s, n),
                (a, b) => {
                    return Err(KernelError::UnsupportedConfig {
                        op: OP,
                        detail: format!("cast {a:?} -> {b:?}: only f32/f16/bf16 are supported"),
                    })
                }
            }
        }
        Ok(LaunchInfo::with_variant("scalar_cast"))
    }

    fn embedding(
        &self,
        out: TensorMut<'_>,
        table: TensorRef<'_>,
        ids: TensorRef<'_>,
        vocab_start: u32,
        _lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        let d = check_embedding("embedding", self.device, &out, &table, &ids)?;
        let (o, t, i) = (host_ptr(out.ptr), host_ptr(table.ptr) as *const u8, host_ptr(ids.ptr) as *const i32);
        for tok in 0..d.tokens {
            // SAFETY: the operands were validated as contiguous `[tokens, width]`,
            // `[rows, width]` and `[tokens]` buffers, `out` disjoint from the
            // others by contract.
            unsafe {
                let row = i64::from(i.add(tok).read_unaligned()) - i64::from(vocab_start);
                let dst = o.add(tok * d.row_bytes);
                if (0..d.rows as i64).contains(&row) {
                    core::ptr::copy_nonoverlapping(t.add(row as usize * d.row_bytes), dst, d.row_bytes);
                } else {
                    core::ptr::write_bytes(dst, 0, d.row_bytes);
                }
            }
        }
        Ok(LaunchInfo::with_variant("scalar_embedding"))
    }

    fn paged_kv_append(&self, a: PagedKvAppend<'_>, _lc: &LaunchCtx<'_>) -> Result<LaunchInfo> {
        let (tokens, row) = check_paged_kv_append("paged_kv_append", self.device, &a)?;
        let elem = a.k.desc.dtype.size_bytes();
        let row_bytes = row * elem;
        let slots = host_ptr(a.slots.ptr) as *const i32;
        for (src, cache, strides) in [(&a.k, &a.k_cache, a.k_strides), (&a.v, &a.v_cache, a.v_strides)] {
            let (src, cache) = (host_ptr(src.ptr) as *const u8, host_ptr(cache.ptr));
            for t in 0..tokens {
                // SAFETY: operands validated as contiguous `[tokens, ..]` rows and
                // `[tokens, 2]` slots; the caller guarantees each (page, slot) lies
                // inside the cache allocation and that rows do not overlap `src`.
                unsafe {
                    let page = slots.add(2 * t).read_unaligned() as i64;
                    let slot = slots.add(2 * t + 1).read_unaligned() as i64;
                    let dst = cache.offset(((page * strides[0] + slot * strides[1]) as isize) * elem as isize);
                    core::ptr::copy_nonoverlapping(src.add(t * row_bytes), dst, row_bytes);
                }
            }
        }
        Ok(LaunchInfo::with_variant("scalar_paged_kv_append"))
    }

    fn embedding_fp8(
        &self,
        out: TensorMut<'_>,
        table: TensorRef<'_>,
        scale: TensorRef<'_>,
        ids: TensorRef<'_>,
        vocab_start: u32,
        _lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        let d = check_embedding_fp8("embedding_fp8", self.device, &out, &table, &scale, &ids)?;
        if d.tokens == 0 {
            return Ok(LaunchInfo::with_variant("scalar_embedding_fp8"));
        }
        let scale_val = unsafe {
            match scale.desc.dtype {
                DType::F32 => (host_ptr(scale.ptr) as *const f32).read_unaligned(),
                DType::Bf16 => (host_ptr(scale.ptr) as *const hal_api::element::bf16)
                    .read_unaligned()
                    .to_f32(),
                other => {
                    return Err(KernelError::UnsupportedConfig {
                        op: "embedding_fp8",
                        detail: format!("unsupported scale dtype {other:?}"),
                    })
                }
            }
        };
        let t = host_ptr(table.ptr) as *const u8;
        let ids_p = host_ptr(ids.ptr) as *const i32;
        let o = host_ptr(out.ptr);
        unsafe {
            use hal_api::element::{bf16, f16};
            match out.desc.dtype {
                DType::F32 => embedding_fp8_run::<f32>(o, t, scale_val, ids_p, vocab_start, d.rows, d.width, d.tokens),
                DType::F16 => embedding_fp8_run::<f16>(o, t, scale_val, ids_p, vocab_start, d.rows, d.width, d.tokens),
                DType::Bf16 => embedding_fp8_run::<bf16>(o, t, scale_val, ids_p, vocab_start, d.rows, d.width, d.tokens),
                other => {
                    return Err(KernelError::UnsupportedConfig {
                        op: "embedding_fp8",
                        detail: format!("unsupported out dtype {other:?}"),
                    })
                }
            }
        }
        Ok(LaunchInfo::with_variant("scalar_embedding_fp8"))
    }
}

/// Gathers and dequantises OCP FP8 `E4M3` embedding rows into element type `E`.
unsafe fn embedding_fp8_run<E: Element>(
    out: *mut u8,
    table: *const u8,
    scale: f32,
    ids: *const i32,
    vocab_start: u32,
    rows: usize,
    width: usize,
    tokens: usize,
) {
    let out = out as *mut E;
    for tok in 0..tokens {
        unsafe {
            let id = ids.add(tok).read_unaligned();
            let dst = out.add(tok * width);
            let row = i64::from(id) - i64::from(vocab_start);
            if id >= 0 && (0..rows as i64).contains(&row) {
                let src = table.add(row as usize * width);
                for c in 0..width {
                    let v = super::fp8::fp8_e4m3_to_f32(*src.add(c)) * scale;
                    *dst.add(c) = E::from_f32(v);
                }
            } else {
                core::ptr::write_bytes(dst, 0, width);
            }
        }
    }
}

/// `out[i] = D::from_f32(S::to_f32(src[i]))` over `n` elements.
unsafe fn cast_run<S: Element, D: Element>(out: *mut u8, src: *const u8, n: usize) {
    let (out, src) = (out as *mut D, src as *const S);
    for i in 0..n {
        unsafe { *out.add(i) = D::from_f32((*src.add(i)).to_f32()) };
    }
}

// ── variant ──────────────────────────────────────────────────────────────────

/// Rank-generic strided→contiguous repack, written once for every [`Element`].
///
/// Writes `out` in linear (row-major) order; for output position `o` with
/// multi-index `idx`, reads `src[Σ idx[d]·src_strides[d]]`. When the innermost
/// axis is unit-strided (the common case — a slice of a wider row, a permuted
/// QKV projection) each row is a contiguous run and copies in one shot;
/// otherwise a mixed-radix counter walks every element.
unsafe fn run<E: Element>(out: *mut u8, src: *const u8, dims: &[usize], src_strides: &[isize]) {
    unsafe {
        let out = out as *mut E;
        let src = src as *const E;
        let rank = dims.len();
        let n: usize = dims.iter().product();
        if n == 0 {
            return;
        }
        if rank == 0 {
            *out = *src; // rank-0: a single element
            return;
        }

        let inner = dims[rank - 1];
        // Fast path: innermost run is contiguous → copy `inner` elements at once,
        // stepping the outer axes with a mixed-radix counter.
        if src_strides[rank - 1] == 1 {
            let outer: usize = dims[..rank - 1].iter().product();
            let mut idx = [0usize; MAX_RANK];
            let mut o = 0usize;
            for _ in 0..outer {
                let mut base: isize = 0;
                for d in 0..rank - 1 {
                    base += idx[d] as isize * src_strides[d];
                }
                core::ptr::copy_nonoverlapping(src.offset(base), out.add(o), inner);
                o += inner;
                // step the outer counter (rightmost outer axis fastest)
                let mut d = rank - 1;
                while d > 0 {
                    d -= 1;
                    idx[d] += 1;
                    if idx[d] < dims[d] {
                        break;
                    }
                    idx[d] = 0;
                }
            }
            return;
        }

        // General path: innermost stride ≠ 1 (e.g. a transpose view). Walk every
        // element with a mixed-radix counter, gathering `src[Σ idx[d]·stride[d]]`
        // into the dense `out`.
        let mut idx = [0usize; MAX_RANK];
        let mut o = 0usize;
        loop {
            let mut off: isize = 0;
            for d in 0..rank {
                off += idx[d] as isize * src_strides[d];
            }
            *out.add(o) = *src.offset(off);
            o += 1;
            if o == n {
                break;
            }
            // step the counter (rightmost axis fastest)
            let mut d = rank;
            while d > 0 {
                d -= 1;
                idx[d] += 1;
                if idx[d] < dims[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use core::marker::PhantomData;

    use hal_api::device::{DeviceId, DeviceKind};
    use hal_api::memory::Workspace;
    use hal_api::shape::Shape;
    use hal_api::stream::StreamPriority;
    use hal_api::tensor::{DevicePtr, TensorDesc};

    use super::*;

    fn dev() -> DeviceId {
        DeviceId { kind: DeviceKind::Cpu, index: 0 }
    }
    fn dptr<T>(v: &[T]) -> DevicePtr {
        DevicePtr { base: v.as_ptr() as u64, byte_offset: 0 }
    }
    fn desc(dt: DType, dims: &[usize], layout: Layout) -> TensorDesc {
        let mut s = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
        s.dims[..dims.len()].copy_from_slice(dims);
        TensorDesc { dtype: dt, shape: s, layout }
    }
    fn strided(dims: &[usize], strides: &[isize]) -> Layout {
        let mut s = [0isize; MAX_RANK];
        s[..strides.len()].copy_from_slice(strides);
        Layout::Strided(Strides { rank: dims.len() as u8, strides: s })
    }

    /// Drives the full trait entry point (validation + launch) over host buffers.
    fn call(out: TensorMut<'_>, src: TensorRef<'_>) -> Result<LaunchInfo> {
        let k = CpuKernels::new(dev());
        let stream = crate::stream::CpuStream::new(dev(), StreamPriority::Normal);
        let ws = Workspace { ptr: DevicePtr { base: 0, byte_offset: 0 }, size: 0, lifetime: PhantomData };
        let lc = LaunchCtx { stream: &stream, workspace: ws };
        k.materialize(out, src, &lc)
    }

    #[test]
    fn dispatch_is_keyed_by_dtype() {
        let name = |d| MATERIALIZE.select(&MaterializeKey { dtype: d }).map(|v| v.name);
        assert_eq!(name(DType::F32).unwrap(), "scalar_f32");
        assert_eq!(name(DType::F16).unwrap(), "scalar_f16");
        assert_eq!(name(DType::Bf16).unwrap(), "scalar_bf16");
        assert!(matches!(
            MATERIALIZE.select(&MaterializeKey { dtype: DType::F64 }),
            Err(KernelError::UnsupportedConfig { .. })
        ));
    }

    /// Fast path: a `[rows, hidden]` window over a wider `[rows, wide]` buffer
    /// (innermost stride 1) packs to the row-major gather.
    #[test]
    fn run_reads_strided_rows() {
        const ROWS: usize = 4;
        const HIDDEN: usize = 5;
        const WIDE: usize = 8; // padded row: hidden(5) + 3 unused
        let buf: Vec<f32> = (0..ROWS * WIDE).map(|i| i as f32).collect();
        let mut got = vec![0f32; ROWS * HIDDEN];
        unsafe {
            run::<f32>(
                got.as_mut_ptr() as *mut u8,
                buf.as_ptr() as *const u8,
                &[ROWS, HIDDEN],
                &[WIDE as isize, 1],
            );
        }
        let mut want = vec![0f32; ROWS * HIDDEN];
        for r in 0..ROWS {
            for c in 0..HIDDEN {
                want[r * HIDDEN + c] = buf[r * WIDE + c];
            }
        }
        assert_eq!(got, want);
    }

    /// Rank-3 fused-QKV case: the Q slab `[tokens, n_q, head_dim]` of a wider
    /// `[tokens, total_dim]` projection, strides `[total_dim, head_dim, 1]`.
    #[test]
    fn run_rank3_fused_qkv() {
        const TOKENS: usize = 3;
        const N_Q: usize = 2;
        const HEAD_DIM: usize = 4;
        const TOTAL: usize = 20; // n_q*head_dim(8) + k/v tail(12)
        let buf: Vec<f32> = (0..TOKENS * TOTAL).map(|i| (i as f32) * 0.5).collect();
        let mut got = vec![0f32; TOKENS * N_Q * HEAD_DIM];
        unsafe {
            run::<f32>(
                got.as_mut_ptr() as *mut u8,
                buf.as_ptr() as *const u8,
                &[TOKENS, N_Q, HEAD_DIM],
                &[TOTAL as isize, HEAD_DIM as isize, 1],
            );
        }
        let mut want = vec![0f32; TOKENS * N_Q * HEAD_DIM];
        for t in 0..TOKENS {
            for h in 0..N_Q {
                for d in 0..HEAD_DIM {
                    want[(t * N_Q + h) * HEAD_DIM + d] = buf[t * TOTAL + h * HEAD_DIM + d];
                }
            }
        }
        assert_eq!(got, want);
    }

    /// General path (innermost stride ≠ 1): a transpose view `[b, a]` over a
    /// contiguous `[a, b]`, strides `[1, b]`.
    #[test]
    fn run_general_path_transpose() {
        const A: usize = 3;
        const B: usize = 5;
        let buf: Vec<f32> = (0..A * B).map(|i| i as f32).collect();
        let mut got = vec![0f32; A * B];
        unsafe {
            run::<f32>(
                got.as_mut_ptr() as *mut u8,
                buf.as_ptr() as *const u8,
                &[B, A],
                &[1, B as isize],
            );
        }
        let mut want = vec![0f32; A * B];
        for i in 0..B {
            for j in 0..A {
                want[i * A + j] = buf[j * B + i];
            }
        }
        assert_eq!(got, want);
    }

    /// A strided source packs to the same bytes as the contiguous gather, run
    /// through the full entry point.
    #[test]
    fn entry_point_materializes_strided_src() {
        const ROWS: usize = 3;
        const HIDDEN: usize = 4;
        const WIDE: usize = 7;
        let buf: Vec<f32> = (0..ROWS * WIDE).map(|i| i as f32).collect();
        let ob = vec![0f32; ROWS * HIDDEN];
        let src = TensorRef {
            ptr: dptr(&buf),
            desc: desc(DType::F32, &[ROWS, HIDDEN], strided(&[ROWS, HIDDEN], &[WIDE as isize, 1])),
            device: dev(),
            lifetime: PhantomData,
        };
        let out = TensorMut {
            ptr: dptr(&ob),
            desc: desc(DType::F32, &[ROWS, HIDDEN], Layout::Contiguous),
            device: dev(),
            lifetime: PhantomData,
        };
        call(out, src).expect("materialize should succeed");
        for r in 0..ROWS {
            for c in 0..HIDDEN {
                assert_eq!(ob[r * HIDDEN + c], buf[r * WIDE + c]);
            }
        }
    }

    /// This op moves bytes only; a dtype difference is rejected, never cast.
    #[test]
    fn rejects_dtype_mismatch() {
        let src_buf = vec![0f32; 4];
        let out_buf = vec![0u16; 4]; // bf16-width storage
        let src = TensorRef {
            ptr: dptr(&src_buf),
            desc: desc(DType::F32, &[4], Layout::Contiguous),
            device: dev(),
            lifetime: PhantomData,
        };
        let out = TensorMut {
            ptr: dptr(&out_buf),
            desc: desc(DType::Bf16, &[4], Layout::Contiguous),
            device: dev(),
            lifetime: PhantomData,
        };
        assert!(matches!(
            call(out, src),
            Err(KernelError::DTypeMismatch { expected: DType::F32, actual: DType::Bf16, .. })
        ));
    }

    /// A strided `out` is the reserved scatter form — rejected today.
    #[test]
    fn rejects_strided_out() {
        let src_buf = vec![0f32; 12];
        let out_buf = vec![0f32; 12];
        let src = TensorRef {
            ptr: dptr(&src_buf),
            desc: desc(DType::F32, &[3, 4], Layout::Contiguous),
            device: dev(),
            lifetime: PhantomData,
        };
        let out = TensorMut {
            ptr: dptr(&out_buf),
            desc: desc(DType::F32, &[3, 4], strided(&[3, 4], &[4, 1])),
            device: dev(),
            lifetime: PhantomData,
        };
        assert!(matches!(
            call(out, src),
            Err(KernelError::UnsupportedConfig { .. })
        ));
    }

    /// `cast` converts through f32: widening is exact, narrowing rounds to nearest
    /// even, and a dtype outside f32/f16/bf16 is rejected.
    #[test]
    fn cast_converts_between_float_dtypes() {
        use hal_api::element::bf16;
        let vals = [0.0f32, 1.0, -2.5, 3.14159, 65504.0, 1e-3];
        let src_buf: Vec<bf16> = vals.iter().map(|&v| bf16::from_f32(v)).collect();
        let out_buf = vec![0f32; vals.len()];
        let src = TensorRef {
            ptr: dptr(&src_buf),
            desc: desc(DType::Bf16, &[vals.len()], Layout::Contiguous),
            device: dev(),
            lifetime: PhantomData,
        };
        let out = TensorMut {
            ptr: dptr(&out_buf),
            desc: desc(DType::F32, &[vals.len()], Layout::Contiguous),
            device: dev(),
            lifetime: PhantomData,
        };
        let k = CpuKernels::new(dev());
        let stream = crate::stream::CpuStream::new(dev(), StreamPriority::Normal);
        let ws = Workspace { ptr: DevicePtr { base: 0, byte_offset: 0 }, size: 0, lifetime: PhantomData };
        let lc = LaunchCtx { stream: &stream, workspace: ws };
        k.cast(out, src, &lc).expect("bf16 -> f32 cast");
        for (g, b) in out_buf.iter().zip(&src_buf) {
            assert_eq!(*g, b.to_f32());
        }

        // F32 -> F64 is not a supported pairing.
        let bad = vec![0f64; vals.len()];
        let src = TensorRef {
            ptr: dptr(&out_buf),
            desc: desc(DType::F32, &[vals.len()], Layout::Contiguous),
            device: dev(),
            lifetime: PhantomData,
        };
        let out = TensorMut {
            ptr: dptr(&bad),
            desc: desc(DType::F64, &[vals.len()], Layout::Contiguous),
            device: dev(),
            lifetime: PhantomData,
        };
        assert!(matches!(k.cast(out, src, &lc), Err(KernelError::UnsupportedConfig { .. })));
    }
}
