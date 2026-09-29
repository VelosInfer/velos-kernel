//! `Matmul` group: scalar reference m-grouped FP8 GEMM.
//!
//! The "correct first" oracle for the m-grouped FP8 e4m3 block-scale GEMM: it
//! decodes each FP8 byte to f32, multiplies by its block scale, and accumulates
//! `out[g] = a[g] · b[g]ᵀ` in f32 before rounding to the output dtype. Written
//! for clarity, not speed.
//!
//! Both forms of [`GroupedForm`] are handled: *contiguous* (`a` is `[m, k]`, a
//! per-row `m_indices` selects each row's group; a negative id is a skipped
//! padding row) and *masked* (`a` is `[num_groups, m, k]`, a per-group
//! `masked_m` bounds the valid rows). `b` is `[num_groups, n, k]` in both.
//!
//! # Scale layout
//!
//! Block scales are read row-major over blocks. For a `Block { rows, cols }`
//! scheme the scale of logical element `(row, c)` (with `row` taken *globally*,
//! i.e. `g·m + r` in the masked form) is
//! `scale[(row / rows) · kblocks + c / cols]`, where `kblocks = ⌈k / cols⌉`; the
//! weight adds a leading `g · nblocks · kblocks` group offset with
//! `nblocks = ⌈n / rows⌉`. Activations use `rows == 1` (per-token), weights a
//! square `128×128` tile — the two recipes the FP8 kernels use.

use hal_api::dtype::DType;
use hal_api::element::{bf16, f16, Element};
use hal_api::error::{KernelError, Result};
use hal_api::ops::matmul::{GroupedForm, MatmulOps};
use hal_api::quant::{QuantGranularity, QuantScheme, QuantizedTensorRef, ScaleLayout};
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::{TensorMut, TensorRef};

use super::fp8::fp8_e4m3_to_f32;
use super::{host_ptr, CpuKernels};

const OP: &str = "grouped_gemm";

/// Block-scale `(rows, cols)` for an FP8 e4m3 scheme, or `None` for anything
/// this reference does not accept.
fn fp8_block_dims(scheme: QuantScheme) -> Option<(usize, usize)> {
    match scheme {
        QuantScheme::Fp8E4M3 {
            granularity: QuantGranularity::Block { rows, cols },
        } => Some((rows, cols)),
        _ => None,
    }
}

/// The reference indexes block scales row-major (`super`'s "Scale layout"),
/// so it accepts only [`ScaleLayout::RowMajor`] operands and rejects a
/// DeepGEMM-oriented MN-major `sfa` explicitly rather than mis-reading it.
fn require_row_major(op: &'static str, name: &str, layout: ScaleLayout) -> Result<()> {
    if layout != ScaleLayout::RowMajor {
        return Err(KernelError::UnsupportedConfig {
            op,
            detail: format!("{name} scales must be RowMajor for the CPU reference, got {layout:?}"),
        });
    }
    Ok(())
}

impl MatmulOps for CpuKernels {
    fn grouped_gemm(
        &self,
        out: TensorMut<'_>,
        a: QuantizedTensorRef<'_>,
        b: QuantizedTensorRef<'_>,
        form: GroupedForm<'_>,
        _lc: &LaunchCtx<'_>, // inline execution: stream ordering is trivial
    ) -> Result<LaunchInfo> {
        // Operand contract: FP8 e4m3 packed inputs, right device, block scales.
        for dt in [a.packed.desc.dtype, b.packed.desc.dtype] {
            if dt != DType::F8E4M3 {
                return Err(KernelError::DTypeMismatch {
                    op: OP,
                    expected: DType::F8E4M3,
                    actual: dt,
                });
            }
        }
        for d in [a.packed.device, b.packed.device, out.device] {
            if d != self.device {
                return Err(KernelError::DeviceMismatch {
                    op: OP,
                    expected: self.device,
                    actual: d,
                });
            }
        }
        let (Some(a_blk), Some(b_blk)) = (fp8_block_dims(a.scheme), fp8_block_dims(b.scheme)) else {
            return Err(KernelError::UnsupportedConfig {
                op: OP,
                detail: "grouped_gemm reference accepts only FP8 e4m3 block-scale operands".into(),
            });
        };
        require_row_major(OP, "a", a.scale_layout)?;
        require_row_major(OP, "b", b.scale_layout)?;

        // SAFETY: pointers are this backend's host addresses; the descriptors
        // and block dims below address in-bounds elements, and dtype dispatch
        // matches the output storage type.
        match out.desc.dtype {
            DType::F32 => unsafe { run::<f32>(&out, &a, &b, &form, a_blk, b_blk) },
            DType::F16 => unsafe { run::<f16>(&out, &a, &b, &form, a_blk, b_blk) },
            DType::Bf16 => unsafe { run::<bf16>(&out, &a, &b, &form, a_blk, b_blk) },
            other => {
                return Err(KernelError::UnsupportedConfig {
                    op: OP,
                    detail: format!("grouped_gemm reference supports F32/F16/Bf16 output, got {other:?}"),
                })
            }
        }
        Ok(LaunchInfo::with_variant("scalar"))
    }

    fn quant_gemm(
        &self,
        out: TensorMut<'_>,
        a: QuantizedTensorRef<'_>,
        b: QuantizedTensorRef<'_>,
        _lc: &LaunchCtx<'_>, // inline execution: stream ordering is trivial
    ) -> Result<LaunchInfo> {
        const OP: &str = "quant_gemm";
        // Operand contract: FP8 e4m3 packed inputs, right device, block scales —
        // identical to grouped_gemm, only without grouping metadata.
        for dt in [a.packed.desc.dtype, b.packed.desc.dtype] {
            if dt != DType::F8E4M3 {
                return Err(KernelError::DTypeMismatch {
                    op: OP,
                    expected: DType::F8E4M3,
                    actual: dt,
                });
            }
        }
        for d in [a.packed.device, b.packed.device, out.device] {
            if d != self.device {
                return Err(KernelError::DeviceMismatch {
                    op: OP,
                    expected: self.device,
                    actual: d,
                });
            }
        }
        let (Some(a_blk), Some(b_blk)) = (fp8_block_dims(a.scheme), fp8_block_dims(b.scheme)) else {
            return Err(KernelError::UnsupportedConfig {
                op: OP,
                detail: "quant_gemm reference accepts only FP8 e4m3 block-scale operands".into(),
            });
        };
        require_row_major(OP, "a", a.scale_layout)?;
        require_row_major(OP, "b", b.scale_layout)?;

        // SAFETY: pointers are this backend's host addresses; the descriptors
        // and block dims below address in-bounds elements, and dtype dispatch
        // matches the output storage type.
        match out.desc.dtype {
            DType::F32 => unsafe { run_dense::<f32>(&out, &a, &b, a_blk, b_blk) },
            DType::F16 => unsafe { run_dense::<f16>(&out, &a, &b, a_blk, b_blk) },
            DType::Bf16 => unsafe { run_dense::<bf16>(&out, &a, &b, a_blk, b_blk) },
            other => {
                return Err(KernelError::UnsupportedConfig {
                    op: OP,
                    detail: format!("quant_gemm reference supports F32/F16/Bf16 output, got {other:?}"),
                })
            }
        }
        Ok(LaunchInfo::with_variant("scalar"))
    }

    fn gemm(
        &self,
        out: TensorMut<'_>,
        a: TensorRef<'_>,
        b: TensorRef<'_>,
        _lc: &LaunchCtx<'_>, // inline execution: stream ordering is trivial
    ) -> Result<LaunchInfo> {
        const OP: &str = "gemm";
        // Plain float GEMM: a/b/out share one float dtype, no quantization.
        for d in [a.device, b.device, out.device] {
            if d != self.device {
                return Err(KernelError::DeviceMismatch {
                    op: OP,
                    expected: self.device,
                    actual: d,
                });
            }
        }
        for dt in [a.desc.dtype, b.desc.dtype] {
            if dt != out.desc.dtype {
                return Err(KernelError::DTypeMismatch {
                    op: OP,
                    expected: out.desc.dtype,
                    actual: dt,
                });
            }
        }

        // SAFETY: pointers are this backend's host addresses; the descriptors
        // address in-bounds elements, and dtype dispatch matches the storage type
        // of all three operands (checked equal above).
        match out.desc.dtype {
            DType::F32 => unsafe { run_gemm::<f32>(&out, &a, &b) },
            DType::F16 => unsafe { run_gemm::<f16>(&out, &a, &b) },
            DType::Bf16 => unsafe { run_gemm::<bf16>(&out, &a, &b) },
            other => {
                return Err(KernelError::UnsupportedConfig {
                    op: OP,
                    detail: format!("gemm reference supports F32/F16/Bf16, got {other:?}"),
                })
            }
        }
        Ok(LaunchInfo::with_variant("scalar"))
    }
}

// RUN_BODY_PLACEHOLDER
/// f32-accumulated grouped GEMM writing storage type `O`. Dequantizes both
/// operands element-by-element (FP8 decode × block scale) and contracts over
/// `k`. See the module docs for the scale layout.
///
/// # Safety
///
/// All pointers must be valid host addresses for the elements the descriptors,
/// block dims and grouping metadata address.
unsafe fn run<O: Element>(
    out: &TensorMut<'_>,
    a: &QuantizedTensorRef<'_>,
    b: &QuantizedTensorRef<'_>,
    form: &GroupedForm<'_>,
    a_blk: (usize, usize),
    b_blk: (usize, usize),
) {
    unsafe {
        let a_ptr = host_ptr(a.packed.ptr) as *const u8;
        let a_scale = host_ptr(a.scales.ptr) as *const f32;
        let b_ptr = host_ptr(b.packed.ptr) as *const u8;
        let b_scale = host_ptr(b.scales.ptr) as *const f32;
        let out_ptr = host_ptr(out.ptr) as *mut O;

        // b is `[num_groups, n, k]`; it fixes n and k for both forms.
        let bshape = b.packed.desc.shape;
        let g_count = bshape.dims[0];
        let n = bshape.dims[1];
        let k = bshape.dims[2];
        let (a_rows, a_cols) = a_blk;
        let (b_rows, b_cols) = b_blk;
        let a_kblocks = k.div_ceil(a_cols);
        let b_kblocks = k.div_ceil(b_cols);
        let b_nblocks = n.div_ceil(b_rows);

        // Dequantized dot product of global activation row `row_g` with weight
        // row `(g, ni)`.
        let dot = |row_g: usize, g: usize, ni: usize| -> f32 {
            let mut acc = 0.0f32;
            for c in 0..k {
                let av = fp8_e4m3_to_f32(*a_ptr.add(row_g * k + c))
                    * *a_scale.add((row_g / a_rows) * a_kblocks + c / a_cols);
                let bv = fp8_e4m3_to_f32(*b_ptr.add((g * n + ni) * k + c))
                    * *b_scale.add(g * b_nblocks * b_kblocks + (ni / b_rows) * b_kblocks + c / b_cols);
                acc += av * bv;
            }
            acc
        };

        match form {
            GroupedForm::Contiguous { m_indices } => {
                let m = out.desc.shape.dims[0]; // out is [m, n]
                let mi = host_ptr(m_indices.ptr) as *const i32;
                for r in 0..m {
                    let gid = *mi.add(r);
                    if gid < 0 {
                        continue; // padding row: skip, leave output untouched
                    }
                    let g = gid as usize;
                    for ni in 0..n {
                        *out_ptr.add(r * n + ni) = O::from_f32(dot(r, g, ni));
                    }
                }
            }
            GroupedForm::Masked { masked_m, .. } => {
                let m = out.desc.shape.dims[1]; // out is [num_groups, m, n]
                let mm = host_ptr(masked_m.ptr) as *const i32;
                for g in 0..g_count {
                    let valid = (*mm.add(g)).max(0) as usize;
                    for r in 0..valid {
                        let row_g = g * m + r;
                        for ni in 0..n {
                            *out_ptr.add(row_g * n + ni) = O::from_f32(dot(row_g, g, ni));
                        }
                    }
                }
            }
        }
    }
}

/// f32-accumulated dense GEMM writing storage type `O`: `out[m,n] = a[m,k] ·
/// b[n,k]ᵀ`. The single-group counterpart of [`run`] — same FP8-decode × block
/// scale dequant, no grouping metadata and no per-group weight-scale offset.
///
/// # Safety
///
/// All pointers must be valid host addresses for the elements the descriptors
/// and block dims address.
unsafe fn run_dense<O: Element>(
    out: &TensorMut<'_>,
    a: &QuantizedTensorRef<'_>,
    b: &QuantizedTensorRef<'_>,
    a_blk: (usize, usize),
    b_blk: (usize, usize),
) {
    unsafe {
        let a_ptr = host_ptr(a.packed.ptr) as *const u8;
        let a_scale = host_ptr(a.scales.ptr) as *const f32;
        let b_ptr = host_ptr(b.packed.ptr) as *const u8;
        let b_scale = host_ptr(b.scales.ptr) as *const f32;
        let out_ptr = host_ptr(out.ptr) as *mut O;

        // out is [m, n]; b is [n, k] (single group).
        let m = out.desc.shape.dims[0];
        let bshape = b.packed.desc.shape;
        let n = bshape.dims[0];
        let k = bshape.dims[1];
        let (a_rows, a_cols) = a_blk;
        let (b_rows, b_cols) = b_blk;
        let a_kblocks = k.div_ceil(a_cols);
        let b_kblocks = k.div_ceil(b_cols);

        for r in 0..m {
            for ni in 0..n {
                let mut acc = 0.0f32;
                for c in 0..k {
                    let av = fp8_e4m3_to_f32(*a_ptr.add(r * k + c))
                        * *a_scale.add((r / a_rows) * a_kblocks + c / a_cols);
                    let bv = fp8_e4m3_to_f32(*b_ptr.add(ni * k + c))
                        * *b_scale.add((ni / b_rows) * b_kblocks + c / b_cols);
                    acc += av * bv;
                }
                *out_ptr.add(r * n + ni) = O::from_f32(acc);
            }
        }
    }
}

/// f32-accumulated plain float GEMM: `out[m,n] = a[m,k] · b[n,k]ᵀ`, all operands
/// storage type `T`. No quantization, no scales — the un-quantized counterpart of
/// [`run_dense`], the oracle for the cuBLAS-backed `gemm`.
///
/// # Safety
///
/// All pointers must be valid host addresses for the elements the descriptors
/// address.
unsafe fn run_gemm<T: Element>(out: &TensorMut<'_>, a: &TensorRef<'_>, b: &TensorRef<'_>) {
    unsafe {
        let a_ptr = host_ptr(a.ptr) as *const T;
        let b_ptr = host_ptr(b.ptr) as *const T;
        let out_ptr = host_ptr(out.ptr) as *mut T;

        // out is [m, n]; a is [m, k]; b is [n, k].
        let m = out.desc.shape.dims[0];
        let n = b.desc.shape.dims[0];
        let k = b.desc.shape.dims[1];

        for r in 0..m {
            for ni in 0..n {
                let mut acc = 0.0f32;
                for c in 0..k {
                    acc += (*a_ptr.add(r * k + c)).to_f32() * (*b_ptr.add(ni * k + c)).to_f32();
                }
                *out_ptr.add(r * n + ni) = T::from_f32(acc);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::marker::PhantomData;

    use hal_api::device::{DeviceId, DeviceKind};
    use hal_api::element::bf16;
    use hal_api::quant::{PackFormat, QuantizedTensorRef};
    use hal_api::shape::{Layout, Shape, MAX_RANK};
    use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};

    use super::*;

    const K: usize = 256;
    const N: usize = 256;
    const BLK: usize = 128;

    fn dev() -> DeviceId {
        DeviceId { kind: DeviceKind::Cpu, index: 0 }
    }
    fn dptr<T>(v: &[T]) -> DevicePtr {
        DevicePtr { base: v.as_ptr() as u64, byte_offset: 0 }
    }
    fn desc(dt: DType, dims: &[usize]) -> TensorDesc {
        let mut s = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
        s.dims[..dims.len()].copy_from_slice(dims);
        TensorDesc { dtype: dt, shape: s, layout: Layout::Contiguous }
    }
    fn unit(seed: usize) -> f32 {
        let mut x = (seed as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        (x & 0xFFFF) as f32 / 65535.0
    }
    /// Random finite e4m3 bytes (exponent ≤ 9, never the NaN pattern).
    fn rand_fp8(n: usize, seed: usize) -> Vec<u8> {
        (0..n)
            .map(|i| {
                let r = (unit(seed + i) * 4096.0) as u32;
                (((r >> 11) & 1) as u8) << 7 | ((r % 10) as u8) << 3 | (((r >> 4) & 0x7) as u8)
            })
            .collect()
    }
    fn rand_scales(n: usize, seed: usize) -> Vec<f32> {
        (0..n).map(|i| 0.25 + unit(seed + i)).collect()
    }
    /// Test-side FP8 view over the given host buffers.
    #[allow(clippy::too_many_arguments)]
    fn fp8<'s>(
        packed: &[u8], packed_dims: &[usize], scales: &[f32], rows: usize, cols: usize,
    ) -> QuantizedTensorRef<'s> {
        QuantizedTensorRef {
            packed: TensorRef { ptr: dptr(packed), desc: desc(DType::F8E4M3, packed_dims), device: dev(), lifetime: PhantomData },
            scales: TensorRef { ptr: dptr(scales), desc: desc(DType::F32, &[scales.len()]), device: dev(), lifetime: PhantomData },
            zero_points: None,
            group_bias: None,
            scheme: QuantScheme::Fp8E4M3 { granularity: QuantGranularity::Block { rows, cols } },
            pack: PackFormat::Linear,
            scale_layout: ScaleLayout::RowMajor,
            logical_shape: { let mut s = Shape { rank: packed_dims.len() as u8, dims: [0; MAX_RANK] }; s.dims[..packed_dims.len()].copy_from_slice(packed_dims); s },
        }
    }
    // MATMUL_TESTS_PLACEHOLDER
    /// bf16 output vs the f32 dequant-and-matmul oracle.
    const TOL: f32 = 3e-2;

    /// Contiguous form: every row assigned a real group, whole `[m, n]` compared.
    #[test]
    fn grouped_gemm_contiguous_matches_reference() {
        const M: usize = 6;
        const G: usize = 2;
        let (akb, bkb, bnb) = (K / BLK, K / BLK, N / BLK);
        let a_bytes = rand_fp8(M * K, 1);
        let a_scale = rand_scales(M * akb, 100);
        let b_bytes = rand_fp8(G * N * K, 2);
        let b_scale = rand_scales(G * bnb * bkb, 200);
        let m_indices: Vec<i32> = (0..M).map(|r| (r % G) as i32).collect();
        let ob: Vec<bf16> = vec![bf16::from_f32(0.0); M * N];

        let a = fp8(&a_bytes, &[M, K], &a_scale, 1, BLK);
        let b = fp8(&b_bytes, &[G, N, K], &b_scale, BLK, BLK);
        let out = TensorMut { ptr: dptr(&ob), desc: desc(DType::Bf16, &[M, N]), device: dev(), lifetime: PhantomData };
        let mi = TensorRef { ptr: dptr(&m_indices), desc: desc(DType::I32, &[M]), device: dev(), lifetime: PhantomData };
        // SAFETY: all pointers address the host Vecs above, sized to the shapes.
        unsafe { run::<bf16>(&out, &a, &b, &GroupedForm::Contiguous { m_indices: mi }, (1, BLK), (BLK, BLK)) };

        for r in 0..M {
            let g = m_indices[r] as usize;
            for ni in 0..N {
                let mut acc = 0f32;
                for c in 0..K {
                    let av = fp8_e4m3_to_f32(a_bytes[r * K + c]) * a_scale[r * akb + c / BLK];
                    let bv = fp8_e4m3_to_f32(b_bytes[(g * N + ni) * K + c])
                        * b_scale[g * bnb * bkb + (ni / BLK) * bkb + c / BLK];
                    acc += av * bv;
                }
                let w = bf16::from_f32(acc).to_f32();
                let got = ob[r * N + ni].to_f32();
                assert!((got - w).abs() <= TOL + TOL * w.abs(), "contiguous r{r} n{ni}: {got} vs {w}");
            }
        }
    }
    // MATMUL_MASKED_PLACEHOLDER
    /// Masked form: only the first `masked_m[g]` rows of each group are written
    /// (output pre-zeroed) and compared.
    #[test]
    fn grouped_gemm_masked_matches_reference() {
        const M: usize = 4;
        const G: usize = 2;
        let (akb, bkb, bnb) = (K / BLK, K / BLK, N / BLK);
        let a_bytes = rand_fp8(G * M * K, 3);
        let a_scale = rand_scales(G * M * akb, 300);
        let b_bytes = rand_fp8(G * N * K, 4);
        let b_scale = rand_scales(G * bnb * bkb, 400);
        let masked_m = vec![3i32, 2i32];
        let ob: Vec<bf16> = vec![bf16::from_f32(0.0); G * M * N];

        let a = fp8(&a_bytes, &[G, M, K], &a_scale, 1, BLK);
        let b = fp8(&b_bytes, &[G, N, K], &b_scale, BLK, BLK);
        let out = TensorMut { ptr: dptr(&ob), desc: desc(DType::Bf16, &[G, M, N]), device: dev(), lifetime: PhantomData };
        let mm = TensorRef { ptr: dptr(&masked_m), desc: desc(DType::I32, &[G]), device: dev(), lifetime: PhantomData };
        // SAFETY: all pointers address the host Vecs above, sized to the shapes.
        unsafe { run::<bf16>(&out, &a, &b, &GroupedForm::Masked { masked_m: mm, expected_m: 2 }, (1, BLK), (BLK, BLK)) };

        for g in 0..G {
            let valid = masked_m[g] as usize;
            for r in 0..valid {
                let row_g = g * M + r;
                for ni in 0..N {
                    let mut acc = 0f32;
                    for c in 0..K {
                        let av = fp8_e4m3_to_f32(a_bytes[row_g * K + c]) * a_scale[row_g * akb + c / BLK];
                        let bv = fp8_e4m3_to_f32(b_bytes[(g * N + ni) * K + c])
                            * b_scale[g * bnb * bkb + (ni / BLK) * bkb + c / BLK];
                        acc += av * bv;
                    }
                    let w = bf16::from_f32(acc).to_f32();
                    let got = ob[row_g * N + ni].to_f32();
                    assert!((got - w).abs() <= TOL + TOL * w.abs(), "masked g{g} r{r} n{ni}: {got} vs {w}");
                }
            }
        }
    }

    /// Dense form: `out[m,n] = a[m,k] · b[n,k]ᵀ`, single group, arbitrary M
    /// (here M=5, not a multiple of 128), whole `[m, n]` compared.
    #[test]
    fn quant_gemm_matches_reference() {
        const M: usize = 5;
        let (akb, bkb) = (K / BLK, K / BLK);
        let a_bytes = rand_fp8(M * K, 5);
        let a_scale = rand_scales(M * akb, 500);
        let b_bytes = rand_fp8(N * K, 6);
        let b_scale = rand_scales((N / BLK) * bkb, 600);
        let ob: Vec<bf16> = vec![bf16::from_f32(0.0); M * N];

        let a = fp8(&a_bytes, &[M, K], &a_scale, 1, BLK);
        let b = fp8(&b_bytes, &[N, K], &b_scale, BLK, BLK);
        let out = TensorMut { ptr: dptr(&ob), desc: desc(DType::Bf16, &[M, N]), device: dev(), lifetime: PhantomData };
        // SAFETY: all pointers address the host Vecs above, sized to the shapes.
        unsafe { run_dense::<bf16>(&out, &a, &b, (1, BLK), (BLK, BLK)) };

        for r in 0..M {
            for ni in 0..N {
                let mut acc = 0f32;
                for c in 0..K {
                    let av = fp8_e4m3_to_f32(a_bytes[r * K + c]) * a_scale[r * akb + c / BLK];
                    let bv = fp8_e4m3_to_f32(b_bytes[ni * K + c])
                        * b_scale[(ni / BLK) * bkb + c / BLK];
                    acc += av * bv;
                }
                let w = bf16::from_f32(acc).to_f32();
                let got = ob[r * N + ni].to_f32();
                assert!((got - w).abs() <= TOL + TOL * w.abs(), "dense r{r} n{ni}: {got} vs {w}");
            }
        }
    }

    /// Plain float `gemm`: `out[m,n] = a[m,k] · b[n,k]ᵀ` over bf16 operands (no
    /// quantization), arbitrary M, compared to an independent f32 dot.
    #[test]
    fn gemm_matches_reference() {
        const M: usize = 5;
        let av: Vec<bf16> = (0..M * K).map(|i| bf16::from_f32(unit(i) - 0.5)).collect();
        let bv: Vec<bf16> = (0..N * K).map(|i| bf16::from_f32(unit(i + 7) - 0.5)).collect();
        let ob: Vec<bf16> = vec![bf16::from_f32(0.0); M * N];

        let a = TensorRef { ptr: dptr(&av), desc: desc(DType::Bf16, &[M, K]), device: dev(), lifetime: PhantomData };
        let b = TensorRef { ptr: dptr(&bv), desc: desc(DType::Bf16, &[N, K]), device: dev(), lifetime: PhantomData };
        let out = TensorMut { ptr: dptr(&ob), desc: desc(DType::Bf16, &[M, N]), device: dev(), lifetime: PhantomData };
        // SAFETY: all pointers address the host Vecs above, sized to the shapes.
        unsafe { run_gemm::<bf16>(&out, &a, &b) };

        for r in 0..M {
            for ni in 0..N {
                let mut acc = 0f32;
                for c in 0..K {
                    acc += av[r * K + c].to_f32() * bv[ni * K + c].to_f32();
                }
                let w = bf16::from_f32(acc).to_f32();
                let got = ob[r * N + ni].to_f32();
                assert!((got - w).abs() <= TOL + TOL * w.abs(), "gemm r{r} n{ni}: {got} vs {w}");
            }
        }
    }
}
