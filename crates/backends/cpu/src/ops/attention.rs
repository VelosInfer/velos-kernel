//! `Attention` group: scalar reference paged-prefill.
//!
//! This is the "correct first" oracle for paged-prefill attention: a plain f32
//! implementation of the same math a fused GPU kernel computes, walking the
//! ragged batch and the paged KV cache directly. It is written for clarity, not
//! speed — one request, head, query row and KV position at a time — so other
//! backends can be conformance-tested against it.
//!
//! Semantics per (row, head): `softmax(sm_scale · q·kᵀ)` over the allowed KV
//! positions, then the weighted sum of V. Grouped-query attention maps query
//! head `h` to KV head `h / (num_qo_heads / num_kv_heads)`. Causal masking
//! aligns each request's `qo_len` query rows to the tail of its `kv_len`
//! context (query `p` attends to `j <= kv_len - qo_len + p`). Accumulation is in
//! f32 regardless of storage dtype (`kernel-api.md` §4.2); the optional
//! log-sum-exp is returned in natural log.
//!
//! Schedulerless: the workspace query reports zero and `prepare` returns a
//! handle carrying only the batch fingerprint (so the executor's shape check
//! still fires). `context.rs` advertises
//! [`OpGroup::Attention`](hal_api::device::OpGroup::Attention) accordingly.

use std::any::Any;

use hal_api::dtype::DType;
use hal_api::element::{bf16, f16, Element};
use hal_api::error::{KernelError, Result};
use hal_api::ops::attention::{
    AttentionOps, AttentionPrepared, KvLayout, PagedAttnWorkspace, PagedAttnWorkspaceSizes,
    PagedPrefillData, PagedPrefillShape, PagedRagged, ShapeFingerprint,
};
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::DevicePtr;

use super::{detach, detach_mut, host_ptr, CpuKernels, Raw};
use crate::stream::submit;

/// Preparation handle: carries only the batch fingerprint. There is no
/// scheduling state — the reference walks the batch itself at launch time.
struct PreparedShape {
    fingerprint: ShapeFingerprint,
}

impl AttentionPrepared for PreparedShape {
    fn fingerprint(&self) -> ShapeFingerprint {
        self.fingerprint
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

const OP: &str = "paged_prefill";

impl AttentionOps for CpuKernels {
    fn prepare_paged_prefill_workspace_size(
        &self,
        _shape: &PagedPrefillShape,
        _ragged: &PagedRagged<'_>,
    ) -> Result<PagedAttnWorkspaceSizes> {
        // Schedulerless reference: no persistent scratch.
        Ok(PagedAttnWorkspaceSizes {
            device_int_bytes: 0,
            device_float_bytes: 0,
            host_int_bytes: 0,
        })
    }

    fn prepare_paged_prefill(
        &self,
        shape: &PagedPrefillShape,
        ragged: &PagedRagged<'_>,
        _ws: PagedAttnWorkspace<'_>,
        _lc: &LaunchCtx<'_>,
    ) -> Result<(Box<dyn AttentionPrepared>, LaunchInfo)> {
        // Schedulerless: the handle carries only the fingerprint; the reference
        // has a single implementation, reported to match the launch.
        Ok((
            Box::new(PreparedShape {
                fingerprint: ShapeFingerprint::of(shape, ragged),
            }),
            LaunchInfo::with_variant("scalar"),
        ))
    }

    fn paged_prefill(
        &self,
        shape: &PagedPrefillShape,
        ragged: &PagedRagged<'_>,
        data: &PagedPrefillData<'_>,
        _prepared: &dyn AttentionPrepared,
        _ws: PagedAttnWorkspace<'_>,
        lc: &LaunchCtx<'_>, // inline execution (or recorded)
    ) -> Result<LaunchInfo> {
        // Device + dtype agreement across q/k/v/out (layout is free here: the
        // paged K/V are addressed through explicit strides, not a descriptor).
        let dev = self.device;
        for d in [data.q.device, data.k.device, data.v.device, data.out.device] {
            if d != dev {
                return Err(KernelError::DeviceMismatch { op: OP, expected: dev, actual: d });
            }
        }
        let dt = data.out.desc.dtype;
        for other in [data.q.desc.dtype, data.k.desc.dtype, data.v.desc.dtype] {
            if other != dt {
                return Err(KernelError::DTypeMismatch { op: OP, expected: dt, actual: other });
            }
        }
        // SAFETY: pointers come from this backend's allocator (host addresses),
        // the shapes/strides describe in-bounds elements, and dtype dispatch
        // matches the storage type below.
        let kernel: PrefillFn = match dt {
            DType::F32 => prefill::<f32>,
            DType::F16 => prefill::<f16>,
            DType::Bf16 => prefill::<bf16>,
            other => {
                return Err(KernelError::UnsupportedConfig {
                    op: OP,
                    detail: format!("paged_prefill reference supports F32/F16/Bf16, got {other:?}"),
                })
            }
        };
        let (shape, ragged, data) = (*shape, RecordedRagged::of(ragged), detach_data(data));
        submit(lc, move || unsafe { kernel(&shape, &ragged.view(), &data) });
        Ok(LaunchInfo::with_variant("scalar"))
    }
}

// ── recording support ───────────────────────────────────────────────────────

/// The dtype-monomorphised kernel, picked before submission.
type PrefillFn = unsafe fn(&PagedPrefillShape, &PagedRagged<'_>, &PagedPrefillData<'_>);

/// [`PagedRagged`] with its two host slices held as raw (pointer, length), so a
/// recorded launch can own it. A replay rebuilds the slices from the same
/// addresses and so reads whatever the caller's arrays hold *then* — the same
/// thing a captured host→device copy of them would do.
struct RecordedRagged {
    qo_indptr_host: Raw<(*const i32, usize)>,
    kv_page_indptr_host: Raw<(*const i32, usize)>,
    qo_indptr: DevicePtr,
    page_indptr: DevicePtr,
    page_indices: DevicePtr,
    last_page_len: DevicePtr,
    page_size: u32,
    layout: KvLayout,
}

impl RecordedRagged {
    fn of(r: &PagedRagged<'_>) -> Self {
        Self {
            qo_indptr_host: Raw((r.qo_indptr_host.as_ptr(), r.qo_indptr_host.len())),
            kv_page_indptr_host: Raw((r.kv_page_indptr_host.as_ptr(), r.kv_page_indptr_host.len())),
            qo_indptr: r.qo_indptr,
            page_indptr: r.page_indptr,
            page_indices: r.page_indices,
            last_page_len: r.last_page_len,
            page_size: r.page_size,
            layout: r.layout,
        }
    }

    /// # Safety
    ///
    /// Both host arrays must still be alive at their recorded addresses.
    unsafe fn view(&self) -> PagedRagged<'_> {
        let (qo, qo_len) = *self.qo_indptr_host.get();
        let (kv, kv_len) = *self.kv_page_indptr_host.get();
        PagedRagged {
            // SAFETY: the caller's obligation above.
            qo_indptr_host: unsafe { std::slice::from_raw_parts(qo, qo_len) },
            kv_page_indptr_host: unsafe { std::slice::from_raw_parts(kv, kv_len) },
            qo_indptr: self.qo_indptr,
            page_indptr: self.page_indptr,
            page_indices: self.page_indices,
            last_page_len: self.last_page_len,
            page_size: self.page_size,
            layout: self.layout,
        }
    }
}

/// [`detach`] for every view inside the launch's data operands.
fn detach_data(d: &PagedPrefillData<'_>) -> PagedPrefillData<'static> {
    PagedPrefillData {
        q: detach(d.q),
        q_stride_row: d.q_stride_row,
        q_stride_head: d.q_stride_head,
        k: detach(d.k),
        v: detach(d.v),
        k_strides: d.k_strides,
        v_strides: d.v_strides,
        out: detach_mut(&d.out),
        lse: d.lse,
        sm_scale: d.sm_scale,
    }
}

/// f32-accumulated paged-prefill for storage type `E`. Walks the ragged batch
/// (`qo_indptr` / `page_indptr` host slices), gathers each request's KV from its
/// pages, and writes `[total_qo_rows, num_qo_heads, head_dim]` contiguous output.
///
/// # Safety
///
/// All pointers must be valid host addresses for the elements the shape,
/// strides and page table address.
unsafe fn prefill<E: Element>(
    shape: &PagedPrefillShape,
    ragged: &PagedRagged<'_>,
    data: &PagedPrefillData<'_>,
) {
    unsafe {
        let head_dim = shape.head_dim as usize;
        let num_qo_heads = shape.num_qo_heads as usize;
        let num_kv_heads = shape.num_kv_heads as usize;
        let group = num_qo_heads / num_kv_heads.max(1);
        let page_size = ragged.page_size as usize;
        let batch = shape.batch_size as usize;
        let sm_scale = if data.sm_scale > 0.0 {
            data.sm_scale
        } else {
            1.0 / (head_dim as f32).sqrt()
        };

        let qo_indptr = ragged.qo_indptr_host;
        let page_indptr = ragged.kv_page_indptr_host;
        let page_indices = host_ptr(ragged.page_indices) as *const i32;
        let last_page_len = host_ptr(ragged.last_page_len) as *const i32;

        let qp = host_ptr(data.q.ptr) as *const E;
        let kp = host_ptr(data.k.ptr) as *const E;
        let vp = host_ptr(data.v.ptr) as *const E;
        let op = host_ptr(data.out.ptr) as *mut E;
        let lse = data.lse.map(|p| host_ptr(p) as *mut f32);

        // KV element offset for (page, slot, kvh, d); head_dim is the unit axis.
        // The layout decides whether the slot or the kv-head axis is `dim1`.
        let kv_off = |s: [i64; 3], page: usize, slot: usize, kvh: usize, d: usize| -> usize {
            let (dim1, dim2) = match ragged.layout {
                KvLayout::Nhd => (slot as i64, kvh as i64),
                KvLayout::Hnd => (kvh as i64, slot as i64),
            };
            (page as i64 * s[0] + dim1 * s[1] + dim2 * s[2] + d as i64) as usize
        };

        for i in 0..batch {
            let qo_start = qo_indptr[i] as usize;
            let qo_len = (qo_indptr[i + 1] - qo_indptr[i]) as usize;
            let pg_start = page_indptr[i] as usize;
            let npg = (page_indptr[i + 1] - page_indptr[i]) as usize;
            let kv_len = if npg == 0 {
                0
            } else {
                (npg - 1) * page_size + (*last_page_len.add(i)) as usize
            };
            // PREFILL_INNER_PLACEHOLDER
            for p in 0..qo_len {
                let row = qo_start + p;
                let q_base = row as i64 * data.q_stride_row;
                for h in 0..num_qo_heads {
                    let kvh = h / group;
                    let out_base = (row * num_qo_heads + h) * head_dim;
                    // Inclusive index of the last KV position this query attends.
                    let allowed = if shape.causal {
                        kv_len as isize - qo_len as isize + p as isize
                    } else {
                        kv_len as isize - 1
                    };
                    if allowed < 0 {
                        for d in 0..head_dim {
                            *op.add(out_base + d) = E::from_f32(0.0);
                        }
                        if let Some(l) = lse {
                            *l.add(row * num_qo_heads + h) = f32::NEG_INFINITY;
                        }
                        continue;
                    }
                    let limit = allowed as usize;
                    let qh_base = q_base + h as i64 * data.q_stride_head;

                    // page/slot for a linear KV position within this request.
                    let locate = |j: usize| -> (usize, usize) {
                        let page = *page_indices.add(pg_start + j / page_size) as usize;
                        (page, j % page_size)
                    };

                    let mut scores = Vec::with_capacity(limit + 1);
                    for j in 0..=limit {
                        let (page, slot) = locate(j);
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            let qv = (*qp.add((qh_base + d as i64) as usize)).to_f32();
                            let kv = (*kp.add(kv_off(data.k_strides, page, slot, kvh, d))).to_f32();
                            dot += qv * kv;
                        }
                        scores.push(dot * sm_scale);
                    }

                    let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut denom = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - m).exp();
                        denom += *s;
                    }
                    for d in 0..head_dim {
                        let mut acc = 0.0f32;
                        for (j, &w) in scores.iter().enumerate() {
                            let (page, slot) = locate(j);
                            acc += w * (*vp.add(kv_off(data.v_strides, page, slot, kvh, d))).to_f32();
                        }
                        *op.add(out_base + d) = E::from_f32(acc / denom);
                    }
                    if let Some(l) = lse {
                        *l.add(row * num_qo_heads + h) = m + denom.ln();
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::marker::PhantomData;

    use hal_api::device::{DeviceId, DeviceKind};
    use hal_api::element::bf16;
    use hal_api::ops::attention::KvLayout;
    use hal_api::shape::{Layout, Shape, MAX_RANK};
    use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};

    use super::*;

    const HEAD_DIM: usize = 8;
    const PAGE_SIZE: usize = 16;
    const TOL: f32 = 2e-2;

    /// One request: `qo` query rows attending `kv` cached tokens (one page each).
    #[derive(Clone, Copy)]
    struct Req {
        qo: usize,
        kv: usize,
    }

    fn dev() -> DeviceId {
        DeviceId { kind: DeviceKind::Cpu, index: 0 }
    }

    fn dptr<T>(v: &[T]) -> DevicePtr {
        DevicePtr { base: v.as_ptr() as u64, byte_offset: 0 }
    }

    fn desc(dims: &[usize]) -> TensorDesc {
        let mut shape = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
        shape.dims[..dims.len()].copy_from_slice(dims);
        TensorDesc { dtype: bf16::DTYPE, shape, layout: Layout::Contiguous }
    }

    /// Deterministic small pseudo-random value in ~[-0.5, 0.5].
    fn sample(seed: usize) -> f32 {
        let mut x = (seed as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        ((x & 0xFFFF) as f32 / 65535.0) - 0.5
    }

    /// Naive f32 attention over the same bf16-rounded operands the kernel reads.
    fn oracle(reqs: &[Req], nqo: usize, nkv: usize, causal: bool, q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        let group = nqo / nkv;
        let total: usize = reqs.iter().map(|r| r.qo).sum();
        let mut out = vec![0.0f32; total * nqo * HEAD_DIM];
        let qi = |row: usize, h: usize, d: usize| (row * nqo + h) * HEAD_DIM + d;
        let ki = |page: usize, slot: usize, kvh: usize, d: usize| ((page * PAGE_SIZE + slot) * nkv + kvh) * HEAD_DIM + d;
        let mut row0 = 0;
        for (page, req) in reqs.iter().enumerate() {
            for p in 0..req.qo {
                let row = row0 + p;
                for h in 0..nqo {
                    let kvh = h / group;
                    let limit = if causal { req.kv - req.qo + p } else { req.kv - 1 };
                    let mut s = Vec::with_capacity(limit + 1);
                    for j in 0..=limit {
                        let mut dot = 0.0f32;
                        for d in 0..HEAD_DIM {
                            dot += q[qi(row, h, d)] * k[ki(page, j, kvh, d)];
                        }
                        s.push(dot * scale);
                    }
                    let m = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut denom = 0.0f32;
                    for x in &mut s {
                        *x = (*x - m).exp();
                        denom += *x;
                    }
                    for d in 0..HEAD_DIM {
                        let mut acc = 0.0f32;
                        for (j, &w) in s.iter().enumerate() {
                            acc += w * v[ki(page, j, kvh, d)];
                        }
                        out[qi(row, h, d)] = acc / denom;
                    }
                }
            }
            row0 += req.qo;
        }
        out
    }
    // ATTN_TEST_RUN_PLACEHOLDER
    /// Builds host operands, runs [`prefill`] directly (no Executor / stream),
    /// and checks the bf16 output against the f32 [`oracle`]. One page per
    /// request keeps the block table trivial (`kv <= PAGE_SIZE`).
    fn run_case(name: &str, reqs: &[Req], nqo: usize, nkv: usize, causal: bool) {
        assert_eq!(nqo % nkv, 0);
        let batch = reqs.len();
        let total: usize = reqs.iter().map(|r| r.qo).sum();
        let num_pages = batch;

        let mut qo_indptr = vec![0i32];
        let mut page_indptr = vec![0i32];
        for (i, r) in reqs.iter().enumerate() {
            qo_indptr.push(qo_indptr[i] + r.qo as i32);
            page_indptr.push(page_indptr[i] + 1);
        }
        let page_indices: Vec<i32> = (0..num_pages as i32).collect();
        let last_page_len: Vec<i32> = reqs.iter().map(|r| r.kv as i32).collect();

        // f32 operands rounded through bf16 so the oracle sees what the kernel does.
        let round = |x: f32| bf16::from_f32(x).to_f32();
        let qf: Vec<f32> = (0..total * nqo * HEAD_DIM).map(|i| round(sample(i))).collect();
        let kvn = num_pages * PAGE_SIZE * nkv * HEAD_DIM;
        let kf: Vec<f32> = (0..kvn).map(|i| round(sample(1_000_000 + i))).collect();
        let vf: Vec<f32> = (0..kvn).map(|i| round(sample(2_000_000 + i))).collect();

        let qb: Vec<bf16> = qf.iter().map(|&x| bf16::from_f32(x)).collect();
        let kb: Vec<bf16> = kf.iter().map(|&x| bf16::from_f32(x)).collect();
        let vb: Vec<bf16> = vf.iter().map(|&x| bf16::from_f32(x)).collect();
        // Written by the kernel through a raw pointer, so the binding is not `mut`.
        let ob: Vec<bf16> = vec![bf16::from_f32(0.0); total * nqo * HEAD_DIM];

        let shape = PagedPrefillShape {
            total_qo_rows: total as u32,
            batch_size: batch as u32,
            num_qo_heads: nqo as u32,
            num_kv_heads: nkv as u32,
            head_dim: HEAD_DIM as u32,
            page_size: PAGE_SIZE as u32,
            causal,
        };
        let kv_strides = [
            (PAGE_SIZE * nkv * HEAD_DIM) as i64,
            (nkv * HEAD_DIM) as i64,
            HEAD_DIM as i64,
        ];
        let ragged = PagedRagged {
            qo_indptr_host: &qo_indptr,
            kv_page_indptr_host: &page_indptr,
            qo_indptr: dptr(&qo_indptr),
            page_indptr: dptr(&page_indptr),
            page_indices: dptr(&page_indices),
            last_page_len: dptr(&last_page_len),
            page_size: PAGE_SIZE as u32,
            layout: KvLayout::Nhd,
        };
        // ATTN_TEST_TAIL_PLACEHOLDER
        let data = PagedPrefillData {
            q: TensorRef { ptr: dptr(&qb), desc: desc(&[total, nqo, HEAD_DIM]), device: dev(), lifetime: PhantomData },
            q_stride_row: (nqo * HEAD_DIM) as i64,
            q_stride_head: HEAD_DIM as i64,
            k: TensorRef { ptr: dptr(&kb), desc: desc(&[num_pages, PAGE_SIZE, nkv, HEAD_DIM]), device: dev(), lifetime: PhantomData },
            v: TensorRef { ptr: dptr(&vb), desc: desc(&[num_pages, PAGE_SIZE, nkv, HEAD_DIM]), device: dev(), lifetime: PhantomData },
            k_strides: kv_strides,
            v_strides: kv_strides,
            out: TensorMut { ptr: dptr(&ob), desc: desc(&[total, nqo, HEAD_DIM]), device: dev(), lifetime: PhantomData },
            lse: None,
            sm_scale: 1.0f32 / (HEAD_DIM as f32).sqrt(),
        };

        // SAFETY: every pointer addresses one of the host Vecs above, each sized
        // to the shape; `ob` is written and read only after the call returns.
        unsafe { prefill::<bf16>(&shape, &ragged, &data) };

        let want = oracle(reqs, nqo, nkv, causal, &qf, &kf, &vf);
        for (i, (&g, &w)) in ob.iter().zip(&want).enumerate() {
            let g = g.to_f32();
            let e = (g - w).abs();
            assert!(
                e <= TOL + TOL * w.abs(),
                "[{name}] mismatch at {i}: got {g}, want {w} (|err| {e})",
            );
        }
    }

    #[test]
    fn decode_single_row() {
        run_case("decode", &[Req { qo: 1, kv: 5 }], 2, 2, true);
    }

    #[test]
    fn prefill_causal() {
        run_case("prefill_causal", &[Req { qo: 4, kv: 4 }], 2, 2, true);
    }

    #[test]
    fn prefill_non_causal() {
        run_case("prefill_non_causal", &[Req { qo: 4, kv: 7 }], 2, 2, false);
    }

    #[test]
    fn mixed_prefill_and_decode_gqa() {
        run_case("mixed_gqa", &[Req { qo: 3, kv: 6 }, Req { qo: 1, kv: 9 }], 4, 2, true);
    }
}
