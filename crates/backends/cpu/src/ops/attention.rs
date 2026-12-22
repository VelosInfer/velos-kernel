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
    PagedPrefillData, PagedPrefillLimits, PagedPrefillShape, PagedRagged, QsaCompressKArgs,
    QsaIndexerSelectArgs, QsaSparseAttentionArgs, ShapeFingerprint,
};
use hal_api::ops::gated_delta::PAD_STATE_SLOT;
use hal_api::shape::Layout;
use hal_api::stream::{LaunchCtx, LaunchInfo};

use super::{host_ptr, CpuKernels};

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

    fn paged_prefill_workspace_bound(&self, _limits: &PagedPrefillLimits) -> Result<PagedAttnWorkspaceSizes> {
        Ok(PagedAttnWorkspaceSizes { device_int_bytes: 0, device_float_bytes: 0, host_int_bytes: 0 })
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
        _lc: &LaunchCtx<'_>, // inline execution: stream ordering is trivial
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
        match dt {
            DType::F32 => unsafe { prefill::<f32>(shape, ragged, data) },
            DType::F16 => unsafe { prefill::<f16>(shape, ragged, data) },
            DType::Bf16 => unsafe { prefill::<bf16>(shape, ragged, data) },
            other => {
                return Err(KernelError::UnsupportedConfig {
                    op: OP,
                    detail: format!("paged_prefill reference supports F32/F16/Bf16, got {other:?}"),
                })
            }
        }
        Ok(LaunchInfo::with_variant("scalar"))
    }

    fn qsa_compress_k_append(
        &self,
        args: QsaCompressKArgs<'_>,
        _lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "qsa_compress_k_append";

        let dev = self.device;
        for d in [
            args.k_raw.device,
            args.positions.device,
            args.k_norm_weight.device,
            args.comp_k_cache.device,
            args.tail_k_pool.device,
            args.tail_pos_pool.device,
        ] {
            if d != dev {
                return Err(KernelError::DeviceMismatch { op: OP, expected: dev, actual: d });
            }
        }
        for (name, layout) in [
            ("k_raw", args.k_raw.desc.layout),
            ("positions", args.positions.desc.layout),
            ("k_norm_weight", args.k_norm_weight.desc.layout),
            ("tail_k_pool", args.tail_k_pool.desc.layout),
            ("tail_pos_pool", args.tail_pos_pool.desc.layout),
        ] {
            if layout != Layout::Contiguous {
                return Err(KernelError::UnsupportedConfig {
                    op: OP,
                    detail: format!("{name} must be contiguous"),
                });
            }
        }
        let dt = args.k_raw.desc.dtype;
        for other in [
            args.k_norm_weight.desc.dtype,
            args.comp_k_cache.desc.dtype,
            args.tail_k_pool.desc.dtype,
        ] {
            if other != dt {
                return Err(KernelError::DTypeMismatch { op: OP, expected: dt, actual: other });
            }
        }
        for other in [args.positions.desc.dtype, args.tail_pos_pool.desc.dtype] {
            if other != DType::I32 {
                return Err(KernelError::DTypeMismatch { op: OP, expected: DType::I32, actual: other });
            }
        }
        if args.compress_ratio < 2 {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!("compress_ratio must be >= 2, got {}", args.compress_ratio),
            });
        }
        if args.comp_k_strides[0] < 0 || args.comp_k_strides[1] < 0 {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!("comp_k_strides must be non-negative, got {:?}", args.comp_k_strides),
            });
        }
        let g = args.compress_ratio as usize;
        let ps = args.pool_size as usize;
        if args.k_raw.desc.shape.rank != 2 {
            return Err(KernelError::ShapeMismatch {
                op: OP,
                expected: "k_raw [T, D_idx]".into(),
                actual: format!("{:?}", &args.k_raw.desc.shape.dims[..args.k_raw.desc.shape.rank as usize]),
            });
        }
        let (t, d_idx) = (args.k_raw.desc.shape.dims[0], args.k_raw.desc.shape.dims[1]);
        if d_idx == 0 {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: "k_raw head dim D_idx must be > 0".into(),
            });
        }
        let check_shape = |name: &str, desc: &hal_api::tensor::TensorDesc, want: &[usize]| -> Result<()> {
            let got = &desc.shape.dims[..desc.shape.rank as usize];
            if got != want {
                return Err(KernelError::ShapeMismatch {
                    op: OP,
                    expected: format!("{name} {want:?}"),
                    actual: format!("{got:?}"),
                });
            }
            Ok(())
        };
        check_shape("positions", &args.positions.desc, &[t])?;
        check_shape("k_norm_weight", &args.k_norm_weight.desc, &[d_idx])?;
        check_shape("tail_k_pool", &args.tail_k_pool.desc, &[ps, g - 1, d_idx])?;
        check_shape("tail_pos_pool", &args.tail_pos_pool.desc, &[ps, g - 1])?;

        if args.rope.rotary_dim % 2 != 0 || args.rope.rotary_dim > d_idx {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!(
                    "rope.rotary_dim must be even and <= D_idx ({d_idx}), got {}",
                    args.rope.rotary_dim
                ),
            });
        }
        if !args.rope.rope_scale.is_finite() || args.rope.rope_scale == 0.0 {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!("rope.rope_scale must be finite and non-zero, got {}", args.rope.rope_scale),
            });
        }
        let num_seqs = check_qsa_ragged(OP, &args.ragged, t)?;
        if args.tail_slots_host.len() != num_seqs {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!(
                    "tail_slots_host len {} != num_sequences {num_seqs}",
                    args.tail_slots_host.len()
                ),
            });
        }
        for &slot in args.tail_slots_host {
            if slot != PAD_STATE_SLOT && (slot < 0 || slot as usize >= ps) {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: format!("tail slot {slot} out of range for pool_size={ps}"),
                });
            }
        }

        match dt {
            DType::F32 => unsafe { qsa_compress_k_append_run::<f32>(&args, d_idx, g) }?,
            DType::F16 => unsafe { qsa_compress_k_append_run::<f16>(&args, d_idx, g) }?,
            DType::Bf16 => unsafe { qsa_compress_k_append_run::<bf16>(&args, d_idx, g) }?,
            other => {
                return Err(KernelError::UnsupportedConfig {
                    op: OP,
                    detail: format!("qsa_compress_k_append supports F32/F16/Bf16, got {other:?}"),
                })
            }
        }
        Ok(LaunchInfo::with_variant("scalar_qsa_compress_k_append"))
    }

    fn qsa_indexer_select(
        &self,
        args: QsaIndexerSelectArgs<'_>,
        _lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "qsa_indexer_select";

        let dev = self.device;
        for d in [
            args.q.device,
            args.positions.device,
            args.comp_k_cache.device,
            args.out_blocks.device,
        ] {
            if d != dev {
                return Err(KernelError::DeviceMismatch { op: OP, expected: dev, actual: d });
            }
        }
        for (name, layout) in [
            ("q", args.q.desc.layout),
            ("positions", args.positions.desc.layout),
            ("out_blocks", args.out_blocks.desc.layout),
        ] {
            if layout != Layout::Contiguous {
                return Err(KernelError::UnsupportedConfig {
                    op: OP,
                    detail: format!("{name} must be contiguous"),
                });
            }
        }
        let dt = args.q.desc.dtype;
        if args.comp_k_cache.desc.dtype != dt {
            return Err(KernelError::DTypeMismatch {
                op: OP,
                expected: dt,
                actual: args.comp_k_cache.desc.dtype,
            });
        }
        for other in [args.positions.desc.dtype, args.out_blocks.desc.dtype] {
            if other != DType::I32 {
                return Err(KernelError::DTypeMismatch { op: OP, expected: DType::I32, actual: other });
            }
        }
        if args.compress_ratio < 2 {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!("compress_ratio must be >= 2, got {}", args.compress_ratio),
            });
        }
        if args.block_budget == 0 {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: "block_budget must be >= 1".into(),
            });
        }
        if args.comp_k_strides[0] < 0 || args.comp_k_strides[1] < 0 {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!("comp_k_strides must be non-negative, got {:?}", args.comp_k_strides),
            });
        }
        if args.q.desc.shape.rank != 3 {
            return Err(KernelError::ShapeMismatch {
                op: OP,
                expected: "q [T, H_idx, D_idx]".into(),
                actual: format!("{:?}", &args.q.desc.shape.dims[..args.q.desc.shape.rank as usize]),
            });
        }
        let (t, h_idx, d_idx) = (
            args.q.desc.shape.dims[0],
            args.q.desc.shape.dims[1],
            args.q.desc.shape.dims[2],
        );
        if h_idx == 0 || d_idx == 0 {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: "H_idx and D_idx must be > 0".into(),
            });
        }
        let budget = args.block_budget as usize;
        if args.positions.desc.shape.rank != 1 || args.positions.desc.shape.dims[0] != t {
            return Err(KernelError::ShapeMismatch {
                op: OP,
                expected: format!("positions [{t}]"),
                actual: format!("{:?}", &args.positions.desc.shape.dims[..args.positions.desc.shape.rank as usize]),
            });
        }
        if args.out_blocks.desc.shape.rank != 2
            || args.out_blocks.desc.shape.dims[0] != t
            || args.out_blocks.desc.shape.dims[1] != budget
        {
            return Err(KernelError::ShapeMismatch {
                op: OP,
                expected: format!("out_blocks [{t}, {budget}]"),
                actual: format!("{:?}", &args.out_blocks.desc.shape.dims[..args.out_blocks.desc.shape.rank as usize]),
            });
        }
        check_qsa_ragged(OP, &args.ragged, t)?;

        match dt {
            DType::F32 => unsafe { qsa_indexer_select_run::<f32>(&args, h_idx, d_idx, budget) }?,
            DType::F16 => unsafe { qsa_indexer_select_run::<f16>(&args, h_idx, d_idx, budget) }?,
            DType::Bf16 => unsafe { qsa_indexer_select_run::<bf16>(&args, h_idx, d_idx, budget) }?,
            other => {
                return Err(KernelError::UnsupportedConfig {
                    op: OP,
                    detail: format!("qsa_indexer_select supports F32/F16/Bf16, got {other:?}"),
                })
            }
        }
        Ok(LaunchInfo::with_variant("scalar_qsa_indexer_select"))
    }

    fn qsa_sparse_paged_attention(
        &self,
        args: QsaSparseAttentionArgs<'_>,
        _lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "qsa_sparse_paged_attention";

        let dev = self.device;
        for d in [
            args.q.device,
            args.positions.device,
            args.selected_blocks.device,
            args.k_cache.device,
            args.v_cache.device,
            args.out.device,
        ] {
            if d != dev {
                return Err(KernelError::DeviceMismatch { op: OP, expected: dev, actual: d });
            }
        }
        for (name, layout) in [
            ("q", args.q.desc.layout),
            ("positions", args.positions.desc.layout),
            ("selected_blocks", args.selected_blocks.desc.layout),
            ("out", args.out.desc.layout),
        ] {
            if layout != Layout::Contiguous {
                return Err(KernelError::UnsupportedConfig {
                    op: OP,
                    detail: format!("{name} must be contiguous"),
                });
            }
        }
        let dt = args.q.desc.dtype;
        for other in [args.k_cache.desc.dtype, args.v_cache.desc.dtype, args.out.desc.dtype] {
            if other != dt {
                return Err(KernelError::DTypeMismatch { op: OP, expected: dt, actual: other });
            }
        }
        for other in [args.positions.desc.dtype, args.selected_blocks.desc.dtype] {
            if other != DType::I32 {
                return Err(KernelError::DTypeMismatch { op: OP, expected: DType::I32, actual: other });
            }
        }
        if args.compress_ratio < 2 {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!("compress_ratio must be >= 2, got {}", args.compress_ratio),
            });
        }
        if args.q.desc.shape.rank != 3 || args.out.desc.shape != args.q.desc.shape {
            return Err(KernelError::ShapeMismatch {
                op: OP,
                expected: "q/out [T, H_q, D]".into(),
                actual: format!(
                    "q {:?}, out {:?}",
                    &args.q.desc.shape.dims[..args.q.desc.shape.rank as usize],
                    &args.out.desc.shape.dims[..args.out.desc.shape.rank as usize],
                ),
            });
        }
        let (t, h_q, head_dim) = (
            args.q.desc.shape.dims[0],
            args.q.desc.shape.dims[1],
            args.q.desc.shape.dims[2],
        );
        if h_q == 0 || head_dim == 0 {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: "H_q and D must be > 0".into(),
            });
        }
        if args.positions.desc.shape.rank != 1 || args.positions.desc.shape.dims[0] != t {
            return Err(KernelError::ShapeMismatch {
                op: OP,
                expected: format!("positions [{t}]"),
                actual: format!("{:?}", &args.positions.desc.shape.dims[..args.positions.desc.shape.rank as usize]),
            });
        }
        if args.selected_blocks.desc.shape.rank != 2 || args.selected_blocks.desc.shape.dims[0] != t {
            return Err(KernelError::ShapeMismatch {
                op: OP,
                expected: format!("selected_blocks [{t}, block_budget]"),
                actual: format!(
                    "{:?}",
                    &args.selected_blocks.desc.shape.dims[..args.selected_blocks.desc.shape.rank as usize]
                ),
            });
        }
        let budget = args.selected_blocks.desc.shape.dims[1];
        if args.k_cache.desc.shape.rank != 4 || args.v_cache.desc.shape != args.k_cache.desc.shape {
            return Err(KernelError::ShapeMismatch {
                op: OP,
                expected: "k_cache and v_cache rank 4 with identical shape".into(),
                actual: format!(
                    "k {:?}, v {:?}",
                    &args.k_cache.desc.shape.dims[..args.k_cache.desc.shape.rank as usize],
                    &args.v_cache.desc.shape.dims[..args.v_cache.desc.shape.rank as usize],
                ),
            });
        }
        let kv_dims = &args.k_cache.desc.shape.dims[..4];
        let h_kv = match args.ragged.layout {
            KvLayout::Nhd => kv_dims[2],
            KvLayout::Hnd => kv_dims[1],
        };
        if kv_dims[3] != head_dim || h_kv == 0 || h_q % h_kv != 0 {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!(
                    "incompatible KV cache shape {kv_dims:?} (layout {:?}) for H_q={h_q}, D={head_dim}",
                    args.ragged.layout
                ),
            });
        }
        for (name, st) in [("k_strides", args.k_strides), ("v_strides", args.v_strides)] {
            if st[0] < 0 || st[1] < 0 || st[2] < 0 {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: format!("{name} must be non-negative, got {st:?}"),
                });
            }
        }
        check_qsa_ragged(OP, &args.ragged, t)?;

        match dt {
            DType::F32 => unsafe { qsa_sparse_attn_run::<f32>(&args, h_q, h_kv, head_dim, budget) }?,
            DType::F16 => unsafe { qsa_sparse_attn_run::<f16>(&args, h_q, h_kv, head_dim, budget) }?,
            DType::Bf16 => unsafe { qsa_sparse_attn_run::<bf16>(&args, h_q, h_kv, head_dim, budget) }?,
            other => {
                return Err(KernelError::UnsupportedConfig {
                    op: OP,
                    detail: format!("qsa_sparse_paged_attention supports F32/F16/Bf16, got {other:?}"),
                })
            }
        }
        Ok(LaunchInfo::with_variant("scalar_qsa_sparse_paged_attention"))
    }
}

fn check_qsa_ragged(op: &'static str, ragged: &PagedRagged<'_>, total_tokens: usize) -> Result<usize> {
    if ragged.page_size == 0 {
        return Err(KernelError::InvalidArgument {
            op,
            detail: "ragged.page_size must be >= 1".into(),
        });
    }
    let qo = ragged.qo_indptr_host;
    if qo.is_empty() || qo[0] != 0 || *qo.last().unwrap() as usize != total_tokens {
        return Err(KernelError::InvalidArgument {
            op,
            detail: "qo_indptr_host must be non-empty, start at 0, and end at total_tokens".into(),
        });
    }
    for w in qo.windows(2) {
        if w[1] < w[0] {
            return Err(KernelError::InvalidArgument {
                op,
                detail: "qo_indptr_host must be non-decreasing".into(),
            });
        }
    }
    let num_seqs = qo.len() - 1;
    let pg = ragged.kv_page_indptr_host;
    if pg.len() != num_seqs + 1 || pg[0] != 0 {
        return Err(KernelError::InvalidArgument {
            op,
            detail: format!("kv_page_indptr_host must have len {} and start at 0", num_seqs + 1),
        });
    }
    for w in pg.windows(2) {
        if w[1] < w[0] {
            return Err(KernelError::InvalidArgument {
                op,
                detail: "kv_page_indptr_host must be non-decreasing".into(),
            });
        }
    }
    Ok(num_seqs)
}

unsafe fn qsa_compress_k_append_run<E: Element>(
    args: &QsaCompressKArgs<'_>,
    d_idx: usize,
    g: usize,
) -> Result<()> {
    const OP: &str = "qsa_compress_k_append";
    let units_per_page = args.ragged.page_size as usize;
    let k_raw = host_ptr(args.k_raw.ptr) as *const E;
    let positions = host_ptr(args.positions.ptr) as *const i32;
    let norm_w = host_ptr(args.k_norm_weight.ptr) as *const E;
    let comp_k = host_ptr(args.comp_k_cache.ptr) as *mut E;
    let tail_k = host_ptr(args.tail_k_pool.ptr) as *mut E;
    let tail_pos = host_ptr(args.tail_pos_pool.ptr) as *mut i32;
    let page_indices = host_ptr(args.ragged.page_indices) as *const i32;
    let qo = args.ragged.qo_indptr_host;
    let pg = args.ragged.kv_page_indptr_host;
    let tail_len_cap = g - 1;

    let mut mean_buf = vec![0.0f32; d_idx];
    let mut normed_buf = vec![E::from_f32(0.0); d_idx];

    for (s, &slot) in args.tail_slots_host.iter().enumerate() {
        if slot == PAD_STATE_SLOT {
            continue;
        }
        let slot = slot as usize;
        let q_start = qo[s] as usize;
        let q_end = qo[s + 1] as usize;
        let q_len = q_end - q_start;
        if q_len == 0 {
            continue;
        }
        let past_len_i32 = unsafe { *positions.add(q_start) };
        if past_len_i32 < 0 {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!("positions[{q_start}] must be >= 0, got {past_len_i32}"),
            });
        }
        let past_len = past_len_i32 as usize;
        let total_len = past_len + q_len;
        let first_blk = past_len / g;
        let end_blk = total_len / g;
        let old_tail = past_len % g;
        let new_tail = total_len % g;
        let pg_start = pg[s] as usize;
        let npg = (pg[s + 1] - pg[s]) as usize;

        let tk_base = unsafe { tail_k.add(slot * tail_len_cap * d_idx) };
        let tp_base = unsafe { tail_pos.add(slot * tail_len_cap) };

        for b in first_blk..end_blk {
            let page_idx = b / units_per_page;
            if page_idx >= npg {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: format!("compressed block {b} exceeds page table length {npg} for seq {s}"),
                });
            }
            let page = unsafe { *page_indices.add(pg_start + page_idx) };
            if page < 0 {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: format!("negative compressed page id {page} for seq {s} block {b}"),
                });
            }
            let slot_in_page = b % units_per_page;

            mean_buf.fill(0.0);
            let mut group_start_pos = 0i32;
            for j in 0..g {
                let m = b * g + j;
                let src_row = if m < past_len {
                    let ti = m - first_blk * g;
                    if j == 0 {
                        group_start_pos = unsafe { *tp_base.add(ti) };
                    }
                    unsafe { tk_base.add(ti * d_idx) }
                } else {
                    let tok = q_start + (m - past_len);
                    if j == 0 {
                        group_start_pos = unsafe { *positions.add(tok) };
                    }
                    unsafe { k_raw.add(tok * d_idx) }
                };
                for d in 0..d_idx {
                    mean_buf[d] += unsafe { (*src_row.add(d)).to_f32() };
                }
            }
            // Match HF `keys.float().mean(dim=2).to(k.dtype)` rounding before GemmaRMSNorm.
            let mut sum_sq = 0.0f32;
            for val in &mut mean_buf {
                let rounded = E::from_f32(*val / g as f32).to_f32();
                *val = rounded;
                sum_sq += rounded * rounded;
            }
            let inv_rms = 1.0 / (sum_sq / d_idx as f32 + args.eps).sqrt();
            for d in 0..d_idx {
                let w = unsafe { (*norm_w.add(d)).to_f32() };
                normed_buf[d] = E::from_f32(mean_buf[d] * inv_rms * (1.0 + w));
            }
            let dst_off =
                (page as i64 * args.comp_k_strides[0] + slot_in_page as i64 * args.comp_k_strides[1]) as usize;
            let dst = unsafe { comp_k.add(dst_off) };
            let rope_pos = group_start_pos as f32 / args.rope.rope_scale;
            unsafe {
                super::position::rope_head::<E>(
                    dst,
                    normed_buf.as_ptr(),
                    rope_pos,
                    d_idx,
                    args.rope.rotary_dim,
                    args.rope.rope_theta,
                    args.rope.interleave,
                );
            }
        }

        if end_blk == first_blk {
            for i in 0..q_len {
                let tok = q_start + i;
                let ti = old_tail + i;
                unsafe {
                    core::ptr::copy_nonoverlapping(k_raw.add(tok * d_idx), tk_base.add(ti * d_idx), d_idx);
                    *tp_base.add(ti) = *positions.add(tok);
                }
            }
        } else {
            let tail_tok_start = end_blk * g - past_len;
            for i in 0..new_tail {
                let tok = q_start + tail_tok_start + i;
                unsafe {
                    core::ptr::copy_nonoverlapping(k_raw.add(tok * d_idx), tk_base.add(i * d_idx), d_idx);
                    *tp_base.add(i) = *positions.add(tok);
                }
            }
        }
    }
    Ok(())
}

unsafe fn qsa_indexer_select_run<E: Element>(
    args: &QsaIndexerSelectArgs<'_>,
    h_idx: usize,
    d_idx: usize,
    budget: usize,
) -> Result<()> {
    const OP: &str = "qsa_indexer_select";
    let g = args.compress_ratio as usize;
    let units_per_page = args.ragged.page_size as usize;
    let q = host_ptr(args.q.ptr) as *const E;
    let positions = host_ptr(args.positions.ptr) as *const i32;
    let comp_k = host_ptr(args.comp_k_cache.ptr) as *const E;
    let out_blocks = host_ptr(args.out_blocks.ptr) as *mut i32;
    let page_indices = host_ptr(args.ragged.page_indices) as *const i32;
    let qo = args.ragged.qo_indptr_host;
    let pg = args.ragged.kv_page_indptr_host;
    let sqrt_d = (d_idx as f32).sqrt();

    let mut scores: Vec<(f32, usize)> = Vec::new();
    for s in 0..qo.len() - 1 {
        let q_start = qo[s] as usize;
        let q_end = qo[s + 1] as usize;
        let pg_start = pg[s] as usize;
        let npg = (pg[s + 1] - pg[s]) as usize;
        for tok in q_start..q_end {
            let pos = unsafe { *positions.add(tok) };
            let num_complete = if pos < 0 { 0 } else { (pos as usize + 1) / g };
            let out_row = unsafe { out_blocks.add(tok * budget) };
            if num_complete <= budget {
                for i in 0..budget {
                    unsafe {
                        *out_row.add(i) = if i < num_complete { i as i32 } else { -1 };
                    }
                }
                continue;
            }
            let max_page_idx = (num_complete - 1) / units_per_page;
            if max_page_idx >= npg {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: format!("complete blocks {num_complete} exceed page table length {npg} for seq {s}"),
                });
            }
            scores.clear();
            scores.reserve(num_complete);
            let q_tok = unsafe { q.add(tok * h_idx * d_idx) };
            for b in 0..num_complete {
                let page = unsafe { *page_indices.add(pg_start + b / units_per_page) };
                if page < 0 {
                    return Err(KernelError::InvalidArgument {
                        op: OP,
                        detail: format!("negative compressed page id {page} for seq {s} block {b}"),
                    });
                }
                let slot_in_page = b % units_per_page;
                let k_off = (page as i64 * args.comp_k_strides[0]
                    + slot_in_page as i64 * args.comp_k_strides[1]) as usize;
                let k_row = unsafe { comp_k.add(k_off) };
                let mut sum_relu = 0.0f32;
                for h in 0..h_idx {
                    let q_row = unsafe { q_tok.add(h * d_idx) };
                    let mut dot = 0.0f32;
                    for d in 0..d_idx {
                        dot += unsafe { (*q_row.add(d)).to_f32() * (*k_row.add(d)).to_f32() };
                    }
                    if dot > 0.0 {
                        sum_relu += dot;
                    }
                }
                scores.push((sum_relu / sqrt_d, b));
            }
            scores.sort_unstable_by(|a, b| {
                if a.0 > b.0 {
                    std::cmp::Ordering::Less
                } else if a.0 < b.0 {
                    std::cmp::Ordering::Greater
                } else if a.0.is_nan() != b.0.is_nan() {
                    if a.0.is_nan() {
                        std::cmp::Ordering::Greater
                    } else {
                        std::cmp::Ordering::Less
                    }
                } else {
                    a.1.cmp(&b.1)
                }
            });
            for i in 0..budget {
                unsafe {
                    *out_row.add(i) = scores[i].1 as i32;
                }
            }
        }
    }
    Ok(())
}

unsafe fn qsa_sparse_attn_run<E: Element>(
    args: &QsaSparseAttentionArgs<'_>,
    h_q: usize,
    h_kv: usize,
    head_dim: usize,
    budget: usize,
) -> Result<()> {
    const OP: &str = "qsa_sparse_paged_attention";
    let g = args.compress_ratio as usize;
    let group = h_q / h_kv;
    let page_size = args.ragged.page_size as usize;
    let sm_scale = if args.sm_scale == 0.0 {
        1.0 / (head_dim as f32).sqrt()
    } else {
        args.sm_scale
    };
    let q = host_ptr(args.q.ptr) as *const E;
    let positions = host_ptr(args.positions.ptr) as *const i32;
    let selected = host_ptr(args.selected_blocks.ptr) as *const i32;
    let k_cache = host_ptr(args.k_cache.ptr) as *const E;
    let v_cache = host_ptr(args.v_cache.ptr) as *const E;
    let out = host_ptr(args.out.ptr) as *mut E;
    let page_indices = host_ptr(args.ragged.page_indices) as *const i32;
    let qo = args.ragged.qo_indptr_host;
    let pg = args.ragged.kv_page_indptr_host;

    let mut acc = vec![0.0f32; head_dim];

    for s in 0..qo.len() - 1 {
        let q_start = qo[s] as usize;
        let q_end = qo[s + 1] as usize;
        let pg_start = pg[s] as usize;
        let npg = (pg[s + 1] - pg[s]) as usize;

        for tok in q_start..q_end {
            let pos = unsafe { *positions.add(tok) };
            let out_tok = unsafe { out.add(tok * h_q * head_dim) };
            if pos < 0 {
                unsafe {
                    core::ptr::write_bytes(out_tok, 0, h_q * head_dim);
                }
                continue;
            }
            let visible = pos as usize + 1;
            let num_complete = visible / g;
            let tail_start = num_complete * g;
            let tail_end = visible;
            if (visible - 1) / page_size >= npg {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: format!("visible token count {visible} exceeds page table length {npg} for seq {s}"),
                });
            }
            let sel_row = unsafe { selected.add(tok * budget) };
            for i in 0..budget {
                let b = unsafe { *sel_row.add(i) };
                if b >= 0 && (b as usize) < num_complete {
                    let last_tok = (b as usize) * g + (g - 1);
                    if last_tok / page_size >= npg {
                        return Err(KernelError::InvalidArgument {
                            op: OP,
                            detail: format!("selected block {b} exceeds page table length {npg} for seq {s}"),
                        });
                    }
                }
            }

            let q_tok = unsafe { q.add(tok * h_q * head_dim) };
            for h in 0..h_q {
                let kvh = h / group;
                let q_row = unsafe { q_tok.add(h * head_dim) };
                let mut m = f32::NEG_INFINITY;
                let mut denom = 0.0f32;
                acc.fill(0.0);

                let mut step_kv = |kv_tok: usize| -> Result<()> {
                    let page = unsafe { *page_indices.add(pg_start + kv_tok / page_size) };
                    if page < 0 {
                        return Err(KernelError::InvalidArgument {
                            op: OP,
                            detail: format!("negative KV page id {page} for seq {s} tok {kv_tok}"),
                        });
                    }
                    let slot = kv_tok % page_size;
                    let k_off = (page as i64 * args.k_strides[0]
                        + slot as i64 * args.k_strides[1]
                        + kvh as i64 * args.k_strides[2]) as usize;
                    let v_off = (page as i64 * args.v_strides[0]
                        + slot as i64 * args.v_strides[1]
                        + kvh as i64 * args.v_strides[2]) as usize;
                    let k_row = unsafe { k_cache.add(k_off) };
                    let v_row = unsafe { v_cache.add(v_off) };
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += unsafe { (*q_row.add(d)).to_f32() * (*k_row.add(d)).to_f32() };
                    }
                    let score = dot * sm_scale;
                    if denom == 0.0 {
                        m = score;
                        denom = 1.0;
                        for d in 0..head_dim {
                            acc[d] = unsafe { (*v_row.add(d)).to_f32() };
                        }
                    } else {
                        let m_new = m.max(score);
                        let alpha = (m - m_new).exp();
                        let p = (score - m_new).exp();
                        denom = denom * alpha + p;
                        for d in 0..head_dim {
                            acc[d] = acc[d] * alpha + p * unsafe { (*v_row.add(d)).to_f32() };
                        }
                        m = m_new;
                    }
                    Ok(())
                };

                for i in 0..budget {
                    let b = unsafe { *sel_row.add(i) };
                    if b >= 0 && (b as usize) < num_complete {
                        let base = (b as usize) * g;
                        for j in 0..g {
                            step_kv(base + j)?;
                        }
                    }
                }
                for kv_tok in tail_start..tail_end {
                    step_kv(kv_tok)?;
                }

                let dst = unsafe { out_tok.add(h * head_dim) };
                if denom > 0.0 {
                    for d in 0..head_dim {
                        unsafe {
                            *dst.add(d) = E::from_f32(acc[d] / denom);
                        }
                    }
                } else {
                    unsafe {
                        core::ptr::write_bytes(dst, 0, head_dim);
                    }
                }
            }
        }
    }
    Ok(())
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
            graph: None,
        };
        let kv_strides = [
            (PAGE_SIZE * nkv * HEAD_DIM) as i64,
            (nkv * HEAD_DIM) as i64,
            HEAD_DIM as i64,
        ];
        let ragged = PagedRagged {
            qo_indptr_host: &qo_indptr,
            kv_page_indptr_host: &page_indptr,
            kv_last_page_len_host: &last_page_len,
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
