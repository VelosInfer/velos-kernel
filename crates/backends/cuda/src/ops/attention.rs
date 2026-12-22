//! `Attention` group: CUDA launch sites.
//!
//! Wired to the FlashInfer FFI (`crate::ffi::flashinfer`) under the `flashinfer`
//! feature — the paged-prefill full-attention path: bf16, `head_dim == 256`,
//! GQA, causal or non-causal, chunked prefill + paged KV + mixed prefill/decode
//! in one batch. Without the feature (so without the nvcc-compiled artifact
//! linked in) every entry point is an `Unsupported` stub, and
//! `context.rs` correspondingly omits
//! [`OpGroup::Attention`](hal_api::device::OpGroup::Attention) from its
//! capability report.

use hal_api::error::{KernelError, Result};
use hal_api::ops::attention::{
    AttentionOps, AttentionPrepared, PagedAttnWorkspace, PagedAttnWorkspaceSizes, PagedPrefillData,
    PagedPrefillLimits, PagedPrefillShape, PagedRagged, QsaCompressKArgs, QsaIndexerSelectArgs,
    QsaSparseAttentionArgs,
};
use hal_api::stream::{LaunchCtx, LaunchInfo};

use super::CudaKernels;
use crate::BACKEND_NAME;

#[cfg(any(feature = "flashinfer", feature = "velos_kernels"))]
use super::raw_stream;

#[cfg(feature = "velos_kernels")]
fn check_qsa_ragged(
    op: &'static str,
    ragged: &PagedRagged<'_>,
    total_tokens: usize,
) -> Result<usize> {
    if ragged.qo_indptr_host.is_empty() {
        return Err(KernelError::InvalidArgument {
            op,
            detail: "qo_indptr_host must be non-empty".into(),
        });
    }
    let ns = ragged.qo_indptr_host.len() - 1;
    if ragged.qo_indptr_host[0] != 0 || ragged.qo_indptr_host[ns] as usize != total_tokens {
        return Err(KernelError::InvalidArgument {
            op,
            detail: "qo_indptr must start at 0 and end at total_tokens".into(),
        });
    }
    for w in ragged.qo_indptr_host.windows(2) {
        if w[1] < w[0] || w[1] as usize > total_tokens {
            return Err(KernelError::InvalidArgument {
                op,
                detail: "qo_indptr must be non-decreasing and within total_tokens".into(),
            });
        }
    }
    if ragged.kv_page_indptr_host.len() != ns + 1 || ragged.kv_page_indptr_host[0] != 0 {
        return Err(KernelError::InvalidArgument {
            op,
            detail: "kv_page_indptr must have length num_sequences + 1 and start at 0".into(),
        });
    }
    for w in ragged.kv_page_indptr_host.windows(2) {
        if w[1] < w[0] {
            return Err(KernelError::InvalidArgument {
                op,
                detail: "kv_page_indptr must be non-decreasing".into(),
            });
        }
    }
    if ragged.page_size == 0 {
        return Err(KernelError::InvalidArgument {
            op,
            detail: "ragged.page_size must be >= 1".into(),
        });
    }
    Ok(ns)
}

#[cfg(feature = "flashinfer")]
fn partition_sms(lc: &LaunchCtx<'_>) -> i32 {
    lc.stream.as_any().downcast_ref::<crate::stream::CudaStreamHandle>()
        .and_then(crate::stream::CudaStreamHandle::green)
        .map_or(0, |green| green.units as i32)
}

impl AttentionOps for CudaKernels {
    fn prepare_paged_prefill_workspace_size(
        &self,
        shape: &PagedPrefillShape,
        ragged: &PagedRagged<'_>,
    ) -> Result<PagedAttnWorkspaceSizes> {
        const OP: &str = "prepare_paged_prefill_workspace_size";
        #[cfg(feature = "flashinfer")]
        {
            crate::ffi::flashinfer::workspace_size(
                OP,
                shape,
                ragged.qo_indptr_host,
                ragged.kv_page_indptr_host,
                ragged.kv_last_page_len_host.len() == shape.batch_size as usize,
                self.hopper_graph,
            )
        }
        #[cfg(not(feature = "flashinfer"))]
        {
            let _ = (shape, ragged);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }

    fn paged_prefill_workspace_bound(&self, limits: &PagedPrefillLimits) -> Result<PagedAttnWorkspaceSizes> {
        const OP: &str = "paged_prefill_workspace_bound";
        #[cfg(feature = "flashinfer")]
        {
            crate::ffi::flashinfer::workspace_bound(OP, limits, self.compute_units, self.hopper_graph)
        }
        #[cfg(not(feature = "flashinfer"))]
        {
            let _ = limits;
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }

    fn prepare_paged_prefill(
        &self,
        shape: &PagedPrefillShape,
        ragged: &PagedRagged<'_>,
        ws: PagedAttnWorkspace<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<(Box<dyn AttentionPrepared>, LaunchInfo)> {
        const OP: &str = "prepare_paged_prefill";
        #[cfg(feature = "flashinfer")]
        {
            let stream = raw_stream(OP, lc)?;
            let plan = crate::ffi::flashinfer::plan(
                OP,
                shape,
                ragged.qo_indptr_host,
                ragged.kv_page_indptr_host,
                ragged.kv_last_page_len_host,
                ws,
                stream,
                self.hopper_graph,
                partition_sms(lc),
            )?;
            Ok((Box::new(plan), LaunchInfo::default()))
        }
        #[cfg(not(feature = "flashinfer"))]
        {
            let _ = (shape, ragged, ws, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }

    fn paged_prefill(
        &self,
        shape: &PagedPrefillShape,
        ragged: &PagedRagged<'_>,
        data: &PagedPrefillData<'_>,
        prepared: &dyn AttentionPrepared,
        ws: PagedAttnWorkspace<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "paged_prefill";
        #[cfg(feature = "flashinfer")]
        {
            let plan = prepared
                .as_any()
                .downcast_ref::<crate::ffi::flashinfer::CudaPrefillPlan>()
                .ok_or(KernelError::ForeignHandle {
                    op: OP,
                    backend: BACKEND_NAME,
                })?;
            let stream = raw_stream(OP, lc)?;
            crate::ffi::flashinfer::run(OP, plan, shape, ragged, data, ws, stream, partition_sms(lc))?;
            Ok(LaunchInfo::default())
        }
        #[cfg(not(feature = "flashinfer"))]
        {
            let _ = (shape, ragged, data, prepared, ws, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }

    fn qsa_compress_k_append(
        &self,
        args: QsaCompressKArgs<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "qsa_compress_k_append";
        #[cfg(feature = "velos_kernels")]
        {
            use hal_api::dtype::DType;
            use hal_api::ops::gated_delta::PAD_STATE_SLOT;
            use hal_api::shape::Layout;
            for dev in [
                args.k_raw.device,
                args.positions.device,
                args.k_norm_weight.device,
                args.comp_k_cache.device,
                args.tail_k_pool.device,
                args.tail_pos_pool.device,
            ] {
                if dev != self.device {
                    return Err(KernelError::DeviceMismatch {
                        op: OP,
                        expected: self.device,
                        actual: dev,
                    });
                }
            }
            let dtype = args.k_raw.desc.dtype;
            for got in [
                args.k_norm_weight.desc.dtype,
                args.comp_k_cache.desc.dtype,
                args.tail_k_pool.desc.dtype,
            ] {
                if got != dtype {
                    return Err(KernelError::DTypeMismatch { op: OP, expected: dtype, actual: got });
                }
            }
            for got in [args.positions.desc.dtype, args.tail_pos_pool.desc.dtype] {
                if got != DType::I32 {
                    return Err(KernelError::DTypeMismatch {
                        op: OP,
                        expected: DType::I32,
                        actual: got,
                    });
                }
            }
            for layout in [
                args.k_raw.desc.layout,
                args.positions.desc.layout,
                args.k_norm_weight.desc.layout,
                args.tail_k_pool.desc.layout,
                args.tail_pos_pool.desc.layout,
            ] {
                if layout != Layout::Contiguous {
                    return Err(KernelError::UnsupportedConfig {
                        op: OP,
                        detail: "qsa_compress_k_append operands must be contiguous".into(),
                    });
                }
            }
            if args.compress_ratio < 2 {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: format!("compress_ratio must be >= 2, got {}", args.compress_ratio),
                });
            }
            if args.k_raw.desc.shape.rank != 2 {
                return Err(KernelError::ShapeMismatch {
                    op: OP,
                    expected: "k_raw [T, D_idx]".into(),
                    actual: format!("rank {}", args.k_raw.desc.shape.rank),
                });
            }
            let t = args.k_raw.desc.shape.dims[0];
            let d_idx = args.k_raw.desc.shape.dims[1];
            let gm1 = (args.compress_ratio - 1) as usize;
            let ps = args.pool_size as usize;
            let pos_d = &args.positions.desc.shape;
            let w_d = &args.k_norm_weight.desc.shape;
            let tk_d = &args.tail_k_pool.desc.shape;
            let tp_d = &args.tail_pos_pool.desc.shape;
            if pos_d.rank != 1 || pos_d.dims[0] != t {
                return Err(KernelError::ShapeMismatch {
                    op: OP,
                    expected: format!("positions [{t}]"),
                    actual: format!("{:?}", &pos_d.dims[..pos_d.rank as usize]),
                });
            }
            if w_d.rank != 1 || w_d.dims[0] != d_idx {
                return Err(KernelError::ShapeMismatch {
                    op: OP,
                    expected: format!("k_norm_weight [{d_idx}]"),
                    actual: format!("{:?}", &w_d.dims[..w_d.rank as usize]),
                });
            }
            if tk_d.rank != 3 || tk_d.dims[0] != ps || tk_d.dims[1] != gm1 || tk_d.dims[2] != d_idx {
                return Err(KernelError::ShapeMismatch {
                    op: OP,
                    expected: format!("tail_k_pool [{ps}, {gm1}, {d_idx}]"),
                    actual: format!("{:?}", &tk_d.dims[..tk_d.rank as usize]),
                });
            }
            if tp_d.rank != 2 || tp_d.dims[0] != ps || tp_d.dims[1] != gm1 {
                return Err(KernelError::ShapeMismatch {
                    op: OP,
                    expected: format!("tail_pos_pool [{ps}, {gm1}]"),
                    actual: format!("{:?}", &tp_d.dims[..tp_d.rank as usize]),
                });
            }
            if args.rope.rotary_dim % 2 != 0
                || args.rope.rotary_dim > d_idx
                || args.rope.rope_scale == 0.0
                || !args.rope.rope_scale.is_finite()
            {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: format!(
                        "invalid rope params for head_dim={d_idx}: rotary_dim={}, rope_scale={}",
                        args.rope.rotary_dim, args.rope.rope_scale
                    ),
                });
            }
            if args.comp_k_strides[0] < 0 || args.comp_k_strides[1] < 0 {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: "comp_k_strides must be non-negative".into(),
                });
            }
            let ns = check_qsa_ragged(OP, &args.ragged, t)?;
            if args.tail_slots_host.len() != ns {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: format!(
                        "tail_slots_host len {} != num_sequences {ns}",
                        args.tail_slots_host.len()
                    ),
                });
            }
            let mut seen = vec![false; ps];
            for &slot in args.tail_slots_host {
                if slot == PAD_STATE_SLOT {
                    continue;
                }
                if slot < 0 || slot as usize >= ps {
                    return Err(KernelError::InvalidArgument {
                        op: OP,
                        detail: format!("tail slot {slot} out of range for pool_size={ps}"),
                    });
                }
                if std::mem::replace(&mut seen[slot as usize], true) {
                    return Err(KernelError::InvalidArgument {
                        op: OP,
                        detail: format!("tail slot {slot} is used by more than one sequence"),
                    });
                }
            }
            let stream = raw_stream(OP, lc)?;
            if ns == 0 || d_idx == 0 {
                return Ok(LaunchInfo::default());
            }
            crate::ffi::velos_kernels::qsa_compress_k_append(
                OP,
                &crate::ffi::velos_kernels::QsaCompressKLaunchArgs {
                    k_raw: args.k_raw.ptr,
                    positions: args.positions.ptr,
                    k_norm_weight: args.k_norm_weight.ptr,
                    eps: args.eps,
                    rotary_dim: args.rope.rotary_dim,
                    rope_theta: args.rope.rope_theta,
                    rope_scale: args.rope.rope_scale,
                    interleave: args.rope.interleave,
                    compress_ratio: args.compress_ratio,
                    units_per_page: args.ragged.page_size,
                    qo_indptr: args.ragged.qo_indptr,
                    page_indptr: args.ragged.page_indptr,
                    page_indices: args.ragged.page_indices,
                    comp_k_cache: args.comp_k_cache.ptr,
                    comp_k_strides: args.comp_k_strides,
                    tail_k_pool: args.tail_k_pool.ptr,
                    tail_pos_pool: args.tail_pos_pool.ptr,
                    tail_slots: args.tail_slots,
                    num_sequences: ns,
                    head_dim: d_idx,
                    dtype,
                },
                stream,
            )?;
            Ok(LaunchInfo::with_variant("velos_qsa_compress_k_append"))
        }
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (args, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }

    fn qsa_indexer_select(
        &self,
        args: QsaIndexerSelectArgs<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "qsa_indexer_select";
        #[cfg(feature = "velos_kernels")]
        {
            use hal_api::dtype::DType;
            use hal_api::shape::Layout;
            for dev in [
                args.q.device,
                args.positions.device,
                args.comp_k_cache.device,
                args.out_blocks.device,
            ] {
                if dev != self.device {
                    return Err(KernelError::DeviceMismatch {
                        op: OP,
                        expected: self.device,
                        actual: dev,
                    });
                }
            }
            let dtype = args.q.desc.dtype;
            if args.comp_k_cache.desc.dtype != dtype {
                return Err(KernelError::DTypeMismatch {
                    op: OP,
                    expected: dtype,
                    actual: args.comp_k_cache.desc.dtype,
                });
            }
            for got in [args.positions.desc.dtype, args.out_blocks.desc.dtype] {
                if got != DType::I32 {
                    return Err(KernelError::DTypeMismatch {
                        op: OP,
                        expected: DType::I32,
                        actual: got,
                    });
                }
            }
            for layout in [
                args.q.desc.layout,
                args.positions.desc.layout,
                args.out_blocks.desc.layout,
            ] {
                if layout != Layout::Contiguous {
                    return Err(KernelError::UnsupportedConfig {
                        op: OP,
                        detail: "qsa_indexer_select operands must be contiguous".into(),
                    });
                }
            }
            if args.compress_ratio < 2 || args.block_budget == 0 {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: format!(
                        "compress_ratio ({}) must be >= 2 and block_budget ({}) must be >= 1",
                        args.compress_ratio, args.block_budget
                    ),
                });
            }
            if args.block_budget > crate::ffi::velos_kernels::MAX_QSA_BUDGET {
                return Err(KernelError::UnsupportedConfig {
                    op: OP,
                    detail: format!(
                        "block_budget {} exceeds kernel limit {}",
                        args.block_budget,
                        crate::ffi::velos_kernels::MAX_QSA_BUDGET
                    ),
                });
            }
            if args.q.desc.shape.rank != 3 {
                return Err(KernelError::ShapeMismatch {
                    op: OP,
                    expected: "q [T, H_idx, D_idx]".into(),
                    actual: format!("rank {}", args.q.desc.shape.rank),
                });
            }
            let t = args.q.desc.shape.dims[0];
            let h_idx = args.q.desc.shape.dims[1];
            let d_idx = args.q.desc.shape.dims[2];
            if h_idx == 0 || d_idx == 0 {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: format!("h_idx ({h_idx}) and d_idx ({d_idx}) must be >= 1"),
                });
            }
            let pos_d = &args.positions.desc.shape;
            let out_d = &args.out_blocks.desc.shape;
            if pos_d.rank != 1 || pos_d.dims[0] != t {
                return Err(KernelError::ShapeMismatch {
                    op: OP,
                    expected: format!("positions [{t}]"),
                    actual: format!("{:?}", &pos_d.dims[..pos_d.rank as usize]),
                });
            }
            if out_d.rank != 2 || out_d.dims[0] != t || out_d.dims[1] != args.block_budget as usize {
                return Err(KernelError::ShapeMismatch {
                    op: OP,
                    expected: format!("out_blocks [{t}, {}]", args.block_budget),
                    actual: format!("{:?}", &out_d.dims[..out_d.rank as usize]),
                });
            }
            if args.comp_k_strides[0] < 0 || args.comp_k_strides[1] < 0 {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: "comp_k_strides must be non-negative".into(),
                });
            }
            let ns = check_qsa_ragged(OP, &args.ragged, t)?;
            let stream = raw_stream(OP, lc)?;
            if t == 0 || ns == 0 {
                return Ok(LaunchInfo::default());
            }
            crate::ffi::velos_kernels::qsa_indexer_select(
                OP,
                &crate::ffi::velos_kernels::QsaIndexerSelectLaunchArgs {
                    q: args.q.ptr,
                    positions: args.positions.ptr,
                    qo_indptr: args.ragged.qo_indptr,
                    page_indptr: args.ragged.page_indptr,
                    page_indices: args.ragged.page_indices,
                    comp_k_cache: args.comp_k_cache.ptr,
                    comp_k_strides: args.comp_k_strides,
                    out_blocks: args.out_blocks.ptr,
                    num_tokens: t,
                    num_sequences: ns,
                    h_idx,
                    d_idx,
                    compress_ratio: args.compress_ratio,
                    units_per_page: args.ragged.page_size,
                    block_budget: args.block_budget,
                    dtype,
                },
                stream,
            )?;
            Ok(LaunchInfo::with_variant("velos_qsa_indexer_select"))
        }
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (args, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }

    fn qsa_sparse_paged_attention(
        &self,
        args: QsaSparseAttentionArgs<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo> {
        const OP: &str = "qsa_sparse_paged_attention";
        #[cfg(feature = "velos_kernels")]
        {
            use hal_api::dtype::DType;
            use hal_api::ops::attention::KvLayout;
            use hal_api::shape::Layout;
            for dev in [
                args.q.device,
                args.positions.device,
                args.selected_blocks.device,
                args.k_cache.device,
                args.v_cache.device,
                args.out.device,
            ] {
                if dev != self.device {
                    return Err(KernelError::DeviceMismatch {
                        op: OP,
                        expected: self.device,
                        actual: dev,
                    });
                }
            }
            let dtype = args.q.desc.dtype;
            for got in [args.k_cache.desc.dtype, args.v_cache.desc.dtype, args.out.desc.dtype] {
                if got != dtype {
                    return Err(KernelError::DTypeMismatch { op: OP, expected: dtype, actual: got });
                }
            }
            for got in [args.positions.desc.dtype, args.selected_blocks.desc.dtype] {
                if got != DType::I32 {
                    return Err(KernelError::DTypeMismatch {
                        op: OP,
                        expected: DType::I32,
                        actual: got,
                    });
                }
            }
            for layout in [
                args.q.desc.layout,
                args.positions.desc.layout,
                args.selected_blocks.desc.layout,
                args.out.desc.layout,
            ] {
                if layout != Layout::Contiguous {
                    return Err(KernelError::UnsupportedConfig {
                        op: OP,
                        detail: "qsa_sparse_paged_attention operands must be contiguous".into(),
                    });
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
                    expected: "q and out [T, H_q, D]".into(),
                    actual: format!(
                        "q {:?}, out {:?}",
                        &args.q.desc.shape.dims[..args.q.desc.shape.rank as usize],
                        &args.out.desc.shape.dims[..args.out.desc.shape.rank as usize]
                    ),
                });
            }
            let t = args.q.desc.shape.dims[0];
            let h_q = args.q.desc.shape.dims[1];
            let head_dim = args.q.desc.shape.dims[2];
            if head_dim == 0 || head_dim > crate::ffi::velos_kernels::MAX_QSA_HEAD_DIM {
                return Err(KernelError::UnsupportedConfig {
                    op: OP,
                    detail: format!(
                        "head_dim {head_dim} must be in 1..={}",
                        crate::ffi::velos_kernels::MAX_QSA_HEAD_DIM
                    ),
                });
            }
            if args.k_cache.desc.shape.rank != 4 || args.v_cache.desc.shape.rank != 4 {
                return Err(KernelError::ShapeMismatch {
                    op: OP,
                    expected: "k_cache and v_cache rank 4".into(),
                    actual: format!(
                        "k rank {}, v rank {}",
                        args.k_cache.desc.shape.rank, args.v_cache.desc.shape.rank
                    ),
                });
            }
            let h_kv = match args.ragged.layout {
                KvLayout::Nhd => args.k_cache.desc.shape.dims[2],
                KvLayout::Hnd => args.k_cache.desc.shape.dims[1],
            };
            if h_kv == 0 || h_q == 0 || h_q % h_kv != 0 {
                return Err(KernelError::InvalidArgument {
                    op: OP,
                    detail: format!("h_q={h_q} must be > 0 and divisible by h_kv={h_kv}"),
                });
            }
            let pos_d = &args.positions.desc.shape;
            let sel_d = &args.selected_blocks.desc.shape;
            if pos_d.rank != 1 || pos_d.dims[0] != t {
                return Err(KernelError::ShapeMismatch {
                    op: OP,
                    expected: format!("positions [{t}]"),
                    actual: format!("{:?}", &pos_d.dims[..pos_d.rank as usize]),
                });
            }
            if sel_d.rank != 2 || sel_d.dims[0] != t {
                return Err(KernelError::ShapeMismatch {
                    op: OP,
                    expected: format!("selected_blocks [{t}, block_budget]"),
                    actual: format!("{:?}", &sel_d.dims[..sel_d.rank as usize]),
                });
            }
            let block_budget = sel_d.dims[1];
            let ns = check_qsa_ragged(OP, &args.ragged, t)?;
            let stream = raw_stream(OP, lc)?;
            if t == 0 || ns == 0 {
                return Ok(LaunchInfo::default());
            }
            crate::ffi::velos_kernels::qsa_sparse_paged_attention(
                OP,
                &crate::ffi::velos_kernels::QsaSparseAttentionLaunchArgs {
                    q: args.q.ptr,
                    positions: args.positions.ptr,
                    selected_blocks: args.selected_blocks.ptr,
                    qo_indptr: args.ragged.qo_indptr,
                    kv_page_indptr: args.ragged.page_indptr,
                    kv_page_indices: args.ragged.page_indices,
                    k_cache: args.k_cache.ptr,
                    v_cache: args.v_cache.ptr,
                    k_strides: args.k_strides,
                    v_strides: args.v_strides,
                    out: args.out.ptr,
                    num_tokens: t,
                    num_sequences: ns,
                    num_q_heads: h_q,
                    num_kv_heads: h_kv,
                    head_dim,
                    block_budget,
                    compress_ratio: args.compress_ratio,
                    page_size: args.ragged.page_size,
                    sm_scale: args.sm_scale,
                    dtype,
                },
                stream,
            )?;
            Ok(LaunchInfo::with_variant("velos_qsa_sparse_paged_attention"))
        }
        #[cfg(not(feature = "velos_kernels"))]
        {
            let _ = (args, lc);
            Err(KernelError::Unsupported {
                op: OP,
                backend: BACKEND_NAME,
            })
        }
    }
}
