//! `Transform` group: layout materialisation, dtype casts, concat/split,
//! gather/scatter.
//!
//! The group's first landed member is [`materialize`](TransformOps::materialize) —
//! the physical repack behind PyTorch's `.contiguous()`: it reads a possibly
//! **strided** view and writes a same-shape **contiguous** copy. It is what lets
//! every *other* op stay contiguous-only: a caller that has built a strided view
//! (a slice of a wider buffer, a `permute`d QKV projection) materialises it once,
//! then feeds the packed result to norm/matmul/attention. Strided support
//! therefore lives in exactly one place — here — rather than leaking a
//! stride parameter into every op's contract.

use crate::device::DeviceId;
use crate::dtype::DType;
use crate::error::{KernelError, Result};
use crate::shape::Layout;
use crate::stream::{LaunchCtx, LaunchInfo};
use crate::tensor::{TensorMut, TensorRef};

/// The extents [`TransformOps::embedding`] works over, once its operands have
/// been validated by [`check_embedding`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbeddingDims {
    /// Rows of the (possibly vocabulary-sliced) table.
    pub rows: usize,
    /// Elements per row.
    pub width: usize,
    /// Bytes per row.
    pub row_bytes: usize,
    /// Token ids, i.e. rows of `out`.
    pub tokens: usize,
}

/// Validates the operands of [`TransformOps::embedding`] for a backend on
/// `device`, so every backend rejects the same inputs the same way: all three on
/// the device and contiguous, `table` and `out` rank 2 with the same dtype,
/// `ids` rank 1 of `I32`, and `out` shaped `[tokens, width]`.
pub fn check_embedding(
    op: &'static str,
    device: DeviceId,
    out: &TensorMut<'_>,
    table: &TensorRef<'_>,
    ids: &TensorRef<'_>,
) -> Result<EmbeddingDims> {
    for d in [out.device, table.device, ids.device] {
        if d != device {
            return Err(KernelError::DeviceMismatch { op, expected: device, actual: d });
        }
    }
    if [out.desc.layout, table.desc.layout, ids.desc.layout].iter().any(|l| *l != Layout::Contiguous) {
        return Err(KernelError::UnsupportedConfig {
            op,
            detail: "embedding requires contiguous operands".into(),
        });
    }
    let dims = |d: &crate::tensor::TensorDesc| d.shape.dims[..d.shape.rank as usize].to_vec();
    if table.desc.shape.rank != 2 || out.desc.shape.rank != 2 || ids.desc.shape.rank != 1 {
        return Err(KernelError::ShapeMismatch {
            op,
            expected: "table [rows, width], ids [tokens], out [tokens, width]".into(),
            actual: format!(
                "table {:?}, ids {:?}, out {:?}",
                dims(&table.desc),
                dims(&ids.desc),
                dims(&out.desc)
            ),
        });
    }
    if out.desc.dtype != table.desc.dtype {
        return Err(KernelError::DTypeMismatch { op, expected: table.desc.dtype, actual: out.desc.dtype });
    }
    if ids.desc.dtype != DType::I32 {
        return Err(KernelError::DTypeMismatch { op, expected: DType::I32, actual: ids.desc.dtype });
    }
    let (rows, width) = (table.desc.shape.dims[0], table.desc.shape.dims[1]);
    let tokens = ids.desc.shape.dims[0];
    if out.desc.shape.dims[0] != tokens || out.desc.shape.dims[1] != width {
        return Err(KernelError::ShapeMismatch {
            op,
            expected: format!("[{tokens}, {width}]"),
            actual: format!("{:?}", dims(&out.desc)),
        });
    }
    Ok(EmbeddingDims { rows, width, row_bytes: width * table.desc.dtype.size_bytes(), tokens })
}

/// Validates the operands of [`TransformOps::embedding_fp8`] for a backend on
/// `device`, ensuring all operands are on `device` and contiguous, `table` is
/// `[rows, width]` of [`DType::F8E4M3`], `scale` is `[1]` of `F32` or `Bf16`,
/// `ids` is `[tokens]` of `I32`, and `out` is `[tokens, width]` of `F32`, `F16`,
/// or `Bf16`.
pub fn check_embedding_fp8(
    op: &'static str,
    device: DeviceId,
    out: &TensorMut<'_>,
    table: &TensorRef<'_>,
    scale: &TensorRef<'_>,
    ids: &TensorRef<'_>,
) -> Result<EmbeddingDims> {
    for d in [out.device, table.device, scale.device, ids.device] {
        if d != device {
            return Err(KernelError::DeviceMismatch { op, expected: device, actual: d });
        }
    }
    if [out.desc.layout, table.desc.layout, scale.desc.layout, ids.desc.layout]
        .iter()
        .any(|l| *l != Layout::Contiguous)
    {
        return Err(KernelError::UnsupportedConfig {
            op,
            detail: "embedding_fp8 requires contiguous operands".into(),
        });
    }
    let dims = |d: &crate::tensor::TensorDesc| d.shape.dims[..d.shape.rank as usize].to_vec();
    if table.desc.shape.rank != 2
        || scale.desc.shape.rank != 1
        || scale.desc.shape.dims[0] != 1
        || out.desc.shape.rank != 2
        || ids.desc.shape.rank != 1
    {
        return Err(KernelError::ShapeMismatch {
            op,
            expected: "table [rows, width], scale [1], ids [tokens], out [tokens, width]".into(),
            actual: format!(
                "table {:?}, scale {:?}, ids {:?}, out {:?}",
                dims(&table.desc),
                dims(&scale.desc),
                dims(&ids.desc),
                dims(&out.desc)
            ),
        });
    }
    if table.desc.dtype != DType::F8E4M3 {
        return Err(KernelError::DTypeMismatch {
            op,
            expected: DType::F8E4M3,
            actual: table.desc.dtype,
        });
    }
    if !matches!(scale.desc.dtype, DType::F32 | DType::Bf16) {
        return Err(KernelError::UnsupportedConfig {
            op,
            detail: format!("embedding_fp8 scale must be F32 or Bf16, got {:?}", scale.desc.dtype),
        });
    }
    if ids.desc.dtype != DType::I32 {
        return Err(KernelError::DTypeMismatch { op, expected: DType::I32, actual: ids.desc.dtype });
    }
    if !matches!(out.desc.dtype, DType::F32 | DType::F16 | DType::Bf16) {
        return Err(KernelError::UnsupportedConfig {
            op,
            detail: format!("embedding_fp8 out must be F32, F16, or Bf16, got {:?}", out.desc.dtype),
        });
    }
    let (rows, width) = (table.desc.shape.dims[0], table.desc.shape.dims[1]);
    let tokens = ids.desc.shape.dims[0];
    if out.desc.shape.dims[0] != tokens || out.desc.shape.dims[1] != width {
        return Err(KernelError::ShapeMismatch {
            op,
            expected: format!("[{tokens}, {width}]"),
            actual: format!("{:?}", dims(&out.desc)),
        });
    }
    Ok(EmbeddingDims { rows, width, row_bytes: width * out.desc.dtype.size_bytes(), tokens })
}

/// Operands of [`TransformOps::paged_kv_append`].
pub struct PagedKvAppend<'a> {
    /// New key rows, contiguous `[tokens, ..]`: everything after the first
    /// extent is one cache row (`kv_heads * head_dim` elements).
    pub k: TensorRef<'a>,
    /// New value rows, same shape and dtype as `k`.
    pub v: TensorRef<'a>,
    /// Where each token goes: contiguous `[tokens, 2]` of
    /// [`I32`](crate::dtype::DType::I32), `(page, slot)` per token. Device
    /// resident and read when the kernel runs.
    pub slots: TensorRef<'a>,
    /// The key cache, whose pointer addresses page 0 and whose dtype must equal
    /// `k`'s. Its extents are not consulted; `k_strides` place the rows.
    pub k_cache: TensorRef<'a>,
    /// The value cache, likewise.
    pub v_cache: TensorRef<'a>,
    /// `(page, slot, head)` strides of the key cache in elements. A slot holds
    /// one dense row, so the slot stride must equal the row width.
    pub k_strides: [i64; 3],
    /// `(page, slot, head)` strides of the value cache in elements.
    pub v_strides: [i64; 3],
}

/// Validates [`PagedKvAppend`] for a backend on `device` and returns
/// `(tokens, row_elems)`. Every backend rejects the same inputs the same way.
pub fn check_paged_kv_append(op: &'static str, device: DeviceId, a: &PagedKvAppend<'_>) -> Result<(usize, usize)> {
    for d in [a.k.device, a.v.device, a.slots.device, a.k_cache.device, a.v_cache.device] {
        if d != device {
            return Err(KernelError::DeviceMismatch { op, expected: device, actual: d });
        }
    }
    let rank = a.k.desc.shape.rank as usize;
    if a.k.desc.layout != Layout::Contiguous
        || a.v.desc.layout != Layout::Contiguous
        || a.slots.desc.layout != Layout::Contiguous
        || rank < 2
        || a.v.desc.shape != a.k.desc.shape
    {
        return Err(KernelError::ShapeMismatch {
            op,
            expected: "k and v contiguous with the same shape [tokens, ..]".into(),
            actual: format!("k {:?}, v {:?}", &a.k.desc.shape.dims[..rank], &a.v.desc.shape.dims[..a.v.desc.shape.rank as usize]),
        });
    }
    let dtype = a.k.desc.dtype;
    for t in [&a.v, &a.k_cache, &a.v_cache] {
        if t.desc.dtype != dtype {
            return Err(KernelError::DTypeMismatch { op, expected: dtype, actual: t.desc.dtype });
        }
    }
    if a.slots.desc.dtype != DType::I32 {
        return Err(KernelError::DTypeMismatch { op, expected: DType::I32, actual: a.slots.desc.dtype });
    }
    let tokens = a.k.desc.shape.dims[0];
    let row: usize = a.k.desc.shape.dims[1..rank].iter().product();
    let sd = &a.slots.desc.shape;
    if sd.rank != 2 || sd.dims[0] != tokens || sd.dims[1] != 2 {
        return Err(KernelError::ShapeMismatch {
            op,
            expected: format!("slots [{tokens}, 2]"),
            actual: format!("{:?}", &sd.dims[..sd.rank as usize]),
        });
    }
    for (name, st) in [("k", a.k_strides), ("v", a.v_strides)] {
        if st[1] != row as i64 || st[0] < 0 {
            return Err(KernelError::InvalidArgument {
                op,
                detail: format!("{name} cache slot stride {} must equal the row width {row} (a slot holds one dense row)", st[1]),
            });
        }
    }
    Ok((tokens, row))
}

/// Layout/shape operations: physical data movement that changes how a tensor is
/// laid out without changing its values.
///
/// Backends that do not implement the group still implement these methods and
/// return [`KernelError::Unsupported`](crate::KernelError::Unsupported);
/// engines rule that out at start-up by checking
/// [`Capabilities::op_groups`](crate::device::Capabilities::op_groups) for
/// [`OpGroup::Transform`](crate::device::OpGroup::Transform).
pub trait TransformOps {
    /// Materialises `src` into `out`: a same-shape, same-dtype copy that reads
    /// `src` through its (possibly strided) layout and writes `out` densely.
    ///
    /// This is the physical repack that turns a strided view into contiguous
    /// storage — the equivalent of PyTorch's `.contiguous()`. For every
    /// multi-dimensional index `idx` in the shared shape,
    /// `out[addr(idx, out)] = src[addr(idx, src)]`, where `addr` is the dot
    /// product of `idx` with the operand's element strides (row-major for a
    /// contiguous operand).
    ///
    /// # Operands
    ///
    /// - `src`: any dtype; layout [`Contiguous`](crate::shape::Layout::Contiguous)
    ///   or [`Strided`](crate::shape::Layout::Strided). This is the *only* op in
    ///   the interface that accepts a strided operand.
    /// - `out`: **same shape and same dtype** as `src`, and **must be
    ///   contiguous**. A strided `out` is reserved for a future scatter form and
    ///   is rejected today with
    ///   [`UnsupportedConfig`](crate::KernelError::UnsupportedConfig).
    ///
    /// This op **moves bytes only — it never casts**: a dtype mismatch between
    /// `out` and `src` is a
    /// [`DTypeMismatch`](crate::KernelError::DTypeMismatch), not a conversion.
    /// (Converting dtype is [`cast`](TransformOps::cast).) `out` and
    /// `src` must name disjoint memory; unlike the elementwise ops, in-place
    /// aliasing is not defined for a repack.
    ///
    /// # Semantics
    ///
    /// Enqueues on `lc.stream` and returns; completion is observed through stream
    /// synchronisation. Shape/dtype/device/layout validation errors are reported
    /// eagerly from this call. Needs no workspace. The returned [`LaunchInfo`]
    /// describes what was submitted.
    fn materialize(
        &self,
        out: TensorMut<'_>,
        src: TensorRef<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;

    /// Converts `src` elementwise into `out`'s dtype: `out[i] = cast(src[i])`.
    ///
    /// Both operands are **contiguous**, on this backend's device, and share a
    /// shape. Supported dtypes are `F32`, `F16` and `Bf16`, in any pairing
    /// (equal dtypes degenerate to a copy). Widening is exact; narrowing rounds
    /// to nearest even. The conversion goes through `f32`.
    ///
    /// `out` and `src` must name disjoint memory. Enqueues on `lc.stream`,
    /// needs no workspace, and reports validation errors eagerly.
    fn cast(
        &self,
        out: TensorMut<'_>,
        src: TensorRef<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;

    /// Gathers embedding rows: `out[t, :] = table[ids[t] - vocab_start, :]`.
    ///
    /// The token ids are a **device** tensor read when the kernel runs, not when
    /// it is enqueued. That is what lets a launch recorded in a graph serve every
    /// step: a host-side loop that copies one row per token bakes the row
    /// addresses of the step it was recorded on.
    ///
    /// # Operands
    ///
    /// - `table`: contiguous `[rows, width]`, any dtype. A tensor-parallel rank
    ///   passes its slice of the vocabulary here, with `vocab_start` the id of the
    ///   slice's first row. May reside in
    ///   [`MemoryKind::HostPinned`](crate::memory::MemoryKind::HostPinned) or
    ///   registered UVA host memory (tagged with the same
    ///   [`DeviceId`](crate::device::DeviceId) as the launching device) for
    ///   zero-copy GPU gather.
    /// - `ids`: contiguous `[tokens]` of [`I32`](crate::dtype::DType::I32).
    /// - `out`: contiguous `[tokens, width]`, **the same dtype as `table`**. The
    ///   op moves bytes and never casts.
    ///
    /// A token whose id lies outside `[vocab_start, vocab_start + rows)` gets a
    /// **zero row** rather than an error: under tensor parallelism that is every
    /// token another rank owns, and the engine sums the ranks' outputs. Because
    /// the ids live on the device they cannot be range-checked here, so a caller
    /// that must reject an id outside the whole vocabulary does so on the host
    /// before staging them.
    ///
    /// `out` must be disjoint from `table` and `ids`. Enqueues on `lc.stream`,
    /// needs no workspace, and reports validation errors eagerly. Zero tokens is
    /// a no-op.
    fn embedding(
        &self,
        out: TensorMut<'_>,
        table: TensorRef<'_>,
        ids: TensorRef<'_>,
        vocab_start: u32,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;

    /// Writes one new key row and one new value row per token into a paged KV
    /// cache: token `t` goes to `(page, slot) = slots[t]` of both caches, at
    /// element offset `page * stride[0] + slot * stride[1]`.
    ///
    /// The slots are a **device** tensor read when the kernel runs, for the same
    /// reason as [`embedding`](Self::embedding)'s ids: a launch recorded in a
    /// graph then serves every step, where a host-side run of copies bakes the
    /// addresses of the step it was recorded on. The op moves bytes and never
    /// casts.
    ///
    /// Operands are described by [`PagedKvAppend`]. Two tokens must not name the
    /// same slot, except that the caller may deliberately aim padding rows at one
    /// scratch slot, whose final contents are then unspecified. Enqueues on
    /// `lc.stream`, needs no workspace, and reports validation errors eagerly.
    /// Zero tokens is a no-op.
    fn paged_kv_append(&self, append: PagedKvAppend<'_>, lc: &LaunchCtx<'_>) -> Result<LaunchInfo>;

    /// Gathers embedding rows from an OCP FP8 `E4M3` table with a per-tensor
    /// scale, dequantising into `out`:
    /// `out[t, d] = cast(fp8_e4m3_to_f32(table[ids[t] - vocab_start, d]) * f32(scale[0]))`.
    ///
    /// # Operands
    ///
    /// - `table`: contiguous `[rows, width]`, [`DType::F8E4M3`]. May reside in
    ///   [`MemoryKind::HostPinned`](crate::memory::MemoryKind::HostPinned) or
    ///   registered UVA host memory (tagged with the same
    ///   [`DeviceId`](crate::device::DeviceId) as the launching device) for
    ///   zero-copy GPU gather.
    /// - `scale`: contiguous `[1]`, `F32` or `Bf16`;
    /// - `ids`: contiguous `[tokens]`, `I32`;
    /// - `out`: contiguous `[tokens, width]`, `F32`, `F16`, or `Bf16`.
    ///
    /// Ids outside `[vocab_start, vocab_start + rows)` (including negative ids)
    /// produce zero rows. Zero tokens is a no-op.
    fn embedding_fp8(
        &self,
        out: TensorMut<'_>,
        table: TensorRef<'_>,
        scale: TensorRef<'_>,
        ids: TensorRef<'_>,
        vocab_start: u32,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;
}
