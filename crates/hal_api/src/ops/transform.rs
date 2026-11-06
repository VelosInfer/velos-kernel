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

use crate::error::Result;
use crate::stream::{LaunchCtx, LaunchInfo};
use crate::tensor::{TensorMut, TensorRef};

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
}
