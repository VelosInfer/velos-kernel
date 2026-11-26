//! Non-owning views over device memory.
//!
//! The kernel layer deliberately has no tensor *container*. The engine owns
//! every allocation (it needs to, in order to run its own arena and KV-cache
//! pools) and hands kernels borrowed descriptions of that memory. A view is
//! therefore just `(pointer, dtype, shape, layout, device)`.

use core::marker::PhantomData;

use crate::device::DeviceId;
use crate::dtype::DType;
use crate::error::{KernelError, Result};
use crate::shape::{DimRange, Layout, Shape, Strides, MAX_RANK};

/// A location in device memory.
///
/// Backends that are pointer-addressable (CPU, CUDA, ROCm, unified memory) put
/// the virtual address in `base`. Backends that are handle-based, where
/// pointer arithmetic is not meaningful (Metal, Vulkan, OpenCL, some NPU
/// runtimes), put an opaque buffer identifier in `base` and express slicing
/// through `byte_offset`. Callers must treat `base` as opaque and only ever
/// adjust `byte_offset`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DevicePtr {
    /// Backend-defined base: a raw address, or an opaque buffer id.
    pub base: u64,
    /// Byte offset from `base`. Slicing a view only changes this field.
    pub byte_offset: usize,
}

/// Everything about a tensor except where its bytes live.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorDesc {
    /// Element type.
    pub dtype: DType,
    /// Extents.
    pub shape: Shape,
    /// Memory layout.
    pub layout: Layout,
}

impl TensorDesc {
    /// This operand's element strides made explicit: the stored `Strided`
    /// strides, or the row-major strides a `Contiguous` layout implies. The
    /// common currency the view builders reason in.
    fn element_strides(&self) -> Strides {
        match self.layout {
            Layout::Contiguous => Strides::row_major(&self.shape),
            Layout::Strided(s) => s,
        }
    }

    /// Reorders the axes by `perm`: axis `i` of the result is axis `perm[i]` of
    /// `self` (`[tokens, heads, dim].permute(&[1, 0, 2])` → `[heads, tokens,
    /// dim]`). Pure metadata — no bytes move — so the result is a
    /// [`Strided`](Layout::Strided) view whose strides follow the moved axes; a
    /// following [`materialize`](crate::ops::transform::TransformOps::materialize) is
    /// what packs it. `perm` must be a permutation of `0..rank`.
    pub fn permute(&self, perm: &[usize]) -> TensorDesc {
        let rank = self.shape.rank as usize;
        assert_eq!(perm.len(), rank, "permute: perm length must equal rank {rank}");
        let src = self.element_strides();
        let mut dims = [0usize; MAX_RANK];
        let mut strides = [0isize; MAX_RANK];
        let mut seen = [false; MAX_RANK];
        for (i, &p) in perm.iter().enumerate() {
            assert!(p < rank, "permute: axis {p} out of range for rank {rank}");
            assert!(!seen[p], "permute: axis {p} repeated");
            seen[p] = true;
            dims[i] = self.shape.dims[p];
            strides[i] = src.strides[p];
        }
        TensorDesc {
            dtype: self.dtype,
            shape: Shape { rank: self.shape.rank, dims },
            layout: Layout::Strided(Strides { rank: self.shape.rank, strides }),
        }
    }

    /// A view with hand-specified extents and element `strides` over the same
    /// storage — the escape hatch for layouts the other builders don't spell
    /// (e.g. an overlapping window). Caller asserts the strides stay in bounds
    /// of the allocation. `dims` and `strides` must be the same length, at most
    /// [`MAX_RANK`].
    pub fn as_strided(&self, dims: &[usize], strides: &[isize]) -> TensorDesc {
        assert_eq!(dims.len(), strides.len(), "as_strided: dims/strides length mismatch");
        assert!(dims.len() <= MAX_RANK, "as_strided: rank {} exceeds MAX_RANK", dims.len());
        let rank = dims.len() as u8;
        let mut d = [0usize; MAX_RANK];
        let mut s = [0isize; MAX_RANK];
        d[..dims.len()].copy_from_slice(dims);
        s[..strides.len()].copy_from_slice(strides);
        TensorDesc {
            dtype: self.dtype,
            shape: Shape { rank, dims: d },
            layout: Layout::Strided(Strides { rank, strides: s }),
        }
    }

    /// The same shape and dtype laid out row-major and gap-free: the target
    /// descriptor a [`materialize`](crate::ops::transform::TransformOps::materialize)
    /// call writes into.
    pub fn contiguous(&self) -> TensorDesc {
        TensorDesc { dtype: self.dtype, shape: self.shape, layout: Layout::Contiguous }
    }

    /// Whether this descriptor is *already* row-major and gap-free — what a
    /// [`materialize`](crate::ops::transform::TransformOps::materialize) would
    /// produce, and the layout every backend is required to accept.
    ///
    /// A [`Contiguous`](Layout::Contiguous) layout always is; a
    /// [`Strided`](Layout::Strided) one only when its strides equal the
    /// row-major strides of its shape — an identity `permute`, a slice along the
    /// outermost axis, and the like. This is the predicate a caller uses to skip
    /// a repack that the layout *tag* alone would wrongly force.
    pub fn is_contiguous(&self) -> bool {
        match self.layout {
            Layout::Contiguous => true,
            Layout::Strided(s) => s == Strides::row_major(&self.shape),
        }
    }

    /// The element stride between the rows (index along the outermost axis) when
    /// every row is itself packed: a [`Contiguous`](Layout::Contiguous) layout, or a
    /// [`Strided`](Layout::Strided) one whose inner strides are the row-major ones of
    /// the inner shape (the stride of a size-1 axis is never stepped, so it is
    /// ignored) and whose row stride is at least a row. That is a column window of a
    /// wider matrix, such as the `q|k|v` part of a fused projection's `[T, C_total]`
    /// output sliced along its last axis, and what an op that takes a *row-strided*
    /// operand accepts. `None` for any other layout (a permuted or overlapping
    /// view, a negative stride) and for a rank-0 descriptor.
    ///
    /// With one row (or none) the stride is never used and the row length is
    /// returned.
    pub fn row_stride(&self) -> Option<usize> {
        let rank = self.shape.rank as usize;
        if rank == 0 {
            return None;
        }
        let row: usize = self.shape.dims[1..rank].iter().product();
        let Layout::Strided(s) = self.layout else { return Some(row) };
        let mut expected = 1isize;
        for d in (1..rank).rev() {
            let size = self.shape.dims[d];
            if size != 1 && s.strides[d] != expected {
                return None;
            }
            expected *= size as isize;
        }
        if self.shape.dims[0] <= 1 {
            return Some(row);
        }
        let outer = s.strides[0];
        (outer >= row as isize).then_some(outer as usize)
    }

    /// **Not yet implemented.** Reinterprets the elements under a new shape
    /// without moving them, when the current layout permits it. The interface is
    /// reserved so call sites can be written against it; today it always returns
    /// [`InvalidArgument`](KernelError::InvalidArgument).
    pub fn reshape(&self, _dims: &[usize]) -> Result<TensorDesc> {
        Err(KernelError::InvalidArgument {
            op: "reshape",
            detail: "TensorDesc::reshape is not yet implemented".into(),
        })
    }
}

/// Narrows `desc` along `dim` to `range`, returning the sliced descriptor and
/// the byte offset the new origin sits at. The result always carries explicit
/// [`Strided`](Layout::Strided) strides (those of the parent), so a slice of a
/// contiguous parent correctly describes the gaps a sub-range introduces.
fn slice_desc(desc: &TensorDesc, dim: usize, range: DimRange) -> (TensorDesc, usize) {
    let rank = desc.shape.rank as usize;
    assert!(dim < rank, "slice: dim {dim} out of range for rank {rank}");
    let extent = desc.shape.dims[dim];
    assert!(
        range.start <= range.end && range.end <= extent,
        "slice: range {}..{} out of bounds for extent {extent}",
        range.start,
        range.end,
    );
    let strides = desc.element_strides();
    let stride = strides.strides[dim];
    // The builders only ever produce non-negative strides; a negative-stride
    // origin shift would move backwards, which nothing needs yet.
    assert!(stride >= 0, "slice: negative stride on axis {dim} not supported");
    let delta = range.start * stride as usize * desc.dtype.size_bytes();
    let mut dims = desc.shape.dims;
    dims[dim] = range.end - range.start;
    (
        TensorDesc {
            dtype: desc.dtype,
            shape: Shape { rank: desc.shape.rank, dims },
            layout: Layout::Strided(strides),
        },
        delta,
    )
}


/// A read-only view of a tensor in device memory.
///
/// # Invariants
///
/// Whoever constructs a view asserts all of the following, and every operation
/// that receives one is entitled to rely on them:
///
/// - `ptr` addresses live, initialised memory resident on `device`, large
///   enough for every element `desc` describes;
/// - the allocation outlives `'a`, *and* outlives completion of every stream
///   operation the view is passed to (the borrow checker only enforces the
///   former — see the asynchrony rules in [`crate::stream`]);
/// - `desc.layout` describes indices that all fall inside that allocation;
/// - the bytes are not mutated by anyone else for the duration of `'a`.
///
/// Constructing a view is therefore an `unsafe` act; the constructors and
/// validators land together with the first backend implementation.
#[derive(Debug, Clone, Copy)]
pub struct TensorRef<'a> {
    /// Where the first element lives.
    pub ptr: DevicePtr,
    /// Type, extents and layout.
    pub desc: TensorDesc,
    /// Device the memory is resident on.
    pub device: DeviceId,
    /// Ties the view to the lifetime of the owning allocation.
    pub lifetime: PhantomData<&'a u8>,
}

/// A writable view of a tensor in device memory.
///
/// Carries the same invariants as [`TensorRef`], plus exclusivity: for the
/// duration of `'a` no other view may read or write the same bytes, unless the
/// operation being called explicitly documents an in-place aliasing rule.
///
/// Deliberately not `Copy`, so that handing the same output to two operands is
/// at least visible at the call site.
#[derive(Debug)]
pub struct TensorMut<'a> {
    /// Where the first element lives.
    pub ptr: DevicePtr,
    /// Type, extents and layout.
    pub desc: TensorDesc,
    /// Device the memory is resident on.
    pub device: DeviceId,
    /// Ties the view to the lifetime of the owning allocation.
    pub lifetime: PhantomData<&'a mut u8>,
}

impl<'a> TensorRef<'a> {
    /// Narrows this view along `dim` to the half-open `range`, moving the origin
    /// and shrinking that extent. The result carries explicit strides, so a
    /// slice of a contiguous parent correctly describes any gaps (feed it to
    /// [`materialize`](crate::ops::transform::TransformOps::materialize) to pack it).
    pub fn slice(self, dim: usize, range: DimRange) -> Self {
        let (desc, delta) = slice_desc(&self.desc, dim, range);
        Self {
            ptr: DevicePtr { base: self.ptr.base, byte_offset: self.ptr.byte_offset + delta },
            desc,
            device: self.device,
            lifetime: self.lifetime,
        }
    }

    /// Reorders the axes; see [`TensorDesc::permute`]. Pure metadata: the pointer
    /// is unchanged.
    pub fn permute(self, perm: &[usize]) -> Self {
        Self { desc: self.desc.permute(perm), ..self }
    }

    /// Reinterprets the storage with explicit extents/strides; see
    /// [`TensorDesc::as_strided`]. Pure metadata.
    pub fn as_strided(self, dims: &[usize], strides: &[isize]) -> Self {
        Self { desc: self.desc.as_strided(dims, strides), ..self }
    }

    /// **Not yet implemented**; see [`TensorDesc::reshape`].
    pub fn reshape(self, dims: &[usize]) -> Result<Self> {
        Ok(Self { desc: self.desc.reshape(dims)?, ..self })
    }
}

impl<'a> TensorMut<'a> {
    /// Narrows this writable view along `dim` to the half-open `range`. Consumes
    /// `self`, so the narrower view is the only one that survives — exclusivity
    /// is preserved. See [`TensorRef::slice`].
    pub fn slice(self, dim: usize, range: DimRange) -> Self {
        let (desc, delta) = slice_desc(&self.desc, dim, range);
        Self {
            ptr: DevicePtr { base: self.ptr.base, byte_offset: self.ptr.byte_offset + delta },
            desc,
            device: self.device,
            lifetime: self.lifetime,
        }
    }

    /// Reorders the axes; see [`TensorDesc::permute`]. Pure metadata.
    pub fn permute(self, perm: &[usize]) -> Self {
        Self { desc: self.desc.permute(perm), ..self }
    }

    /// Reinterprets the storage with explicit extents/strides; see
    /// [`TensorDesc::as_strided`]. Pure metadata.
    pub fn as_strided(self, dims: &[usize], strides: &[isize]) -> Self {
        Self { desc: self.desc.as_strided(dims, strides), ..self }
    }

    /// **Not yet implemented**; see [`TensorDesc::reshape`].
    pub fn reshape(self, dims: &[usize]) -> Result<Self> {
        Ok(Self { desc: self.desc.reshape(dims)?, ..self })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(dims: &[usize], layout: Layout) -> TensorDesc {
        let mut shape = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
        shape.dims[..dims.len()].copy_from_slice(dims);
        TensorDesc { dtype: DType::F32, shape, layout }
    }

    fn strided(dims: &[usize], strides: &[isize]) -> Layout {
        let mut s = [0isize; MAX_RANK];
        s[..strides.len()].copy_from_slice(strides);
        Layout::Strided(Strides { rank: dims.len() as u8, strides: s })
    }

    #[test]
    fn a_contiguous_layout_is_contiguous() {
        assert!(desc(&[2, 3], Layout::Contiguous).is_contiguous());
        assert!(desc(&[], Layout::Contiguous).is_contiguous()); // rank-0
    }

    #[test]
    fn row_major_strides_count_as_contiguous() {
        // An explicit-strides view that happens to be row-major — e.g. a slice
        // along the outermost axis — needs no repack.
        assert!(desc(&[2, 3], strided(&[2, 3], &[3, 1])).is_contiguous());
    }

    #[test]
    fn a_gap_or_a_transpose_is_not_contiguous() {
        assert!(!desc(&[2, 3], strided(&[2, 3], &[4, 1])).is_contiguous()); // inner row gap
        assert!(!desc(&[3, 2], strided(&[3, 2], &[1, 3])).is_contiguous()); // transposed
    }

    #[test]
    fn a_window_of_a_wider_matrix_has_a_row_stride() {
        // Contiguous: the row length. A column window of a 12-wide matrix: 12.
        assert_eq!(desc(&[4, 8], Layout::Contiguous).row_stride(), Some(8));
        assert_eq!(desc(&[4, 8], strided(&[4, 8], &[12, 1])).row_stride(), Some(12));
        // Per-head view of the same window: the heads are packed within a row.
        assert_eq!(desc(&[4, 2, 4], strided(&[4, 2, 4], &[12, 4, 1])).row_stride(), Some(12));
        // One row: the stride is never stepped, so any value (and the row length) is fine.
        assert_eq!(desc(&[1, 8], strided(&[1, 8], &[12, 1])).row_stride(), Some(8));
        // A size-1 axis inside a row has a stride nobody steps.
        assert_eq!(desc(&[4, 1, 8], strided(&[4, 1, 8], &[12, 99, 1])).row_stride(), Some(12));
    }

    #[test]
    fn a_gap_inside_a_row_or_overlapping_rows_has_no_row_stride() {
        assert_eq!(desc(&[4, 8], strided(&[4, 8], &[12, 2])).row_stride(), None); // gap inside a row
        assert_eq!(desc(&[4, 2, 4], strided(&[4, 2, 4], &[12, 8, 1])).row_stride(), None); // gap between heads
        assert_eq!(desc(&[4, 8], strided(&[4, 8], &[4, 1])).row_stride(), None); // rows overlap
        assert_eq!(desc(&[4, 8], strided(&[4, 8], &[-12, 1])).row_stride(), None); // reversed
        assert_eq!(desc(&[3, 2], strided(&[3, 2], &[1, 3])).row_stride(), None); // transposed
        assert_eq!(desc(&[], Layout::Contiguous).row_stride(), None); // rank 0
    }
}

