//! Shape and stride description.
//!
//! Shapes are fixed-capacity value types so that describing a tensor on the
//! launch path never allocates. See [`MAX_RANK`] for the capacity limit.

/// Maximum tensor rank the kernel layer can describe.
///
/// Transformer inference tops out at rank 5 (paged KV caches); 8 leaves room
/// without making [`Shape`] unreasonably large.
pub const MAX_RANK: usize = 8;

/// Extents of a tensor, most-significant dimension first.
///
/// Only the first `rank` entries of `dims` are meaningful; the rest must be
/// ignored by callees and are conventionally set to `0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Shape {
    /// Number of meaningful dimensions. Must be `<= MAX_RANK`.
    pub rank: u8,
    /// Extent of each dimension. An extent of `0` yields an empty tensor.
    pub dims: [usize; MAX_RANK],
}

/// Element strides of a tensor, most-significant dimension first.
///
/// Strides count *elements*, not bytes, so the same value works for any
/// [`DType`](crate::dtype::DType). They are signed to allow reversed views,
/// though most operations reject negative strides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Strides {
    /// Number of meaningful entries. Must equal the companion `Shape::rank`.
    pub rank: u8,
    /// Stride of each dimension, in elements.
    pub strides: [isize; MAX_RANK],
}

/// How a tensor's elements are laid out in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Layout {
    /// Row-major (C order) and gap-free. The default and the only layout every
    /// backend is required to accept.
    Contiguous,
    /// Explicit element strides. A backend that reports
    /// `Capabilities::strided_operands == false` rejects these.
    Strided(Strides),
}

impl Strides {
    /// The row-major (C-order) strides implied by `shape`: innermost stride `1`,
    /// each outer dimension the product of the extents nested inside it. This is
    /// the explicit form of [`Layout::Contiguous`], used when a view builder or
    /// a backend needs to reason about a contiguous operand's strides
    /// numerically (e.g. to `permute` it, or to walk it alongside a strided one).
    ///
    /// A rank-0 shape yields rank-0 strides.
    pub fn row_major(shape: &Shape) -> Self {
        let rank = shape.rank as usize;
        let mut strides = [0isize; MAX_RANK];
        let mut acc: isize = 1;
        for d in (0..rank).rev() {
            strides[d] = acc;
            acc *= shape.dims[d] as isize;
        }
        Self { rank: shape.rank, strides }
    }
}


/// What an operation requires of an operand's layout.
///
/// Returned by capability queries so the engine can insert a layout-normalising
/// copy exactly where one is needed instead of defensively everywhere.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LayoutRequirement {
    /// Any layout the backend supports.
    Any,
    /// Must be row-major contiguous.
    Contiguous,
    /// Must be contiguous in the innermost dimension; outer strides are free.
    InnermostContiguous,
}

/// A half-open range along one dimension, used to describe slices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DimRange {
    /// First index, inclusive.
    pub start: usize,
    /// One past the last index.
    pub end: usize,
}
