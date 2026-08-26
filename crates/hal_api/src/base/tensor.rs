//! Non-owning views over device memory.
//!
//! The kernel layer deliberately has no tensor *container*. The engine owns
//! every allocation (it needs to, in order to run its own arena and KV-cache
//! pools) and hands kernels borrowed descriptions of that memory. A view is
//! therefore just `(pointer, dtype, shape, layout, device)`.

use core::marker::PhantomData;

use crate::device::DeviceId;
use crate::dtype::DType;
use crate::shape::{Layout, Shape};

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
