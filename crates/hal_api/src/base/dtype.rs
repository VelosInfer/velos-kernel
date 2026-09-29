//! Element types understood by the kernel layer.

/// A byte-addressable element type.
///
/// Only types whose elements occupy a whole number of bytes appear here.
/// Sub-byte formats (int4, nf4, mxfp4, ...) are never exposed as a `DType`:
/// they are always reached through a packed
/// [`QuantizedTensorRef`](crate::quant::QuantizedTensorRef), because such
/// tensors are meaningless without their scale/zero-point companions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum DType {
    /// IEEE-754 binary64.
    F64,
    /// IEEE-754 binary32.
    F32,
    /// TensorFloat-32: stored as 4 bytes, 19 significant bits. Compute-only.
    Tf32,
    /// IEEE-754 binary16.
    F16,
    /// bfloat16.
    Bf16,
    /// 8-bit float, 4 exponent / 3 mantissa bits (OCP `E4M3`).
    F8E4M3,
    /// 8-bit float, 5 exponent / 2 mantissa bits (OCP `E5M2`).
    F8E5M2,
    /// Signed 64-bit integer.
    I64,
    /// Signed 32-bit integer.
    I32,
    /// Signed 16-bit integer.
    I16,
    /// Signed 8-bit integer.
    I8,
    /// Unsigned 64-bit integer.
    U64,
    /// Unsigned 32-bit integer.
    U32,
    /// Unsigned 16-bit integer.
    U16,
    /// Unsigned 8-bit integer. Also the storage type for opaque packed payloads.
    U8,
    /// Boolean stored as one byte per element (`0` or `1`).
    Bool,
}

impl DType {
    /// Size of one element of this dtype, in bytes.
    ///
    /// Every dtype the kernel layer exposes occupies a whole number of bytes
    /// (sub-byte formats are only reachable packed; see the [`DType`] docs), so
    /// this is exact. Used by view builders to turn an element offset into the
    /// byte offset a [`DevicePtr`](crate::tensor::DevicePtr) carries.
    pub const fn size_bytes(self) -> usize {
        match self {
            DType::F64 | DType::I64 | DType::U64 => 8,
            DType::F32 | DType::Tf32 | DType::I32 | DType::U32 => 4,
            DType::F16 | DType::Bf16 | DType::I16 | DType::U16 => 2,
            DType::F8E4M3 | DType::F8E5M2 | DType::I8 | DType::U8 | DType::Bool => 1,
        }
    }
}

/// Coarse classification of a [`DType`], used by operation contracts that
/// accept "any float" or "any integer".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DTypeClass {
    /// Floating point, including the 8-bit formats.
    Float,
    /// Signed integer.
    SignedInt,
    /// Unsigned integer.
    UnsignedInt,
    /// Boolean.
    Bool,
}

/// Accumulation precision requested for a reduction-style operation.
///
/// This is a *request*: a backend that cannot honour it must fail with
/// [`KernelError::UnsupportedConfig`](crate::KernelError::UnsupportedConfig)
/// rather than silently accumulate in a lower precision, so that numerical
/// behaviour never changes behind the engine's back.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum AccumDType {
    /// Accumulate in the input dtype.
    Same,
    /// Accumulate in `f32`.
    F32,
    /// Accumulate in `f64`.
    F64,
    /// Accumulate in `i32` (integer/quantized paths).
    I32,
}
