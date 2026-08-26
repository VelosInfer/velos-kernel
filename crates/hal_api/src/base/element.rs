//! Typed element access for backends that compute on the host.
//!
//! Backend-facing glue in the same spirit as [`variant`](crate::variant):
//! optional machinery so that a host-computing backend (the CPU reference,
//! unified-memory devices, test harnesses) can write *one* generic kernel
//! per operation instead of one per dtype, and dispatch to the right
//! monomorphisation with a [`DType`]-keyed table lookup. The pattern is
//! proven at scale by candle's `UnaryOpT`/`Map1` layer.
//!
//! [`Element`] deliberately exposes only what reduction-style contracts
//! need: the [`DType`] identity and lossless widening to / rounding from the
//! `f32` accumulator (`kernel-api.md` §4.2 — accumulate in f32 regardless of
//! storage dtype). Device-only formats (`Tf32`, the f8 pair) get no impl
//! here: hosts cannot compute in them natively, and pretending otherwise
//! would bake rounding decisions into the interface. A backend that needs
//! more (e.g. integer elements for quant paths) can implement the trait for
//! its own types.
//!
//! The half-precision types are re-exported so backends name them through
//! this module and stay on the workspace's `half` version.

use crate::dtype::DType;

pub use half::{bf16, f16};

/// A Rust type that stores one tensor element of a known [`DType`].
///
/// Implementations must be exactly the width [`DType`] prescribes, with the
/// backend's native byte order; a `TensorRef` whose descriptor says
/// `Self::DTYPE` must be soundly viewable as `&[Self]`.
pub trait Element: Copy + Send + Sync + 'static {
    /// The dtype this type stores.
    const DTYPE: DType;

    /// Widens to the `f32` accumulator. Must be exact for every value the
    /// type can hold.
    fn to_f32(self) -> f32;

    /// Rounds from the `f32` accumulator (round-to-nearest-even).
    fn from_f32(v: f32) -> Self;
}

impl Element for f32 {
    const DTYPE: DType = DType::F32;
    fn to_f32(self) -> f32 {
        self
    }
    fn from_f32(v: f32) -> Self {
        v
    }
}

impl Element for f16 {
    const DTYPE: DType = DType::F16;
    fn to_f32(self) -> f32 {
        f16::to_f32(self)
    }
    fn from_f32(v: f32) -> Self {
        f16::from_f32(v)
    }
}

impl Element for bf16 {
    const DTYPE: DType = DType::Bf16;
    fn to_f32(self) -> f32 {
        bf16::to_f32(self)
    }
    fn from_f32(v: f32) -> Self {
        bf16::from_f32(v)
    }
}
