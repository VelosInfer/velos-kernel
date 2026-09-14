//! Shared vocabulary and provided machinery: no trait in here is something
//! a device backend *must* implement.
//!
//! - Plain data types both sides speak: [`device`] (identity, properties,
//!   capabilities), [`dtype`], [`shape`], [`tensor`] (borrowed views),
//!   [`quant`], [`error`].
//! - Optional backend-side utilities with provided implementations:
//!   [`variant`] (variant registration + dispatch), [`element`] (dtype
//!   genericity for host-computing backends).
//! - [`trace`] (launch tracing) sits here because both sides feed it: the
//!   caller-facing executor describes the launch, [`variant`] names the
//!   implementation the backend picked.
//!
//! These modules are re-exported at the crate root, so paths stay
//! `hal_api::tensor::...` etc.; this folder exists to keep the shared
//! vocabulary physically separate from the backend contract modules
//! (`backend`, `stream`, `memory`, `ops/`) and the caller-facing layer
//! (`executor/`, `registry.rs`).

pub mod device;
pub mod dtype;
pub mod element;
pub mod error;
pub mod quant;
pub mod shape;
pub mod tensor;
pub mod trace;
pub mod variant;
