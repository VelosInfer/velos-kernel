//! Operation groups: one trait per [`OpGroup`](crate::device::OpGroup)
//! variant, landing incrementally.
//!
//! Each group trait becomes a supertrait of
//! [`Kernels`](crate::backend::Kernels) when it lands, which is what forces
//! every backend to answer every entry point — a backend that lacks a group
//! still implements its methods and returns
//! [`KernelError::Unsupported`](crate::KernelError::Unsupported), and the
//! engine rules that path out at start-up via
//! [`Capabilities::op_groups`](crate::device::Capabilities::op_groups).
//!
//! [`norm`] landed first as the end-to-end pathfinder (simplest contract: no
//! workspace); [`attention`] followed as the first stateful group (a host-side
//! `plan` step and persistent scheduling scratch). The five mandatory groups
//! (`Transfer`, `Transform`, `Elementwise`, `Reduce`, `Matmul`) follow per the
//! roadmap in `docs/design/kernel-api.md` §10.

pub mod attention;
pub mod collective;
pub mod elementwise;
pub mod gated_delta;
pub mod matmul;
pub mod moe;
pub mod norm;
pub mod sampling;
pub mod position;
pub mod quant;
pub mod transform;
