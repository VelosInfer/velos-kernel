//! Raw FFI binding layer: one submodule per external kernel source.
//!
//! Each submodule declares the `extern "C"` symbols of one archive / shared
//! library and wraps them in thin, `Result`-returning functions that translate
//! the C ABI's `cudaError_t`-as-`int` into a [`KernelError`](hal_api::error::KernelError).
//! This is the layer the operator trait impls in [`crate::ops`] call into; the
//! split keeps the HAL-facing `*Ops` implementations separate from the unsafe
//! boundary they sit on.
//!
//! Every submodule is gated on the feature that links its artifact, exactly as
//! `build.rs` links them, so a build with a feature off compiles none of its
//! bindings:
//!
//! - [`cublas`] — float dense GEMM backing `gemm` (`cuda` feature). Unlike the
//!   others it links no offline archive: cudarc's dynamic-loading `cublas`
//!   bindings dlopen `libcublas` at run time, so it is available whenever the
//!   backend is built.
//! - [`flashinfer`] — paged-prefill attention + RMSNorm/GemmaRMSNorm
//!   (`flashinfer` feature, offline-nvcc `libflashinfer_ffi.a`).
//! - [`velos_kernels`] — our own hand-written kernels, currently the vectorised
//!   elementwise `add` (`velos_kernels` feature, offline-nvcc
//!   `libvelos_kernels.a`).
//! - [`deepgemm`] — SM90 grouped FP8 GEMM (`deepgemm` feature, offline-nvcc
//!   `libdeepgemm_ffi.a` + generated routing table).
//! - [`cutlass_moe`] — the bf16/f16 MoE expert grouped GEMM, a port of vLLM's
//!   CUTLASS `cutlass_moe_mm` (`cutlass_moe` feature, offline-nvcc
//!   `libcutlass_moe.a`).
//! - [`nccl`] — NCCL collectives backing `all_reduce` (`nccl` feature, links
//!   `libnccl.so.2`; plain C ABI, no offline nvcc step).

#[cfg(feature = "cuda")]
pub(crate) mod cublas;
#[cfg(feature = "cutlass_moe")]
pub(crate) mod cutlass_moe;
#[cfg(feature = "deepgemm")]
pub(crate) mod deepgemm;
#[cfg(feature = "flashinfer")]
pub(crate) mod flashinfer;
#[cfg(feature = "nccl")]
pub(crate) mod nccl;
#[cfg(feature = "velos_kernels")]
pub(crate) mod velos_kernels;

#[cfg(feature = "flashinfer")]
pub(crate) mod sampling;
