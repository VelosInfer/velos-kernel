//! `Matmul` group: dense and grouped GEMM.
//!
//! The first entry points to land are the two **m-grouped FP8 GEMMs** a
//! mixture-of-experts layer issues: a *contiguous* form (expert tokens permuted
//! into one packed matrix, split by a per-row `m_indices` group id) and a
//! *masked* form (a fixed per-group `M` with a runtime valid-row count, the
//! shape a CUDA-graph decode captures). Both are FP8 e4m3 inputs with block
//! scales — a per-token `1×128` activation scale and a `128×128` weight scale —
//! accumulating in f32 to a bf16 output. See the CUDA backend's `deepgemm`
//! module for the sole implementation today.
//!
//! Plain dense FP8 GEMM ([`MatmulOps::quant_gemm`]) has since landed alongside
//! them, reusing DeepGEMM's dense (`GemmType::Normal`) series — the same
//! `sm90_fp8_gemm_1d2d` kernel with a single group and no grouping metadata.
//! The **floating-point** grouped GEMM ([`MatmulOps::grouped_gemm`]) is the
//! 16-bit sibling of those two, grouped by an offsets array
//! ([`GroupedForm::Offsets`]) and used for bf16/f16 mixture-of-experts layers.
//! For the **non-quantized** path, [`MatmulOps::gemm`] is a plain floating-point
//! dense GEMM over `TensorRef` operands (bf16/f16), backed by cuBLAS on CUDA and
//! independent of the DeepGEMM archive. Batched dense GEMM lands later; it is the
//! rest of the mandatory `Matmul` group (`docs/design/kernel-api.md` §10).

use crate::error::Result;
use crate::quant::QuantizedTensorRef;
use crate::stream::{LaunchCtx, LaunchInfo};
use crate::tensor::{TensorMut, TensorRef};

/// How the rows of a grouped GEMM map to groups, carrying the per-form grouping
/// metadata that is the only thing distinguishing the forms.
///
/// The `out`/`a`/`b` operands are otherwise identical across forms, so they stay
/// positional arguments of [`MatmulOps::grouped_gemm`] and
/// [`MatmulOps::quant_grouped_gemm`]; only the grouping differs, and modelling it
/// as a sum type keeps the mixed-up metadata (a masked `expected_m` on a
/// contiguous launch, a missing `masked_m`) unrepresentable. Two contracts the
/// enum cannot carry in the type system are checked eagerly instead: operand
/// **rank** (`Contiguous` and `Offsets` take 2-D `out`/`a`, `Masked` takes 3-D)
/// and which entry point accepts which form. `quant_grouped_gemm` takes
/// `Contiguous` and `Masked`; `grouped_gemm` takes `Offsets`. The other forms
/// are rejected with [`KernelError::UnsupportedConfig`](crate::KernelError::UnsupportedConfig).
pub enum GroupedForm<'a> {
    /// Contiguous activation matrix: expert tokens permuted into one packed
    /// `[m, k]` matrix and split by a per-row group id.
    ///
    /// - `m_indices`: `[m]` `i32`, the group id of each activation row. Rows of
    ///   one group are contiguous and the count per group is a multiple of the
    ///   backend's contiguous-layout alignment (128 for DeepGEMM SM90); a
    ///   negative id marks a padding row that is skipped.
    ///
    /// With this form `out` is bf16 `[m, n]` and `a` is `[m, k]`.
    Contiguous {
        /// Per-row group ids; see the variant docs.
        m_indices: TensorRef<'a>,
    },
    /// Masked batch of equal-`M` groups: a fixed per-group `M` with a runtime
    /// valid-row count, the shape a CUDA-graph decode captures.
    ///
    /// - `masked_m`: `[num_groups]` `i32`, the valid row count of each group
    ///   (only the first `masked_m[g]` rows of group `g` participate).
    /// - `expected_m`: the average valid `M` across groups — a scheduling hint
    ///   the kernel sizes its grid on, and the key the offline routing table
    ///   buckets on, so it is what selects the launcher.
    ///
    /// With this form `out` is bf16 `[num_groups, m, n]` and `a` is
    /// `[num_groups, m, k]`.
    Masked {
        /// Valid row count per group; see the variant docs.
        masked_m: TensorRef<'a>,
        /// Average valid `M`, the routing/scheduling hint; see the variant docs.
        expected_m: usize,
    },
    /// Row ranges given by an offsets array, the tight expert layout of a
    /// mixture-of-experts layer (see [`MoeLayout::TIGHT`](crate::ops::moe::MoeLayout::TIGHT)).
    ///
    /// - `expert_offsets`: `[num_groups + 1]` `i32`; group `g` owns rows
    ///   `expert_offsets[g]..expert_offsets[g + 1]` of `a`/`out`. Groups sit back
    ///   to back with no padding, and rows at or past `expert_offsets[num_groups]`
    ///   are not written. The offsets are read on the device, so one launch covers
    ///   every group whatever the routing.
    ///
    /// With this form `out` is `[rows, n]` and `a` is `[rows, k]`.
    Offsets {
        /// Group row boundaries; see the variant docs.
        expert_offsets: TensorRef<'a>,
    },
}

/// Matrix-multiplication operations.
///
/// Backends that do not implement the group still implement these methods and
/// return [`KernelError::Unsupported`](crate::KernelError::Unsupported);
/// engines rule that out at start-up by checking
/// [`Capabilities::op_groups`](crate::device::Capabilities::op_groups) for
/// [`OpGroup::Matmul`](crate::device::OpGroup::Matmul).
pub trait MatmulOps {
    /// Quantized (FP8) M-grouped GEMM, in the contiguous or masked form selected
    /// by `form`. [`GroupedForm::Offsets`] is rejected with
    /// [`KernelError::UnsupportedConfig`](crate::KernelError::UnsupportedConfig);
    /// it belongs to the floating-point [`grouped_gemm`](MatmulOps::grouped_gemm).
    ///
    /// Computes, per group `g`, `out[g] = a[g] @ b[g]ᵀ` — how rows map to groups
    /// (a per-row `m_indices` vs a per-group `masked_m` + `expected_m`) and the
    /// `out`/`a` rank are set by [`GroupedForm`]; see its variant docs.
    ///
    /// The element type is a property of the operands, not of the method: `a`/`b`
    /// are [`QuantizedTensorRef`], so the [`QuantScheme`](crate::quant::QuantScheme)
    /// they carry is what selects the arithmetic — this is why a new dtype does
    /// not mean a new entry point. The only scheme implemented today is FP8 e4m3
    /// with block scales (described below); a backend declines any scheme it does
    /// not advertise in its [`Capabilities`](crate::device::Capabilities).
    ///
    /// # Operands
    ///
    /// - `a`: FP8 e4m3 activations, K-major, with a per-token `1×128` block
    ///   scale ([`QuantGranularity::Block { rows: 1, cols: 128 }`](crate::quant::QuantGranularity::Block)).
    /// - `b`: FP8 e4m3 weights `[num_groups, n, k]`, K-major, with a `128×128`
    ///   block scale.
    /// - `out`: bf16, f32 accumulation.
    /// - `form`: the grouping metadata, which also fixes the `out`/`a` rank.
    ///
    /// # Semantics
    ///
    /// Enqueues on `lc.stream` and returns; completion is observed through
    /// stream synchronisation. Shape/dtype/device/layout validation errors are
    /// reported eagerly. Needs no caller workspace.
    fn quant_grouped_gemm(
        &self,
        out: TensorMut<'_>,
        a: QuantizedTensorRef<'_>,
        b: QuantizedTensorRef<'_>,
        form: GroupedForm<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;

    /// Floating-point M-grouped GEMM over [`GroupedForm::Offsets`], vLLM's
    /// `cutlass_moe_mm` with 16-bit operands: for every group `g` and every row
    /// `p` in `expert_offsets[g]..expert_offsets[g + 1]`,
    /// `out[p, :] = a[p, :] · b[g]ᵀ`, accumulated in f32 and rounded once at the
    /// store. The other forms are rejected with
    /// [`KernelError::UnsupportedConfig`](crate::KernelError::UnsupportedConfig);
    /// the FP8 counterpart is
    /// [`quant_grouped_gemm`](MatmulOps::quant_grouped_gemm).
    ///
    /// The row count of `a` picks the tile configuration (vLLM's dispatch on
    /// `m`). Scratch comes from `lc.workspace`, at least
    /// [`grouped_gemm_workspace_size`](MatmulOps::grouped_gemm_workspace_size)
    /// bytes.
    ///
    /// # Operands
    ///
    /// - `a`: activations `[R, k]`, grouped by `form`;
    /// - `b`: stacked weights `[G, n, k]` (each group `[n, k]`,
    ///   `out = a · bᵀ`);
    /// - `out`: `[R, n]`, the dtype of `a` and `b`;
    /// - `form`: `Offsets` with `expert_offsets` `[G + 1]`, `i32`, as a
    ///   [`moe_permute`](crate::ops::moe::MoeOps::moe_permute) with
    ///   [`MoeLayout::TIGHT`](crate::ops::moe::MoeLayout::TIGHT) writes it,
    ///   `expert_offsets[G] <= R`.
    ///
    /// # Semantics
    ///
    /// Enqueues on `lc.stream` and returns; completion is observed through
    /// stream synchronisation. Shape/dtype/device/layout validation errors are
    /// reported eagerly.
    fn grouped_gemm(
        &self,
        out: TensorMut<'_>,
        a: TensorRef<'_>,
        b: TensorRef<'_>,
        form: GroupedForm<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;

    /// Bytes of `lc.workspace` that [`grouped_gemm`](MatmulOps::grouped_gemm)
    /// needs for `groups` groups, whatever the routing.
    fn grouped_gemm_workspace_size(&self, groups: usize) -> usize {
        let _ = groups;
        0
    }

    /// Quantized (FP8) dense GEMM: `out = a @ bᵀ`.
    ///
    /// The dense sibling of [`quant_grouped_gemm`](MatmulOps::quant_grouped_gemm) — the same
    /// FP8 e4m3 block-scale arithmetic (selected, as there, by the operands'
    /// [`QuantScheme`](crate::quant::QuantScheme)) over a single group, with no
    /// grouping metadata. Reuses DeepGEMM's dense (`GemmType::Normal`) series on
    /// the CUDA backend. The **non-quantized** counterpart is
    /// [`gemm`](MatmulOps::gemm), which takes plain [`TensorRef`] operands.
    ///
    /// # Operands
    ///
    /// - `a`: FP8 e4m3 activations `[m, k]`, K-major, per-token `1×128` block
    ///   scale ([`QuantGranularity::Block { rows: 1, cols: 128 }`](crate::quant::QuantGranularity::Block)).
    /// - `b`: FP8 e4m3 weights `[n, k]`, K-major, `128×128` block scale.
    /// - `out`: bf16 `[m, n]`, f32 accumulation.
    ///
    /// Unlike the contiguous grouped form, `M` need not be a multiple of 128 —
    /// the dense kernel handles a partial final tile; the caller's activation
    /// scale must still be TMA-aligned.
    ///
    /// # Semantics
    ///
    /// Enqueues on `lc.stream` and returns; completion is observed through
    /// stream synchronisation. Shape/dtype/device/layout validation errors are
    /// reported eagerly. Needs no caller workspace.
    fn quant_gemm(
        &self,
        out: TensorMut<'_>,
        a: QuantizedTensorRef<'_>,
        b: QuantizedTensorRef<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;

    /// Plain **floating-point** dense GEMM: `out = a @ bᵀ`.
    ///
    /// The non-quantized sibling of [`quant_gemm`](MatmulOps::quant_gemm). Where
    /// `quant_gemm` takes [`QuantizedTensorRef`] and selects FP8 arithmetic from a
    /// [`QuantScheme`](crate::quant::QuantScheme), `gemm` takes plain
    /// [`TensorRef`] operands and the arithmetic is simply their element type —
    /// so it is the entry point for an un-quantized (e.g. bf16 checkpoint) path,
    /// not a DeepGEMM one. On the CUDA backend it is backed by cuBLAS
    /// (`cublasGemmEx`), independent of the `deepgemm` archive.
    ///
    /// # Operands
    ///
    /// - `a`: activations `[m, k]`, row-major contiguous.
    /// - `b`: weights `[n, k]`, row-major contiguous.
    /// - `out`: `[m, n]`, row-major contiguous.
    ///
    /// `a`, `b` and `out` must all carry the **same** float dtype; the supported
    /// dtypes are those a backend advertises in
    /// [`Capabilities::storage_dtypes`](crate::device::Capabilities::storage_dtypes)
    /// (bf16 and f16 on CUDA today), and accumulation is in f32. `M`/`N`/`K` are
    /// arbitrary — no alignment requirement.
    ///
    /// # Semantics
    ///
    /// Enqueues on `lc.stream` and returns; completion is observed through stream
    /// synchronisation. Shape/dtype/device/layout validation errors are reported
    /// eagerly. Scratch comes from `lc.workspace`, sized by
    /// [`gemm_workspace_size`](MatmulOps::gemm_workspace_size); a zero-sized
    /// workspace is valid and leaves the backend on its own scratch.
    fn gemm(
        &self,
        out: TensorMut<'_>,
        a: TensorRef<'_>,
        b: TensorRef<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;

    /// Bytes of `lc.workspace` that let [`gemm`](MatmulOps::gemm) run its
    /// scratch-hungry algorithms (split-K and the like) out of caller-owned
    /// memory. Shape-independent; `0` when the backend wants none.
    fn gemm_workspace_size(&self) -> usize {
        0
    }
}
