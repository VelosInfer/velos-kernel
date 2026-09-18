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
//! Plain and batched dense GEMM land later under this same trait; they are the
//! rest of the mandatory `Matmul` group (`docs/design/kernel-api.md` §10).

use crate::error::Result;
use crate::quant::QuantizedTensorRef;
use crate::stream::{LaunchCtx, LaunchInfo};
use crate::tensor::{TensorMut, TensorRef};

/// Which m-grouped form a grouped FP8 GEMM runs, carrying the per-form grouping
/// metadata that is the only thing distinguishing the two.
///
/// The `out`/`a`/`b` operands are otherwise identical across forms, so they stay
/// positional arguments of [`MatmulOps::grouped_gemm`]; only the grouping
/// differs, and modelling it as a sum type keeps the illegal combinations
/// (a masked `expected_m` on a contiguous launch, a missing `masked_m`)
/// unrepresentable rather than validated. The one contract the enum cannot carry
/// in the type system is operand **rank**: `Contiguous` takes 2-D `out`/`a`,
/// `Masked` takes 3-D `out`/`a` (see the variant docs), checked eagerly.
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
}

/// Matrix-multiplication operations.
///
/// Backends that do not implement the group still implement these methods and
/// return [`KernelError::Unsupported`](crate::KernelError::Unsupported);
/// engines rule that out at start-up by checking
/// [`Capabilities::op_groups`](crate::device::Capabilities::op_groups) for
/// [`OpGroup::Matmul`](crate::device::OpGroup::Matmul).
pub trait MatmulOps {
    /// M-grouped GEMM, in the contiguous or masked form selected by `form`.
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
    fn grouped_gemm(
        &self,
        out: TensorMut<'_>,
        a: QuantizedTensorRef<'_>,
        b: QuantizedTensorRef<'_>,
        form: GroupedForm<'_>,
        lc: &LaunchCtx<'_>,
    ) -> Result<LaunchInfo>;
}
