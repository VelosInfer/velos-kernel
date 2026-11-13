//! Stream-bound, rank-local BF16 MoE. Norm, residual and TP SUM are caller policy.

use crate::{DType, DeviceId, KernelError, Layout, LaunchInfo, Result, Stream, TensorMut, TensorRef, Workspace};
use std::sync::Arc;

/// Global experts and rank-local intermediate dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeConfig {
    /// Model hidden width.
    pub hidden: usize,
    /// Global routed expert count (EP dispatch is separate).
    pub experts: usize,
    /// Renormalized softmax expert selections per token.
    pub top_k: usize,
    /// Rank-local intermediate width, routed and shared.
    pub intermediate: usize,
    /// Maximum query rows supported by the recipe.
    pub max_rows: usize,
}

/// Contiguous immutable weights, with gate then up inside each expert.
#[derive(Clone, Copy)]
pub struct MoeWeights<'a> {
    /// Router `[experts, hidden]`.
    pub router: TensorRef<'a>,
    /// Routed `[experts, 2 * intermediate, hidden]`.
    pub expert_gate_up: TensorRef<'a>,
    /// Routed `[experts, hidden, intermediate]`.
    pub expert_down: TensorRef<'a>,
    /// Shared `[2 * intermediate, hidden]`.
    pub shared_gate_up: TensorRef<'a>,
    /// Shared `[hidden, intermediate]`.
    pub shared_down: TensorRef<'a>,
    /// Shared sigmoid gate `[1, hidden]`.
    pub shared_gate: TensorRef<'a>,
}

/// One startup-bound recipe; output includes the gated shared contribution.
pub trait Moe: Send {
    /// Bound dimensions and capacity.
    fn config(&self) -> MoeConfig;
    /// Exact stream retained by this recipe.
    fn stream(&self) -> &Arc<dyn Stream>;
    /// Caller-owned scratch bytes for `rows`.
    fn workspace_size(&self, rows: usize) -> Result<usize>;
    /// All operands must stay alive until the retained stream completes.
    ///
    /// # Safety
    /// Live device allocations; disjoint output/scratch and inputs.
    unsafe fn execute(&mut self, out: TensorMut<'_>, input: TensorRef<'_>, weights: MoeWeights<'_>, workspace: Workspace<'_>) -> Result<LaunchInfo>;
}

/// Validate dimensions before creating any backend resources.
pub fn validate_config(c: MoeConfig) -> Result<()> {
    if c.hidden == 0 || c.experts == 0 || c.top_k == 0 || c.top_k > c.experts || c.intermediate == 0 || c.max_rows == 0 {
        return Err(invalid("positive dimensions and 1 <= top_k <= experts required"));
    }
    Ok(())
}

fn invalid(detail: impl Into<String>) -> KernelError {
    KernelError::InvalidArgument { op: "moe", detail: detail.into() }
}

/// Shared backend validation, including complete address overlap checks.
pub fn validate_operands(device: DeviceId, c: MoeConfig, out: &TensorMut<'_>, input: TensorRef<'_>, w: MoeWeights<'_>, ws: Workspace<'_>, required: usize) -> Result<usize> {
    validate_config(c)?;
    let rows = input.desc.shape.dims[0];
    if rows == 0 || rows > c.max_rows { return Err(invalid("rows exceed recipe capacity")); }
    let (h, e, i) = (c.hidden, c.experts, c.intermediate);
    let mut ranges = Vec::new();
    for (ptr, desc, actual, dims) in [
        (out.ptr, out.desc, out.device, vec![rows, h]),
        (input.ptr, input.desc, input.device, vec![rows, h]),
        (w.router.ptr, w.router.desc, w.router.device, vec![e, h]),
        (w.expert_gate_up.ptr, w.expert_gate_up.desc, w.expert_gate_up.device, vec![e, 2 * i, h]),
        (w.expert_down.ptr, w.expert_down.desc, w.expert_down.device, vec![e, h, i]),
        (w.shared_gate_up.ptr, w.shared_gate_up.desc, w.shared_gate_up.device, vec![2 * i, h]),
        (w.shared_down.ptr, w.shared_down.desc, w.shared_down.device, vec![h, i]),
        (w.shared_gate.ptr, w.shared_gate.desc, w.shared_gate.device, vec![1, h]),
    ] {
        if actual != device { return Err(KernelError::DeviceMismatch { op: "moe", expected: device, actual }); }
        if desc.dtype != DType::Bf16 || desc.layout != Layout::Contiguous || desc.shape.rank as usize != dims.len() || desc.shape.dims[..dims.len()] != dims {
            return Err(invalid(format!("expected contiguous BF16 {dims:?}")));
        }
        let bytes = dims.iter().try_fold(2usize, |n, d| n.checked_mul(*d)).ok_or_else(|| invalid("tensor size overflow"))?;
        let start = ptr.base.checked_add(ptr.byte_offset as u64).ok_or_else(|| invalid("pointer overflow"))?;
        let end = start.checked_add(bytes as u64).ok_or_else(|| invalid("address span overflow"))?;
        if start == 0 || start % 2 != 0 { return Err(invalid("null or unaligned tensor")); }
        ranges.push(start..end);
    }
    if ws.size < required { return Err(KernelError::WorkspaceTooSmall { op: "moe", required, provided: ws.size }); }
    if ws.size != 0 {
        let start = ws.ptr.base.checked_add(ws.ptr.byte_offset as u64).ok_or_else(|| invalid("workspace pointer overflow"))?;
        let end = start.checked_add(ws.size as u64).ok_or_else(|| invalid("workspace span overflow"))?;
        if start == 0 || start % 256 != 0 { return Err(invalid("workspace must be 256-byte aligned")); }
        ranges.push(start..end);
    }
    for (a, b) in ranges.iter().enumerate().flat_map(|(n, a)| ranges.iter().skip(n + 1).map(move |b| (a, b))) {
        if a.start < b.end && b.start < a.end { return Err(invalid("MoE operands overlap")); }
    }
    Ok(rows)
}
