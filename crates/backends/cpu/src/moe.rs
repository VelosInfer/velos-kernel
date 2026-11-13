//! BF16 MoE reference with storage rounding at every projection/activation.
use std::sync::Arc;
use hal_api::element::bf16;
use hal_api::moe::{Moe, MoeConfig, MoeWeights};
use hal_api::{LaunchInfo, Result, Stream, TensorMut, TensorRef, Workspace};

pub(crate) struct Reference {
    pub(crate) config: MoeConfig,
    pub(crate) stream: Arc<dyn Stream>,
}

fn addr(t: TensorRef<'_>) -> *const bf16 {
    (t.ptr.base + t.ptr.byte_offset as u64) as *const bf16
}

fn matvec(x: &[bf16], w: &[bf16], rows: usize) -> Vec<bf16> {
    w.chunks_exact(x.len()).take(rows).map(|row| {
        bf16::from_f32(row.iter().zip(x).map(|(w, x)| w.to_f32() * x.to_f32()).sum())
    }).collect()
}

fn expert(x: &[bf16], gu: &[bf16], down: &[bf16], i: usize) -> Vec<bf16> {
    let projected = matvec(x, gu, 2 * i);
    let activated: Vec<_> = (0..i).map(|j| {
        let gate = projected[j].to_f32();
        bf16::from_f32(gate / (1.0 + (-gate).exp()) * projected[i + j].to_f32())
    }).collect();
    matvec(&activated, down, x.len())
}

impl Moe for Reference {
    fn config(&self) -> MoeConfig { self.config }
    fn stream(&self) -> &Arc<dyn Stream> { &self.stream }
    fn workspace_size(&self, rows: usize) -> Result<usize> {
        if rows == 0 || rows > self.config.max_rows {
            return Err(hal_api::KernelError::InvalidArgument { op: "moe", detail: "rows exceed capacity".into() });
        }
        Ok(0)
    }
    unsafe fn execute(&mut self, out: TensorMut<'_>, input: TensorRef<'_>, w: MoeWeights<'_>, ws: Workspace<'_>) -> Result<LaunchInfo> {
        let rows = hal_api::moe::validate_operands(self.stream.device(), self.config, &out, input, w, ws, 0)?;
        let (h, e, i, k) = (self.config.hidden, self.config.experts, self.config.intermediate, self.config.top_k);
        // SAFETY: shared validation and caller's allocation lifetime contract.
        unsafe {
            let input = std::slice::from_raw_parts(addr(input), rows * h);
            let router = std::slice::from_raw_parts(addr(w.router), e * h);
            let gu = std::slice::from_raw_parts(addr(w.expert_gate_up), e * 2 * i * h);
            let down = std::slice::from_raw_parts(addr(w.expert_down), e * h * i);
            let sgu = std::slice::from_raw_parts(addr(w.shared_gate_up), 2 * i * h);
            let sd = std::slice::from_raw_parts(addr(w.shared_down), h * i);
            let sg = std::slice::from_raw_parts(addr(w.shared_gate), h);
            let out = std::slice::from_raw_parts_mut((out.ptr.base + out.ptr.byte_offset as u64) as *mut bf16, rows * h);
            for (x, out) in input.chunks_exact(h).zip(out.chunks_exact_mut(h)) {
                let logits = matvec(x, router, e);
                let mut order: Vec<_> = (0..e).collect();
                order.sort_by(|a, b| logits[*b].to_f32().total_cmp(&logits[*a].to_f32()).then(a.cmp(b)));
                let max = logits[order[0]].to_f32();
                let selected = &order[..k];
                let mass: f32 = selected.iter().map(|id| (logits[*id].to_f32() - max).exp()).sum();
                let mut routed = vec![0.0f32; h];
                for id in selected {
                    let probability = (logits[*id].to_f32() - max).exp() / mass;
                    let value = expert(x, &gu[id * 2 * i * h..(id + 1) * 2 * i * h], &down[id * h * i..(id + 1) * h * i], i);
                    for j in 0..h { routed[j] += probability * value[j].to_f32(); }
                }
                let shared = expert(x, sgu, sd, i);
                let gate = matvec(x, sg, 1)[0].to_f32();
                let sigmoid = bf16::from_f32(1.0 / (1.0 + (-gate).exp())).to_f32();
                for j in 0..h {
                    let routed = bf16::from_f32(routed[j]).to_f32();
                    let shared = bf16::from_f32(shared[j].to_f32() * sigmoid).to_f32();
                    out[j] = bf16::from_f32(routed + shared);
                }
            }
        }
        Ok(LaunchInfo::with_variant("reference_bf16_moe"))
    }
}
