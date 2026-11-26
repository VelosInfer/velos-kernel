//! Centralized operator tests for the `Moe` group: vLLM's router top-k, the
//! slot permutation with its activation gather, the 16-bit grouped expert GEMM
//! and the unpermute, comparing backends.
//!
//! Same shape as the other operator tests: every op is driven through the
//! public call chain ([`hal_api::Executor`] → `Kernels` → the backend op), with
//! operands staged through `Device` memory as a real launch does. The **CPU
//! reference backend runs on every host** and produces the expected values (its
//! own semantics are pinned by the unit tests in `hal_api_cpu`'s `ops/moe.rs`);
//! with the `velos_kernels` feature (plus `cutlass_moe` for the GEMM) and a
//! visible GPU the **CUDA backend** runs the same operands and must agree.
//! Routing results (ids, permutation, gathered rows) must match exactly; float
//! outputs within bf16 tolerance.

use std::marker::PhantomData;
use std::sync::Arc;

use half::bf16;
use hal_api::backend::{DeviceContext, KernelBackend};
use hal_api::dtype::DType;
use hal_api::error::KernelError;
use hal_api::memory::{Allocation, MemoryKind, Workspace};
use hal_api::ops::matmul::GroupedForm;
use hal_api::ops::moe::{MoeLayout, MoePermuteData, MoeUnpermuteData};
use hal_api::shape::{Layout, MAX_RANK, Shape};
use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};
use hal_api::Executor;
use hal_api_cpu::CpuBackend;

/// Absolute + relative tolerance for bf16 outputs across backends.
const TOL: f32 = 2e-2;

/// Deterministic pseudo-random value in roughly [-0.5, 0.5] (the sampler the
/// other operator tests use).
fn sample(seed: usize) -> f32 {
    let mut x = (seed as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    ((x & 0xFFFF) as f32 / 65535.0) - 0.5
}

fn bf16s(n: usize, seed: usize, scale: f32) -> Vec<bf16> {
    (0..n).map(|i| bf16::from_f32(sample(seed + i) * scale)).collect()
}

/// Expert ids in `0..experts`, every 97th slot out of range (alternately -1 and
/// past the end) so the dropped-slot path runs too.
fn route_ids(slots: usize, experts: usize, seed: usize) -> Vec<i32> {
    (0..slots)
        .map(|s| match s % 97 {
            50 => -1,
            96 => (experts + 5) as i32,
            _ => (((sample(seed + s) + 0.5) * experts as f32) as usize).min(experts - 1) as i32,
        })
        .collect()
}
/// One backend's device for a run: its executor, plus every allocation, freed
/// together on drop (after draining the stream) so a failing assertion still
/// releases device and pinned memory.
struct Dev {
    ctx: Arc<dyn DeviceContext>,
    exec: Executor,
    live: Vec<Allocation>,
}

impl Dev {
    fn new(ctx: &Arc<dyn DeviceContext>) -> Self {
        let exec = Executor::new(Arc::clone(ctx), Arc::clone(ctx.default_stream()));
        Self { ctx: Arc::clone(ctx), exec, live: Vec::new() }
    }

    fn alloc(&mut self, bytes: usize, kind: MemoryKind) -> DevicePtr {
        let a = self.ctx.allocator().allocate(bytes.max(1), 256, kind).expect("allocation");
        self.live.push(a);
        a.ptr
    }

    /// A device scratch region of `bytes` bytes.
    fn workspace(&mut self, bytes: usize) -> Workspace<'static> {
        Workspace { ptr: self.alloc(bytes, MemoryKind::Device), size: bytes, lifetime: PhantomData }
    }

    /// A device buffer holding `data`'s bytes.
    fn upload<T: Copy>(&mut self, data: &[T]) -> DevicePtr {
        let bytes = size_of_val(data);
        let stage = self.alloc(bytes, MemoryKind::HostPinned);
        // SAFETY: a fresh pinned buffer of `bytes` bytes; `T` is plain data.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, stage.base as *mut u8, bytes) };
        let dev = self.alloc(bytes, MemoryKind::Device);
        let stream = self.ctx.default_stream();
        stream.copy_h2d(dev, stage, bytes).expect("h2d");
        stream.synchronize().expect("sync");
        dev
    }

    /// `n` elements of `T` read back from device buffer `ptr`, after every
    /// launch queued so far.
    fn download<T: Copy + Default>(&mut self, ptr: DevicePtr, n: usize) -> Vec<T> {
        let bytes = n * size_of::<T>();
        let stage = self.alloc(bytes, MemoryKind::HostPinned);
        let stream = self.ctx.default_stream();
        stream.copy_d2h(stage, ptr, bytes).expect("d2h");
        stream.synchronize().expect("sync");
        let mut out = vec![T::default(); n];
        // SAFETY: the synchronized copy filled `bytes` bytes of `stage`.
        unsafe { std::ptr::copy_nonoverlapping(stage.base as *const u8, out.as_mut_ptr() as *mut u8, bytes) };
        out
    }
    fn desc(dtype: DType, dims: &[usize]) -> TensorDesc {
        let mut shape = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
        shape.dims[..dims.len()].copy_from_slice(dims);
        TensorDesc { dtype, shape, layout: Layout::Contiguous }
    }

    fn r(&self, ptr: DevicePtr, dtype: DType, dims: &[usize]) -> TensorRef<'static> {
        TensorRef { ptr, desc: Self::desc(dtype, dims), device: self.ctx.device(), lifetime: PhantomData }
    }

    fn m(&self, ptr: DevicePtr, dtype: DType, dims: &[usize]) -> TensorMut<'static> {
        TensorMut { ptr, desc: Self::desc(dtype, dims), device: self.ctx.device(), lifetime: PhantomData }
    }
}

impl Drop for Dev {
    fn drop(&mut self) {
        let _ = self.ctx.default_stream().synchronize();
        for a in self.live.drain(..) {
            // SAFETY: each came from this allocator and the stream is drained.
            let _ = unsafe { self.ctx.allocator().deallocate(a) };
        }
    }
}

/// The CPU reference first, then — with the kernels linked and a GPU visible —
/// the CUDA backend. `gemm` asks for the grouped GEMM too, which the CUDA leg
/// only has with the `cutlass_moe` archive.
fn backends(gemm: bool) -> Vec<(&'static str, Arc<dyn DeviceContext>)> {
    let cpu = CpuBackend;
    let device = *cpu.devices().unwrap().first().expect("cpu backend always has a device");
    #[allow(unused_mut)]
    let mut v = vec![("cpu", cpu.open(device).unwrap())];
    #[cfg(feature = "velos_kernels")]
    {
        use hal_api_cuda::CudaBackend;
        match CudaBackend.devices().ok().and_then(|d| d.first().copied()) {
            Some(_) if gemm && !cfg!(feature = "cutlass_moe") => eprintln!("cutlass_moe not linked — cuda gemm legs skipped"),
            Some(device) => v.push(("cuda", CudaBackend.open(device).unwrap())),
            None => eprintln!("no CUDA device visible — cuda legs skipped"),
        }
    }
    let _ = gemm;
    v
}

/// The CPU reference device.
fn cpu() -> Dev {
    Dev::new(&backends(false)[0].1)
}

/// Runs `run` on every backend and checks each result against the CPU one.
fn cross_check<R: std::fmt::Debug>(label: &str, gemm: bool, run: impl Fn(&mut Dev) -> R, check: impl Fn(&str, &R, &R)) {
    let mut want = None;
    for (name, ctx) in backends(gemm) {
        let got = run(&mut Dev::new(&ctx));
        match &want {
            None => want = Some(got),
            Some(w) => {
                check(&format!("{name}:{label}"), &got, w);
                eprintln!("[{name}:{label}] matches cpu");
            }
        }
    }
}

fn assert_close(label: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "[{label}] length");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tol + tol * w.abs(), "[{label}] at {i}: got {g}, want {w}");
    }
}

fn widen(v: &[bf16]) -> Vec<f32> {
    v.iter().map(|x| x.to_f32()).collect()
}
// ── router top-k ────────────────────────────────────────────────────────────

fn topk(dev: &mut Dev, logits: &[bf16], tokens: usize, experts: usize, k: usize, renormalize: bool) -> (Vec<f32>, Vec<i32>) {
    let l = dev.upload(logits);
    let w = dev.alloc(tokens * k * 4, MemoryKind::Device);
    let ids = dev.alloc(tokens * k * 4, MemoryKind::Device);
    let ws = dev.workspace(dev.exec.moe_topk_softmax_workspace_size(tokens, experts));
    dev.exec
        .moe_topk_softmax(
            dev.m(w, DType::F32, &[tokens, k]),
            dev.m(ids, DType::I32, &[tokens, k]),
            dev.r(l, DType::Bf16, &[tokens, experts]),
            renormalize,
            ws,
        )
        .expect("moe_topk_softmax");
    (dev.download(w, tokens * k), dev.download(ids, tokens * k))
}

/// Ids must agree exactly — equal bf16 logits give equal probabilities on both
/// backends, so the lower-index rule is exercised by the coarse bf16 grid — and
/// the weights to f32 rounding of the exponentials. Expert counts cover vLLM's
/// fused warp kernel (4, 128, 256) and its workspace-backed fallback (33, 1000).
#[test]
fn topk_softmax_matches_across_backends() {
    for (tokens, experts, k) in [(1, 4, 1), (37, 256, 8), (5, 1000, 32), (64, 128, 4), (3, 33, 2)] {
        let mut logits = bf16s(tokens * experts, tokens * 7919 + experts, 6.0);
        logits[experts / 2] = bf16::NAN; // poisons token 0's softmax
        for renormalize in [true, false] {
            let label = format!("topk t{tokens} e{experts} k{k} renorm={renormalize}");
            cross_check(&label, false, |d| topk(d, &logits, tokens, experts, k, renormalize), |l, got, want| {
                assert_eq!(got.1, want.1, "[{l}] ids");
                for (i, (&g, &w)) in got.0.iter().zip(&want.0).enumerate() {
                    assert!((g - w).abs() <= 1e-6 + 1e-5 * w.abs(), "[{l}] weight {i}: got {g}, want {w}");
                }
            });
        }
        let (w, ids) = topk(&mut cpu(), &logits, tokens, experts, k, true);
        // vLLM zeroes the NaN row's probabilities: experts 0..k, weight 0.
        assert_eq!(&ids[..k], &(0..k as i32).collect::<Vec<_>>()[..], "NaN row picks the first experts");
        assert!(w[..k].iter().all(|&x| x == 0.0), "NaN row weights are zero: {:?}", &w[..k]);
        for t in 1..tokens {
            let row = &ids[t * k..(t + 1) * k];
            assert!(row.iter().all(|&e| (0..experts as i32).contains(&e)), "ids in range: {row:?}");
            let sum: f32 = w[t * k..(t + 1) * k].iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "renormalised weights sum to 1, got {sum}");
        }
    }
}
// ── slot permutation ────────────────────────────────────────────────────────

/// Everything one permutation writes: `(expert_offsets, row_tokens,
/// row_experts, slot_rows, gathered rows as bf16 bits)`. The row outputs start
/// as `-9` / a sentinel so rows the op skipped would show.
type Permutation = (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>, Vec<u16>);

/// The activation rows the permutation gathers: `[tokens, hidden]`.
fn activations(tokens: usize, hidden: usize) -> Vec<bf16> {
    bf16s(tokens * hidden, 4242 + hidden, 3.0)
}

fn permute(dev: &mut Dev, ids: &[i32], mask: Option<&[i32]>, tokens: usize, k: usize, experts: usize, align: usize, hidden: usize) -> Permutation {
    let layout = MoeLayout { align };
    let rows = layout.capacity(tokens * k, experts);
    let ids_d = dev.upload(ids);
    let mask_d = mask.map(|m| dev.upload(m));
    let offs = dev.alloc((experts + 1) * 4, MemoryKind::Device);
    let row_tokens = dev.upload(&vec![-9i32; rows]);
    let row_experts = dev.upload(&vec![-9i32; rows]);
    let slot_rows = dev.alloc((tokens * k).max(1) * 4, MemoryKind::Device);
    let x = dev.upload(&activations(tokens, hidden));
    let gathered = dev.upload(&vec![bf16::from_f32(1234.0); rows * hidden]);
    let data = MoePermuteData {
        ids: dev.r(ids_d, DType::I32, &[tokens, k]),
        token_mask: mask_d.map(|m| dev.r(m, DType::I32, &[tokens])),
        layout,
        expert_offsets: dev.m(offs, DType::I32, &[experts + 1]),
        row_tokens: dev.m(row_tokens, DType::I32, &[rows]),
        row_experts: Some(dev.m(row_experts, DType::I32, &[rows])),
        slot_rows: dev.m(slot_rows, DType::I32, &[tokens, k]),
        gather: (hidden > 0).then(|| (dev.m(gathered, DType::Bf16, &[rows, hidden]), dev.r(x, DType::Bf16, &[tokens, hidden]))),
    };
    let ws = dev.workspace(dev.exec.moe_permute_workspace_size(tokens, k, experts));
    dev.exec.moe_permute(data, ws).expect("moe_permute");
    let bits: Vec<bf16> = dev.download(gathered, rows * hidden);
    (
        dev.download(offs, experts + 1),
        dev.download(row_tokens, rows),
        dev.download(row_experts, rows),
        dev.download(slot_rows, tokens * k),
        bits.iter().map(|v| v.to_bits()).collect(),
    )
}

/// The permutation is deterministic (a stable sort), so every backend must
/// produce it exactly — from an empty batch to one wide enough to spread over
/// the whole permutation block and an expert count that limits its warps — in
/// the tight layout and DeepGEMM's 128-row one, gathering 16-byte rows (64
/// bf16) and ragged ones (3 bf16, the byte path). The small tight batches of a
/// decode step take the fused single-block kernel on CUDA: the shapes around its
/// limits (32 slots, 1024 experts) check both sides of each, and a 2048-wide row
/// is the model's own.
#[test]
fn permute_matches_across_backends() {
    let shapes = [
        (0, 8, 256),
        (1, 8, 256),
        (3, 2, 4),
        (3, 8, 256),
        (4, 8, 256),
        (5, 8, 256),
        (4, 8, 1024),
        (4, 8, 1025),
        (1000, 8, 256),
        (8192, 8, 256),
        (300, 4, 4096),
        (50, 1, 7),
    ];
    for (tokens, k, experts) in shapes {
        check_permutation(tokens, k, experts, &route_ids(tokens * k, experts, tokens + experts), None);
    }
}

/// A decode step's few slots with ids outside `0..experts` among them: the fused
/// kernel must drop them as the sort does (no row, `slot_rows` of -1, a zero
/// padding row at the end), including every slot of a token.
#[test]
fn permute_drops_bad_ids_in_small_batches() {
    for (tokens, k, experts) in [(1, 8, 256), (3, 8, 256), (4, 8, 64), (2, 3, 5)] {
        let mut ids = route_ids(tokens * k, experts, 17 * tokens + experts);
        for (i, bad) in [-1, experts as i32, i32::MIN, experts as i32 + 99].into_iter().enumerate() {
            let at = (i * 5 + 1) % ids.len();
            ids[at] = bad;
        }
        let first = k.min(ids.len());
        ids[..first].fill(-1); // the first token loses every slot
        check_permutation(tokens, k, experts, &ids, None);
    }
}

/// A decode step padded to its graph bucket: the padding tokens carry a negative
/// mask entry and must not take a row, whatever ids they hold. Every other token
/// routes as without the mask. Shapes cover the fused kernel and the general
/// ones, a fully masked batch, and the mask with bad ids in the mix.
#[test]
fn permute_skips_masked_tokens() {
    for (tokens, k, experts) in [(1, 8, 256), (3, 8, 256), (4, 8, 256), (8, 8, 256), (5, 3, 7), (300, 8, 256), (1000, 4, 64)] {
        let mut ids = route_ids(tokens * k, experts, 29 * tokens + experts);
        ids[0] = -1;
        let masks: [Vec<i32>; 3] = [
            (0..tokens).map(|t| if t + 1 == tokens { -1 } else { 0 }).collect(),
            (0..tokens).map(|t| if t % 3 == 1 { -7 } else { t as i32 }).collect(),
            vec![-1; tokens],
        ];
        for mask in &masks {
            check_permutation(tokens, k, experts, &ids, Some(mask));
        }
    }
}

/// One routing table over every backend, layout and row width: the outputs must
/// agree exactly, and each slot's row must hold its token's activations.
fn check_permutation(tokens: usize, k: usize, experts: usize, ids: &[i32], mask: Option<&[i32]>) {
    let wide: &[(usize, usize)] = if tokens * k <= 512 { &[(1, 2048)] } else { &[] };
    for &(align, hidden) in [(1, 64), (128, 64), (1, 3), (128, 0)].iter().chain(wide) {
        let label = format!("permute t{tokens} k{k} e{experts} align{align} h{hidden}");
        cross_check(&label, false, |d| permute(d, ids, mask, tokens, k, experts, align, hidden), |l, got, want| {
            assert_eq!(got.0, want.0, "[{l}] expert_offsets");
            assert_eq!(got.1, want.1, "[{l}] row_tokens");
            assert_eq!(got.2, want.2, "[{l}] row_experts");
            assert_eq!(got.3, want.3, "[{l}] slot_rows");
            assert!(got.4 == want.4, "[{l}] gathered rows differ");
        });
        let (offs, rows, row_experts, slot_rows, gathered) = permute(&mut cpu(), ids, mask, tokens, k, experts, align, hidden);
        assert!(offs.iter().all(|&o| o as usize % align == 0), "[{label}] segments start on the alignment");
        let x = activations(tokens, hidden);
        for (s, &r) in slot_rows.iter().enumerate() {
            if r >= 0 {
                assert!(mask.is_none_or(|m| m[s / k] >= 0), "[{label}] masked slot {s} took a row");
                let r = r as usize;
                assert_eq!(rows[r] as usize, s / k, "[{label}] row of slot {s} reads its token");
                assert_eq!(row_experts[r], ids[s], "[{label}] row of slot {s} belongs to its expert");
                let t = s / k;
                assert!(
                    gathered[r * hidden..(r + 1) * hidden].iter().zip(&x[t * hidden..(t + 1) * hidden]).all(|(g, v)| *g == v.to_bits()),
                    "[{label}] row {r} gathers token {t}"
                );
            } else {
                let masked = mask.is_some_and(|m| m[s / k] < 0);
                assert!(masked || !(0..experts as i32).contains(&ids[s]), "[{label}] only bad ids and masked tokens drop");
            }
        }
        for (r, &t) in rows.iter().enumerate() {
            if t < 0 {
                assert_eq!(row_experts[r], -1, "[{label}] padding row {r} has no expert");
                assert!(gathered[r * hidden..(r + 1) * hidden].iter().all(|&g| g == 0), "[{label}] padding row {r} is zero");
            }
        }
    }
}
// ── grouped expert GEMM ─────────────────────────────────────────────────────

/// One grouped-GEMM problem over a tight permuted order: `a` `[rows, k]`, `b`
/// `[E, n, k]`, the expert row ranges `offsets` (`[E + 1]`) a CPU permutation of
/// routed ids produced.
struct Gemm {
    n: usize,
    k: usize,
    experts: usize,
    rows: usize,
    a: Vec<bf16>,
    b: Vec<bf16>,
    offsets: Vec<i32>,
}

impl Gemm {
    /// `tokens` tokens routed `top_k` ways over `experts`; some slots drop, so
    /// the rows past `offsets[E]` are unused.
    fn routed(tokens: usize, top_k: usize, experts: usize, n: usize, k: usize) -> Self {
        let rows = tokens * top_k;
        let ids = route_ids(rows, experts, 31 * tokens + n);
        let (offsets, ..) = permute(&mut cpu(), &ids, None, tokens, top_k, experts, 1, 0);
        Self { n, k, experts, rows, a: bf16s(rows * k, 11, 1.0), b: bf16s(experts * n * k, 977, 0.5), offsets }
    }

    /// The output, rows past `offsets[E]` pre-filled with a sentinel the op
    /// must leave in place.
    fn run(&self, dev: &mut Dev) -> Vec<f32> {
        let (a, b, offs) = (dev.upload(&self.a), dev.upload(&self.b), dev.upload(&self.offsets));
        let out = dev.upload(&vec![bf16::from_f32(1234.0); self.rows * self.n]);
        let ws = dev.workspace(dev.exec.grouped_gemm_workspace_size(self.experts));
        let offsets = dev.r(offs, DType::I32, &[self.experts + 1]);
        let info = dev
            .exec
            .grouped_gemm(
                dev.m(out, DType::Bf16, &[self.rows, self.n]),
                dev.r(a, DType::Bf16, &[self.rows, self.k]),
                dev.r(b, DType::Bf16, &[self.experts, self.n, self.k]),
                GroupedForm::Offsets { expert_offsets: offsets },
                ws,
            )
            .expect("grouped_gemm");
        eprintln!("  variant {:?}", info.variant);
        widen(&dev.download(out, self.rows * self.n))
    }

    /// `out[p] = a[p] · b[e]ᵀ` straight from the definition (f32 sums, bf16
    /// store), sentinel past the routed rows.
    fn expected(&self) -> Vec<f32> {
        let mut out = vec![bf16::from_f32(1234.0).to_f32(); self.rows * self.n];
        for e in 0..self.experts {
            for p in self.offsets[e] as usize..self.offsets[e + 1] as usize {
                for c in 0..self.n {
                    let mut acc = 0.0f32;
                    for i in 0..self.k {
                        acc += self.a[p * self.k + i].to_f32() * self.b[(e * self.n + c) * self.k + i].to_f32();
                    }
                    out[p * self.n + c] = bf16::from_f32(acc).to_f32();
                }
            }
        }
        out
    }
}

/// Every configuration vLLM's sm90 dispatch picks by row count (swap-AB for at
/// most 4 and at most 64 rows, the default tile above), mostly-empty and fuller
/// experts, `n` / `k` that are not whole tiles, and the checkpoint's expert
/// shapes (tp1 gate_up / down, tp2 down).
#[test]
fn grouped_gemm_matches_across_backends() {
    let cases = [
        ("4 rows, swap-AB", Gemm::routed(1, 4, 256, 192, 264)),
        ("64 rows, swap-AB", Gemm::routed(8, 8, 256, 136, 72)),
        ("512 rows", Gemm::routed(64, 8, 64, 256, 200)),
        ("1200 rows", Gemm::routed(600, 2, 8, 128, 128)),
        ("gate_up shape", Gemm::routed(8, 8, 256, 1024, 2048)),
        ("down shape", Gemm::routed(16, 8, 256, 2048, 512)),
        ("tp2 down shape", Gemm::routed(16, 8, 256, 2048, 256)),
    ];
    for (label, g) in cases {
        let want = g.expected();
        for (name, ctx) in backends(true) {
            // The reference sums in the definition's order: it must match exactly.
            let tol = if name == "cpu" { 0.0 } else { TOL };
            assert_close(&format!("{name}:{label}"), &g.run(&mut Dev::new(&ctx)), &want, tol);
            eprintln!("[{name}:{label}] matches the definition");
        }
    }
}

/// `grouped_gemm` takes the `Offsets` form only: the DeepGEMM forms belong to
/// `quant_grouped_gemm`, which in turn rejects `Offsets`.
#[test]
fn grouped_gemm_rejects_forms_of_the_other_entry_point() {
    let g = Gemm::routed(8, 2, 8, 64, 64);
    let mut dev = cpu();
    let (a, b, idx) = (dev.upload(&g.a), dev.upload(&g.b), dev.upload(&g.offsets));
    let out = dev.upload(&vec![bf16::from_f32(0.0); g.rows * g.n]);
    let ws = dev.workspace(dev.exec.grouped_gemm_workspace_size(g.experts));
    let result = dev.exec.grouped_gemm(
        dev.m(out, DType::Bf16, &[g.rows, g.n]),
        dev.r(a, DType::Bf16, &[g.rows, g.k]),
        dev.r(b, DType::Bf16, &[g.experts, g.n, g.k]),
        GroupedForm::Contiguous { m_indices: dev.r(idx, DType::I32, &[g.experts + 1]) },
        ws,
    );
    let Err(err) = result else { panic!("Contiguous is not a grouped_gemm form") };
    assert!(matches!(err, KernelError::UnsupportedConfig { op: "grouped_gemm", .. }), "got {err:?}");
}


/// `out[t] = round(Σⱼ w·y[row])` plus vLLM's gated shared term over
/// `[rows, hidden]` expert outputs, and a residual when asked.
fn unpermute(dev: &mut Dev, tokens: usize, k: usize, hidden: usize, shared: bool, gate: bool, residual: bool) -> Vec<f32> {
    let rows = tokens * k;
    let y = dev.upload(&bf16s(rows * hidden, 5, 4.0));
    let w: Vec<f32> = (0..rows).map(|i| sample(7 + i) + 0.5).collect();
    // Slot rows: a reversed permutation, one dropped slot and one past the end.
    let mut slot_rows: Vec<i32> = (0..rows as i32).rev().collect();
    slot_rows[0] = -1;
    if rows > 1 {
        slot_rows[rows - 1] = rows as i32 + 3;
    }
    let (w, slot_rows) = (dev.upload(&w), dev.upload(&slot_rows));
    let shared = shared.then(|| dev.upload(&bf16s(tokens * hidden, 99, 2.0)));
    let gate = gate.then(|| dev.upload(&bf16s(tokens, 3, 8.0)));
    let residual = residual.then(|| dev.upload(&bf16s(tokens * hidden, 123, 6.0)));
    let out = dev.alloc(tokens * hidden * 2, MemoryKind::Device);
    let data = MoeUnpermuteData {
        out: dev.m(out, DType::Bf16, &[tokens, hidden]),
        expert_out: dev.r(y, DType::Bf16, &[rows, hidden]),
        weights: dev.r(w, DType::F32, &[tokens, k]),
        slot_rows: dev.r(slot_rows, DType::I32, &[tokens, k]),
        shared: shared.map(|s| dev.r(s, DType::Bf16, &[tokens, hidden])),
        shared_gate: gate.map(|g| dev.r(g, DType::Bf16, &[tokens, 1])),
        residual: residual.map(|r| dev.r(r, DType::Bf16, &[tokens, hidden])),
    };
    let info = dev.exec.moe_unpermute(data).expect("moe_unpermute");
    eprintln!("  variant {:?}", info.variant);
    widen(&dev.download(out, tokens * hidden))
}

/// The vectorised and scalar paths (a `hidden` of 100 bf16 is not a whole
/// number of 16-byte vectors), with and without the (gated) shared term and the
/// residual. Both backends round at the same points, so they agree to a bf16 step.
#[test]
fn unpermute_matches_across_backends() {
    for (tokens, k, hidden) in [(5, 8, 2048), (3, 2, 100), (1, 1, 8)] {
        for (shared, gate, residual) in [(false, false, false), (true, false, false), (true, true, false), (false, false, true), (true, true, true)] {
            let label = format!("unpermute t{tokens} k{k} h{hidden} shared={shared} gate={gate} residual={residual}");
            cross_check(&label, false, |d| unpermute(d, tokens, k, hidden, shared, gate, residual), |l, got, want| {
                assert_close(l, got, want, TOL)
            });
        }
    }
}

/// The residual folded into the unpermute is the add it replaces: the same bits
/// as an unpermute without it followed by `out + residual`.
#[test]
fn unpermute_residual_is_the_add_it_replaces() {
    for (tokens, k, hidden) in [(1, 8, 2048), (5, 8, 2048), (3, 2, 100)] {
        let (plain, fused) = (|dev: &mut Dev| unpermute(dev, tokens, k, hidden, true, true, false), |dev: &mut Dev| unpermute(dev, tokens, k, hidden, true, true, true));
        let res = widen(&bf16s(tokens * hidden, 123, 6.0));
        for (label, ctx) in backends(false) {
            let mut dev = Dev::new(&ctx);
            let (a, b) = (plain(&mut dev), fused(&mut dev));
            for i in 0..a.len() {
                let want = bf16::from_f32(res[i] + a[i]).to_f32();
                assert_eq!(b[i], want, "[{label} t{tokens} h{hidden}] element {i}");
            }
        }
    }
}
