//! Graph-capture feasibility for paged attention (`prepare_paged_prefill` +
//! `paged_prefill`) with a decode-shaped batch: every sequence contributes one
//! query row and the kv lengths span several pages.
//!
//! - `attention_launch_is_capturable` is the intended engine usage: the plan is
//!   prepared outside the capture, only the launch is recorded.
//! - `probe_prepare_inside_capture` and `probe_replan_with_new_kv_lengths` are
//!   probes. They print what happens and never fail, so the outcome is visible
//!   without blocking the suite.
#![cfg(feature = "flashinfer")]

mod common;

use std::marker::PhantomData;

use common::{Dev, check_capturable, expect_capturable};
use hal_api::Executor;
use hal_api::dtype::DType;
use hal_api::memory::Workspace;
use hal_api::ops::attention::{
    KvLayout, PagedAttnWorkspace, PagedGraphMode, PagedPrefillData, PagedPrefillShape, PagedRagged,
};
use hal_api::tensor::DevicePtr;

/// The FFI wrapper is compiled only for this head dimension.
const HEAD_DIM: usize = 256;
const PAGE_SIZE: usize = 16;
/// Qwen3.5 attention head layout.
const QO_HEADS: usize = 16;
const KV_HEADS: usize = 2;
/// Four decode rows; 3, 7, 2 and 9 pages.
const KV_A: [usize; 4] = [40, 100, 17, 130];
/// Each sequence grew by a few tokens, still inside the same pages.
const KV_B: [usize; 4] = [48, 108, 25, 138];

fn sample(seed: usize) -> f32 {
    let mut x = (seed as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    ((x & 0xFFFF) as f32 / 65535.0) - 0.5
}

fn bf16_data(n: usize, seed: usize) -> Vec<f32> {
    (0..n).map(|i| half::bf16::from_f32(sample(seed + i)).to_f32()).collect()
}

fn bf16_bytes(n: usize, seed: usize) -> Vec<u8> {
    bf16_data(n, seed).iter().flat_map(|&x| half::bf16::from_f32(x).to_le_bytes()).collect()
}

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bf16_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect()
}

/// Host-side description of one set of kv lengths.
struct Lens {
    page_indptr: Vec<i32>,
    last: Vec<i32>,
}

fn lens(kv: &[usize]) -> Lens {
    let mut page_indptr = vec![0i32];
    let mut last = Vec::new();
    for &n in kv {
        let pages = n.div_ceil(PAGE_SIZE);
        page_indptr.push(page_indptr.last().unwrap() + pages as i32);
        last.push((n - (pages - 1) * PAGE_SIZE) as i32);
    }
    Lens { page_indptr, last }
}

/// Device operands and workspace for one decode batch. The page table lists the
/// physical pages in reverse order so it is a real indirection.
struct Case<'d> {
    dev: &'d Dev,
    shape: PagedPrefillShape,
    qo_host: Vec<i32>,
    indices_host: Vec<i32>,
    rows: usize,
    pages: usize,
    q: DevicePtr,
    k: DevicePtr,
    v: DevicePtr,
    out: DevicePtr,
    qo_indptr: DevicePtr,
    page_indptr: DevicePtr,
    page_indices: DevicePtr,
    last_page_len: DevicePtr,
    ws: PagedAttnWorkspace<'static>,
}

impl<'d> Case<'d> {
    fn new(dev: &'d Dev, kv: &[usize]) -> Self {
        Self::build(dev, kv, None, &[kv])
    }

    /// K/V storage and the page table are sized for `kv_alloc`; the workspace
    /// covers every length set in `plan_for` (an ordinary plan's footprint
    /// depends on the lengths, a graph-stable one's does not). The page-table
    /// contents start as `kv_alloc`'s; see [`Self::set_lens`].
    fn build(
        dev: &'d Dev,
        kv_alloc: &[usize],
        graph: Option<PagedGraphMode>,
        plan_for: &[&[usize]],
    ) -> Self {
        let kv = kv_alloc;
        let rows = kv.len();
        let l = lens(kv);
        let pages = *l.page_indptr.last().unwrap() as usize;
        let qo_host: Vec<i32> = (0..=rows as i32).collect();
        let indices_host: Vec<i32> = (0..pages as i32).rev().collect();
        let kv_elems = pages * PAGE_SIZE * KV_HEADS * HEAD_DIM;
        let shape = PagedPrefillShape {
            total_qo_rows: rows as u32,
            batch_size: rows as u32,
            num_qo_heads: QO_HEADS as u32,
            num_kv_heads: KV_HEADS as u32,
            head_dim: HEAD_DIM as u32,
            page_size: PAGE_SIZE as u32,
            causal: true,
            graph,
        };
        let mut c = Case {
            dev,
            shape,
            qo_host,
            indices_host,
            rows,
            pages,
            q: dev.upload_bf16(&bf16_data(rows * QO_HEADS * HEAD_DIM, 0)),
            k: dev.upload_bf16(&bf16_data(kv_elems, 1_000_000)),
            v: dev.upload_bf16(&bf16_data(kv_elems, 2_000_000)),
            out: dev.device_buf(rows * QO_HEADS * HEAD_DIM * 2),
            qo_indptr: DevicePtr { base: 0, byte_offset: 0 },
            page_indptr: DevicePtr { base: 0, byte_offset: 0 },
            page_indices: DevicePtr { base: 0, byte_offset: 0 },
            last_page_len: DevicePtr { base: 0, byte_offset: 0 },
            ws: PagedAttnWorkspace {
                device_int: Workspace { ptr: DevicePtr { base: 0, byte_offset: 0 }, size: 0, lifetime: PhantomData },
                device_float: Workspace { ptr: DevicePtr { base: 0, byte_offset: 0 }, size: 0, lifetime: PhantomData },
                host_int: Workspace { ptr: DevicePtr { base: 0, byte_offset: 0 }, size: 0, lifetime: PhantomData },
            },
        };
        c.qo_indptr = dev.upload_i32(&c.qo_host);
        c.page_indptr = dev.upload_i32(&l.page_indptr);
        c.page_indices = dev.upload_i32(&c.indices_host);
        c.last_page_len = dev.upload_i32(&l.last);
        let (mut int_bytes, mut float_bytes, mut host_bytes) = (0, 0, 0);
        for &kv in plan_for {
            let lp = lens(kv);
            let s = dev.exec.prepare_paged_prefill_workspace_size(&c.shape, &c.ragged(&lp)).unwrap();
            int_bytes = int_bytes.max(s.device_int_bytes);
            float_bytes = float_bytes.max(s.device_float_bytes);
            host_bytes = host_bytes.max(s.host_int_bytes);
        }
        let ws = |ptr, size| Workspace { ptr, size, lifetime: PhantomData };
        c.ws = PagedAttnWorkspace {
            device_int: ws(dev.device_buf(int_bytes), int_bytes),
            device_float: ws(dev.device_buf(float_bytes), float_bytes),
            host_int: ws(dev.pinned_buf(host_bytes), host_bytes),
        };
        c
    }

    /// Writes the device-side page table for the lengths `l`: the `indptr`, the
    /// last-page lengths, and the page ids (the physical pages in reverse order,
    /// as at construction).
    fn set_lens(&self, l: &Lens) {
        let pages = *l.page_indptr.last().unwrap();
        assert!(pages as usize <= self.pages, "lengths need more pages than were allocated");
        self.dev.write(self.page_indptr, &i32_bytes(&l.page_indptr));
        self.dev.write(self.last_page_len, &i32_bytes(&l.last));
        self.dev.write(self.page_indices, &i32_bytes(&(0..pages).rev().collect::<Vec<_>>()));
    }

    fn ragged<'a>(&'a self, l: &'a Lens) -> PagedRagged<'a> {
        PagedRagged {
            qo_indptr_host: &self.qo_host,
            kv_page_indptr_host: &l.page_indptr,
            kv_last_page_len_host: &l.last,
            qo_indptr: self.qo_indptr,
            page_indptr: self.page_indptr,
            page_indices: self.page_indices,
            last_page_len: self.last_page_len,
            page_size: PAGE_SIZE as u32,
            layout: KvLayout::Nhd,
        }
    }

    fn data(&self) -> PagedPrefillData<'static> {
        let d = self.dev;
        let kv_dims = [self.pages, PAGE_SIZE, KV_HEADS, HEAD_DIM];
        let kv_strides: [i64; 3] =
            [(PAGE_SIZE * KV_HEADS * HEAD_DIM) as i64, (KV_HEADS * HEAD_DIM) as i64, HEAD_DIM as i64];
        PagedPrefillData {
            q: d.tref(self.q, DType::Bf16, &[self.rows, QO_HEADS, HEAD_DIM]),
            q_stride_row: (QO_HEADS * HEAD_DIM) as i64,
            q_stride_head: HEAD_DIM as i64,
            k: d.tref(self.k, DType::Bf16, &kv_dims),
            v: d.tref(self.v, DType::Bf16, &kv_dims),
            k_strides: kv_strides,
            v_strides: kv_strides,
            out: d.tmut(self.out, DType::Bf16, &[self.rows, QO_HEADS, HEAD_DIM]),
            lse: None,
            sm_scale: 1.0 / (HEAD_DIM as f32).sqrt(),
        }
    }

    fn out_bytes(&self) -> usize {
        self.rows * QO_HEADS * HEAD_DIM * 2
    }
}

/// Intended usage: plan outside the capture, record only the launch.
#[test]
fn attention_launch_is_capturable() {
    let Some(dev) = Dev::open(0) else { return };
    let c = Case::new(&dev, &KV_A);
    let la = lens(&KV_A);
    let ragged = c.ragged(&la);
    let (prepared, _) = dev.exec.prepare_paged_prefill(&c.shape, &ragged, c.ws).unwrap();
    dev.exec.synchronize().unwrap();

    let outs = [(c.out, c.out_bytes())];
    let body = |exec: &Executor| {
        exec.paged_prefill(&c.shape, &ragged, &c.data(), &prepared).map(|_| ())
    };
    // New queries, same plan: the replay must read Q when it runs.
    let change = |d: &Dev| d.write(c.q, &bf16_bytes(c.rows * QO_HEADS * HEAD_DIM, 7_000_000));
    expect_capturable(
        "paged_prefill (plan prepared outside the capture)",
        check_capturable(&dev, "paged_prefill", &outs, &body, Some(&change)),
    );
}

/// Probe: record the planning step too (host scheduler, pinned staging, H2D).
#[test]
fn probe_prepare_inside_capture() {
    let Some(dev) = Dev::open(0) else { return };
    let c = Case::new(&dev, &KV_A);
    let la = lens(&KV_A);
    let ragged = c.ragged(&la);
    let outs = [(c.out, c.out_bytes())];
    let body = |exec: &Executor| {
        let (prepared, _) = exec.prepare_paged_prefill(&c.shape, &ragged, c.ws)?;
        exec.paged_prefill(&c.shape, &ragged, &c.data(), &prepared).map(|_| ())
    };
    match check_capturable(&dev, "prepare+paged_prefill", &outs, &body, None) {
        Ok(nodes) => eprintln!("[graph-ops] probe prepare inside capture: OK ({nodes} nodes)"),
        Err(e) => eprintln!("[graph-ops] probe prepare inside capture: FAIL - {e}"),
    }
}

/// Probe: capture the launch for kv lengths A, then re-plan for lengths B into
/// the same buffers (outside the capture) and replay. A mismatch means decode
/// with growing kv length cannot reuse a graph without fixed-grid planning.
#[test]
fn probe_replan_with_new_kv_lengths() {
    let Some(dev) = Dev::open(0) else { return };
    let c = Case::new(&dev, &KV_A);
    let (la, lb) = (lens(&KV_A), lens(&KV_B));
    assert_eq!(la.page_indptr, lb.page_indptr, "probe keeps the page counts");
    let (ragged_a, ragged_b) = (c.ragged(&la), c.ragged(&lb));
    let out_len = c.out_bytes();

    let (prep_a, _) = dev.exec.prepare_paged_prefill(&c.shape, &ragged_a, c.ws).unwrap();
    dev.exec.synchronize().unwrap();
    dev.exec.paged_prefill(&c.shape, &ragged_a, &c.data(), &prep_a).unwrap();
    dev.exec.synchronize().unwrap();
    let out_a = dev.read(c.out, out_len);
    dev.write(c.out, &vec![0u8; out_len]);

    let capture = dev.ctx.graph_capture().unwrap();
    capture.begin_capture(&*dev.stream).unwrap();
    if let Err(e) = dev.exec.paged_prefill(&c.shape, &ragged_a, &c.data(), &prep_a) {
        let _ = capture.abort_capture(&*dev.stream);
        eprintln!("[graph-ops] probe replan: capture of the launch failed - {e}");
        return;
    }
    let graph = capture.end_capture(&*dev.stream).unwrap();

    // Lengths B: device metadata first, then a new plan into the same workspace.
    dev.write(c.last_page_len, &i32_bytes(&lb.last));
    let (prep_b, _) = dev.exec.prepare_paged_prefill(&c.shape, &ragged_b, c.ws).unwrap();
    dev.exec.synchronize().unwrap();
    dev.exec.paged_prefill(&c.shape, &ragged_b, &c.data(), &prep_b).unwrap();
    dev.exec.synchronize().unwrap();
    let out_b = dev.read(c.out, out_len);
    dev.write(c.out, &vec![0u8; out_len]);

    graph.launch(&*dev.stream).unwrap();
    dev.stream.synchronize().unwrap();
    let replay = dev.read(c.out, out_len);

    let max_diff = |x: &[u8], y: &[u8]| {
        bf16_to_f32(x).iter().zip(bf16_to_f32(y)).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max)
    };
    let verdict = if replay == out_b { "MATCH" } else { "DIFFER" };
    eprintln!(
        "[graph-ops] probe replan with new kv lengths: {verdict} (replay vs eager-B max|diff|={:.3e}, \
         eager-A vs eager-B max|diff|={:.3e}, replay == eager-A: {})",
        max_diff(&replay, &out_b),
        max_diff(&out_a, &out_b),
        replay == out_a,
    );
}

/// Capture a launch planned for kv lengths `a`, then re-plan for `b` outside the
/// capture (same workspace, same shape) and replay. Returns whether the replay
/// equals an eager run for `b`, and the largest absolute difference.
fn replan_replay(dev: &Dev, graph: Option<PagedGraphMode>, a: &[usize], b: &[usize]) -> (bool, f32) {
    // Storage for whichever set of lengths needs more pages.
    let pages = |kv: &[usize]| *lens(kv).page_indptr.last().unwrap();
    let c = Case::build(dev, if pages(a) > pages(b) { a } else { b }, graph, &[a, b]);
    let (la, lb) = (lens(a), lens(b));
    let (ragged_a, ragged_b) = (c.ragged(&la), c.ragged(&lb));
    let out_len = c.out_bytes();

    c.set_lens(&la);
    let (prep_a, _) = dev.exec.prepare_paged_prefill(&c.shape, &ragged_a, c.ws).unwrap();
    dev.exec.synchronize().unwrap();
    // An eager launch first, so lazy setup in the kernel does not land in the capture.
    dev.exec.paged_prefill(&c.shape, &ragged_a, &c.data(), &prep_a).unwrap();
    dev.exec.synchronize().unwrap();
    dev.write(c.out, &vec![0u8; out_len]);

    let capture = dev.ctx.graph_capture().unwrap();
    capture.begin_capture(&*dev.stream).unwrap();
    if let Err(e) = dev.exec.paged_prefill(&c.shape, &ragged_a, &c.data(), &prep_a) {
        let _ = capture.abort_capture(&*dev.stream);
        panic!("capturing the launch failed: {e}");
    }
    let graph = capture.end_capture(&*dev.stream).unwrap();

    c.set_lens(&lb);
    let (prep_b, _) = dev.exec.prepare_paged_prefill(&c.shape, &ragged_b, c.ws).unwrap();
    dev.exec.synchronize().unwrap();
    dev.exec.paged_prefill(&c.shape, &ragged_b, &c.data(), &prep_b).unwrap();
    dev.exec.synchronize().unwrap();
    let eager_b = dev.read(c.out, out_len);
    dev.write(c.out, &vec![0u8; out_len]);

    graph.launch(&*dev.stream).unwrap();
    dev.stream.synchronize().unwrap();
    let replay = dev.read(c.out, out_len);
    let diff = bf16_to_f32(&replay)
        .iter()
        .zip(bf16_to_f32(&eager_b))
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    (replay == eager_b, diff)
}

const DECODE: Option<PagedGraphMode> = Some(PagedGraphMode { uniform_q_len: 1 });
/// Far longer than `KV_A`: the page counts, and with them the ordinary plan's
/// grid and KV chunking, change.
const KV_LONG: [usize; 4] = [600, 900, 300, 2000];

/// A graph-stable plan replays correctly after the KV lengths change, including
/// across page and split-KV boundaries.
#[test]
fn graph_mode_replay_after_replan_with_longer_kv() {
    let Some(dev) = Dev::open(0) else { return };
    for (name, b) in [("within pages", KV_B), ("long", KV_LONG)] {
        let (ok, diff) = replan_replay(&dev, DECODE, &KV_A, &b);
        eprintln!("[graph-ops] graph-stable plan, kv {name}: match={ok} max|diff|={diff:.3e}");
        assert!(ok, "replay differs from eager for the new kv lengths ({name}, max|diff|={diff})");
    }
    // And the other direction: planned long, replayed short.
    let (ok, diff) = replan_replay(&dev, DECODE, &KV_LONG, &KV_A);
    assert!(ok, "replay differs after the kv lengths shrank (max|diff|={diff})");
}

/// Probe: the ordinary plan under the same change. This is what the engine would
/// get without graph mode; the outcome is printed, not asserted.
#[test]
fn probe_ordinary_plan_with_longer_kv() {
    let Some(dev) = Dev::open(0) else { return };
    let (ok, diff) = replan_replay(&dev, None, &KV_A, &KV_LONG);
    eprintln!(
        "[graph-ops] probe ordinary plan, kv grows {KV_A:?} -> {KV_LONG:?}: {} (max|diff|={diff:.3e})",
        if ok { "MATCH" } else { "DIFFER" },
    );
}

/// A request whose query length differs from `uniform_q_len` is an error, not a
/// crash: the scheduler's exception must not cross the FFI.
#[test]
fn graph_mode_rejects_a_non_uniform_batch() {
    let Some(dev) = Dev::open(0) else { return };
    let c = Case::build(&dev, &KV_A, DECODE, &[&KV_A]);
    let l = lens(&KV_A);
    let qo = vec![0, 2, 3, 4, 5]; // the first request has two query rows
    let mut shape = c.shape;
    shape.total_qo_rows = 5;
    let mut ragged = c.ragged(&l);
    ragged.qo_indptr_host = &qo;
    let err = dev.exec.prepare_paged_prefill(&shape, &ragged, c.ws).err().expect("must be rejected");
    eprintln!("[graph-ops] non-uniform batch rejected: {err}");
    assert!(matches!(err, hal_api::error::KernelError::InvalidArgument { .. }), "{err:?}");
}
