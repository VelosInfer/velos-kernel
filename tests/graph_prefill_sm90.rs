//! A fixed prefill graph must read a new ragged schedule on every replay,
//! including the separate request that pads an engine bucket.
#![cfg(feature = "flashinfer")]

mod common;

use std::marker::PhantomData;

use common::Dev;
use hal_api::dtype::DType;
use hal_api::memory::Workspace;
use hal_api::ops::attention::{
    KvLayout, PagedAttnWorkspace, PagedAttnWorkspaceSizes, PagedGraphMode, PagedPrefillData,
    PagedPrefillShape, PagedRagged,
};
use hal_api::tensor::DevicePtr;

const ROWS: usize = 257;
const HEAD_DIM: usize = 256;
const QO_HEADS: usize = 4;
const KV_HEADS: usize = 1;
const PAGE_SIZE: usize = 16;
const ROW_ELEMS: usize = QO_HEADS * HEAD_DIM;
const TOL: f32 = 2e-2;

#[derive(Clone, Copy)]
struct Step {
    q: [usize; 2],
    kv: [usize; 2],
    seed: usize,
}

const STEPS: [Step; 3] = [
    Step {
        q: [256, 1],
        kv: [512, 1],
        seed: 0,
    },
    Step {
        q: [129, 128],
        kv: [2048, 128],
        seed: 3_000_000,
    },
    Step {
        q: [255, 2],
        kv: [320, 2],
        seed: 4_000_000,
    },
];

fn bf16_bytes(n: usize, seed: usize) -> Vec<u8> {
    (0..n)
        .flat_map(|i| {
            let mut x = ((seed + i) as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^= x >> 31;
            half::bf16::from_f32(((x & 0xFFFF) as f32 / 65535.0) - 0.5).to_le_bytes()
        })
        .collect()
}

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

struct Metadata {
    qo: [i32; 3],
    pages: [i32; 3],
    last: [i32; 2],
}

impl Metadata {
    fn new(step: Step) -> Self {
        assert_eq!(step.q.iter().sum::<usize>(), ROWS);
        let page_counts = step.kv.map(|n| n.div_ceil(PAGE_SIZE));
        Self {
            qo: [0, step.q[0] as i32, ROWS as i32],
            pages: [
                0,
                page_counts[0] as i32,
                page_counts.iter().sum::<usize>() as i32,
            ],
            last: step.kv.map(|n| ((n - 1) % PAGE_SIZE + 1) as i32),
        }
    }
}

struct Case<'d> {
    dev: &'d Dev,
    shape: PagedPrefillShape,
    pages: usize,
    q: DevicePtr,
    k: DevicePtr,
    v: DevicePtr,
    out: DevicePtr,
    qo_indptr: DevicePtr,
    page_indptr: DevicePtr,
    page_indices: DevicePtr,
    last_page_len: DevicePtr,
}

impl<'d> Case<'d> {
    fn new(dev: &'d Dev) -> Self {
        let pages = STEPS
            .iter()
            .map(|s| Metadata::new(*s).pages[2] as usize)
            .max()
            .unwrap();
        let kv_elems = pages * PAGE_SIZE * KV_HEADS * HEAD_DIM;
        Self {
            dev,
            shape: PagedPrefillShape {
                total_qo_rows: ROWS as u32,
                batch_size: 2,
                num_qo_heads: QO_HEADS as u32,
                num_kv_heads: KV_HEADS as u32,
                head_dim: HEAD_DIM as u32,
                page_size: PAGE_SIZE as u32,
                causal: true,
                graph: Some(PagedGraphMode { uniform_q_len: 0 }),
            },
            pages,
            q: dev.device_buf(ROWS * ROW_ELEMS * 2),
            k: dev.upload(&bf16_bytes(kv_elems, 1_000_000)),
            v: dev.upload(&bf16_bytes(kv_elems, 2_000_000)),
            out: dev.device_buf(ROWS * ROW_ELEMS * 2),
            qo_indptr: dev.device_buf(3 * 4),
            page_indptr: dev.device_buf(3 * 4),
            page_indices: dev.device_buf(pages * 4),
            last_page_len: dev.device_buf(2 * 4),
        }
    }

    fn set_step(&self, step: Step, meta: &Metadata) {
        self.dev
            .write(self.q, &bf16_bytes(ROWS * ROW_ELEMS, step.seed));
        self.dev.write(self.qo_indptr, &i32_bytes(&meta.qo));
        self.dev.write(self.page_indptr, &i32_bytes(&meta.pages));
        self.dev.write(self.last_page_len, &i32_bytes(&meta.last));
        // Real indirection, and changing page counts move the second request's
        // page-table start. Padding repeats a private scratch page, as in the
        // engine. Storage is sized for the largest step.
        let indices: Vec<i32> = (0..meta.pages[1])
            .rev()
            .chain(std::iter::repeat_n(
                (self.pages - 1) as i32,
                (meta.pages[2] - meta.pages[1]) as usize,
            ))
            .collect();
        self.dev.write(self.page_indices, &i32_bytes(&indices));
    }

    fn ragged<'a>(&self, meta: &'a Metadata) -> PagedRagged<'a> {
        PagedRagged {
            qo_indptr_host: &meta.qo,
            kv_page_indptr_host: &meta.pages,
            kv_last_page_len_host: &meta.last,
            qo_indptr: self.qo_indptr,
            page_indptr: self.page_indptr,
            page_indices: self.page_indices,
            last_page_len: self.last_page_len,
            page_size: PAGE_SIZE as u32,
            layout: KvLayout::Nhd,
        }
    }

    fn data(&self) -> PagedPrefillData<'static> {
        let kv_dims = [self.pages, PAGE_SIZE, KV_HEADS, HEAD_DIM];
        let strides = [
            (PAGE_SIZE * KV_HEADS * HEAD_DIM) as i64,
            (KV_HEADS * HEAD_DIM) as i64,
            HEAD_DIM as i64,
        ];
        PagedPrefillData {
            q: self
                .dev
                .tref(self.q, DType::Bf16, &[ROWS, QO_HEADS, HEAD_DIM]),
            q_stride_row: ROW_ELEMS as i64,
            q_stride_head: HEAD_DIM as i64,
            k: self.dev.tref(self.k, DType::Bf16, &kv_dims),
            v: self.dev.tref(self.v, DType::Bf16, &kv_dims),
            k_strides: strides,
            v_strides: strides,
            out: self
                .dev
                .tmut(self.out, DType::Bf16, &[ROWS, QO_HEADS, HEAD_DIM]),
            lse: None,
            sm_scale: 1.0 / (HEAD_DIM as f32).sqrt(),
        }
    }

    fn workspace(&self, shape: &PagedPrefillShape) -> PagedAttnWorkspace<'static> {
        let mut sizes = PagedAttnWorkspaceSizes {
            device_int_bytes: 0,
            device_float_bytes: 0,
            host_int_bytes: 0,
        };
        for step in STEPS {
            let meta = Metadata::new(step);
            let s = self
                .dev
                .exec
                .prepare_paged_prefill_workspace_size(shape, &self.ragged(&meta))
                .unwrap();
            sizes.device_int_bytes = sizes.device_int_bytes.max(s.device_int_bytes);
            sizes.device_float_bytes = sizes.device_float_bytes.max(s.device_float_bytes);
            sizes.host_int_bytes = sizes.host_int_bytes.max(s.host_int_bytes);
        }
        let ws = |ptr, size| Workspace {
            ptr,
            size,
            lifetime: PhantomData,
        };
        PagedAttnWorkspace {
            device_int: ws(
                self.dev.device_buf(sizes.device_int_bytes),
                sizes.device_int_bytes,
            ),
            device_float: ws(
                self.dev.device_buf(sizes.device_float_bytes),
                sizes.device_float_bytes,
            ),
            host_int: ws(
                self.dev.pinned_buf(sizes.host_int_bytes),
                sizes.host_int_bytes,
            ),
        }
    }

    fn read_output(&self) -> Vec<u8> {
        self.dev.read(self.out, ROWS * ROW_ELEMS * 2)
    }

    fn clear_output(&self) {
        self.dev.write(self.out, &vec![0; ROWS * ROW_ELEMS * 2]);
    }
}

fn assert_close(got: &[u8], want: &[u8]) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.chunks_exact(2).zip(want.chunks_exact(2)).enumerate() {
        let g = half::bf16::from_le_bytes([g[0], g[1]]).to_f32();
        let w = half::bf16::from_le_bytes([w[0], w[1]]).to_f32();
        assert!(
            (g - w).abs() <= TOL + TOL * w.abs(),
            "element {i}: graph {g}, ordinary {w}"
        );
    }
}

#[test]
fn prefill_graph_replays_after_query_and_kv_lengths_change() {
    let Some(dev) = Dev::open(0) else { return };
    let c = Case::new(&dev);
    let graph_ws = c.workspace(&c.shape);
    let ordinary_shape = PagedPrefillShape {
        graph: None,
        ..c.shape
    };
    // The oracle must not overwrite the schedule the captured graph reads.
    let ordinary_ws = c.workspace(&ordinary_shape);

    let initial = Metadata::new(STEPS[0]);
    c.set_step(STEPS[0], &initial);
    let initial_ragged = c.ragged(&initial);
    let initial_sizes = dev
        .exec
        .prepare_paged_prefill_workspace_size(&c.shape, &initial_ragged)
        .unwrap();
    if dev.ctx.properties().arch.starts_with("sm90") {
        assert_eq!(
            initial_sizes.device_float_bytes, 0,
            "a large prefill graph should use Hopper without split-KV scratch"
        );
    }
    let (prepared, _) = dev
        .exec
        .prepare_paged_prefill(&c.shape, &initial_ragged, graph_ws)
        .unwrap();
    dev.exec
        .paged_prefill(&c.shape, &initial_ragged, &c.data(), &prepared)
        .unwrap();
    dev.exec.synchronize().unwrap();
    c.clear_output();

    let capture = dev.ctx.graph_capture().unwrap();
    capture.begin_capture(&*dev.stream).unwrap();
    if let Err(e) = dev
        .exec
        .paged_prefill(&c.shape, &initial_ragged, &c.data(), &prepared)
    {
        let _ = capture.abort_capture(&*dev.stream);
        panic!("capturing prefill failed: {e}");
    }
    let graph = capture.end_capture(&*dev.stream).unwrap();
    assert!(
        c.read_output().iter().all(|&x| x == 0),
        "capture executed the attention launch"
    );

    for (round, step) in STEPS.into_iter().enumerate() {
        let meta = Metadata::new(step);
        c.set_step(step, &meta);
        let ragged = c.ragged(&meta);
        let sizes = dev
            .exec
            .prepare_paged_prefill_workspace_size(&c.shape, &ragged)
            .unwrap();
        assert_eq!(
            sizes, initial_sizes,
            "graph scratch changed with query/KV lengths at round {round}"
        );
        let (next, _) = dev
            .exec
            .prepare_paged_prefill(&c.shape, &ragged, graph_ws)
            .unwrap();
        dev.exec
            .paged_prefill(&c.shape, &ragged, &c.data(), &next)
            .unwrap();
        dev.exec.synchronize().unwrap();
        let graph_eager = c.read_output();
        assert!(
            graph_eager.iter().any(|&x| x != 0),
            "attention produced no output at round {round}"
        );

        let (ordinary, _) = dev
            .exec
            .prepare_paged_prefill(&ordinary_shape, &ragged, ordinary_ws)
            .unwrap();
        dev.exec
            .paged_prefill(&ordinary_shape, &ragged, &c.data(), &ordinary)
            .unwrap();
        dev.exec.synchronize().unwrap();
        assert_close(&graph_eager, &c.read_output());

        for replay in 0..2 {
            c.clear_output();
            graph.launch(&*dev.stream).unwrap();
            dev.stream.synchronize().unwrap();
            assert_eq!(
                c.read_output(),
                graph_eager,
                "captured schedule differs after replan at round {round}, replay {replay}"
            );
        }
    }
}
