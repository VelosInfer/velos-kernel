//! GPU correctness tests for the FlashInfer paged-prefill attention op.
//!
//! Centralized operator UT: it drives the op through the public call chain the
//! engine uses — [`hal_api::frontend::Executor`] → `Kernels` → the backend op —
//! rather than calling the backend surface directly. Lives at the workspace root
//! (`tests/`) so every operator's tests sit together, behind the root crate's
//! `flashinfer` feature.
//!
//! # Why this shape
//!
//! The HAL has no host<->device copy primitive (`DeviceAllocator` only
//! allocates and frees), so the test cannot stage operands into `Device`
//! memory the usual way. Instead every operand is allocated as
//! [`MemoryKind::HostPinned`]: under CUDA unified addressing a page-locked host
//! pointer is dereferenceable from the device (zero-copy), so the host fills
//! Q/K/V/indptr directly, launches, synchronises, and reads the output back
//! through the same pointer. Slow (PCIe-speed loads), but exact and
//! dependency-free — which is all a correctness test needs. Only the scheduler
//! scratch that the kernel itself writes stays in `Device` memory.
//!
//! The reference is a naive f32 attention. Inputs are rounded f32 -> bf16
//! before the kernel sees them and the oracle reads the *same* bf16 back, so
//! the only divergence is the kernel's internal f32 accumulation plus the final
//! bf16 store — comfortably inside a ~2e-2 tolerance.
//!
//! The whole file is `#![cfg(feature = "flashinfer")]`: without the feature
//! there is no kernel to test. With it but no GPU visible, each test prints a
//! line and passes.

#![cfg(feature = "flashinfer")]

use std::marker::PhantomData;
use std::sync::Arc;

use half::bf16;
use hal_api::backend::{DeviceContext, KernelBackend};
use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::frontend::Executor;
use hal_api::memory::{Allocation, DeviceAllocator, MemoryKind, Workspace};
use hal_api::ops::attention::{
    KvLayout, PagedPrefillData, PagedPrefillShape, PagedPrefillWorkspace, PagedRagged,
};
use hal_api::shape::{Layout, Shape, MAX_RANK};
use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};
use hal_api_cuda::CudaBackend;

/// The FFI wrapper is compiled only for this head dimension (returns -1 for
/// anything else); every scenario must use it.
const HEAD_DIM: usize = 256;
/// Tokens per KV page. Scenarios keep each request's `kv_len <= PAGE_SIZE` so
/// one request maps to exactly one page and the block table stays trivial.
const PAGE_SIZE: usize = 16;
/// Absolute+relative tolerance for the bf16 output vs the f32 oracle.
const TOL: f32 = 2e-2;

/// Deterministic pseudo-random value in roughly [-0.5, 0.5] from an integer
/// seed — reproducible operands without a data file.
fn sample(seed: usize) -> f32 {
    // A cheap integer hash (splitmix-ish), mapped into a small symmetric range
    // so bf16 rounding of the inputs stays tight.
    let mut x = (seed as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    ((x & 0xFFFF) as f32 / 65535.0) - 0.5
}

/// A `TensorDesc` over `dims`; bf16 + contiguous. The FFI reads shapes from the
/// `PagedPrefillShape`, not from these descriptors, so they exist only to build
/// legal `TensorRef`/`TensorMut` handles.
fn desc(dims: &[usize]) -> TensorDesc {
    let mut shape = Shape {
        rank: dims.len() as u8,
        dims: [0; MAX_RANK],
    };
    shape.dims[..dims.len()].copy_from_slice(dims);
    TensorDesc {
        dtype: DType::Bf16,
        shape,
        layout: Layout::Contiguous,
    }
}

/// Owns every allocation for one scenario and frees them together on drop, so a
/// failing assertion still releases device + pinned memory.
struct Arena<'a> {
    allocator: &'a dyn DeviceAllocator,
    live: Vec<Allocation>,
}

impl<'a> Arena<'a> {
    fn new(ctx: &'a dyn DeviceContext) -> Self {
        Self {
            allocator: ctx.allocator(),
            live: Vec::new(),
        }
    }

    /// Raw allocation of `bytes` (rounded up to 1) of the given kind.
    fn alloc(&mut self, bytes: usize, kind: MemoryKind) -> Result<DevicePtr> {
        let a = self.allocator.allocate(bytes.max(1), 256, kind)?;
        let ptr = a.ptr;
        self.live.push(a);
        Ok(ptr)
    }
    /// Pinned host buffer holding `data` cast to bf16; device-readable via UVA.
    fn bf16(&mut self, data: &[f32]) -> Result<DevicePtr> {
        let ptr = self.alloc(data.len() * size_of::<bf16>(), MemoryKind::HostPinned)?;
        // SAFETY: just-allocated pinned buffer of exactly `data.len()` bf16s.
        unsafe {
            let dst = ptr.base as *mut bf16;
            for (i, &v) in data.iter().enumerate() {
                *dst.add(i) = bf16::from_f32(v);
            }
        }
        Ok(ptr)
    }

    /// Pinned host buffer holding an i32 array (indptr / page table).
    fn i32s(&mut self, data: &[i32]) -> Result<DevicePtr> {
        let ptr = self.alloc(data.len() * size_of::<i32>(), MemoryKind::HostPinned)?;
        // SAFETY: just-allocated pinned buffer of exactly `data.len()` i32s.
        unsafe {
            let dst = ptr.base as *mut i32;
            for (i, &v) in data.iter().enumerate() {
                *dst.add(i) = v;
            }
        }
        Ok(ptr)
    }

    /// Zeroed pinned bf16 output buffer of `n` elements.
    fn zeros_bf16(&mut self, n: usize) -> Result<DevicePtr> {
        let ptr = self.alloc(n * size_of::<bf16>(), MemoryKind::HostPinned)?;
        // SAFETY: just-allocated pinned buffer of n*2 bytes.
        unsafe { std::ptr::write_bytes(ptr.base as *mut u8, 0, n * size_of::<bf16>()) };
        Ok(ptr)
    }
}

impl Drop for Arena<'_> {
    fn drop(&mut self) {
        for a in self.live.drain(..) {
            // SAFETY: each `a` came from this allocator; the caller synchronises
            // the stream before the arena drops, so no launch still reads it.
            unsafe {
                let _ = self.allocator.deallocate(a);
            }
        }
    }
}

/// Reads `n` bf16 values back from a (pinned, host-addressable) output pointer.
fn read_bf16(ptr: DevicePtr, n: usize) -> Vec<f32> {
    // SAFETY: `ptr` is a pinned host buffer of at least `n` bf16s, and the
    // stream has been synchronised so the kernel's writes are visible.
    unsafe {
        let src = ptr.base as *const bf16;
        (0..n).map(|i| (*src.add(i)).to_f32()).collect()
    }
}

/// One request in a batch: `qo_len` query rows attending to `kv_len` cached
/// tokens. `qo_len == 1` is a decode row; `qo_len > 1` is a (chunked) prefill.
#[derive(Clone, Copy)]
struct Request {
    qo_len: usize,
    kv_len: usize,
}

/// A batch shape plus head config. Each request occupies its own single KV page
/// (enforced: `kv_len <= PAGE_SIZE`), so page `i` belongs to request `i`.
struct Scenario {
    name: &'static str,
    requests: &'static [Request],
    num_qo_heads: usize,
    num_kv_heads: usize,
    causal: bool,
}

/// Flat index into a `[rows, num_qo_heads, HEAD_DIM]` query/output tensor.
fn q_idx(row: usize, h: usize, d: usize, num_qo_heads: usize) -> usize {
    (row * num_qo_heads + h) * HEAD_DIM + d
}

/// Flat index into the NHD KV cache `[num_pages, PAGE_SIZE, num_kv_heads, HEAD_DIM]`.
fn kv_idx(page: usize, slot: usize, kvh: usize, d: usize, num_kv_heads: usize) -> usize {
    ((page * PAGE_SIZE + slot) * num_kv_heads + kvh) * HEAD_DIM + d
}

/// Naive f32 reference: for every (row, head), softmax(scale · q·kᵀ) over the
/// allowed KV positions, then the weighted sum of V. Reads the already
/// bf16-rounded operands, matching what the kernel consumes.
fn oracle(sc: &Scenario, q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let group = sc.num_qo_heads / sc.num_kv_heads;
    let total_rows: usize = sc.requests.iter().map(|r| r.qo_len).sum();
    let mut out = vec![0.0f32; total_rows * sc.num_qo_heads * HEAD_DIM];

    let mut row0 = 0;
    for (page, req) in sc.requests.iter().enumerate() {
        for p in 0..req.qo_len {
            let row = row0 + p;
            for h in 0..sc.num_qo_heads {
                let kvh = h / group;
                // Causal aligns the qo_len queries to the tail of the sequence:
                // query p attends to kv j where j <= kv_len - qo_len + p.
                let limit = if sc.causal {
                    req.kv_len - req.qo_len + p
                } else {
                    req.kv_len - 1
                };
                let mut scores = Vec::with_capacity(limit + 1);
                for j in 0..=limit {
                    let mut dot = 0.0f32;
                    for d in 0..HEAD_DIM {
                        dot += q[q_idx(row, h, d, sc.num_qo_heads)]
                            * k[kv_idx(page, j, kvh, d, sc.num_kv_heads)];
                    }
                    scores.push(dot * scale);
                }
                let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut denom = 0.0f32;
                for s in &mut scores {
                    *s = (*s - m).exp();
                    denom += *s;
                }
                for d in 0..HEAD_DIM {
                    let mut acc = 0.0f32;
                    for (j, &w) in scores.iter().enumerate() {
                        acc += w * v[kv_idx(page, j, kvh, d, sc.num_kv_heads)];
                    }
                    out[q_idx(row, h, d, sc.num_qo_heads)] = acc / denom;
                }
            }
        }
        row0 += req.qo_len;
    }
    out
}

/// Builds every operand for `sc`, runs plan+run on the first CUDA device, and
/// checks the output against [`oracle`]. Passes (with a printed note) when no
/// GPU is visible, so the suite is harmless on non-GPU hosts.
fn run_scenario(sc: &Scenario) -> Result<()> {
    assert_eq!(
        sc.num_qo_heads % sc.num_kv_heads,
        0,
        "num_qo_heads must be a multiple of num_kv_heads"
    );
    for r in sc.requests {
        assert!(
            r.kv_len <= PAGE_SIZE && r.kv_len >= r.qo_len,
            "scenario keeps kv_len in [qo_len, PAGE_SIZE]"
        );
    }

    let backend = CudaBackend;
    let Some(&device) = backend.devices()?.first() else {
        eprintln!("[{}] no CUDA device visible — skipping", sc.name);
        return Ok(());
    };
    let ctx = backend.open(device)?;

    let batch = sc.requests.len();
    let total_rows: usize = sc.requests.iter().map(|r| r.qo_len).sum();
    let num_pages = batch; // one page per request (kv_len <= PAGE_SIZE)

    // Host-side ragged offsets: qo rows and (page-unit) KV offsets.
    let mut qo_indptr_host = vec![0i32];
    let mut page_indptr_host = vec![0i32];
    for (i, r) in sc.requests.iter().enumerate() {
        qo_indptr_host.push(qo_indptr_host[i] + r.qo_len as i32);
        page_indptr_host.push(page_indptr_host[i] + 1);
    }
    let page_indices_host: Vec<i32> = (0..num_pages as i32).collect();
    let last_page_len_host: Vec<i32> = sc.requests.iter().map(|r| r.kv_len as i32).collect();

    // Operands, generated in f32 then pinned to the exact bf16 the kernel reads.
    let round = |x: f32| bf16::from_f32(x).to_f32();
    let q: Vec<f32> = (0..total_rows * sc.num_qo_heads * HEAD_DIM)
        .map(|i| round(sample(i)))
        .collect();
    let kv_elems = num_pages * PAGE_SIZE * sc.num_kv_heads * HEAD_DIM;
    let k: Vec<f32> = (0..kv_elems).map(|i| round(sample(1_000_000 + i))).collect();
    let v: Vec<f32> = (0..kv_elems).map(|i| round(sample(2_000_000 + i))).collect();

    let shape = PagedPrefillShape {
        total_qo_rows: total_rows as u32,
        batch_size: batch as u32,
        num_qo_heads: sc.num_qo_heads as u32,
        num_kv_heads: sc.num_kv_heads as u32,
        head_dim: HEAD_DIM as u32,
        page_size: PAGE_SIZE as u32,
        causal: sc.causal,
    };
    // Drive the op through the same seam the engine uses: a per-stream `Executor`
    // binds the context and stream, owns its (here unused) per-launch scratch, and
    // forwards to the kernel. Attention scheduling carries its own workspace, so the
    // executor's per-launch scratch stays zero-sized.
    let stream = Arc::clone(ctx.default_stream());
    let exec = Executor::new(Arc::clone(&ctx), Arc::clone(&stream));

    // All operands live in pinned host memory (UVA-addressable from the device);
    // only the scheduler's own scratch stays in Device memory. The arena frees
    // everything on drop, even if an assertion below unwinds.
    let mut arena = Arena::new(&*ctx);
    let q_ptr = arena.bf16(&q)?;
    let k_ptr = arena.bf16(&k)?;
    let v_ptr = arena.bf16(&v)?;
    let out_ptr = arena.zeros_bf16(total_rows * sc.num_qo_heads * HEAD_DIM)?;
    let qo_indptr_ptr = arena.i32s(&qo_indptr_host)?;
    let page_indptr_ptr = arena.i32s(&page_indptr_host)?;
    let page_indices_ptr = arena.i32s(&page_indices_host)?;
    let last_page_len_ptr = arena.i32s(&last_page_len_host)?;

    // NHD strides in elements: (page, page_size, num_kv_heads); head_dim is unit.
    let kv_strides: [i64; 3] = [
        (PAGE_SIZE * sc.num_kv_heads * HEAD_DIM) as i64,
        (sc.num_kv_heads * HEAD_DIM) as i64,
        HEAD_DIM as i64,
    ];

    // Ragged/structural half of the operands: host indptr slices for the scheduler
    // plus the device pointers the kernel dereferences.
    let ragged = PagedRagged {
        qo_indptr_host: &qo_indptr_host,
        kv_page_indptr_host: &page_indptr_host,
        qo_indptr: qo_indptr_ptr,
        page_indptr: page_indptr_ptr,
        page_indices: page_indices_ptr,
        last_page_len: last_page_len_ptr,
        page_size: PAGE_SIZE as u32,
        layout: KvLayout::Nhd,
    };

    let sizes = exec.prepare_paged_prefill_workspace_size(&shape, &ragged)?;

    let device_int = arena.alloc(sizes.device_int_bytes, MemoryKind::Device)?;
    let device_float = arena.alloc(sizes.device_float_bytes, MemoryKind::Device)?;
    let host_int = arena.alloc(sizes.host_int_bytes, MemoryKind::HostPinned)?;
    let ws = PagedPrefillWorkspace {
        device_int: Workspace {
            ptr: device_int,
            size: sizes.device_int_bytes,
            lifetime: PhantomData,
        },
        device_float: Workspace {
            ptr: device_float,
            size: sizes.device_float_bytes,
            lifetime: PhantomData,
        },
        host_int: Workspace {
            ptr: host_int,
            size: sizes.host_int_bytes,
            lifetime: PhantomData,
        },
    };

    // Pure-data half: Q, the paged K/V with their strides, and the output.
    let data = PagedPrefillData {
        q: TensorRef {
            ptr: q_ptr,
            desc: desc(&[total_rows, sc.num_qo_heads, HEAD_DIM]),
            device,
            lifetime: PhantomData,
        },
        q_stride_row: (sc.num_qo_heads * HEAD_DIM) as i64,
        q_stride_head: HEAD_DIM as i64,
        k: TensorRef {
            ptr: k_ptr,
            desc: desc(&[num_pages, PAGE_SIZE, sc.num_kv_heads, HEAD_DIM]),
            device,
            lifetime: PhantomData,
        },
        v: TensorRef {
            ptr: v_ptr,
            desc: desc(&[num_pages, PAGE_SIZE, sc.num_kv_heads, HEAD_DIM]),
            device,
            lifetime: PhantomData,
        },
        k_strides: kv_strides,
        v_strides: kv_strides,
        out: TensorMut {
            ptr: out_ptr,
            desc: desc(&[total_rows, sc.num_qo_heads, HEAD_DIM]),
            device,
            lifetime: PhantomData,
        },
        lse: None,
        sm_scale: 1.0f32 / (HEAD_DIM as f32).sqrt(),
    };

    let prepared = exec.prepare_paged_prefill(&shape, &ragged, ws)?;
    exec.paged_prefill(&shape, &ragged, &data, &prepared)?;
    stream.synchronize()?;

    // Output is only valid after the sync above; the arena (and its pinned
    // buffers) is still alive here, so the read-back is safe.
    let got = read_bf16(out_ptr, total_rows * sc.num_qo_heads * HEAD_DIM);
    let want = oracle(sc, &q, &k, &v);
    let mut max_err = 0.0f32;
    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
        let err = (g - w).abs();
        max_err = max_err.max(err);
        assert!(
            err <= TOL + TOL * w.abs(),
            "[{}] mismatch at flat index {i}: got {g}, want {w} (|err| {err})",
            sc.name,
        );
    }
    eprintln!(
        "[{}] ok — {total_rows} rows x {} heads, max |err| {max_err:.2e}",
        sc.name, sc.num_qo_heads,
    );
    Ok(())
}

/// A single decode row (`qo_len == 1`) attending to a short cached context.
#[test]
fn decode_single_row() -> Result<()> {
    run_scenario(&Scenario {
        name: "decode_single_row",
        requests: &[Request { qo_len: 1, kv_len: 5 }],
        num_qo_heads: 2,
        num_kv_heads: 2,
        causal: true,
    })
}

/// A short causal (chunked) prefill: several query rows over the same context.
#[test]
fn prefill_causal() -> Result<()> {
    run_scenario(&Scenario {
        name: "prefill_causal",
        requests: &[Request { qo_len: 4, kv_len: 4 }],
        num_qo_heads: 2,
        num_kv_heads: 2,
        causal: true,
    })
}

/// Non-causal prefill — every query row attends to the whole context.
#[test]
fn prefill_non_causal() -> Result<()> {
    run_scenario(&Scenario {
        name: "prefill_non_causal",
        requests: &[Request { qo_len: 4, kv_len: 7 }],
        num_qo_heads: 2,
        num_kv_heads: 2,
        causal: false,
    })
}

/// A mixed continuous-batching step — one chunked prefill next to one decode row
/// — with GQA (4 query heads sharing 2 KV heads, group size 2).
#[test]
fn mixed_prefill_and_decode_gqa() -> Result<()> {
    run_scenario(&Scenario {
        name: "mixed_prefill_and_decode_gqa",
        requests: &[
            Request { qo_len: 3, kv_len: 6 }, // chunked prefill
            Request { qo_len: 1, kv_len: 9 }, // decode
        ],
        num_qo_heads: 4,
        num_kv_heads: 2,
        causal: true,
    })
}
