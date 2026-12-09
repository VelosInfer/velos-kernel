//! Centralized operator tests for paged-prefill attention, comparing backends.
//!
//! Drives the op through the public call chain the engine uses
//! ([`hal_api::Executor`] → `Kernels` → the backend op), staging every operand
//! through `Device` memory exactly as a real launch does. Lives at the
//! workspace root (`tests/`) so every operator's tests sit together.
//!
//! # Why this shape
//!
//! The same harness runs on any backend. Every operand lives in `Device`
//! memory: the host stages each input into a [`MemoryKind::HostPinned`] buffer
//! and copies it up with [`Stream::copy_h2d`]; after the launch the output is
//! copied back with [`Stream::copy_d2h`] and read once the stream has
//! synchronised. Both copies are stream-ordered, so they serialise with the
//! kernel on the same stream. Staging and device buffers stay alive in the
//! [`Arena`] until after the sync, as the asynchrony contract requires.
//!
//! The **CPU reference backend runs on every host** and produces the reference
//! output; its own correctness is guaranteed by the unit tests in `hal_api_cpu`
//! (`ops/attention.rs`). With the `flashinfer` feature and a visible GPU the
//! **CUDA backend** runs the same operands and must match the CPU output. This
//! file makes no independent numeric claim: it is a pure CPU-vs-CUDA cross-check
//! (inputs rounded f32 → bf16; both accumulate in f32, so agreement is within a
//! ~2e-2 tolerance).
//!
//! Because the CPU leg needs no GPU, this file is not feature-gated; the CUDA
//! leg is `#[cfg(feature = "flashinfer")]` and skipped when no device is present.

use std::marker::PhantomData;
use std::sync::Arc;

use half::bf16;
use hal_api::backend::{DeviceContext, KernelBackend};
use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::Executor;
use hal_api::memory::{Allocation, DeviceAllocator, MemoryKind, Workspace};
use hal_api::ops::attention::{
    KvLayout, PagedPrefillData, PagedPrefillShape, PagedAttnWorkspace, PagedRagged,
};
use hal_api::shape::{Layout, Shape, MAX_RANK};
use hal_api::stream::Stream;
use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};
use hal_api_cpu::CpuBackend;

/// The FFI wrapper is compiled only for this head dimension (returns -1 for
/// anything else); every scenario must use it.
const HEAD_DIM: usize = 256;
/// Tokens per KV page.
const PAGE_SIZE: usize = 16;
/// Absolute+relative tolerance for the CUDA bf16 output vs the CPU reference.
#[cfg_attr(not(feature = "flashinfer"), allow(dead_code))]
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

    /// Stages `data` (cast to bf16) into a pinned host buffer and copies it up to
    /// a fresh `Device` buffer on `stream`, returning the device pointer. The
    /// staging buffer stays alive in the arena until the caller synchronises, as
    /// the async copy requires.
    fn upload_bf16(&mut self, stream: &dyn Stream, data: &[f32]) -> Result<DevicePtr> {
        let bytes = data.len() * size_of::<bf16>();
        let stage = self.alloc(bytes, MemoryKind::HostPinned)?;
        // SAFETY: just-allocated pinned buffer of exactly `data.len()` bf16s.
        unsafe {
            let dst = stage.base as *mut bf16;
            for (i, &v) in data.iter().enumerate() {
                *dst.add(i) = bf16::from_f32(v);
            }
        }
        let dev = self.alloc(bytes, MemoryKind::Device)?;
        stream.copy_h2d(dev, stage, bytes)?;
        Ok(dev)
    }

    /// Like [`Arena::upload_bf16`] but for an i32 array (indptr / page table).
    fn upload_i32(&mut self, stream: &dyn Stream, data: &[i32]) -> Result<DevicePtr> {
        let bytes = data.len() * size_of::<i32>();
        let stage = self.alloc(bytes, MemoryKind::HostPinned)?;
        // SAFETY: just-allocated pinned buffer of exactly `data.len()` i32s.
        unsafe {
            let dst = stage.base as *mut i32;
            for (i, &v) in data.iter().enumerate() {
                *dst.add(i) = v;
            }
        }
        let dev = self.alloc(bytes, MemoryKind::Device)?;
        stream.copy_h2d(dev, stage, bytes)?;
        Ok(dev)
    }

    /// A fresh `Device` buffer of `n` bf16 elements for a kernel to write into.
    fn device_bf16(&mut self, n: usize) -> Result<DevicePtr> {
        self.alloc(n * size_of::<bf16>(), MemoryKind::Device)
    }

    /// A pinned host buffer of `n` bf16 elements to receive a device→host copy.
    fn pinned_bf16(&mut self, n: usize) -> Result<DevicePtr> {
        self.alloc(n * size_of::<bf16>(), MemoryKind::HostPinned)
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

/// A batch shape plus head config. Each request owns `ceil(kv_len / PAGE_SIZE)`
/// consecutive entries of the page table, which lists the physical pages in
/// reverse order.
struct Scenario {
    name: &'static str,
    requests: &'static [Request],
    num_qo_heads: usize,
    num_kv_heads: usize,
    causal: bool,
}

/// Runs plan → launch for one scenario on `ctx` and returns the output as f32.
/// Backend-agnostic: the CPU reference uses heap "device" memory and memcpy
/// copies, the CUDA backend real device memory and DMA. The arena frees every
/// allocation (staging buffers included) on drop, even if an assertion unwinds.
#[allow(clippy::too_many_arguments)]
fn execute(
    ctx: &Arc<dyn DeviceContext>,
    sc: &Scenario,
    shape: &PagedPrefillShape,
    qo_indptr_host: &[i32],
    page_indptr_host: &[i32],
    page_indices_host: &[i32],
    last_page_len_host: &[i32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
) -> Result<(Vec<f32>, Vec<f32>)> {
    let device = ctx.device();
    let total_rows = shape.total_qo_rows as usize;
    let num_pages = page_indices_host.len();

    let stream = Arc::clone(ctx.default_stream());
    let exec = Executor::new(Arc::clone(ctx), Arc::clone(&stream));

    let mut arena = Arena::new(&**ctx);
    let out_elems = total_rows * sc.num_qo_heads * HEAD_DIM;
    let q_ptr = arena.upload_bf16(&*stream, q)?;
    let k_ptr = arena.upload_bf16(&*stream, k)?;
    let v_ptr = arena.upload_bf16(&*stream, v)?;
    let out_ptr = arena.device_bf16(out_elems)?;
    let lse_elems = total_rows * sc.num_qo_heads;
    let lse_bytes = lse_elems * size_of::<f32>();
    let lse_ptr = arena.alloc(lse_bytes, MemoryKind::Device)?;
    let qo_indptr_ptr = arena.upload_i32(&*stream, qo_indptr_host)?;
    let page_indptr_ptr = arena.upload_i32(&*stream, page_indptr_host)?;
    let page_indices_ptr = arena.upload_i32(&*stream, page_indices_host)?;
    let last_page_len_ptr = arena.upload_i32(&*stream, last_page_len_host)?;

    // NHD strides in elements: (page, page_size, num_kv_heads); head_dim is unit.
    let kv_strides: [i64; 3] = [
        (PAGE_SIZE * sc.num_kv_heads * HEAD_DIM) as i64,
        (sc.num_kv_heads * HEAD_DIM) as i64,
        HEAD_DIM as i64,
    ];

    let ragged = PagedRagged {
        qo_indptr_host,
        kv_page_indptr_host: page_indptr_host,
        kv_last_page_len_host: last_page_len_host,
        qo_indptr: qo_indptr_ptr,
        page_indptr: page_indptr_ptr,
        page_indices: page_indices_ptr,
        last_page_len: last_page_len_ptr,
        page_size: PAGE_SIZE as u32,
        layout: KvLayout::Nhd,
    };
    // EXECUTE_TAIL_PLACEHOLDER
    let sizes = exec.prepare_paged_prefill_workspace_size(shape, &ragged)?;
    let device_int = arena.alloc(sizes.device_int_bytes, MemoryKind::Device)?;
    let device_float = arena.alloc(sizes.device_float_bytes, MemoryKind::Device)?;
    let host_int = arena.alloc(sizes.host_int_bytes, MemoryKind::HostPinned)?;
    let ws = PagedAttnWorkspace {
        device_int: Workspace { ptr: device_int, size: sizes.device_int_bytes, lifetime: PhantomData },
        device_float: Workspace { ptr: device_float, size: sizes.device_float_bytes, lifetime: PhantomData },
        host_int: Workspace { ptr: host_int, size: sizes.host_int_bytes, lifetime: PhantomData },
    };

    let data = PagedPrefillData {
        q: TensorRef { ptr: q_ptr, desc: desc(&[total_rows, sc.num_qo_heads, HEAD_DIM]), device, lifetime: PhantomData },
        q_stride_row: (sc.num_qo_heads * HEAD_DIM) as i64,
        q_stride_head: HEAD_DIM as i64,
        k: TensorRef { ptr: k_ptr, desc: desc(&[num_pages, PAGE_SIZE, sc.num_kv_heads, HEAD_DIM]), device, lifetime: PhantomData },
        v: TensorRef { ptr: v_ptr, desc: desc(&[num_pages, PAGE_SIZE, sc.num_kv_heads, HEAD_DIM]), device, lifetime: PhantomData },
        k_strides: kv_strides,
        v_strides: kv_strides,
        out: TensorMut { ptr: out_ptr, desc: desc(&[total_rows, sc.num_qo_heads, HEAD_DIM]), device, lifetime: PhantomData },
        lse: Some(lse_ptr),
        sm_scale: 1.0f32 / (HEAD_DIM as f32).sqrt(),
    };

    let (prepared, _) = exec.prepare_paged_prefill(shape, &ragged, ws)?;
    exec.paged_prefill(shape, &ragged, &data, &prepared)?;

    let out_host = arena.pinned_bf16(out_elems)?;
    let lse_host = arena.alloc(lse_bytes, MemoryKind::HostPinned)?;
    stream.copy_d2h(out_host, out_ptr, out_elems * size_of::<bf16>())?;
    stream.copy_d2h(lse_host, lse_ptr, lse_bytes)?;
    stream.synchronize()?;
    // SAFETY: lse_host is an aligned pinned allocation, and the copy has completed.
    let lse = unsafe { std::slice::from_raw_parts(lse_host.base as *const f32, lse_elems) }.to_vec();
    Ok((read_bf16(out_host, out_elems), lse))
}

/// Asserts `got` matches `want` within `tol` (absolute + relative), returning
/// the max absolute error for a status line. Only used under the CUDA leg.
#[cfg_attr(not(feature = "flashinfer"), allow(dead_code))]
fn assert_close(label: &str, got: &[f32], want: &[f32], tol: f32) -> f32 {
    assert_eq!(got.len(), want.len(), "[{label}] length mismatch");
    let mut max_err = 0.0f32;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let err = (g - w).abs();
        max_err = max_err.max(err);
        assert!(
            err <= tol + tol * w.abs(),
            "[{label}] mismatch at flat index {i}: got {g}, want {w} (|err| {err})",
        );
    }
    max_err
}

/// Builds operands for `sc`, runs the op on the CPU reference backend (always)
/// and — with the `flashinfer` feature and a visible GPU — on the CUDA backend,
/// asserting CUDA matches the CPU reference. On a non-GPU host only the CPU leg
/// runs (a plumbing smoke test); CPU numeric correctness is covered by the
/// `hal_api_cpu` unit tests, not here.
fn run_scenario(sc: &Scenario) -> Result<()> {
    assert_eq!(
        sc.num_qo_heads % sc.num_kv_heads,
        0,
        "num_qo_heads must be a multiple of num_kv_heads"
    );
    for r in sc.requests {
        assert!(r.kv_len >= r.qo_len && r.qo_len >= 1, "scenario keeps kv_len >= qo_len >= 1");
    }

    let batch = sc.requests.len();
    let total_rows: usize = sc.requests.iter().map(|r| r.qo_len).sum();
    let pages_of = |r: &Request| r.kv_len.div_ceil(PAGE_SIZE);
    let num_pages: usize = sc.requests.iter().map(pages_of).sum();

    let mut qo_indptr_host = vec![0i32];
    let mut page_indptr_host = vec![0i32];
    for (i, r) in sc.requests.iter().enumerate() {
        qo_indptr_host.push(qo_indptr_host[i] + r.qo_len as i32);
        page_indptr_host.push(page_indptr_host[i] + pages_of(r) as i32);
    }
    // Physical pages in reverse order, so the page table is a real indirection.
    let page_indices_host: Vec<i32> = (0..num_pages as i32).rev().collect();
    let last_page_len_host: Vec<i32> = sc
        .requests
        .iter()
        .map(|r| (r.kv_len - (pages_of(r) - 1) * PAGE_SIZE) as i32)
        .collect();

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
        graph: None,
    };
    // The CPU reference backend is the trusted reference here; its own
    // correctness is covered by the unit tests in `hal_api_cpu`. It runs on
    // every host and produces the values CUDA is checked against.
    let cpu = CpuBackend;
    let device = *cpu.devices()?.first().expect("cpu backend always has a device");
    let cpu_ctx = cpu.open(device)?;
    let (cpu_out, cpu_lse) = execute(
        &cpu_ctx, sc, &shape, &qo_indptr_host, &page_indptr_host, &page_indices_host,
        &last_page_len_host, &q, &k, &v,
    )?;
    eprintln!("[cpu:{}] produced {total_rows} rows x {} heads", sc.name, sc.num_qo_heads);

    // CUDA backend: only under the feature and only if a device is present.
    // This is the actual comparison — CUDA must match the CPU reference.
    #[cfg(feature = "flashinfer")]
    {
        use hal_api_cuda::CudaBackend;
        let backend = CudaBackend;
        if let Some(&device) = backend.devices()?.first() {
            let cuda_ctx = backend.open(device)?;
            let (cuda_out, mut cuda_lse) = execute(
                &cuda_ctx, sc, &shape, &qo_indptr_host, &page_indptr_host,
                &page_indices_host, &last_page_len_host, &q, &k, &v,
            )?;
            let err = assert_close(&format!("cuda-vs-cpu:{}", sc.name), &cuda_out, &cpu_out, TOL);
            // FlashInfer returns log base 2. The CPU backend returns natural logs.
            for lse in &mut cuda_lse {
                *lse *= std::f32::consts::LN_2;
            }
            assert_close(&format!("cuda-vs-cpu:{}:lse", sc.name), &cuda_lse, &cpu_lse, TOL);
            eprintln!("[cuda:{}] ok — matches cpu within {err:.2e}", sc.name);
        } else {
            eprintln!("[cuda:{}] no CUDA device visible — skipping", sc.name);
        }
    }
    #[cfg(not(feature = "flashinfer"))]
    let _ = (&cpu_out, &cpu_lse);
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

/// Long query chunks go to the Hopper (FA3-style) kernel under the `flashinfer`
/// feature: every request has at least 128 query rows. Two requests with chunked
/// causal prefill over several pages (one continuing a cached context, one whole),
/// and the Qwen3.5 head layout (16 query heads over 2 KV heads).
#[test]
fn long_chunks_gqa_hopper() -> Result<()> {
    run_scenario(&Scenario {
        name: "long_chunks_gqa_hopper",
        requests: &[
            Request { qo_len: 160, kv_len: 300 },
            Request { qo_len: 130, kv_len: 130 },
        ],
        num_qo_heads: 16,
        num_kv_heads: 2,
        causal: true,
    })
}

/// The same chunks, non-causal.
#[test]
fn long_chunks_non_causal_hopper() -> Result<()> {
    run_scenario(&Scenario {
        name: "long_chunks_non_causal_hopper",
        requests: &[Request { qo_len: 128, kv_len: 200 }],
        num_qo_heads: 16,
        num_kv_heads: 2,
        causal: false,
    })
}

/// Short requests ahead of long ones split the batch: the decode rows and the
/// short chunk run on FA2, the two long chunks on Hopper, in one plan.
#[test]
fn short_then_long_splits_fa2_hopper() -> Result<()> {
    run_scenario(&Scenario {
        name: "short_then_long_splits_fa2_hopper",
        requests: &[
            Request { qo_len: 1, kv_len: 50 },
            Request { qo_len: 20, kv_len: 100 },
            Request { qo_len: 1, kv_len: 200 },
            Request { qo_len: 160, kv_len: 300 },
            Request { qo_len: 130, kv_len: 130 },
        ],
        num_qo_heads: 16,
        num_kv_heads: 2,
        causal: true,
    })
}

/// Short requests before and after a long chunk use their own FA2 plans.
#[test]
fn short_around_long_splits_fa2_hopper_fa2() -> Result<()> {
    run_scenario(&Scenario {
        name: "short_around_long_splits_fa2_hopper_fa2",
        requests: &[
            Request { qo_len: 1, kv_len: 97 },
            Request { qo_len: 256, kv_len: 271 },
            Request { qo_len: 1, kv_len: 51 },
        ],
        num_qo_heads: 4,
        num_kv_heads: 2,
        causal: true,
    })
}

/// Interleaved long groups still use one FA2 plan.
#[test]
fn short_between_long_stays_on_fa2() -> Result<()> {
    run_scenario(&Scenario {
        name: "short_between_long_stays_on_fa2",
        requests: &[
            Request { qo_len: 130, kv_len: 130 },
            Request { qo_len: 1, kv_len: 50 },
            Request { qo_len: 160, kv_len: 300 },
        ],
        num_qo_heads: 16,
        num_kv_heads: 2,
        causal: true,
    })
}
