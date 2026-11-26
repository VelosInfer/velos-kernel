//! Centralized operator test for `paged_kv_append` (the `Transform` group): the
//! device-side write of new K/V rows into a paged cache, which replaces a host
//! loop of per-token copies so the write can sit inside a CUDA graph.
//!
//! The CPU reference backend runs on every host; with the `velos_kernels`
//! feature and a visible GPU the CUDA backend runs the same operands and must
//! leave the same bytes in the cache. The op moves bytes, so the check is exact.

use std::marker::PhantomData;
use std::sync::Arc;

use hal_api::Executor;
use hal_api::backend::{DeviceContext, KernelBackend};
use hal_api::dtype::DType;
use hal_api::error::{KernelError, Result};
use hal_api::memory::{Allocation, MemoryKind};
use hal_api::ops::transform::PagedKvAppend;
use hal_api::shape::{Layout, MAX_RANK, Shape};
use hal_api::tensor::{DevicePtr, TensorDesc, TensorRef};

fn desc(dtype: DType, dims: &[usize]) -> TensorDesc {
    let mut shape = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
    shape.dims[..dims.len()].copy_from_slice(dims);
    TensorDesc { dtype, shape, layout: Layout::Contiguous }
}

struct Mem {
    ctx: Arc<dyn DeviceContext>,
    live: Vec<Allocation>,
}

impl Mem {
    fn alloc(&mut self, bytes: usize, kind: MemoryKind) -> DevicePtr {
        let a = self.ctx.allocator().allocate(bytes.max(1), 256, kind).unwrap();
        self.live.push(a);
        a.ptr
    }

    fn upload(&mut self, bytes: &[u8]) -> DevicePtr {
        let stage = self.alloc(bytes.len(), MemoryKind::HostPinned);
        // SAFETY: a fresh pinned allocation of `bytes.len()` bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), stage.base as *mut u8, bytes.len()) };
        let dev = self.alloc(bytes.len(), MemoryKind::Device);
        let stream = self.ctx.default_stream();
        stream.copy_h2d(dev, stage, bytes.len()).unwrap();
        stream.synchronize().unwrap();
        dev
    }

    fn read(&mut self, src: DevicePtr, len: usize) -> Vec<u8> {
        let stage = self.alloc(len, MemoryKind::HostPinned);
        let stream = self.ctx.default_stream();
        stream.copy_d2h(stage, src, len).unwrap();
        stream.synchronize().unwrap();
        // SAFETY: the copy completed; `stage` holds `len` bytes.
        unsafe { std::slice::from_raw_parts(stage.base as *const u8, len).to_vec() }
    }
}

impl Drop for Mem {
    fn drop(&mut self) {
        for a in self.live.drain(..) {
            // SAFETY: allocated from this allocator; the stream has drained.
            let _ = unsafe { self.ctx.allocator().deallocate(a) };
        }
    }
}

fn pattern(n: usize, salt: usize) -> Vec<u8> {
    (0..n).map(|i| ((i * 13 + salt * 101 + 7) % 251) as u8 | 1).collect()
}

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn contexts() -> Vec<Arc<dyn DeviceContext>> {
    let cpu = hal_api_cpu::CpuBackend;
    #[cfg_attr(not(feature = "velos_kernels"), allow(unused_mut))]
    let mut all = vec![cpu.open(cpu.devices().unwrap()[0]).unwrap()];
    #[cfg(feature = "velos_kernels")]
    {
        let cuda = hal_api_cuda::CudaBackend;
        if let Some(&d) = cuda.devices().ok().as_ref().and_then(|v| v.first()) {
            all.push(cuda.open(d).unwrap());
        }
    }
    all
}

/// One scenario: `pages` cache pages of `page_size` slots, a row of `heads * dim`
/// bf16 elements, `slots` naming where each token goes. The cache layout is the
/// engine's NHD one (`[page, slot, head, dim]`); `pad` extra elements per page
/// make the page stride larger than `page_size * row`, as in a cache that holds
/// other state between pages.
fn run(ctx: &Arc<dyn DeviceContext>, heads: usize, dim: usize, page_size: usize, pages: usize, pad: usize, slots: &[(i32, i32)]) -> Result<()> {
    let device = ctx.device();
    let (row, elem) = (heads * dim, 2usize);
    let tokens = slots.len();
    let page_stride = page_size * row + pad;
    let cache_elems = pages * page_stride;
    let mut mem = Mem { ctx: ctx.clone(), live: Vec::new() };

    let k_new = pattern(tokens * row * elem, 1);
    let v_new = pattern(tokens * row * elem, 2);
    let k0 = pattern(cache_elems * elem, 3);
    let v0 = pattern(cache_elems * elem, 4);
    let flat: Vec<i32> = slots.iter().flat_map(|&(p, s)| [p, s]).collect();
    let (kd, vd, sd) = (mem.upload(&k_new), mem.upload(&v_new), mem.upload(&i32_bytes(&flat)));
    let (kc, vc) = (mem.upload(&k0), mem.upload(&v0));

    let t = |ptr, dtype, dims: &[usize]| TensorRef { ptr, desc: desc(dtype, dims), device, lifetime: PhantomData };
    let exec = Executor::new(ctx.clone(), ctx.default_stream().clone());
    let strides = [page_stride as i64, row as i64, dim as i64];
    exec.paged_kv_append(PagedKvAppend {
        k: t(kd, DType::Bf16, &[tokens, heads, dim]),
        v: t(vd, DType::Bf16, &[tokens, heads, dim]),
        slots: t(sd, DType::I32, &[tokens, 2]),
        k_cache: t(kc, DType::Bf16, &[pages, page_size, heads, dim]),
        v_cache: t(vc, DType::Bf16, &[pages, page_size, heads, dim]),
        k_strides: strides,
        v_strides: strides,
    })?;
    exec.synchronize()?;

    // Expected: the old cache with each named slot's row replaced.
    let (mut want_k, mut want_v) = (k0.clone(), v0.clone());
    for (i, &(p, s)) in slots.iter().enumerate() {
        let at = (p as usize * page_stride + s as usize * row) * elem;
        want_k[at..at + row * elem].copy_from_slice(&k_new[i * row * elem..][..row * elem]);
        want_v[at..at + row * elem].copy_from_slice(&v_new[i * row * elem..][..row * elem]);
    }
    assert_eq!(mem.read(kc, cache_elems * elem), want_k, "k cache heads={heads} dim={dim} pad={pad}");
    assert_eq!(mem.read(vc, cache_elems * elem), want_v, "v cache heads={heads} dim={dim} pad={pad}");
    Ok(())
}

/// Rows of every alignment class (16-byte: 2x256 bf16; 4-byte: 3x2; 1-byte: odd
/// element counts are not possible in bf16, so a padded page stride that breaks
/// 16-byte alignment stands in), scattered across pages out of order.
#[test]
fn appends_rows_at_their_slots() -> Result<()> {
    let slots = [(3, 0), (0, 15), (1, 4), (3, 1), (2, 9)];
    for ctx in contexts() {
        run(&ctx, 2, 256, 16, 4, 0, &slots)?; // 1024-byte rows, vectorised
        run(&ctx, 2, 256, 16, 4, 6, &slots)?; // page stride off the 16-byte grid
        run(&ctx, 3, 2, 16, 4, 0, &slots)?; // 12-byte rows
        run(&ctx, 1, 3, 16, 4, 0, &slots)?; // 6-byte rows
    }
    Ok(())
}

#[test]
fn zero_tokens_is_a_no_op() -> Result<()> {
    for ctx in contexts() {
        run(&ctx, 2, 64, 16, 2, 0, &[])?;
    }
    Ok(())
}

#[test]
fn rejects_malformed_operands() {
    for ctx in contexts() {
        let device = ctx.device();
        let mut mem = Mem { ctx: ctx.clone(), live: Vec::new() };
        let (row, tokens) = (128usize, 2usize);
        let (kd, vd) = (mem.upload(&pattern(tokens * row * 2, 1)), mem.upload(&pattern(tokens * row * 2, 2)));
        let sd = mem.upload(&i32_bytes(&[0, 0, 0, 1]));
        let (kc, vc) = (mem.upload(&pattern(4 * 16 * row * 2, 3)), mem.upload(&pattern(4 * 16 * row * 2, 4)));
        let exec = Executor::new(ctx.clone(), ctx.default_stream().clone());
        let t = |ptr, dtype, dims: &[usize]| TensorRef { ptr, desc: desc(dtype, dims), device, lifetime: PhantomData };
        let call = |slots: TensorRef<'_>, k_cache_dtype: DType, strides: [i64; 3]| {
            exec.paged_kv_append(PagedKvAppend {
                k: t(kd, DType::Bf16, &[tokens, 2, 64]),
                v: t(vd, DType::Bf16, &[tokens, 2, 64]),
                slots,
                k_cache: t(kc, k_cache_dtype, &[4, 16, 2, 64]),
                v_cache: t(vc, DType::Bf16, &[4, 16, 2, 64]),
                k_strides: strides,
                v_strides: strides,
            })
        };
        let ok = [(16 * row) as i64, row as i64, 64];
        assert!(call(t(sd, DType::I32, &[tokens, 2]), DType::Bf16, ok).is_ok());
        assert!(matches!(call(t(sd, DType::I32, &[tokens, 2]), DType::F32, ok), Err(KernelError::DTypeMismatch { .. })));
        assert!(matches!(call(t(sd, DType::U64, &[tokens, 2]), DType::Bf16, ok), Err(KernelError::DTypeMismatch { .. })));
        assert!(matches!(call(t(sd, DType::I32, &[tokens + 1, 2]), DType::Bf16, ok), Err(KernelError::ShapeMismatch { .. })));
        assert!(matches!(call(t(sd, DType::I32, &[tokens, 3]), DType::Bf16, ok), Err(KernelError::ShapeMismatch { .. })));
        let bad = [(16 * row) as i64, 7, 64]; // slot stride is not the row width
        assert!(matches!(call(t(sd, DType::I32, &[tokens, 2]), DType::Bf16, bad), Err(KernelError::InvalidArgument { .. })));
    }
}
