//! Plain C ABI for the sampling section of flashinfer_ffi.cu.
use core::ffi::c_void;
use hal_api::ops::sampling::*;
use hal_api::stream::LaunchCtx;
use hal_api::tensor::{DevicePtr, TensorRef};
use hal_api::{KernelError, Result};

// Must match VelosSamplingParams in flashinfer_ffi.cu. All pointers are borrowed
// device memory; the C++ shim neither owns nor retains host pointers.
#[repr(C)]
struct Params {
    input: *mut f32,
    output: *mut c_void,
    valid: *mut u8,
    indices: *mut i32,
    temperature: *mut f32,
    top_k: *mut i32,
    top_p: *mut f32,
    min_p: *mut f32,
    seed: *mut u64,
    offset: *mut u64,
    temperature_value: f32,
    top_k_value: i32,
    top_p_value: f32,
    min_p_value: f32,
    seed_value: u64,
    offset_value: u64,
    rows: u32,
    vocab: u32,
    samples: u32,
    joint: i32,
    deterministic: i32,
}
unsafe extern "C" {
    fn velos_sampling_workspace_size(op: i32, rows: u32, vocab: u32) -> usize;
    fn velos_sampling(
        op: i32,
        params: *const Params,
        workspace: *mut c_void,
        workspace_size: usize,
        stream: *mut c_void,
    ) -> i32;
}
fn addr<T>(p: DevicePtr) -> *mut T {
    (p.base + p.byte_offset as u64) as *mut T
}
fn param<T: Default>(p: SamplingParam<'_, T>) -> (*mut T, T) {
    match p {
        SamplingParam::Scalar(x) => (core::ptr::null_mut(), x),
        SamplingParam::Tensor(t) => (addr(t.ptr), T::default()),
    }
}
pub(crate) fn workspace_size(op: SamplingOp, rows: usize, vocab: usize) -> Result<usize> {
    hal_api::ops::sampling::validation::shape(op, rows, vocab)?;
    // SAFETY: pure size query with validated, bounded dimensions, no pointers.
    Ok(unsafe { velos_sampling_workspace_size(op as i32, rows as u32, vocab as u32) })
}
impl Params {
    fn new(
        input: TensorRef<'_>,
        out: DevicePtr,
        o: SamplingOptions<'_>,
        rng: SamplingRng<'_>,
        rows: usize,
        vocab: usize,
        n: usize,
    ) -> Self {
        let (temperature, temperature_value) = param(o.temperature);
        let (top_k, top_k_value) = param(o.top_k);
        let (top_p, top_p_value) = param(o.top_p);
        let (min_p, min_p_value) = param(o.min_p);
        let (seed, seed_value) = param(rng.seed);
        let (offset, offset_value) = param(rng.offset);
        Self {
            input: addr(input.ptr),
            output: addr(out),
            valid: core::ptr::null_mut(),
            indices: core::ptr::null_mut(),
            temperature,
            top_k,
            top_p,
            min_p,
            seed,
            offset,
            temperature_value,
            top_k_value,
            top_p_value,
            min_p_value,
            seed_value,
            offset_value,
            rows: rows as u32,
            vocab: vocab as u32,
            samples: n as u32,
            joint: (o.filter_apply_order == FilterApplyOrder::Joint) as i32,
            deterministic: o.deterministic as i32,
        }
    }
}
fn run(op: SamplingOp, p: &Params, lc: &LaunchCtx<'_>, stream: *mut c_void) -> Result<()> {
    let required = workspace_size(op, p.rows as usize, p.vocab as usize)?;
    if lc.workspace.size < required {
        return Err(KernelError::WorkspaceTooSmall {
            op: op.name(),
            required,
            provided: lc.workspace.size,
        });
    }
    let scratch = if required == 0 {
        core::ptr::null_mut()
    } else {
        addr::<c_void>(lc.workspace.ptr)
    };
    if required > 0 && (scratch.is_null() || scratch as usize % 256 != 0) {
        return Err(KernelError::InvalidArgument {
            op: op.name(),
            detail: "sampling workspace must be non-null and 256-byte aligned".into(),
        });
    }
    // SAFETY: backend validated every tensor's dtype, shape and device; scratch
    // is sized/aligned above. Launch uses the validated CUDA stream; caller
    // retains all device allocations through stream completion.
    let status = unsafe { velos_sampling(op as i32, p, scratch, lc.workspace.size, stream) };
    if status != 0 {
        return Err(KernelError::Driver {
            op: op.name(),
            code: status as i64,
            message: "FlashInfer sampling launch failed".into(),
        });
    }
    Ok(())
}
pub(crate) fn transform(
    op: SamplingOp,
    a: SamplingTransformArgs<'_>,
    rows: usize,
    vocab: usize,
    lc: &LaunchCtx<'_>,
    stream: *mut c_void,
) -> Result<()> {
    run(
        op,
        &Params::new(
            a.input,
            a.out.ptr,
            a.opts,
            SamplingRng::default(),
            rows,
            vocab,
            rows,
        ),
        lc,
        stream,
    )
}
pub(crate) fn sample(
    op: SamplingOp,
    a: SamplingArgs<'_>,
    rows: usize,
    vocab: usize,
    n: usize,
    lc: &LaunchCtx<'_>,
    stream: *mut c_void,
) -> Result<()> {
    let mut p = Params::new(a.input, a.out.ptr, a.opts, a.rng, rows, vocab, n);
    if let Some(t) = a.valid {
        p.valid = addr(t.ptr);
    }
    if let Some(t) = a.indices {
        p.indices = addr(t.ptr);
    }
    run(op, &p, lc, stream)
}
