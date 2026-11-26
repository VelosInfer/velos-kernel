//! Plain C ABI for the sampling section of flashinfer_ffi.cu.
use core::ffi::c_void;
use cudarc::driver::sys;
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
    // The caller's intermediate matrices of the combined kernels (`SamplingTemps`).
    tmp0: *mut f32,
    tmp1: *mut f32,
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
    // Thresholds the selected kernel does not read stay null/identity.
    fn new(input: TensorRef<'_>, out: DevicePtr, rows: usize, vocab: usize, n: usize) -> Self {
        Self {
            input: addr(input.ptr),
            output: addr(out),
            valid: core::ptr::null_mut(),
            indices: core::ptr::null_mut(),
            temperature: core::ptr::null_mut(),
            top_k: core::ptr::null_mut(),
            top_p: core::ptr::null_mut(),
            min_p: core::ptr::null_mut(),
            seed: core::ptr::null_mut(),
            offset: core::ptr::null_mut(),
            tmp0: core::ptr::null_mut(),
            tmp1: core::ptr::null_mut(),
            temperature_value: 1.0,
            top_k_value: vocab as i32,
            top_p_value: 1.0,
            min_p_value: 0.0,
            seed_value: 0,
            offset_value: 0,
            rows: rows as u32,
            vocab: vocab as u32,
            samples: n as u32,
            joint: 0,
            deterministic: 0,
        }
    }
    fn top_k(&mut self, k: SamplingParam<'_, i32>) {
        (self.top_k, self.top_k_value) = param(k);
    }
    fn top_p(&mut self, p: SamplingParam<'_, f32>) {
        (self.top_p, self.top_p_value) = param(p);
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
    let mut p = Params::new(a.input, a.out.ptr, rows, vocab, rows);
    p.deterministic = a.deterministic as i32;
    match a.transform {
        SamplingTransform::Softmax { temperature } => {
            (p.temperature, p.temperature_value) = param(temperature)
        }
        SamplingTransform::TopKRenormProbs { top_k }
        | SamplingTransform::TopKMaskLogits { top_k } => p.top_k(top_k),
        SamplingTransform::TopPRenormProbs { top_p } => p.top_p(top_p),
    }
    run(op, &p, lc, stream)
}
pub(crate) fn sample(
    op: SamplingOp,
    a: SamplingArgs<'_>,
    rows: usize,
    vocab: usize,
    n: usize,
    lc: &LaunchCtx<'_>,
    stream: sys::CUstream,
) -> Result<()> {
    let mut p = Params::new(a.input, a.out.ptr, rows, vocab, n);
    p.valid = addr(a.valid.ptr);
    if let Some(t) = a.indices {
        p.indices = addr(t.ptr);
    }
    // Validated against the kernel's need (`check::sample`): present exactly when used.
    if let Some(t) = &a.temps.first {
        p.tmp0 = addr(t.ptr);
    }
    if let Some(t) = &a.temps.second {
        p.tmp1 = addr(t.ptr);
    }
    p.deterministic = a.deterministic as i32;
    (p.seed, p.seed_value) = param(a.rng.seed);
    (p.offset, p.offset_value) = param(a.rng.offset);
    match a.filter {
        SamplingFilter::None => {}
        SamplingFilter::TopK(k) => p.top_k(k),
        SamplingFilter::TopP(t) => p.top_p(t),
        SamplingFilter::MinP(m) => (p.min_p, p.min_p_value) = param(m),
        SamplingFilter::TopKTopP {
            top_k,
            top_p,
            order,
        } => {
            p.top_k(top_k);
            p.top_p(top_p);
            p.joint = (order == FilterApplyOrder::Joint) as i32;
        }
    }
    run(op, &p, lc, stream.cast())?;
    if op == SamplingOp::SamplingFromLogits {
        // FlashInfer's SamplingFromLogits has no status output; an unfiltered
        // draw from valid logits always succeeds, so mark every row valid.
        // SAFETY: valid is a validated Bool [n] device tensor; the memset is
        // enqueued on the same validated stream (capturable).
        crate::error::check(op.name(), unsafe {
            sys::cuMemsetD8Async(p.valid as sys::CUdeviceptr, 1, n, stream)
        })?;
    }
    Ok(())
}
