//! The `trace` hook over the real CPU backend.
//!
//! The call site is the one from `examples/end_to_end.rs`, unchanged —
//! `exec.rms_norm(out, x, w, eps)` — and the registration path is the plain one:
//! installing a hook is the only difference. What the line must carry is the op
//! name, every operand's dtype and extents, and the variant `ops/norm.rs`
//! selected, which the backend reports through its `LaunchInfo`.

use std::marker::PhantomData;
use std::sync::{Arc, Mutex, PoisonError};

use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::frontend::{Executor, Registry};
use hal_api::memory::{MemoryKind, Workspace};
use hal_api::shape::{Layout, Shape, MAX_RANK};
use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};
use hal_api::trace::{self, OpCall, OpTrace};
use hal_api_cpu::CpuPlugin;

/// Keeps every reported line, so the test can assert on names and shapes.
#[derive(Default)]
struct Recorder(Mutex<Vec<String>>);

impl OpTrace for Recorder {
    fn on_launch(&self, call: &OpCall<'_>) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(call.to_string());
    }
}

fn desc(dims: &[usize]) -> TensorDesc {
    let mut shape = Shape {
        rank: dims.len() as u8,
        dims: [0; MAX_RANK],
    };
    shape.dims[..dims.len()].copy_from_slice(dims);
    TensorDesc {
        dtype: DType::F32,
        shape,
        layout: Layout::Contiguous,
    }
}

/// One test, not several: the hook slot is process-wide, so concurrent tests
/// installing and clearing it would race.
#[test]
fn hook_reports_op_shapes_and_selected_variant() -> Result<()> {
    const ROWS: usize = 2;
    const HIDDEN: usize = 4;
    const EPS: f32 = 1e-6;

    // Own registry: registrations must not leak into other tests.
    let registry = Registry::new();
    registry.register(Arc::new(CpuPlugin));
    let backend = registry.select_best()?;
    let device = backend.devices()?[0];
    let ctx = backend.open(device)?;

    let alloc = ctx.allocator();
    let elem = size_of::<f32>();
    let in_buf = alloc.allocate(ROWS * HIDDEN * elem, 64, MemoryKind::Device)?;
    let w_buf = alloc.allocate(HIDDEN * elem, 64, MemoryKind::Device)?;
    let out_buf = alloc.allocate(ROWS * HIDDEN * elem, 64, MemoryKind::Device)?;
    // All-ones input and weight: rms is 1, so out is 1 to within eps.
    unsafe {
        for i in 0..ROWS * HIDDEN {
            *(in_buf.ptr.base as *mut f32).add(i) = 1.0;
        }
        for i in 0..HIDDEN {
            *(w_buf.ptr.base as *mut f32).add(i) = 1.0;
        }
    }

    let stream = ctx.default_stream();
    let exec = Executor {
        kernels: ctx.kernels(),
        stream: &**stream,
        workspace: Workspace {
            ptr: DevicePtr {
                base: 0,
                byte_offset: 0,
            },
            size: 0,
            lifetime: PhantomData,
        },
    };
    let input = TensorRef {
        ptr: in_buf.ptr,
        desc: desc(&[ROWS, HIDDEN]),
        device,
        lifetime: PhantomData,
    };
    let weight = TensorRef {
        ptr: w_buf.ptr,
        desc: desc(&[HIDDEN]),
        device,
        lifetime: PhantomData,
    };
    let out = || TensorMut {
        ptr: out_buf.ptr,
        desc: desc(&[ROWS, HIDDEN]),
        device,
        lifetime: PhantomData,
    };

    // The variant is whatever `ops/norm.rs` registers first for (f32, 4).
    let variant = if cfg!(target_arch = "aarch64") {
        "neon_f32x4"
    } else {
        "scalar_f32"
    };

    let recorder = Arc::new(Recorder::default());
    trace::set(recorder.clone());
    // The name reaches the caller directly, hook or no hook; the hook just
    // means it also reaches the line.
    let launched = exec.rms_norm(out(), input, weight, EPS)?;
    stream.synchronize()?;
    assert_eq!(launched.variant, Some(variant));

    assert_eq!(
        *recorder.0.lock().unwrap(),
        [format!(
            "rms_norm cpu:0 out=F32[2,4] input=F32[2,4] weight=F32[4] variant={variant}"
        )]
    );

    // Tracing changed nothing about the result.
    let device_out =
        unsafe { std::slice::from_raw_parts(out_buf.ptr.base as *const f32, ROWS * HIDDEN) };
    assert!(device_out.iter().all(|v| (v - 1.0).abs() < 1e-6));

    // A launch that fails validation is still reported, without a variant:
    // `check_operands` rejects a rank-2 weight before dispatch runs. The view
    // stays legal — same buffer, same element count, just the wrong shape.
    let bad_weight = TensorRef {
        ptr: w_buf.ptr,
        desc: desc(&[2, 2]),
        device,
        lifetime: PhantomData,
    };
    assert!(exec.rms_norm(out(), input, bad_weight, EPS).is_err());
    assert_eq!(
        recorder.0.lock().unwrap()[1],
        "rms_norm cpu:0 out=F32[2,4] input=F32[2,4] weight=F32[2,2]"
    );

    // Clearing the hook stops the reporting.
    trace::clear();
    exec.rms_norm(out(), input, weight, EPS)?;
    stream.synchronize()?;
    assert_eq!(recorder.0.lock().unwrap().len(), 2);

    unsafe {
        alloc.deallocate(in_buf)?;
        alloc.deallocate(w_buf)?;
        alloc.deallocate(out_buf)?;
    }
    Ok(())
}
