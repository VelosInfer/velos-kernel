//! Streams and events, both owned as raw driver handles.
//!
//! cudarc's `CudaStream` / `CudaEvent` are deliberately **not** used: its
//! `new_stream()` takes no priority argument and `cuGreenCtxStreamCreate`
//! (`green.rs`) hands back a bare `CUstream` cudarc cannot adopt, so no single
//! cudarc type could cover the whole surface. Keeping two representations meant
//! an event's internals depended on which stream recorded it; one raw
//! representation is simpler and RAII is ours to provide (`Drop` below).
//!
//! NOTE (plan's verification caveat): most of this reaches for cudarc's raw
//! `sys::` surface (`cuStream*`, `cuEvent*`, `cuLaunchHostFunc`,
//! `cuCtxGetStreamPriorityRange`) whose exact names track cudarc releases;
//! adjust if one drifted.

use std::any::Any;
use std::ffi::{c_int, c_uint, c_void};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use cudarc::driver::{DriverError, result, sys};
use hal_api::device::DeviceId;
use hal_api::error::{KernelError, Result};
use hal_api::stream::{Event, Stream, StreamContext, StreamPriority};
use hal_api::tensor::DevicePtr;

use crate::BACKEND_NAME;
use crate::error::{check, map_driver};

/// Absolute address behind a [`DevicePtr`]. Valid because this backend stores
/// raw addresses in `base` (`alloc.rs`), for both device and pinned-host
/// allocations.
fn addr(p: DevicePtr) -> u64 {
    p.base + p.byte_offset as u64
}

/// Recovers this backend's raw stream from a launch context for native kernel
/// launchers that take a bare `CUstream`.
#[cfg(feature = "velos_kernels")]
pub(crate) fn raw_stream(
    op: &'static str,
    lc: &hal_api::stream::LaunchCtx<'_>,
) -> Result<sys::CUstream> {
    lc.stream
        .as_any()
        .downcast_ref::<CudaStreamHandle>()
        .map(CudaStreamHandle::raw)
        .ok_or(KernelError::ForeignHandle {
            op,
            backend: BACKEND_NAME,
        })
}

/// Polling gap while waiting on a deadline in [`Stream::synchronize_timeout`].
const POLL_INTERVAL: Duration = Duration::from_micros(200);

/// `CU_STREAM_NON_BLOCKING` from `cuda.h`.
///
/// Every stream this backend creates is non-blocking: the alternative
/// (`CU_STREAM_DEFAULT`) makes streams implicitly synchronise with the legacy
/// default stream, which would quietly contradict the interface's promise that
/// work on different streams is unordered unless linked with an event.
/// `cuGreenCtxStreamCreate` requires this flag anyway.
pub(crate) const STREAM_NON_BLOCKING: c_uint = 0x1;

/// The device's stream-priority window, queried once per context.
///
/// CUDA orders priorities **numerically ascending = lower priority**, and the
/// legal range is device-specific, so the interface's three levels have to be
/// mapped onto whatever this host reports rather than onto fixed constants.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PriorityRange {
    least: c_int,
    greatest: c_int,
}

impl PriorityRange {
    /// Queries the calling thread's current context. Bind before calling.
    pub(crate) fn query(op: &'static str) -> Result<Self> {
        let mut least: c_int = 0;
        let mut greatest: c_int = 0;
        check(op, unsafe {
            sys::cuCtxGetStreamPriorityRange(&mut least, &mut greatest)
        })?;
        Ok(Self { least, greatest })
    }

    /// The driver-side value for one of the interface's three levels.
    pub(crate) fn value(self, priority: StreamPriority) -> c_int {
        match priority {
            StreamPriority::Low => self.least,
            // 0 is the driver's documented default and always inside the range,
            // whatever the endpoints turn out to be.
            StreamPriority::Normal => 0,
            StreamPriority::High => self.greatest,
        }
    }
}

// ── shared plumbing ────────────────────────────────────────────────────────
//
// Both stream flavours below need these; the raw-pointer versions are the only
// ones that work for a green-context stream, so they are the shared ones.

/// The driver has no timed wait, so poll and give up at the deadline — this is
/// what lets a serving loop detect a hung device.
fn poll_until(
    op: &'static str,
    timeout: Duration,
    mut done: impl FnMut() -> Result<bool>,
) -> Result<()> {
    let deadline = Instant::now() + timeout;
    loop {
        if done()? {
            return Ok(());
        }
        if Instant::now() >= deadline {
            return Err(KernelError::Timeout {
                op,
                millis: timeout.as_millis() as u64,
            });
        }
        std::thread::sleep(POLL_INTERVAL);
    }
}

/// Non-blocking completion query: SUCCESS = drained, NOT_READY = work pending.
fn stream_is_complete(op: &'static str, raw: sys::CUstream) -> Result<bool> {
    match unsafe { sys::cuStreamQuery(raw) } {
        sys::CUresult::CUDA_SUCCESS => Ok(true),
        sys::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
        e => Err(map_driver(op, DriverError(e))),
    }
}

fn enqueue_host_callback_on(
    op: &'static str,
    raw: sys::CUstream,
    callback: Box<dyn FnOnce() + Send + 'static>,
) -> Result<()> {
    // Double-box so the fat trait-object pointer fits behind one thin
    // `*mut c_void`, then let the driver call the trampoline once preceding
    // work completes.
    let boxed: Box<Box<dyn FnOnce() + Send + 'static>> = Box::new(callback);
    let user_data = Box::into_raw(boxed) as *mut c_void;

    unsafe extern "C" fn trampoline(data: *mut c_void) {
        // SAFETY: `data` is exactly the pointer we handed to cuLaunchHostFunc;
        // the driver invokes this once.
        let cb = unsafe { Box::from_raw(data as *mut Box<dyn FnOnce() + Send + 'static>) };
        cb();
    }

    let status = unsafe { sys::cuLaunchHostFunc(raw, Some(trampoline), user_data) };
    if status != sys::CUresult::CUDA_SUCCESS {
        // Enqueue failed, so the trampoline will never run: reclaim the box here
        // to avoid leaking the closure.
        drop(unsafe { Box::from_raw(user_data as *mut Box<dyn FnOnce() + Send + 'static>) });
        return Err(map_driver(op, DriverError(status)));
    }
    Ok(())
}

// ── event ──────────────────────────────────────────────────────────────────

/// An owned `CUevent`.
///
/// Created by hand rather than through cudarc's `CudaEvent`, because the streams
/// that record events are themselves raw handles ([`CudaRawStream`]) and cudarc
/// offers no way to record into one.
pub(crate) struct CudaEventHandle {
    device: DeviceId,
    event: sys::CUevent,
}

impl Drop for CudaEventHandle {
    fn drop(&mut self) {
        // Nothing useful to do with a failure while tearing down.
        let _ = unsafe { sys::cuEventDestroy_v2(self.event) };
    }
}

// SAFETY: a `CUevent` is an opaque driver handle, valid from any thread — the
// same assertion cudarc makes for its own `CudaEvent`. Without this the raw
// pointer would make the handle `!Send`.
unsafe impl Send for CudaEventHandle {}
unsafe impl Sync for CudaEventHandle {}

impl Event for CudaEventHandle {
    fn device(&self) -> DeviceId {
        self.device
    }

    fn synchronize(&self) -> Result<()> {
        check("event.synchronize", unsafe {
            sys::cuEventSynchronize(self.event)
        })
    }

    fn is_complete(&self) -> Result<bool> {
        // Non-blocking query: SUCCESS = reached, NOT_READY = pending.
        match unsafe { sys::cuEventQuery(self.event) } {
            sys::CUresult::CUDA_SUCCESS => Ok(true),
            sys::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
            e => Err(map_driver("event.is_complete", DriverError(e))),
        }
    }

    fn elapsed_since(&self, start: &dyn Event) -> Result<Duration> {
        const OP: &str = "event.elapsed_since";
        let start =
            start
                .as_any()
                .downcast_ref::<CudaEventHandle>()
                .ok_or(KernelError::ForeignHandle {
                    op: OP,
                    backend: BACKEND_NAME,
                })?;
        // The driver reports device time in milliseconds between two events.
        let mut millis: f32 = 0.0;
        check(OP, unsafe {
            sys::cuEventElapsedTime(&mut millis, start.event, self.event)
        })?;
        Ok(Duration::from_secs_f64(millis as f64 / 1_000.0))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

// ── stream ─────────────────────────────────────────────────────────────────

/// An owned `CUstream`.
///
/// Every stream in this backend is one of these, the context's default stream
/// included: cudarc's `new_stream()` takes no priority argument and
/// `cuGreenCtxStreamCreate` (`green.rs`) hands back a bare `CUstream` cudarc
/// cannot adopt, so there was never a case where cudarc's `CudaStream` could
/// cover the whole surface. One representation is worth more than two.
pub(crate) struct CudaStreamHandle {
    device: DeviceId,
    priority: StreamPriority,
    raw: sys::CUstream,
    max_pitch: OnceLock<std::result::Result<i32, DriverError>>,
    /// Keeps whatever the stream was carved out of alive: the primary context
    /// for a whole-device stream, the green context for a partitioned one —
    /// destroying either while its streams still exist is undefined. Opaque on
    /// purpose, so this file needs to know about neither.
    _owner: std::sync::Arc<dyn Any + Send + Sync>,
}

// SAFETY: a `CUstream` is an opaque driver handle valid from any thread; the
// driver serialises concurrent submissions itself. This mirrors what cudarc
// asserts for its own `CudaStream`.
unsafe impl Send for CudaStreamHandle {}
unsafe impl Sync for CudaStreamHandle {}

impl CudaStreamHandle {
    pub(crate) fn new(
        device: DeviceId,
        priority: StreamPriority,
        raw: sys::CUstream,
        owner: std::sync::Arc<dyn Any + Send + Sync>,
    ) -> Self {
        Self {
            device,
            priority,
            raw,
            max_pitch: OnceLock::new(),
            _owner: owner,
        }
    }

    /// The underlying `CUstream`, for handing to a vendor library (e.g. the
    /// FlashInfer, DeepGEMM or NCCL FFI) or our own kernels (velos_kernels) that
    /// take a raw stream. Valid for as long as `self` is.
    #[cfg_attr(
        not(feature = "cuda"),
        expect(dead_code, reason = "consumed by raw_stream (gemm/FFI launch sites) only under the `cuda` feature")
    )]
    pub(crate) fn raw(&self) -> sys::CUstream {
        self.raw
    }

    pub(crate) fn green(&self) -> Option<&crate::green::GreenCtx> {
        self._owner.downcast_ref::<crate::green::GreenCtx>()
    }

    /// A graph may outlive the stream that recorded its nodes.
    pub(crate) fn green_owner(&self) -> Option<std::sync::Arc<crate::green::GreenCtx>> {
        self._owner.clone().downcast::<crate::green::GreenCtx>().ok()
    }

    /// Whether the stream is in capture mode (including a capture the driver has
    /// invalidated, which still has to be ended).
    pub(crate) fn is_capturing(&self, op: &'static str) -> Result<bool> {
        let mut status = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        check(op, unsafe { sys::cuStreamIsCapturing(self.raw, &mut status) })?;
        Ok(status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
    }

    /// Creates a stream on the calling thread's current context with `priority`
    /// honoured. Bind before calling.
    ///
    /// The whole-device path; green-context streams come from
    /// `cuGreenCtxStreamCreate` in `green.rs` instead.
    pub(crate) fn create(
        op: &'static str,
        device: DeviceId,
        priority: StreamPriority,
        range: PriorityRange,
        owner: std::sync::Arc<dyn Any + Send + Sync>,
    ) -> Result<std::sync::Arc<dyn Stream>> {
        let mut raw: sys::CUstream = std::ptr::null_mut();
        check(op, unsafe {
            sys::cuStreamCreateWithPriority(&mut raw, STREAM_NON_BLOCKING, range.value(priority))
        })?;
        Ok(std::sync::Arc::new(Self::new(device, priority, raw, owner)))
    }
}

impl Drop for CudaStreamHandle {
    fn drop(&mut self) {
        // Runs before `_owner` is released, which is the order the driver needs:
        // streams first, then the context they belong to.
        let _ = unsafe { sys::cuStreamDestroy_v2(self.raw) };
    }
}

impl Stream for CudaStreamHandle {
    fn enter_context(&self) -> Result<Option<Box<dyn StreamContext + '_>>> {
        const OP: &str = "stream.enter_context";
        if let Some(green) = self.green() {
            return Ok(Some(Box::new(green.enter(OP)?)));
        }
        self._owner.downcast_ref::<cudarc::driver::CudaContext>().map(|primary| {
            let binding = crate::green::enter_context(OP, primary.cu_ctx())?;
            Ok(Box::new(binding) as Box<dyn StreamContext>)
        }).transpose()
    }
    fn device(&self) -> DeviceId {
        self.device
    }

    fn priority(&self) -> StreamPriority {
        self.priority
    }

    fn synchronize(&self) -> Result<()> {
        check("stream.synchronize", unsafe {
            sys::cuStreamSynchronize(self.raw)
        })
    }

    fn synchronize_timeout(&self, timeout: Duration) -> Result<()> {
        poll_until("stream.synchronize_timeout", timeout, || self.is_complete())
    }

    fn is_complete(&self) -> Result<bool> {
        stream_is_complete("stream.is_complete", self.raw)
    }

    fn record_event(&self) -> Result<Box<dyn Event>> {
        const OP: &str = "stream.record_event";
        let mut event: sys::CUevent = std::ptr::null_mut();
        // Default flags: whether a wait spins or blocks is the engine's choice to
        // make through `synchronize_timeout`, not ours to bake in here.
        check(OP, unsafe { sys::cuEventCreate(&mut event, 0) })?;
        let handle = CudaEventHandle {
            device: self.device,
            event,
        };
        // `handle` owns the event from here, so an enqueue failure below destroys
        // it on drop rather than leaking.
        check(OP, unsafe { sys::cuEventRecord(event, self.raw) })?;
        Ok(Box::new(handle))
    }

    fn wait_event(&self, event: &dyn Event) -> Result<()> {
        const OP: &str = "stream.wait_event";
        let handle =
            event
                .as_any()
                .downcast_ref::<CudaEventHandle>()
                .ok_or(KernelError::ForeignHandle {
                    op: OP,
                    backend: BACKEND_NAME,
                })?;
        check(OP, unsafe {
            sys::cuStreamWaitEvent(self.raw, handle.event, 0)
        })
    }

    fn enqueue_host_callback(&self, callback: Box<dyn FnOnce() + Send + 'static>) -> Result<()> {
        const OP: &str = "stream.enqueue_host_callback";
        // The driver would capture this as a host node and run it on every graph
        // replay, but the callback is `FnOnce` and is freed after its first run.
        if self.is_capturing(OP)? {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: "cannot enqueue a host callback while the stream is capturing a graph"
                    .into(),
            });
        }
        enqueue_host_callback_on(OP, self.raw, callback)
    }

    fn copy_h2d(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()> {
        // CUDA is pointer-addressable, so `base + byte_offset` is the absolute
        // address of each endpoint (`alloc.rs`). A zero-length copy is a no-op
        // the driver rejects, so skip the enqueue.
        if len == 0 {
            return Ok(());
        }
        check("stream.copy_h2d", unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                addr(dst),
                addr(src) as *const c_void,
                len,
                self.raw,
            )
        })
    }

    fn copy_d2h(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        check("stream.copy_d2h", unsafe {
            sys::cuMemcpyDtoHAsync_v2(
                addr(dst) as *mut c_void,
                addr(src),
                len,
                self.raw,
            )
        })
    }

    fn copy_d2d(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        check("stream.copy_d2d", unsafe {
            sys::cuMemcpyDtoDAsync_v2(addr(dst), addr(src), len, self.raw)
        })
    }

    fn memset_d8(&self, dst: DevicePtr, value: u8, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        check("stream.memset_d8", unsafe {
            sys::cuMemsetD8Async(addr(dst), value, len, self.raw)
        })
    }

    fn memset_d8_2d(&self, dst: DevicePtr, pitch: usize, value: u8, width: usize, height: usize) -> Result<()> {
        const OP: &str = "stream.memset_d8_2d";
        if width == 0 || height == 0 {
            return Ok(());
        }
        if width > pitch {
            return Err(KernelError::InvalidArgument { op: OP, detail: "width exceeds pitch".into() });
        }
        let max_pitch = (*self.max_pitch.get_or_init(|| {
            let dev = result::device::get(self.device.index as i32)?;
            unsafe { result::device::get_attribute(dev, sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_PITCH) }
        })).map_err(|e| map_driver(OP, e))?;
        // A large VMM reservation can space adjacent layers farther apart
        // than the device supports for a single pitched operation.
        if pitch > max_pitch as usize {
            for row in 0..height {
                let target = DevicePtr { byte_offset: dst.byte_offset + row * pitch, ..dst };
                self.memset_d8(target, value, width)?;
            }
            return Ok(());
        }
        check(OP, unsafe {
            sys::cuMemsetD2D8Async(addr(dst), pitch, value, width, height, self.raw)
        })
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
