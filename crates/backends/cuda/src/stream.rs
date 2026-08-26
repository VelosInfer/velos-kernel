//! Streams and events: thin wrappers over cudarc's `CudaStream` / `CudaEvent`.
//!
//! Unlike allocations, streams *are* owned handles, so wrapping cudarc's RAII
//! types (kept alive by `Arc`) is the right fit here — the engine holds
//! `Arc<dyn Stream>` and the underlying `CUstream` is destroyed when the last
//! clone drops.
//!
//! NOTE (plan's verification caveat): a few calls reach for cudarc's raw
//! `sys`/accessor surface (`cu_stream`, `cuStreamQuery`, `cuLaunchHostFunc`)
//! whose exact names track cudarc releases; adjust if one drifted.

use std::any::Any;
use std::ffi::c_void;
use std::time::{Duration, Instant};

use cudarc::driver::{CudaEvent, CudaStream, DriverError, sys};
use hal_api::device::DeviceId;
use hal_api::error::{KernelError, Result};
use hal_api::stream::{Event, Stream, StreamPriority};

use crate::BACKEND_NAME;
use crate::error::map_driver;

/// Polling gap while waiting on a deadline in [`Stream::synchronize_timeout`].
const POLL_INTERVAL: Duration = Duration::from_micros(200);

// ── event ──────────────────────────────────────────────────────────────────

pub(crate) struct CudaEventHandle {
    device: DeviceId,
    event: CudaEvent,
}

impl Event for CudaEventHandle {
    fn device(&self) -> DeviceId {
        self.device
    }

    fn synchronize(&self) -> Result<()> {
        self.event.synchronize().map_err(|e| map_driver("event.synchronize", e))
    }

    fn is_complete(&self) -> Result<bool> {
        // Non-blocking query: SUCCESS = reached, NOT_READY = pending.
        match unsafe { sys::cuEventQuery(self.event.cu_event()) } {
            sys::CUresult::CUDA_SUCCESS => Ok(true),
            sys::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
            e => Err(map_driver("event.is_complete", DriverError(e))),
        }
    }

    fn elapsed_since(&self, start: &dyn Event) -> Result<Duration> {
        let start = start
            .as_any()
            .downcast_ref::<CudaEventHandle>()
            .ok_or(KernelError::ForeignHandle {
                op: "event.elapsed_since",
                backend: BACKEND_NAME,
            })?;
        // cudarc reports device time in milliseconds between two events.
        let millis = start
            .event
            .elapsed_ms(&self.event)
            .map_err(|e| map_driver("event.elapsed_since", e))?;
        Ok(Duration::from_secs_f64(millis as f64 / 1_000.0))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

// ── stream ─────────────────────────────────────────────────────────────────

pub(crate) struct CudaStreamHandle {
    device: DeviceId,
    priority: StreamPriority,
    stream: std::sync::Arc<CudaStream>,
}

impl CudaStreamHandle {
    pub(crate) fn new(
        device: DeviceId,
        priority: StreamPriority,
        stream: std::sync::Arc<CudaStream>,
    ) -> Self {
        Self { device, priority, stream }
    }

    fn raw(&self) -> sys::CUstream {
        self.stream.cu_stream()
    }
}

impl Stream for CudaStreamHandle {
    fn device(&self) -> DeviceId {
        self.device
    }

    fn priority(&self) -> StreamPriority {
        self.priority
    }

    fn synchronize(&self) -> Result<()> {
        self.stream.synchronize().map_err(|e| map_driver("stream.synchronize", e))
    }

    fn synchronize_timeout(&self, timeout: Duration) -> Result<()> {
        // cudarc has no timed wait, so poll the stream and give up at the
        // deadline — this is what lets a serving loop detect a hung device.
        let deadline = Instant::now() + timeout;
        loop {
            if self.is_complete()? {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(KernelError::Timeout {
                    op: "stream.synchronize_timeout",
                    millis: timeout.as_millis() as u64,
                });
            }
            std::thread::sleep(POLL_INTERVAL);
        }
    }

    fn is_complete(&self) -> Result<bool> {
        match unsafe { sys::cuStreamQuery(self.raw()) } {
            sys::CUresult::CUDA_SUCCESS => Ok(true),
            sys::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
            e => Err(map_driver("stream.is_complete", DriverError(e))),
        }
    }

    fn record_event(&self) -> Result<Box<dyn Event>> {
        let event = self
            .stream
            .record_event(None)
            .map_err(|e| map_driver("stream.record_event", e))?;
        Ok(Box::new(CudaEventHandle { device: self.device, event }))
    }

    fn wait_event(&self, event: &dyn Event) -> Result<()> {
        let handle = event
            .as_any()
            .downcast_ref::<CudaEventHandle>()
            .ok_or(KernelError::ForeignHandle {
                op: "stream.wait_event",
                backend: BACKEND_NAME,
            })?;
        self.stream
            .wait(&handle.event)
            .map_err(|e| map_driver("stream.wait_event", e))
    }

    fn enqueue_host_callback(&self, callback: Box<dyn FnOnce() + Send + 'static>) -> Result<()> {
        // Double-box so the fat trait-object pointer fits behind one thin
        // `*mut c_void`, then let the driver call the trampoline once
        // preceding work completes.
        let boxed: Box<Box<dyn FnOnce() + Send + 'static>> = Box::new(callback);
        let user_data = Box::into_raw(boxed) as *mut c_void;

        unsafe extern "C" fn trampoline(data: *mut c_void) {
            // SAFETY: `data` is exactly the pointer we handed to
            // cuLaunchHostFunc; the driver invokes this once.
            let cb = unsafe { Box::from_raw(data as *mut Box<dyn FnOnce() + Send + 'static>) };
            cb();
        }

        let status = unsafe { sys::cuLaunchHostFunc(self.raw(), Some(trampoline), user_data) };
        if status != sys::CUresult::CUDA_SUCCESS {
            // Enqueue failed, so the trampoline will never run: reclaim the box
            // here to avoid leaking the closure.
            drop(unsafe { Box::from_raw(user_data as *mut Box<dyn FnOnce() + Send + 'static>) });
            return Err(map_driver("stream.enqueue_host_callback", DriverError(status)));
        }
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
