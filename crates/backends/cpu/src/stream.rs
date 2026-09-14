//! Inline-completion stream: enqueue equals run.
//!
//! Because every operation in this backend executes on the calling thread
//! before its entry point returns, "the stream" never holds pending work.
//! All waits succeed immediately and every completion query answers `true`.

use std::any::Any;
use std::time::Duration;

use hal_api::device::DeviceId;
use hal_api::error::{KernelError, Result};
use hal_api::stream::{Event, Stream, StreamPriority};
use hal_api::tensor::DevicePtr;

use crate::BACKEND_NAME;

pub(crate) struct CpuEvent {
    device: DeviceId,
}

impl Event for CpuEvent {
    fn device(&self) -> DeviceId {
        self.device
    }
    fn synchronize(&self) -> Result<()> {
        Ok(())
    }
    fn is_complete(&self) -> Result<bool> {
        Ok(true)
    }
    fn elapsed_since(&self, _start: &dyn Event) -> Result<Duration> {
        Err(KernelError::Unsupported {
            op: "event.elapsed_since",
            backend: BACKEND_NAME,
        })
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub(crate) struct CpuStream {
    device: DeviceId,
    priority: StreamPriority,
}

impl CpuStream {
    pub(crate) fn new(device: DeviceId, priority: StreamPriority) -> Self {
        Self { device, priority }
    }
}

impl Stream for CpuStream {
    fn device(&self) -> DeviceId {
        self.device
    }
    fn priority(&self) -> StreamPriority {
        self.priority
    }
    fn synchronize(&self) -> Result<()> {
        Ok(())
    }
    fn synchronize_timeout(&self, _timeout: Duration) -> Result<()> {
        Ok(())
    }
    fn is_complete(&self) -> Result<bool> {
        Ok(true)
    }
    fn record_event(&self) -> Result<Box<dyn Event>> {
        Ok(Box::new(CpuEvent {
            device: self.device,
        }))
    }
    fn wait_event(&self, event: &dyn Event) -> Result<()> {
        if event.as_any().is::<CpuEvent>() {
            Ok(())
        } else {
            Err(KernelError::ForeignHandle {
                op: "stream.wait_event",
                backend: BACKEND_NAME,
            })
        }
    }
    fn enqueue_host_callback(&self, callback: Box<dyn FnOnce() + Send + 'static>) -> Result<()> {
        callback(); // inline semantics: all preceding work already completed
        Ok(())
    }
    fn copy_h2d(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()> {
        copy(dst, src, len)
    }
    fn copy_d2h(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()> {
        copy(dst, src, len)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Both "device" and "host" memory are ordinary heap here (`alloc.rs` stores
/// the virtual address in `DevicePtr::base`), so either copy direction is a
/// plain, immediate `memcpy` — matching this backend's inline-completion model.
fn copy(dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    // SAFETY: the `Stream` copy contract requires each endpoint to address at
    // least `len` bytes of non-overlapping memory; on this backend both are
    // host pointers, so a byte-wise copy is exactly the CUDA memcpy's analogue.
    unsafe {
        std::ptr::copy_nonoverlapping(
            (src.base + src.byte_offset as u64) as *const u8,
            (dst.base + dst.byte_offset as u64) as *mut u8,
            len,
        );
    }
    Ok(())
}
