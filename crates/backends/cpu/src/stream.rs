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
    fn as_any(&self) -> &dyn Any {
        self
    }
}
