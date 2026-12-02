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
    fn copy_d2d(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()> {
        copy(dst, src, len)
    }
    fn memset_d8(&self, dst: DevicePtr, value: u8, len: usize) -> Result<()> {
        if len != 0 {
            // SAFETY: the caller supplies a writable range in CPU device memory.
            unsafe { std::ptr::write_bytes((dst.base + dst.byte_offset as u64) as *mut u8, value, len) };
        }
        Ok(())
    }
    fn memset_d8_2d(&self, dst: DevicePtr, pitch: usize, value: u8, width: usize, height: usize) -> Result<()> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        if width > pitch {
            return Err(KernelError::InvalidArgument {
                op: "stream.memset_d8_2d", detail: "width exceeds pitch".into(),
            });
        }
        for row in 0..height {
            let mut target = dst;
            target.byte_offset += row * pitch;
            self.memset_d8(target, value, width)?;
        }
        Ok(())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Both "device" and "host" memory are ordinary heap here (`alloc.rs` stores
/// the virtual address in `DevicePtr::base`), so every copy direction —
/// host→device, device→host and device→device — is a plain, immediate
/// `memcpy`, matching this backend's inline-completion model.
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

#[cfg(test)]
mod tests {
    use hal_api::device::{DeviceId, DeviceKind};
    use hal_api::memory::{DeviceAllocator, MemoryKind};

    use super::*;
    use crate::alloc::CpuAllocator;

    fn dev() -> DeviceId {
        DeviceId { kind: DeviceKind::Cpu, index: 0 }
    }

    /// `copy_d2d` moves exactly `len` bytes between two device allocations
    /// at arbitrary byte offsets, and leaves the bytes around the window
    /// untouched — the property a KV snapshot copy relies on.
    #[test]
    fn copy_d2d_moves_exactly_the_window() {
        let alloc = CpuAllocator::new(dev());
        let stream = CpuStream::new(dev(), StreamPriority::Normal);
        let src = alloc.allocate(64, 64, MemoryKind::Device).unwrap();
        let dst = alloc.allocate(64, 64, MemoryKind::Device).unwrap();

        // CPU "device" memory is plain heap, so the test can fill and read it
        // through the raw pointer (the contract in `alloc.rs`).
        let (sp, dp) = (src.ptr.base as *mut u8, dst.ptr.base as *mut u8);
        unsafe {
            for i in 0..64 {
                sp.add(i).write(i as u8);
                dp.add(i).write(0xEE);
            }
        }

        // Copy src[8..24) into dst[32..48) via byte_offset-addressed endpoints.
        let at = |a: &hal_api::memory::Allocation, off: usize| DevicePtr {
            base: a.ptr.base,
            byte_offset: off,
        };
        stream.copy_d2d(at(&dst, 32), at(&src, 8), 16).unwrap();

        for i in 0..64usize {
            let got = unsafe { dp.add(i).read() };
            let want = if (32..48).contains(&i) { (i - 32 + 8) as u8 } else { 0xEE };
            assert_eq!(got, want, "byte {i}");
        }

        // A zero-length copy is a harmless no-op.
        stream.copy_d2d(at(&dst, 0), at(&src, 0), 0).unwrap();

        unsafe {
            alloc.deallocate(src).unwrap();
            alloc.deallocate(dst).unwrap();
        }
    }
}
