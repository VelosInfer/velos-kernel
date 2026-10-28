//! Inline-completion stream: enqueue equals run — except while capturing.
//!
//! Because every operation in this backend executes on the calling thread
//! before its entry point returns, "the stream" never holds pending work.
//! All waits succeed immediately and every completion query answers `true`.
//!
//! While a [`CpuGraphCapture`](crate::graph::CpuGraphCapture) is recording the
//! stream, work is appended to the stream's recording instead of run (see
//! [`submit`]), and the calls a capture cannot hold — waits, completion queries,
//! host callbacks — are rejected with
//! [`KernelError::CaptureViolation`], matching what the CUDA backend reports.
//! Capture is per stream: work on another stream is never pulled into it, so
//! cross-stream capture (fork/join) is not supported here.

use std::any::Any;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use hal_api::device::DeviceId;
use hal_api::error::{KernelError, Result};
use hal_api::stream::{CaptureStatus, Event, LaunchCtx, Stream, StreamPriority};
use hal_api::tensor::DevicePtr;

use crate::BACKEND_NAME;

/// One recorded unit of work. `Fn`, not `FnOnce`, because a graph replays it
/// every launch; it captures raw addresses and plain values only, never a
/// borrow (see [`submit`]).
pub(crate) type Node = Arc<dyn Fn() + Send + Sync>;

/// Runs `work` on the stream `lc` names, or records it if that stream is
/// capturing. Every op's launch goes through here.
///
/// `work` must own everything it touches — raw addresses (`DevicePtr`, host
/// slices as pointer + length) and plain values — since a recorded node
/// outlives the call that built it. Re-reading those addresses on each replay
/// is exactly the contract of
/// [`ExecutableGraph::launch`](hal_api::stream::ExecutableGraph::launch).
///
/// A stream that is not this backend's runs `work` inline, as every op here did
/// before capture existed.
pub(crate) fn submit(lc: &LaunchCtx<'_>, work: impl Fn() + Send + Sync + 'static) {
    match lc.stream.as_any().downcast_ref::<CpuStream>() {
        Some(stream) => stream.submit(work),
        None => work(),
    }
}

/// Rejects an op this backend cannot record if `lc`'s stream is capturing.
pub(crate) fn reject_in_capture(
    lc: &LaunchCtx<'_>,
    op: &'static str,
    reason: &'static str,
) -> Result<()> {
    match lc.stream.as_any().downcast_ref::<CpuStream>() {
        Some(stream) => stream.reject_in_capture(op, reason),
        None => Ok(()),
    }
}

pub(crate) struct CpuEvent {
    device: DeviceId,
    /// Recorded inside a capture: a marker in the graph, not a point in time,
    /// so it cannot be waited on or timed.
    captured: bool,
}

impl CpuEvent {
    fn reject_if_captured(&self, op: &'static str) -> Result<()> {
        if self.captured {
            return Err(KernelError::CaptureViolation {
                op,
                reason: "the event was recorded inside a capture",
            });
        }
        Ok(())
    }
}

impl Event for CpuEvent {
    fn device(&self) -> DeviceId {
        self.device
    }
    fn synchronize(&self) -> Result<()> {
        self.reject_if_captured("event.synchronize")
    }
    fn is_complete(&self) -> Result<bool> {
        self.reject_if_captured("event.is_complete").map(|()| true)
    }
    fn elapsed_since(&self, _start: &dyn Event) -> Result<Duration> {
        self.reject_if_captured("event.elapsed_since")?;
        Err(KernelError::Unsupported {
            op: "event.elapsed_since",
            backend: BACKEND_NAME,
        })
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Whether a stream is recording, and what it has recorded so far.
enum CaptureState {
    Idle,
    Recording(Vec<Node>),
}

pub(crate) struct CpuStream {
    device: DeviceId,
    priority: StreamPriority,
    capture: Mutex<CaptureState>,
}

impl CpuStream {
    pub(crate) fn new(device: DeviceId, priority: StreamPriority) -> Self {
        Self { device, priority, capture: Mutex::new(CaptureState::Idle) }
    }

    /// The capture state. A poisoned lock only means some thread panicked
    /// while holding it; the state itself is always consistent, so carry on.
    fn state(&self) -> MutexGuard<'_, CaptureState> {
        self.capture.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn is_capturing(&self) -> bool {
        matches!(*self.state(), CaptureState::Recording(_))
    }

    /// See the free function [`submit`].
    pub(crate) fn submit(&self, work: impl Fn() + Send + Sync + 'static) {
        {
            let mut state = self.state();
            if let CaptureState::Recording(nodes) = &mut *state {
                nodes.push(Arc::new(work));
                return;
            }
        }
        // Run outside the lock, so work that blocks or touches this stream
        // again cannot deadlock on it.
        work();
    }

    fn reject_in_capture(&self, op: &'static str, reason: &'static str) -> Result<()> {
        if self.is_capturing() {
            return Err(KernelError::CaptureViolation { op, reason });
        }
        Ok(())
    }

    /// Starts recording. Captures do not nest.
    pub(crate) fn begin_capture(&self) -> Result<()> {
        let mut state = self.state();
        if let CaptureState::Recording(_) = *state {
            return Err(KernelError::CaptureViolation {
                op: "begin_capture",
                reason: "the stream is already capturing; captures do not nest",
            });
        }
        *state = CaptureState::Recording(Vec::new());
        Ok(())
    }

    /// Stops recording and hands back what was recorded.
    pub(crate) fn end_capture(&self, op: &'static str) -> Result<Vec<Node>> {
        match std::mem::replace(&mut *self.state(), CaptureState::Idle) {
            CaptureState::Recording(nodes) => Ok(nodes),
            CaptureState::Idle => Err(KernelError::InvalidArgument {
                op,
                detail: "the stream is not capturing".into(),
            }),
        }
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
        self.reject_in_capture("stream.synchronize", "a capturing stream cannot be waited on")
    }
    fn synchronize_timeout(&self, _timeout: Duration) -> Result<()> {
        self.reject_in_capture(
            "stream.synchronize_timeout",
            "a capturing stream cannot be waited on",
        )
    }
    fn is_complete(&self) -> Result<bool> {
        self.reject_in_capture("stream.is_complete", "a capturing stream cannot be queried")
            .map(|()| true)
    }
    fn record_event(&self) -> Result<Box<dyn Event>> {
        Ok(Box::new(CpuEvent {
            device: self.device,
            captured: self.is_capturing(),
        }))
    }
    fn wait_event(&self, event: &dyn Event) -> Result<()> {
        let Some(event) = event.as_any().downcast_ref::<CpuEvent>() else {
            return Err(KernelError::ForeignHandle {
                op: "stream.wait_event",
                backend: BACKEND_NAME,
            });
        };
        // Waiting on a captured event from outside the capture would fork that
        // capture onto this stream — cross-stream capture, which this backend
        // does not do.
        if event.captured && !self.is_capturing() {
            return Err(KernelError::CaptureViolation {
                op: "stream.wait_event",
                reason: "cross-stream capture is not supported on the CPU backend",
            });
        }
        Ok(())
    }
    fn enqueue_host_callback(&self, callback: Box<dyn FnOnce() + Send + 'static>) -> Result<()> {
        // A `FnOnce` cannot be replayed, so it cannot be recorded.
        self.reject_in_capture(
            "stream.enqueue_host_callback",
            "a one-shot host callback cannot be replayed",
        )?;
        callback(); // inline semantics: all preceding work already completed
        Ok(())
    }
    fn copy_h2d(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()> {
        self.submit(move || copy(dst, src, len));
        Ok(())
    }
    fn copy_d2h(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()> {
        self.submit(move || copy(dst, src, len));
        Ok(())
    }
    fn copy_d2d(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()> {
        self.submit(move || copy(dst, src, len));
        Ok(())
    }
    fn capture_status(&self) -> Result<CaptureStatus> {
        // Nothing here ever invalidates a capture: an illegal call is rejected
        // before it is recorded, leaving the capture intact.
        Ok(if self.is_capturing() { CaptureStatus::Active } else { CaptureStatus::Idle })
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Both "device" and "host" memory are ordinary heap here (`alloc.rs` stores
/// the virtual address in `DevicePtr::base`), so every copy direction —
/// host→device, device→host and device→device — is a plain, immediate
/// `memcpy`, matching this backend's inline-completion model.
fn copy(dst: DevicePtr, src: DevicePtr, len: usize) {
    if len == 0 {
        return;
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
