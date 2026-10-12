//! Per-recording static bump layout, without physical allocation or device access.

use crate::error::{Error, ErrorKind, Result};
use crate::memory::ByteRange;

const CREATE: &str = "graph.memory_planner.create";
const ALLOC: &str = "graph.memory_planner.alloc";

/// Independent cold-path layout planner for one graph recording.
///
/// Each recording creates a new planner over the same pool bounds. Returned
/// ranges may overlap ranges from other recordings; they must not execute
/// concurrently. Within one planner, successful allocations never overlap and
/// never reuse storage. used includes alignment padding and equals this layout's
/// peak capacity requirement. No reset/free operation or physical allocator exists.
///
/// This helper does not own a Region, tag slices, coordinate the pool, or change
/// recording state. RecordingBackend resolves ranges to pool subslices and
/// invalidates its recording on any allocation error. Failed requests leave the
/// planner unchanged, allowing isolated layout/profiling callers to inspect it.
///
/// ```
/// use velos_runtime::graph::GraphMemoryPlanner;
/// let mut layout = GraphMemoryPlanner::new(64, 0x1003).unwrap();
/// let range = layout.alloc(3, 8).unwrap();
/// assert_eq!(range.offset, 5); // 0x1003 + 5 is aligned to 8 bytes.
/// assert_eq!(layout.used(), 8); // Five bytes padding plus three bytes data.
/// ```
#[derive(Debug)]
pub struct GraphMemoryPlanner {
    capacity: u64,
    alignment_origin: u64,
    cursor: u64,
}

impl GraphMemoryPlanner {
    /// Creates an offset-zero layout for a positive-length backing range.
    ///
    /// alignment_origin is the backing range's starting coordinate for alignment:
    /// for pointer-addressable backends, its resolved device address; for opaque
    /// buffers, its offset from a native base known to satisfy requested alignment.
    /// The backend must separately establish that guarantee for opaque buffers;
    /// treating an arbitrary buffer handle as a numerical address is incorrect.
    ///
    /// The origin plus capacity must fit u64. This validates metadata only, not
    /// whether storage exists or is mapped. Construction and alloc never submit work.
    pub fn new(capacity: u64, alignment_origin: u64) -> Result<Self> {
        if capacity == 0 {
            return Err(Error::before_submit(
                CREATE,
                ErrorKind::InvalidArgument {
                    detail: "graph pool capacity must be positive".into(),
                },
            ));
        }
        if alignment_origin.checked_add(capacity).is_none() {
            return Err(Error::before_submit(
                CREATE,
                ErrorKind::InvalidArgument {
                    detail: "graph pool alignment coordinate range overflows u64".into(),
                },
            ));
        }
        Ok(Self {
            capacity,
            alignment_origin,
            cursor: 0,
        })
    }

    /// Immutable pool byte capacity used for this layout.
    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    /// Immutable starting coordinate used for alignment, not a native handle.
    pub fn alignment_origin(&self) -> u64 {
        self.alignment_origin
    }

    /// Bytes consumed including prefix/inter-allocation padding; also the peak usage.
    pub fn used(&self) -> u64 {
        self.cursor
    }

    /// Remaining tail capacity before accounting for a future request's alignment.
    pub fn remaining(&self) -> u64 {
        self.capacity - self.cursor
    }

    /// Reserves positive len bytes with nonzero power-of-two alignment.
    ///
    /// Returns a range relative to the pool backing slice, not to the Region or
    /// native buffer base. Alignment applies to alignment_origin + range.offset.
    /// Invalid length/alignment returns InvalidArgument; insufficient capacity,
    /// including alignment padding or allocation arithmetic overflow, returns
    /// OutOfMemory. Errors all have SubmissionProgress::None and preserve used.
    /// Successful calls perform no host allocation, Region creation, or mapping.
    pub fn alloc(&mut self, len: u64, align: u64) -> Result<ByteRange> {
        if len == 0 || !align.is_power_of_two() {
            return Err(Error::before_submit(
                ALLOC,
                ErrorKind::InvalidArgument {
                    detail:
                        "allocation length must be positive and alignment a nonzero power of two"
                            .into(),
                },
            ));
        }
        // Constructor and prior allocation checks ensure origin + cursor fits.
        let coordinate = self.alignment_origin + self.cursor;
        let mask = align - 1;
        let padding = (align - (coordinate & mask)) & mask;
        let offset = self.cursor.checked_add(padding).ok_or_else(out_of_memory)?;
        let end = offset.checked_add(len).ok_or_else(out_of_memory)?;
        if end > self.capacity {
            return Err(out_of_memory());
        }
        self.cursor = end;
        Ok(ByteRange { offset, len })
    }
}

fn out_of_memory() -> Error {
    Error::before_submit(ALLOC, ErrorKind::OutOfMemory)
}
