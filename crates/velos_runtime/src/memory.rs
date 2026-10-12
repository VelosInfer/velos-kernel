//! Static regions and owned, bounded views; no hot-path allocator is provided.

use std::ptr::NonNull;

use crate::error::{Error, ErrorKind, Result};
use crate::event::Event;
use crate::identity::{RecordingId, RegionId};

/// Location of physical storage; these placements are not interchangeable addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Placement {
    /// Device-local storage.
    Device,
    /// Pinned host storage suitable for asynchronous copy.
    HostPinned,
    /// Host-coherent storage; requires coherent_host support.
    HostCoherent,
}

/// Initial mapping policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionMode {
    /// Allocate and map the whole region immediately.
    Committed,
    /// Reserve an address range without physical backing; requires VMM.
    Reserved,
}

/// Cold-path region creation request; length must be positive.
#[derive(Debug, Clone, Copy)]
pub struct RegionDesc {
    /// Byte length, including any caller-planned padding.
    pub len: u64,
    /// Power-of-two alignment; backend also honors its minimum (at least 256).
    pub alignment: u64,
    /// Initial placement for Committed; intended placement for Reserved.
    pub placement: Placement,
    /// Initial mapping policy.
    pub mode: RegionMode,
}

/// A checked-arithmetic range relative to a region or slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByteRange {
    /// Byte offset from the containing object's start.
    pub offset: u64,
    /// Byte length.
    pub len: u64,
}

/// Backend-defined device address; slicing changes the offset, not the opaque base.
///
/// Pointer-addressable backends resolve base + byte_offset. Handle-based backends
/// interpret base as a buffer identity. Host addresses are queried separately.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceAddress {
    /// Opaque backend base.
    pub base: u64,
    /// Byte offset from the base.
    pub byte_offset: u64,
}

/// Observable region lifecycle; snapshots do not reserve future access.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionState {
    /// New submissions may use mapped ranges.
    Live,
    /// Close accepted; old work may remain, new access is rejected.
    Closing,
    /// Physical backing and virtual reservation have been released.
    Closed,
}

shared_handle!(
    Region,
    RegionBackend,
    "A stable device address range with an explicit close lifecycle."
);

impl Region {
    /// Allocation identity, unchanged by map/unmap.
    pub fn id(&self) -> RegionId {
        self.0.id()
    }
    /// Reserved byte length, unchanged over the region's lifetime.
    pub fn len(&self) -> u64 {
        self.0.len()
    }
    /// Whether the region has zero length (creation rejects zero-sized regions).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Address origin; value remains stable until close, even for unmapped ranges.
    pub fn address(&self) -> DeviceAddress {
        self.0.address()
    }
    /// Lifecycle snapshot; DeviceLost returns an error instead of a usable state.
    pub fn state(&self) -> Result<RegionState> {
        self.0.state()
    }
    /// Creates an owned bounded view. Zero-length slices at len are allowed.
    ///
    /// Closing/Closed regions reject new slices. A slice proves bounds and owner
    /// retention, not mapping, initialization, or absence of concurrent writers.
    pub fn slice(&self, offset: u64, len: u64) -> Result<BufferSlice> {
        if self.state()? != RegionState::Live {
            return Err(Error::before_submit(
                "region.slice",
                ErrorKind::ResourceClosed,
            ));
        }
        if offset.checked_add(len).is_none_or(|end| end > self.len()) {
            return Err(Error::before_submit(
                "region.slice",
                ErrorKind::InvalidArgument {
                    detail: "slice exceeds region bounds".into(),
                },
            ));
        }
        Ok(BufferSlice {
            region: self.clone(),
            offset,
            len,
            recording: None,
        })
    }
    /// Cold-path physical mapping; offsets and lengths follow VMM granularity.
    /// Address and RegionId do not change; contents are not preserved implicitly.
    ///
    /// # Safety
    /// No in-flight or concurrently submitted access may touch the range during
    /// mapping. Caller must exclude concurrent close and mapping changes. All
    /// consumers must support the requested placement.
    pub unsafe fn map(&self, range: ByteRange, placement: Placement) -> Result<()> {
        // SAFETY: caller satisfies mapping exclusion and placement preconditions.
        unsafe { self.0.map(range, placement) }
    }
    /// Cold-path unmap; unsupported without VMM. Access afterwards is illegal.
    ///
    /// # Safety
    /// All accesses to this range must have completed; concurrent new accesses,
    /// close, and other mapping changes must be excluded.
    pub unsafe fn unmap(&self, range: ByteRange) -> Result<()> {
        // SAFETY: caller excludes all accesses and concurrent mapping changes.
        unsafe { self.0.unmap(range) }
    }
    /// Accepts an asynchronous close and transitions Live to Closing.
    ///
    /// Dependencies must be eager events from this context. Closing completes
    /// only after every dependency completes; observe state or call Device::drain.
    /// Acceptance returns immediately, not when memory is freed. Repeated close
    /// is rejected as ResourceClosed. Last-owner Drop must conservatively drain
    /// or defer reclamation; it may block and cannot report errors to its caller.
    ///
    /// # Safety
    /// after must cover every pending access. Exclude concurrent submissions,
    /// mapping changes, and all future accesses, including captured graph replays.
    pub unsafe fn close_after(&self, after: &[Event]) -> Result<()> {
        // SAFETY: caller supplies a complete fence set and excludes new accesses.
        unsafe { self.0.close_after(after) }
    }
}

/// A region-retaining view with immutable bounds; it does not grant read/write exclusivity.
#[derive(Debug, Clone)]
pub struct BufferSlice {
    region: Region,
    offset: u64,
    len: u64,
    pub(crate) recording: Option<RecordingId>,
}

impl BufferSlice {
    /// Owning region; clone this handle to retain its allocation identity.
    pub fn region(&self) -> &Region {
        &self.region
    }
    /// Offset relative to the owning region, not to an opaque backend base.
    pub fn offset(&self) -> u64 {
        self.offset
    }
    /// Byte length of the declared access range.
    pub fn len(&self) -> u64 {
        self.len
    }
    /// Whether this view has no accessible bytes.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Originating graph recording, if allocated through GraphRecording::alloc.
    /// Its lifetime is checked by submission implementations, not RegionState alone.
    pub fn recording(&self) -> Option<RecordingId> {
        self.recording
    }
    /// Creates a bounded subview, retaining backend-defined recording provenance.
    pub fn subslice(&self, offset: u64, len: u64) -> Result<Self> {
        if offset.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(Error::before_submit(
                "buffer.subslice",
                ErrorKind::InvalidArgument {
                    detail: "subslice exceeds parent bounds".into(),
                },
            ));
        }
        let mut slice = self.region.slice(self.offset + offset, len)?;
        slice.recording = self.recording;
        Ok(slice)
    }
    /// Resolves this view's device address; never a proof of host accessibility.
    pub fn address(&self) -> Result<DeviceAddress> {
        let base = self.region.address();
        let byte_offset = base.byte_offset.checked_add(self.offset).ok_or_else(|| {
            Error::before_submit(
                "buffer.address",
                ErrorKind::InvalidArgument {
                    detail: "device address offset overflow".into(),
                },
            )
        })?;
        Ok(DeviceAddress {
            base: base.base,
            byte_offset,
        })
    }
    /// Retrieves a host mapping of the full view, rejecting non-host-accessible storage.
    ///
    /// # Safety
    /// Caller must retain the region, exclude close/unmap, honor initialization
    /// and Rust aliasing rules, and synchronize conflicting device accesses for
    /// the entire duration of pointer use. A returned pointer is not a Rust borrow.
    pub unsafe fn host_address(&self) -> Result<NonNull<u8>> {
        // SAFETY: caller provides the host-access and mapping lifetime guarantees.
        unsafe {
            self.region.0.host_address(ByteRange {
                offset: self.offset,
                len: self.len,
            })
        }
    }
}
