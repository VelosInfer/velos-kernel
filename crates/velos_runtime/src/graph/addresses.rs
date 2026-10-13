//! Recording memory-range authorization; metadata only, never pointer inspection.

use super::BindingKey;
use crate::error::{Error, ErrorKind, Result};
use crate::identity::{RecordingId, RegionId};
use crate::memory::{BufferSlice, ByteRange};

/// Immutable region-relative bounds and provenance snapshot.
///
/// Construct from BufferSlice in the engine. Handwritten snapshots are useful for
/// metadata tests, but do not prove allocation ownership, mapping or valid access.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordingRange {
    /// Stable allocation identity, not a native address.
    pub region: RegionId,
    /// Bounds relative to the region, not the pool or a parent slice.
    pub range: ByteRange,
    /// Graph allocation origin; None for ordinary external storage.
    pub recording: Option<RecordingId>,
}

impl RecordingRange {
    /// Copies immutable bounds/provenance without querying region state or memory.
    pub fn from_buffer(buffer: &BufferSlice) -> Self {
        Self {
            region: buffer.region().id(),
            range: ByteRange {
                offset: buffer.offset(),
                len: buffer.len(),
            },
            recording: buffer.recording(),
        }
    }
}

/// Allowed graph allocations and external ranges for one recording.
///
/// Tagged accesses must belong to this session and fit one registered allocation;
/// untagged accesses must fit one declared external range. Adjacent declarations
/// are not merged. Zero-length accesses still need a matching range, and may be
/// positioned at its end. Explicit NullPointer arguments require no buffer check.
///
/// This helper retains metadata only. The engine retains actual buffers/bindings,
/// checks health, owner thread, lifecycle, mappings and resource state, then uses
/// these checks before accepting any command. Every direct/indirect access must be
/// checked; the helper does not parse kernels or pointer tables, infer conflicts,
/// validate access intent, or prevent unsafe raw aliases of pool storage.
/// Calls are serialized under the recording gate. Failures invalidate the shared
/// RecordingLifecycle; this helper itself neither invalidates nor cleans up.
/// Discard it after end/abort; matching RecordingId alone does not prove liveness.
///
/// ```
/// use velos_runtime::graph::{BindingKey, RecordingAddressSpace, RecordingRange};
/// use velos_runtime::identity::{ContextId, RecordingId, RegionId};
/// use velos_runtime::memory::ByteRange;
/// let context = ContextId(1);
/// let recording = RecordingId { context, local: 2 };
/// let pool = RecordingRange {
///     region: RegionId { context, local: 3 },
///     range: ByteRange { offset: 256, len: 1024 }, recording: None,
/// };
/// let mut addresses = RecordingAddressSpace::new(recording, pool).unwrap();
/// let output = RecordingRange {
///     range: ByteRange { offset: 256, len: 64 }, recording: Some(recording), ..pool
/// };
/// addresses.register_allocation(output).unwrap();
/// addresses.validate(output).unwrap();
/// let input = RecordingRange {
///     region: RegionId { context, local: 4 },
///     range: ByteRange { offset: 0, len: 128 }, recording: None,
/// };
/// addresses.declare_external(BindingKey("input".into()), input).unwrap();
/// addresses.validate(input).unwrap();
/// ```
#[derive(Debug)]
pub struct RecordingAddressSpace {
    recording: RecordingId,
    backing: RecordingRange,
    allocations: Vec<RecordingRange>,
    externals: Vec<(BindingKey, RecordingRange)>,
}

impl RecordingAddressSpace {
    /// Starts with no authorized accesses over a positive ordinary backing range.
    /// Pool/context ownership and actual region bounds remain engine obligations.
    pub fn new(recording: RecordingId, backing: RecordingRange) -> Result<Self> {
        let operation = "recording.addresses.new";
        check_range(operation, recording, backing)?;
        if backing.range.len == 0 || backing.recording.is_some() {
            return Err(invalid(
                operation,
                "pool backing must be positive and untagged",
            ));
        }
        Ok(Self {
            recording,
            backing,
            allocations: Vec::new(),
            externals: Vec::new(),
        })
    }

    /// Authorizes one successful graph allocation, using region-relative bounds.
    /// Must carry this session's tag and fit the backing; zero/overlapping ranges
    /// are rejected, consistent with the independent bump planner. Failure does
    /// not authorize anything. Registration is not an allocation or a slice factory.
    pub fn register_allocation(&mut self, allocation: RecordingRange) -> Result<()> {
        let operation = "recording.addresses.register_allocation";
        check_range(operation, self.recording, allocation)?;
        if allocation.recording != Some(self.recording)
            || allocation.range.len == 0
            || !contains(self.backing, allocation)
        {
            return Err(invalid(
                operation,
                "allocation must belong to this session and fit the pool",
            ));
        }
        if self
            .allocations
            .iter()
            .any(|previous| overlaps(*previous, allocation))
        {
            return Err(invalid(
                operation,
                "graph allocation overlaps an existing allocation",
            ));
        }
        self.allocations.push(allocation);
        Ok(())
    }

    /// Declares a unique external key before commands use its complete range.
    /// Ordinary external declarations may overlap each other. Graph-tagged views
    /// cannot masquerade as external storage, even from this session. The engine
    /// separately retains ExternalBinding and its layout fingerprint for launch.
    pub fn declare_external(&mut self, key: BindingKey, external: RecordingRange) -> Result<()> {
        let operation = "recording.addresses.declare_external";
        check_range(operation, self.recording, external)?;
        if external.recording.is_some() {
            return Err(invalid(
                operation,
                "graph-owned views cannot be external bindings",
            ));
        }
        if self.externals.iter().any(|(previous, _)| previous == &key) {
            return Err(invalid(operation, "duplicate external binding key"));
        }
        self.externals.push((key, external));
        Ok(())
    }

    /// Checks a full declared access without submission, queries or success allocation.
    /// ForeignContext and malformed arithmetic are preflight errors. Unauthorized
    /// bounds, unknown RegionId, or another session's tag return UnboundAddress.
    pub fn validate(&self, access: RecordingRange) -> Result<()> {
        let operation = "recording.addresses.validate";
        check_range(operation, self.recording, access)?;
        let allowed = match access.recording {
            Some(recording) if recording == self.recording => self
                .allocations
                .iter()
                .any(|allocation| contains(*allocation, access)),
            Some(_) => false,
            None => self
                .externals
                .iter()
                .any(|(_, external)| contains(*external, access)),
        };
        if allowed {
            Ok(())
        } else {
            Err(Error::before_submit(operation, ErrorKind::UnboundAddress))
        }
    }

    /// Validates an owner-retaining view using its immutable metadata.
    /// Success is not proof the retained region is still live or mapped.
    pub fn validate_buffer(&self, buffer: &BufferSlice) -> Result<()> {
        self.validate(RecordingRange::from_buffer(buffer))
    }
}

fn check_range(
    operation: &'static str,
    recording: RecordingId,
    range: RecordingRange,
) -> Result<()> {
    if range.region.context != recording.context {
        return Err(Error::before_submit(
            operation,
            ErrorKind::ForeignContext {
                expected: recording.context,
                found: range.region.context,
            },
        ));
    }
    if range.range.offset.checked_add(range.range.len).is_none() {
        return Err(invalid(operation, "range end overflows u64"));
    }
    Ok(())
}

// Only called after both ranges have passed checked-end validation.
fn contains(container: RecordingRange, access: RecordingRange) -> bool {
    container.region == access.region
        && container.range.offset <= access.range.offset
        && access.range.offset + access.range.len <= container.range.offset + container.range.len
}

fn overlaps(a: RecordingRange, b: RecordingRange) -> bool {
    a.region == b.region
        && a.range.offset < b.range.offset + b.range.len
        && b.range.offset < a.range.offset + a.range.len
}

fn invalid(operation: &'static str, detail: &str) -> Error {
    Error::before_submit(
        operation,
        ErrorKind::InvalidArgument {
            detail: detail.into(),
        },
    )
}
