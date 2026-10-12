//! Logical identities; native driver handles and memory addresses are not IDs.

/// Stable implementation namespace, such as `cuda` or `cpu`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BackendId(pub &'static str);

/// Physical device selection within the visible enumeration of a backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceId {
    /// Backend namespace.
    pub backend: BackendId,
    /// Visible ordinal; use the device UUID for stable hardware identification.
    pub ordinal: u32,
}

/// Runtime-open identity, unique across all contexts in this process.
///
/// Assigned by implementation factories, never reused. Two opens of the same
/// device have distinct IDs; cloning a handle keeps the same ID. The integer
/// representation does not specify an allocation algorithm or a native context.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ContextId(pub u64);

/// Stream identity, scoped to a runtime context.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StreamId {
    /// Owning context.
    pub context: ContextId,
    /// Context-local identity; must never be reused.
    pub local: u64,
}

/// Region allocation identity; reusing an address must mint a new identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegionId {
    /// Owning context.
    pub context: ContextId,
    /// Context-local identity; must never be reused.
    pub local: u64,
}

/// Recording-session identity; internal dependency events carry this identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RecordingId {
    /// Owning context.
    pub context: ContextId,
    /// Context-local identity; must never be reused.
    pub local: u64,
}
