//! Owned replay adapters and scoped third-party library submission.
//!
//! Operator implementations submit through Stream::submit. Replaying a graph
//! executes these adapters, not the model Executor or its host hooks. Raw library
//! submission alone cannot be replayed by a software graph.

use std::sync::Arc;

use crate::error::Result;
use crate::identity::{BackendId, ContextId};
use crate::memory::BufferSlice;
use crate::module::{Function, KernelArgs, LaunchCfg};

/// Whether a command has a valid adapter for each graph lowering.
#[derive(Debug, Clone, Copy, Default)]
pub struct CaptureSupport {
    /// Can be retained without execution and encoded on every software replay.
    pub software: bool,
    /// Can execute during native capture without initialization or forbidden calls.
    pub native: bool,
}

/// Device-side access intent; does not automatically derive dependencies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessMode {
    /// Reads existing contents.
    Read,
    /// Writes contents.
    Write,
    /// Reads and writes contents.
    ReadWrite,
}

/// Declared complete range for direct or indirect command access.
#[derive(Debug, Clone)]
pub struct BufferAccess {
    /// Region-retaining byte range.
    pub buffer: BufferSlice,
    /// Access intent, useful for validation and diagnostics.
    pub mode: AccessMode,
}

/// Lifetime-only owner for a library plan, descriptor, module, or communicator.
///
/// Retaining this Arc does not prevent mutation or establish device dependencies.
pub trait KeepAlive: Send + Sync + 'static {}
impl<T: Send + Sync + 'static> KeepAlive for T {}

/// Declarations retained through the completion boundary, or drain after failure.
#[derive(Clone, Default)]
pub struct CommandResources {
    /// All buffer accesses, including indirect pointer targets and workspace.
    pub accesses: Vec<BufferAccess>,
    /// Extra backend/library owners that must not be dropped prematurely.
    pub keep_alive: Vec<Arc<dyn KeepAlive>>,
}

/// Stream handle descriptor valid only inside a native submission callback.
///
/// The callback must not retain this value or use it after returning; unsafe
/// library calls must use exactly this stream and cannot escape the submission
/// lock. This value never represents a process default stream.
#[derive(Debug, Clone, Copy)]
pub struct NativeStreamHandle {
    /// Backend namespace, checked before interpreting bits.
    pub backend: BackendId,
    /// ABI tag, such as `CUstream`; never infer the ABI from bits.
    pub kind: &'static str,
    /// Opaque native handle representation.
    pub bits: u64,
}

/// Already-locked encoding target for a replay adapter.
///
/// Implemented by the runtime/backend execution engine, not by model code.
/// Methods submit primitives without re-entering Stream's recording gate or its
/// lock. Software recording stores adapters without calling encode. A native
/// encoder uses the selected capture stream; a CPU encoder may execute inline.
///
/// # Safety
/// Implementations must honor stream ordering, accurately report submission
/// progress, and expose native handles only in the documented scoped operation.
pub unsafe trait CommandEncoder {
    /// Context of this execution target.
    fn context(&self) -> ContextId;
    /// Encodes a bounded non-overlapping copy; lengths must match.
    ///
    /// # Safety
    /// Adapter guarantees lifetime, mapping and conflict ordering of both ranges.
    unsafe fn copy(&mut self, dst: &BufferSlice, src: &BufferSlice) -> Result<()>;
    /// Encodes byte fill; a zero-length range produces no work.
    ///
    /// # Safety
    /// Adapter guarantees a mapped writable range and ordered conflicting accesses.
    unsafe fn fill_u8(&mut self, dst: &BufferSlice, value: u8) -> Result<()>;
    /// Encodes native launch using owned arguments; fails if raw launch is unsupported.
    ///
    /// # Safety
    /// Kernel ABI, complete access declarations and execution lifetimes are valid.
    unsafe fn launch(
        &mut self,
        function: &Function,
        cfg: LaunchCfg,
        args: &KernelArgs,
    ) -> Result<()>;
    /// Executes a library callback while the submission lock/context are active.
    ///
    /// # Safety
    /// Callback may neither retain/use the handle later, re-enter stream APIs,
    /// synchronize, initialize, allocate workspace, nor submit on another stream.
    /// Its errors accurately describe whether it submitted work.
    unsafe fn with_native_submission(
        &mut self,
        callback: &mut dyn FnMut(NativeStreamHandle) -> Result<()>,
    ) -> Result<()>;
}

/// An owned operator/library adapter whose implementation and metadata are frozen.
///
/// The Arc is retained through eager completion and for the lifetime of recorded
/// graphs. Members must own data, never borrow TensorRef/LaunchCtx stack values.
/// Input buffer *contents* may change between ordered replays. No variant selection
/// or host hooks are rerun during encode. Multiple calls to encode must be legal.
///
/// # Safety
/// resources must declare every direct/indirect access and keep all required
/// objects alive. encode must honor that declaration, the target context and ABI,
/// accurately report submission progress, and obey declared capture support.
pub unsafe trait ReplayCommand: Send + Sync + 'static {
    /// Context for all command resources and prepared state.
    fn context(&self) -> ContextId;
    /// Stable diagnostic name.
    fn name(&self) -> &str;
    /// Capturability after all warmup and preparation have finished.
    fn capture_support(&self) -> CaptureSupport;
    /// Stable retained resources, frozen when the command is submitted.
    fn resources(&self) -> &CommandResources;
    /// Executes or natively captures the selected command using an already-locked target.
    ///
    /// # Safety
    /// Caller provides a target in this context, retains this command through
    /// completion, and guarantees valid mapped storage and external access order.
    unsafe fn encode(&self, target: &mut dyn CommandEncoder) -> Result<()>;
}
