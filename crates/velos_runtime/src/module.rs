//! Backend binary modules and owned, explicitly typed kernel arguments.

use crate::error::Result;
use crate::identity::ContextId;
use crate::memory::BufferSlice;

/// Driver binary format; unsupported formats return Unsupported before loading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BinaryFormat {
    /// NVIDIA compiled device code.
    Cubin,
    /// NVIDIA intermediate device code.
    Ptx,
    /// AMD compiled device code.
    Hsaco,
    /// SPIR-V module.
    SpirV,
    /// Explicit backend-owned format namespace.
    Backend(&'static str),
}

/// Borrowed input only for synchronous module loading; the module must own required bytes.
#[derive(Debug, Clone, Copy)]
pub struct ModuleBlob<'a> {
    /// Binary encoding.
    pub format: BinaryFormat,
    /// Module contents, which may be released when load_module returns.
    pub bytes: &'a [u8],
}

/// Validated by the backend against its launch limits before enqueue.
#[derive(Debug, Clone, Copy)]
pub struct LaunchCfg {
    /// Positive grid extents.
    pub grid: [u32; 3],
    /// Positive block extents.
    pub block: [u32; 3],
    /// Dynamic shared-memory bytes.
    pub shared_mem: u32,
}

/// Supported scalar ABI vocabulary; no Rust aggregate padding is passed to a driver.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum ScalarArg {
    /// Signed 32-bit integer.
    I32(i32),
    /// Unsigned 32-bit integer.
    U32(u32),
    /// Signed 64-bit integer.
    I64(i64),
    /// Unsigned 64-bit integer.
    U64(u64),
    /// IEEE binary32.
    F32(f32),
    /// IEEE binary64.
    F64(f64),
}

/// One positional argument with pointer provenance separate from scalar values.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum KernelArg {
    /// An owned typed scalar, frozen during recording.
    Scalar(ScalarArg),
    /// Pointer plus full declared byte access range, retained through execution.
    Buffer(BufferSlice),
    /// Explicit nullable device pointer with no referenced memory.
    NullPointer,
}

/// Owned positional arguments; drivers encode scalar and pointer ABI per backend.
///
/// Ordered arguments replace user-provided byte offsets. Scalar byte encoding,
/// alignment, and pointer width belong to backend lowering. Function signatures
/// cannot generally be introspected, so matching the kernel ABI remains unsafe.
#[derive(Debug, Clone, Default)]
pub struct KernelArgs {
    arguments: Vec<KernelArg>,
}

impl KernelArgs {
    /// Owns the provided positional arguments and their retained buffer handles.
    pub fn new(arguments: Vec<KernelArg>) -> Self {
        Self { arguments }
    }
    /// Immutable positional argument list.
    pub fn arguments(&self) -> &[KernelArg] {
        &self.arguments
    }
}

shared_handle!(
    Module,
    ModuleBackend,
    "A loaded backend module; function handles retain the module's native resources."
);
shared_handle!(
    Function,
    FunctionBackend,
    "A native kernel entry point belonging to one runtime context."
);

impl Module {
    /// Owning runtime context.
    pub fn context(&self) -> ContextId {
        self.0.context()
    }
    /// Resolves a function, retaining the module independently of this handle.
    pub fn function(&self, name: &str) -> Result<Function> {
        self.0.function(name)
    }
}

impl Function {
    /// Owning context; launch in another context is rejected before submission.
    pub fn context(&self) -> ContextId {
        self.0.context()
    }
    /// Stable function name used for diagnostics.
    pub fn name(&self) -> &str {
        self.0.name()
    }
}
