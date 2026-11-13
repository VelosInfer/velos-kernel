//! Stream-owned adapter for the pinned vLLM/ATen BF16 MoE artifact.
use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::{Arc, OnceLock};
use hal_api::moe::{Moe, MoeConfig, MoeWeights};
use hal_api::{KernelError, LaunchInfo, Result, Stream, TensorMut, TensorRef, Workspace};
use crate::stream::CudaStreamHandle;

type Size = unsafe extern "C" fn(i32, i32, *mut usize, *mut c_char, usize) -> i32;
type Create = unsafe extern "C" fn(i32, *mut c_void, *const c_char, *const c_char, *mut *mut c_void, *mut c_char, usize) -> i32;
type Execute = unsafe extern "C" fn(*mut c_void, *const c_void, *const c_void, *const c_void, *const c_void, *const c_void, *const c_void, *const c_void, *mut c_void, *mut c_void, usize, i32, i32, *mut c_char, usize) -> i32;
type Destroy = unsafe extern "C" fn(*mut c_void, *mut c_char, usize) -> i32;
pub(crate) type Release = unsafe extern "C" fn(i32, *mut c_void, *mut c_char, usize) -> i32;

struct Runtime {
    _library: libloading::Library,
    size: Size,
    create: Create,
    execute: Execute,
    destroy: Destroy,
    release: Release,
    core: CString,
    moe: CString,
    max_rows: usize,
}

fn invalid(detail: impl Into<String>) -> KernelError {
    KernelError::InvalidArgument { op: "moe", detail: detail.into() }
}

fn path(key: &str) -> std::result::Result<CString, String> {
    let p = std::env::var(key).map_err(|_| format!("{key} is required"))?;
    if !std::path::Path::new(&p).is_absolute() { return Err(format!("{key} must be absolute")); }
    CString::new(p).map_err(|_| format!("{key} contains NUL"))
}

fn runtime() -> Result<&'static Runtime> {
    static RUNTIME: OnceLock<std::result::Result<Runtime, String>> = OnceLock::new();
    RUNTIME.get_or_init(|| {
        let library_path = path("VELOS_MOE_LIBRARY")?;
        let core = path("VELOS_VLLM_CORE_LIBRARY")?;
        let moe = path("VELOS_VLLM_MOE_LIBRARY")?;
        let pin = std::env::var("VELOS_MOE_MANIFEST_SHA256").map_err(|_| "MoE manifest pin required")?;
        if pin.len() != 64 || !pin.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
            return Err("invalid manifest SHA256".into());
        }
        // SAFETY: explicit absolute library configuration; symbols checked before use.
        unsafe {
            let library = libloading::Library::new(library_path.to_str().map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
            let abi = *library.get::<unsafe extern "C" fn() -> u32>(b"velos_moe_abi\0").map_err(|e| e.to_string())?;
            let version = *library.get::<unsafe extern "C" fn() -> *const c_char>(b"velos_moe_torch_version\0").map_err(|e| e.to_string())?;
            let hash = *library.get::<unsafe extern "C" fn() -> *const c_char>(b"velos_moe_artifact_hash\0").map_err(|e| e.to_string())?;
            let (v, h) = (version(), hash());
            if abi() != 2 || v.is_null() || h.is_null() || CStr::from_ptr(v).to_bytes() != b"2.13.0" || CStr::from_ptr(h).to_bytes() != pin.as_bytes() {
                return Err("MoE ABI, Torch version or manifest mismatch".into());
            }
            let size = *library.get::<Size>(b"velos_moe_workspace\0").map_err(|e| e.to_string())?;
            let create = *library.get::<Create>(b"velos_moe_create\0").map_err(|e| e.to_string())?;
            let execute = *library.get::<Execute>(b"velos_moe_execute\0").map_err(|e| e.to_string())?;
            let destroy = *library.get::<Destroy>(b"velos_moe_destroy\0").map_err(|e| e.to_string())?;
            let release = *library.get::<Release>(b"velos_moe_release_stream\0").map_err(|e| e.to_string())?;
            let max_rows = library.get::<unsafe extern "C" fn() -> u32>(b"velos_moe_max_rows\0").map_or(512, |f| f() as usize);
            Ok(Runtime { _library: library, size, create, execute, destroy, release, core, moe, max_rows })
        }
    }).as_ref().map_err(|e| KernelError::UnsupportedConfig { op: "moe", detail: e.clone() })
}

fn status(code: i32, error: &[u8]) -> Result<()> {
    if code == 0 { return Ok(()); }
    let end = error.iter().position(|b| *b == 0).unwrap_or(error.len());
    Err(KernelError::Driver { op: "moe", code: code as i64, message: String::from_utf8_lossy(&error[..end]).into_owned() })
}

struct Adapter {
    runtime: &'static Runtime,
    config: MoeConfig,
    stream: Arc<dyn Stream>,
    handle: *mut c_void,
    sizes: Vec<usize>,
    poisoned: bool,
}
// SAFETY: handle mutations require exclusive access; artifact binds context per call.
unsafe impl Send for Adapter {}

pub(crate) fn create(config: MoeConfig, stream: Arc<dyn Stream>) -> Result<Box<dyn Moe>> {
    hal_api::moe::validate_config(config)?;
    let r = runtime()?;
    if config.hidden != 2048 || config.experts != 256 || config.top_k != 8 || !matches!(config.intermediate, 256 | 512) || config.max_rows > r.max_rows {
        return Err(invalid("shape exceeds pinned SM89 MoE artifact"));
    }
    let cuda = stream.as_any().downcast_ref::<CudaStreamHandle>().ok_or(KernelError::ForeignHandle { op: "moe", backend: "cuda" })?;
    if !cuda.is_primary_context() || stream.device().index > i8::MAX as u32 { return Err(invalid("primary-context stream required")); }
    let mut sizes = vec![0];
    let mut error = [0u8; 2048];
    for rows in 1..=config.max_rows {
        let mut bytes = 0;
        // SAFETY: bounded dimensions and valid host output pointers.
        status(unsafe { (r.size)(rows as i32, config.intermediate as i32, &mut bytes, error.as_mut_ptr().cast(), error.len()) }, &error)?;
        if bytes == 0 || bytes < *sizes.last().unwrap() || bytes > isize::MAX as usize { return Err(invalid("invalid scratch contract")); }
        sizes.push(bytes);
    }
    let mut handle = std::ptr::null_mut();
    // SAFETY: retained primary stream; creation does not enqueue device work.
    status(unsafe { (r.create)(stream.device().index as i32, cuda.raw().cast(), r.core.as_ptr(), r.moe.as_ptr(), &mut handle, error.as_mut_ptr().cast(), error.len()) }, &error)?;
    if handle.is_null() { return Err(invalid("null successful MoE handle")); }
    cuda.moe_cleanup.get_or_init(|| r.release);
    Ok(Box::new(Adapter { runtime: r, config, stream, handle, sizes, poisoned: false }))
}

impl Moe for Adapter {
    fn config(&self) -> MoeConfig { self.config }
    fn stream(&self) -> &Arc<dyn Stream> { &self.stream }
    fn workspace_size(&self, rows: usize) -> Result<usize> {
        self.sizes.get(rows).copied().filter(|n| *n > 0).ok_or_else(|| invalid("rows exceed capacity"))
    }
    unsafe fn execute(&mut self, out: TensorMut<'_>, input: TensorRef<'_>, w: MoeWeights<'_>, ws: Workspace<'_>) -> Result<LaunchInfo> {
        if self.poisoned { return Err(invalid("MoE recipe poisoned after partial submission")); }
        let required = self.workspace_size(input.desc.shape.dims[0])?;
        let rows = hal_api::moe::validate_operands(self.stream.device(), self.config, &out, input, w, ws, required)?;
        let p = |t: hal_api::DevicePtr| (t.base + t.byte_offset as u64) as *mut c_void;
        let mut error = [0u8; 2048];
        // SAFETY: validation above and caller's stream lifetime/exclusivity contract.
        let code = unsafe { (self.runtime.execute)(self.handle, p(input.ptr), p(w.router.ptr), p(w.expert_gate_up.ptr), p(w.expert_down.ptr), p(w.shared_gate_up.ptr), p(w.shared_down.ptr), p(w.shared_gate.ptr), p(out.ptr), p(ws.ptr), ws.size, rows as i32, self.config.intermediate as i32, error.as_mut_ptr().cast(), error.len()) };
        self.poisoned |= code != 0;
        status(code, &error)?;
        Ok(LaunchInfo::with_variant("vllm_aten_bf16_moe_sm89"))
    }
}

impl Drop for Adapter {
    fn drop(&mut self) {
        let mut error = [0u8; 2048];
        let closed = self.stream.is_complete().unwrap_or(false) && unsafe { (self.runtime.destroy)(self.handle, error.as_mut_ptr().cast(), error.len()) == 0 };
        if !closed {
            std::mem::forget(self.stream.clone());
            eprintln!("MoE handle quarantined: stream completion/destruction uncertain");
        }
    }
}
