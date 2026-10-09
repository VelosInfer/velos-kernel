//! Optional FlashInfer Gated Delta / SSM bridge.
//!
//! FlashInfer v0.6.x publishes GDN as Python CuTe-DSL JIT kernels.  There is no
//! C++ header or stable C ABI to link beside the existing full-attention FFI, so
//! this module embeds Python through PyO3 and presents the HAL's raw CUDA
//! allocations as zero-copy DLPack tensors.  The call runs under an
//! `ExternalStream` wrapping the HAL stream, which keeps the vendor launch in
//! the same stream order as the rest of the backend.
//!
//! The bridge is deliberately conservative.  H20/SM90 uses FlashInfer for the
//! common `K = V = 128`, f32 state shapes. Decode uses bf16 activations and
//! supports the indexed state pool directly. SM90 prefill uses f16/bf16
//! activations but does not support indexed pools in FlashInfer, so it is
//! enabled only for a dense, sequential pool. Every other shape returns
//! `Ok(None)` and the caller launches the native CUDA fallback.

use core::ffi::c_void;
use core::ptr;
use pyo3::exceptions::PyException;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict, PyModule};

use cudarc::driver::sys;
use hal_api::device::DeviceId;
use hal_api::dtype::DType;
use hal_api::error::{KernelError, Result};
use hal_api::ops::gated_delta::{
    GatedDeltaDecodeData, GatedDeltaPrefillData, GatedDeltaPrefillOpts, GatedDeltaRagged,
    GatedDeltaShape, GatedDeltaState,
};
use hal_api::stream::{LaunchCtx, LaunchInfo};
use hal_api::tensor::DevicePtr;

const CUDA_DEVICE_TYPE: i32 = 2;
const DL_INT: u8 = 0;
const DL_FLOAT: u8 = 2;
const DL_BFLOAT: u8 = 4;

#[repr(C)]
#[derive(Clone, Copy)]
struct DlDevice {
    device_type: i32,
    device_id: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DlDataType {
    code: u8,
    bits: u8,
    lanes: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DlTensor {
    data: *mut c_void,
    device: DlDevice,
    ndim: i32,
    dtype: DlDataType,
    shape: *mut i64,
    strides: *mut i64,
    byte_offset: u64,
}

type DlDeleter = unsafe extern "C" fn(*mut DlManagedTensor);

#[repr(C)]
struct DlManagedTensor {
    dl_tensor: DlTensor,
    manager_ctx: *mut c_void,
    deleter: Option<DlDeleter>,
}

// The object is copied into a Python capsule and only contains process-local
// pointers.  The capsule is consumed while the GIL is held; the DLPack deleter
// releases the shape metadata after PyTorch has finished with it.
unsafe impl Send for DlManagedTensor {}

struct DlMeta {
    shape: *mut i64,
    ndim: usize,
}

unsafe fn release_dlmanaged(tensor: *mut DlManagedTensor) {
    unsafe {
        if tensor.is_null() {
            return;
        }
        let ctx = (*tensor).manager_ctx;
        if ctx.is_null() {
            return;
        }
        (*tensor).manager_ctx = ptr::null_mut();
        let meta = Box::from_raw(ctx.cast::<DlMeta>());
        if !meta.shape.is_null() {
            let slice = ptr::slice_from_raw_parts_mut(meta.shape, meta.ndim);
            drop(Box::from_raw(slice));
        }
        drop(Box::from_raw(tensor));
    }
}

unsafe extern "C" fn dlpack_deleter(tensor: *mut DlManagedTensor) {
    unsafe {
        release_dlmanaged(tensor);
    }
}

/// The DLPack consumer renames a consumed capsule to `used_dltensor`.  The
/// capsule destructor therefore only owns an unconsumed managed tensor; once
/// PyTorch has taken it, the DLPack deleter above owns the allocation.
unsafe extern "C" fn dlpack_capsule_destructor(capsule: *mut ffi::PyObject) {
    unsafe {
        let name = b"dltensor\0";
        if ffi::PyCapsule_IsValid(capsule, name.as_ptr().cast()) == 0 {
            return;
        }
        let ptr = ffi::PyCapsule_GetPointer(capsule, name.as_ptr().cast());
        if !ptr.is_null() {
            release_dlmanaged(ptr.cast());
        }
    }
}

fn addr(ptr: DevicePtr) -> *mut c_void {
    (ptr.base + ptr.byte_offset as u64) as usize as *mut c_void
}

fn dl_dtype(dtype: DType) -> Option<DlDataType> {
    let (code, bits) = match dtype {
        DType::F16 => (DL_FLOAT, 16),
        DType::Bf16 => (DL_BFLOAT, 16),
        DType::F32 => (DL_FLOAT, 32),
        DType::I32 => (DL_INT, 32),
        _ => return None,
    };
    Some(DlDataType {
        code,
        bits,
        lanes: 1,
    })
}

fn dlpack_tensor<'py>(
    py: Python<'py>,
    ptr: DevicePtr,
    dtype: DType,
    dims: &[usize],
    device_index: u32,
) -> PyResult<Bound<'py, PyCapsule>> {
    let dtype = dl_dtype(dtype).ok_or_else(|| {
        PyErr::new::<PyException, _>(format!("unsupported DLPack dtype {dtype:?}"))
    })?;
    let mut shape = dims
        .iter()
        .map(|&d| d as i64)
        .collect::<Vec<_>>()
        .into_boxed_slice();
    let shape_ptr = shape.as_mut_ptr();
    let ndim = shape.len();
    let _ = Box::into_raw(shape);
    let meta = Box::new(DlMeta {
        shape: shape_ptr,
        ndim,
    });
    let meta_ptr = Box::into_raw(meta);
    let managed = Box::new(DlManagedTensor {
        dl_tensor: DlTensor {
            data: addr(ptr),
            device: DlDevice {
                device_type: CUDA_DEVICE_TYPE,
                device_id: device_index as i32,
            },
            ndim: ndim as i32,
            dtype,
            shape: shape_ptr,
            strides: ptr::null_mut(),
            byte_offset: 0,
        },
        manager_ctx: meta_ptr.cast(),
        deleter: Some(dlpack_deleter),
    });
    let managed_ptr = Box::into_raw(managed);
    let raw = unsafe {
        ffi::PyCapsule_New(
            managed_ptr.cast(),
            b"dltensor\0".as_ptr().cast(),
            Some(dlpack_capsule_destructor),
        )
    };
    if raw.is_null() {
        unsafe {
            release_dlmanaged(managed_ptr);
        }
        return Err(PyErr::fetch(py));
    }
    let any: Bound<'py, PyAny> = unsafe { Bound::from_owned_ptr(py, raw) };
    Ok(any.downcast_into::<PyCapsule>()?)
}

fn from_dlpack<'py>(
    py: Python<'py>,
    capsule: Bound<'py, PyCapsule>,
) -> PyResult<Bound<'py, PyAny>> {
    let torch = PyModule::import(py, "torch")?;
    let dlpack = torch.getattr("utils")?.getattr("dlpack")?;
    dlpack.getattr("from_dlpack")?.call1((capsule,))
}

fn py_dtype<'py>(tensor: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    tensor.getattr("dtype")
}

fn is_decline(py: Python<'_>, err: &PyErr) -> bool {
    let name = err
        .get_type(py)
        .name()
        .ok()
        .and_then(|n| n.to_str().ok().map(str::to_owned))
        .unwrap_or_default();
    matches!(
        name.as_str(),
        "ImportError" | "ModuleNotFoundError" | "NotImplementedError" | "AssertionError"
    )
}

fn py_driver_error(op: &'static str, py: Python<'_>, err: PyErr) -> KernelError {
    let message = err
        .value(py)
        .str()
        .map(|v| v.to_string())
        .unwrap_or_else(|_| "FlashInfer Python bridge failed".to_string());
    KernelError::Driver {
        op,
        code: -1,
        message,
    }
}

fn with_external_stream<'py, T>(
    py: Python<'py>,
    stream: sys::CUstream,
    device_index: u32,
    f: impl FnOnce(Python<'py>) -> PyResult<T>,
) -> PyResult<T> {
    let torch = PyModule::import(py, "torch")?;
    let cuda = torch.getattr("cuda")?;
    let external = cuda
        .getattr("ExternalStream")?
        .call1((stream as usize, device_index as i32))?;
    external.call_method0("__enter__")?;
    let value = f(py);
    let exit = external.call_method1("__exit__", (py.None(), py.None(), py.None()));
    match (value, exit) {
        (Ok(value), Ok(_)) => Ok(value),
        (Err(err), Ok(_)) => Err(err),
        (Ok(_), Err(err)) => Err(err),
        (Err(err), Err(_exit_err)) => Err(err),
    }
}

fn import_gdn<'py>(py: Python<'py>, module: &str, function: &str) -> PyResult<Bound<'py, PyAny>> {
    Ok(PyModule::import(py, module)?.getattr(function)?)
}

fn call_decode_python(
    op: &'static str,
    device: DeviceId,
    shape: &GatedDeltaShape,
    data: &GatedDeltaDecodeData<'_>,
    state: &GatedDeltaState<'_>,
    lc: &LaunchCtx<'_>,
) -> Result<LaunchInfo> {
    let stream = lc
        .stream
        .as_any()
        .downcast_ref::<crate::stream::CudaStreamHandle>()
        .ok_or(KernelError::ForeignHandle {
            op,
            backend: crate::BACKEND_NAME,
        })?
        .raw();
    let batch = data.q.desc.shape.dims[0];
    let hv = shape.num_state_heads() as usize;
    let nq = shape.num_q_heads as usize;
    let nk = shape.num_k_heads as usize;
    let nv = shape.num_v_heads as usize;
    let kd = shape.head_k_dim as usize;
    let vd = shape.head_v_dim as usize;
    let ps = state.pool_size as usize;
    let qdtype = data.q.desc.dtype;

    let result = Python::with_gil(|py| -> PyResult<()> {
        with_external_stream(py, stream, device.index, |py| {
            let torch = PyModule::import(py, "torch")?;
            let q = from_dlpack(
                py,
                dlpack_tensor(py, data.q.ptr, qdtype, &[batch, 1, nq, kd], device.index)?,
            )?;
            let k = from_dlpack(
                py,
                dlpack_tensor(py, data.k.ptr, qdtype, &[batch, 1, nk, kd], device.index)?,
            )?;
            let v = from_dlpack(
                py,
                dlpack_tensor(py, data.v.ptr, qdtype, &[batch, 1, nv, vd], device.index)?,
            )?;
            let output = from_dlpack(
                py,
                dlpack_tensor(py, data.out.ptr, qdtype, &[batch, 1, hv, vd], device.index)?,
            )?;
            let pool = from_dlpack(
                py,
                dlpack_tensor(
                    py,
                    state.pool.ptr,
                    DType::F32,
                    &[ps, hv, vd, kd],
                    device.index,
                )?,
            )?;
            let indices = from_dlpack(
                py,
                dlpack_tensor(py, state.state_indices, DType::I32, &[batch], device.index)?,
            )?;
            let a_log = from_dlpack(
                py,
                dlpack_tensor(py, data.a_log.ptr, DType::F32, &[hv], device.index)?,
            )?;
            let dt_bias = from_dlpack(
                py,
                dlpack_tensor(py, data.dt_bias.ptr, DType::F32, &[hv], device.index)?,
            )?;
            let a_raw = from_dlpack(
                py,
                dlpack_tensor(py, data.a.ptr, DType::F32, &[batch, 1, hv], device.index)?,
            )?;
            let b_raw = from_dlpack(
                py,
                dlpack_tensor(py, data.b.ptr, DType::F32, &[batch, 1, hv], device.index)?,
            )?;
            // FlashInfer's SM90 legacy path requires a/b to share the activation
            // dtype.  The HAL contract keeps these projections in f32, so cast
            // the temporary views on the same external stream before dispatch.
            let q_dtype = py_dtype(&q)?;
            let a = a_raw.call_method1("to", (q_dtype.clone(),))?;
            let b = b_raw.call_method1("to", (q_dtype,))?;
            let func = import_gdn(
                py,
                "flashinfer.gdn_decode",
                "gated_delta_rule_decode_pretranspose",
            )?;
            let kwargs = PyDict::new(py);
            kwargs.set_item("scale", 1.0f32)?;
            kwargs.set_item("output", output)?;
            kwargs.set_item("use_qk_l2norm", false)?;
            kwargs.set_item("initial_state", pool)?;
            kwargs.set_item("initial_state_indices", &indices)?;
            kwargs.set_item("output_state_indices", &indices)?;
            func.call((q, k, v, py.None(), a_log, a, dt_bias, b), Some(&kwargs))?;
            // Keep `torch` alive until after the call; its module owns the CUDA
            // context and stream wrappers used by the JIT launch.
            let _ = torch;
            Ok(())
        })
    });
    match result {
        Ok(()) => Ok(LaunchInfo::with_variant(
            "flashinfer_gdn_decode_pretranspose",
        )),
        Err(err) => Python::with_gil(|py| {
            if is_decline(py, &err) {
                Ok(LaunchInfo::default())
            } else {
                Err(py_driver_error(op, py, err))
            }
        }),
    }
}

fn call_prefill_python(
    op: &'static str,
    device: DeviceId,
    shape: &GatedDeltaShape,
    ragged: &GatedDeltaRagged<'_>,
    data: &GatedDeltaPrefillData<'_>,
    state: &GatedDeltaState<'_>,
    opts: &GatedDeltaPrefillOpts,
    lc: &LaunchCtx<'_>,
) -> Result<LaunchInfo> {
    let stream = lc
        .stream
        .as_any()
        .downcast_ref::<crate::stream::CudaStreamHandle>()
        .ok_or(KernelError::ForeignHandle {
            op,
            backend: crate::BACKEND_NAME,
        })?
        .raw();
    let total = ragged.total_tokens as usize;
    let ns = ragged.num_sequences as usize;
    let hv = shape.num_state_heads() as usize;
    let nq = shape.num_q_heads as usize;
    let nk = shape.num_k_heads as usize;
    let nv = shape.num_v_heads as usize;
    let kd = shape.head_k_dim as usize;
    let vd = shape.head_v_dim as usize;
    let ps = state.pool_size as usize;
    let qdtype = data.q.desc.dtype;

    let result = Python::with_gil(|py| -> PyResult<()> {
        with_external_stream(py, stream, device.index, |py| {
            let q = from_dlpack(
                py,
                dlpack_tensor(py, data.q.ptr, qdtype, &[total, nq, kd], device.index)?,
            )?;
            let k = from_dlpack(
                py,
                dlpack_tensor(py, data.k.ptr, qdtype, &[total, nk, kd], device.index)?,
            )?;
            let v = from_dlpack(
                py,
                dlpack_tensor(py, data.v.ptr, qdtype, &[total, nv, vd], device.index)?,
            )?;
            let g = from_dlpack(
                py,
                dlpack_tensor(py, data.g.ptr, DType::F32, &[total, hv], device.index)?,
            )?;
            let beta = from_dlpack(
                py,
                dlpack_tensor(py, data.beta.ptr, DType::F32, &[total, hv], device.index)?,
            )?;
            let output = from_dlpack(
                py,
                dlpack_tensor(py, data.out.ptr, qdtype, &[total, hv, vd], device.index)?,
            )?;
            let pool = from_dlpack(
                py,
                dlpack_tensor(
                    py,
                    state.pool.ptr,
                    DType::F32,
                    &[ps, hv, vd, kd],
                    device.index,
                )?,
            )?;
            let cu_seqlens = from_dlpack(
                py,
                dlpack_tensor(py, ragged.cu_seqlens, DType::I32, &[ns + 1], device.index)?,
            )?;
            let func = import_gdn(py, "flashinfer.gdn_prefill", "chunk_gated_delta_rule")?;
            let kwargs = PyDict::new(py);
            kwargs.set_item("g", g)?;
            kwargs.set_item("beta", beta)?;
            kwargs.set_item("scale", 1.0f32)?;
            if opts.use_initial_state {
                kwargs.set_item("initial_state", &pool)?;
            } else {
                kwargs.set_item("initial_state", py.None())?;
            }
            kwargs.set_item("output_final_state", true)?;
            kwargs.set_item("cu_seqlens", cu_seqlens)?;
            kwargs.set_item("use_qk_l2norm_in_kernel", false)?;
            kwargs.set_item("output", output)?;
            kwargs.set_item("output_state", pool)?;
            kwargs.set_item("use_cp", false)?;
            func.call((q, k, v), Some(&kwargs))?;
            Ok(())
        })
    });
    match result {
        Ok(()) => Ok(LaunchInfo::with_variant("flashinfer_gdn_chunk_sm90")),
        Err(err) => Python::with_gil(|py| {
            if is_decline(py, &err) {
                Ok(LaunchInfo::default())
            } else {
                Err(py_driver_error(op, py, err))
            }
        }),
    }
}

/// Attempts the FlashInfer decode path. `Ok(None)` means the caller should use
/// its normal native implementation.
pub(crate) fn try_decode(
    op: &'static str,
    arch_major: u32,
    device: DeviceId,
    shape: &GatedDeltaShape,
    data: &GatedDeltaDecodeData<'_>,
    state: &GatedDeltaState<'_>,
    lc: &LaunchCtx<'_>,
) -> Result<Option<LaunchInfo>> {
    // The tested FlashInfer legacy kernel vector-loads q/k/v as BF16 even
    // though its Python API accepts FP16. Passing FP16 silently misreads the
    // activations. CuTe also cannot infer a dynamic gate layout's leading
    // dimension when batch = HV = 1. Both cases must use native decode.
    let batch = data.q.desc.shape.dims[0];
    if arch_major < 9
        || data.q.desc.dtype != DType::Bf16
        || state.pool.desc.dtype != DType::F32
        || shape.head_k_dim != 128
        || shape.head_v_dim != 128
        || batch == 0
        || (batch == 1 && shape.num_state_heads() == 1)
    {
        return Ok(None);
    }
    match call_decode_python(op, device, shape, data, state, lc)? {
        info @ LaunchInfo {
            variant: Some(_), ..
        } => Ok(Some(info)),
        _ => Ok(None),
    }
}

/// Attempts the FlashInfer SM90 prefill path. Indexed pools are intentionally
/// declined because FlashInfer only wires `state_indices` on SM100/SM103.
pub(crate) fn try_prefill(
    op: &'static str,
    arch_major: u32,
    device: DeviceId,
    shape: &GatedDeltaShape,
    ragged: &GatedDeltaRagged<'_>,
    data: &GatedDeltaPrefillData<'_>,
    state: &GatedDeltaState<'_>,
    opts: &GatedDeltaPrefillOpts,
    lc: &LaunchCtx<'_>,
) -> Result<Option<LaunchInfo>> {
    let sequential = state.pool_size as usize == ragged.num_sequences as usize
        && state
            .state_indices_host
            .iter()
            .enumerate()
            .all(|(i, &slot)| slot == i as i32);
    if arch_major != 9
        || data.q.desc.dtype != DType::F16 && data.q.desc.dtype != DType::Bf16
        || state.pool.desc.dtype != DType::F32
        || shape.head_k_dim != 128
        || shape.head_v_dim != 128
        || ragged.num_sequences == 0
        || !sequential
    {
        return Ok(None);
    }
    match call_prefill_python(op, device, shape, ragged, data, state, opts, lc)? {
        info @ LaunchInfo {
            variant: Some(_), ..
        } => Ok(Some(info)),
        _ => Ok(None),
    }
}
