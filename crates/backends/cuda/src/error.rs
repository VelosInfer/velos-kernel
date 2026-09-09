//! Mapping `cudarc`'s `DriverError` onto the interface's [`KernelError`].
//!
//! Every vendor failure crosses the kernel/engine boundary as
//! [`KernelError::Driver`], carrying the numeric CUDA status and the driver's
//! own message so the engine can log and route without knowing CUDA
//! (`error.rs`: backends never panic across this boundary).

use cudarc::driver::{DriverError, sys};
use hal_api::error::{KernelError, Result};

/// Turns a `cudarc` driver failure into a [`KernelError::Driver`] tagged with
/// the logical operation name.
///
/// `DriverError` wraps a `CUresult`; we surface its discriminant as `code` and
/// its `Debug` form as `message`. (If a future cudarc changes the wrapper's
/// shape, this is the one spot to adjust.)
pub(crate) fn map_driver(op: &'static str, err: DriverError) -> KernelError {
    KernelError::Driver {
        op,
        code: err.0 as i64,
        message: format!("{err:?}"),
    }
}

/// [`map_driver`] for the raw `sys::` calls, which return a bare `CUresult`
/// instead of cudarc's `Result`.
///
/// Used by the parts of this backend that reach past cudarc's safe surface
/// because it has none for them yet (virtual memory, green contexts).
pub(crate) fn check(op: &'static str, status: sys::CUresult) -> Result<()> {
    if status == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(map_driver(op, DriverError(status)))
    }
}
