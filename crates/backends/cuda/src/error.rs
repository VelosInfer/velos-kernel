//! Mapping `cudarc`'s `DriverError` onto the interface's [`KernelError`].
//!
//! Every vendor failure crosses the kernel/engine boundary as
//! [`KernelError::Driver`], carrying the numeric CUDA status and the driver's
//! own message so the engine can log and route without knowing CUDA
//! (`error.rs`: backends never panic across this boundary).

use cudarc::driver::DriverError;
use hal_api::error::KernelError;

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
