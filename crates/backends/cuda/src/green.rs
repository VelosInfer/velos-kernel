//! CUDA green contexts: hard partitions of the device's SMs.
//!
//! Implements [`ComputePartition`] over `cuDevSmResourceSplitByCount` +
//! `cuGreenCtxCreate` (CUDA 12.4+). Work submitted on a stream created from a
//! green context only ever occupies that partition's SMs, which is what makes
//! prefill and decode co-location a hardware guarantee instead of a scheduling
//! hope.
//!
//! Like `vmem.rs`, cudarc has no safe wrapper for any of this, so the calls go
//! through `sys::` and [`check`](crate::error::check). Two constants are spelled
//! numerically rather than by symbol (`CU_GREEN_CTX_DEFAULT_STREAM`,
//! `CU_STREAM_NON_BLOCKING`): they are the newest part of the header and the
//! cheapest thing to get wrong if cudarc names them differently.
//!
//! Availability is a *driver version* property — 12.4 is the floor — which
//! `context.rs` probes before constructing this, so
//! `FeatureSet::compute_partitioning` never over-promises.

use std::ffi::c_uint;
use std::sync::Arc;

use cudarc::driver::{CudaContext, sys};
use hal_api::device::DeviceId;
use hal_api::error::{KernelError, Result};
use hal_api::stream::{ComputePartition, Stream, StreamContext, StreamPriority};

use crate::error::{check, map_driver};
use crate::stream::{CudaStreamHandle, PriorityRange, STREAM_NON_BLOCKING};

/// `CU_GREEN_CTX_DEFAULT_STREAM` from `cuda.h`: currently the only legal flag —
/// a green context must own a default stream.
const GREEN_CTX_DEFAULT_STREAM: c_uint = 0x1;

/// Minimum driver version exposing green contexts (CUDA 12.4).
pub(crate) const MIN_DRIVER_VERSION: i32 = 12_040;

/// An owned `CUgreenCtx`. Destroying it while streams made from it are still
/// alive is undefined, so every stream holds an `Arc` of this.
pub(crate) struct GreenCtx {
    raw: sys::CUgreenCtx,
    current: sys::CUcontext,
    pub(crate) units: u32,
    pub(crate) cublas: Option<crate::ffi::cublas::Cublas>,
}

impl Drop for GreenCtx {
    fn drop(&mut self) {
        if let Some(cublas) = self.cublas.take() {
            if let Ok(_binding) = self.enter("green_context.drop") {
                drop(cublas);
            } else {
                std::mem::forget(cublas);
            }
        }
        let _ = unsafe { sys::cuGreenCtxDestroy(self.raw) };
    }
}

// SAFETY: a `CUgreenCtx` is an opaque driver handle, valid from any thread and
// not tied to the thread's current context (unlike the raw `result::*` calls).
unsafe impl Send for GreenCtx {}
unsafe impl Sync for GreenCtx {}

struct Binding {
    previous: Option<sys::CUcontext>,
}

impl StreamContext for Binding {}

impl Drop for Binding {
    fn drop(&mut self) {
        if let Some(previous) = self.previous {
            let _ = unsafe { sys::cuCtxSetCurrent(previous) };
        }
    }
}

impl GreenCtx {
    pub(crate) fn enter(&self, op: &'static str) -> Result<impl StreamContext + '_> {
        enter_context(op, self.current)
    }
}

pub(crate) fn enter_context(op: &'static str, current: sys::CUcontext) -> Result<impl StreamContext> {
    let mut previous = std::ptr::null_mut();
    check(op, unsafe { sys::cuCtxGetCurrent(&mut previous) })?;
    let previous = if previous != current {
        check(op, unsafe { sys::cuCtxSetCurrent(current) })?;
        Some(previous)
    } else {
        None
    };
    Ok(Binding { previous })
}

/// Reads the SM resource of a device, which is the input to every split.
fn sm_resource(op: &'static str, cu_device: sys::CUdevice) -> Result<sys::CUdevResource> {
    // SAFETY: out-param is fully initialised by the driver on success.
    let mut res: sys::CUdevResource = unsafe { std::mem::zeroed() };
    check(op, unsafe {
        sys::cuDeviceGetDevResource(
            cu_device,
            &mut res,
            sys::CUdevResourceType::CU_DEV_RESOURCE_TYPE_SM,
        )
    })?;
    Ok(res)
}

/// How many groups the device would produce for `min_count` SMs each.
///
/// Passing a null `result` makes this a pure query, which is how the driver
/// exposes "what would a split look like" without committing to one.
fn group_count(op: &'static str, input: &sys::CUdevResource, min_count: c_uint) -> Result<u32> {
    let mut nb_groups: c_uint = 0;
    check(op, unsafe {
        sys::cuDevSmResourceSplitByCount(
            std::ptr::null_mut(),
            &mut nb_groups,
            input,
            std::ptr::null_mut(),
            0,
            min_count,
        )
    })?;
    Ok(nb_groups)
}

/// Everything a cut needs besides the resource being cut, shared by the device
/// root and every partition carved out of it.
struct CutCtx {
    device: DeviceId,
    /// Kept so raw driver calls run against the right primary context.
    ctx: Arc<CudaContext>,
    cu_device: sys::CUdevice,
    /// The device's SM granularity, probed once. A device property, so it stays
    /// the same however deep the cutting goes.
    min_units: u32,
    /// The device's stream-priority window, so every partition can honour
    /// `StreamPriority` without re-querying.
    priorities: PriorityRange,
}

impl CutCtx {
    fn bind(&self, op: &'static str) -> Result<()> {
        self.ctx.bind_to_thread().map_err(|e| map_driver(op, e))
    }

    /// Wraps one SM resource into a green context the engine can submit to.
    fn green_context(
        self: &Arc<Self>,
        op: &'static str,
        mut resource: sys::CUdevResource,
        units: u32,
    ) -> Result<Arc<dyn ComputePartition>> {
        let mut desc: sys::CUdevResourceDesc = std::ptr::null_mut();
        check(op, unsafe {
            sys::cuDevResourceGenerateDesc(&mut desc, &mut resource, 1)
        })?;
        let mut raw: sys::CUgreenCtx = std::ptr::null_mut();
        check(op, unsafe {
            sys::cuGreenCtxCreate(&mut raw, desc, self.cu_device, GREEN_CTX_DEFAULT_STREAM)
        })?;
        let mut green = GreenCtx { raw, current: std::ptr::null_mut(), units, cublas: None };
        check(op, unsafe { sys::cuCtxFromGreenCtx(&mut green.current, green.raw) })?;
        green.cublas = Some(crate::ffi::cublas::Cublas::for_current_context(units));
        Ok(Arc::new(CudaPartition {
            cut: self.clone(),
            units,
            green: Arc::new(green),
        }))
    }

    /// The one cutting primitive: takes `units` out of `input`, which is the
    /// whole device at the root and an existing partition below it.
    fn cut(
        self: &Arc<Self>,
        op: &'static str,
        input: &sys::CUdevResource,
        total_units: u32,
        units: u32,
    ) -> Result<(Arc<dyn ComputePartition>, Arc<dyn ComputePartition>)> {
        if units == 0 || units >= total_units {
            return Err(KernelError::InvalidArgument {
                op,
                detail: format!(
                    "{units} units leaves nothing for the remainder; expected 1..{total_units}"
                ),
            });
        }
        self.bind(op)?;

        // One group of at least `units`, and the leftover handed back through
        // `remaining` rather than discarded — that leftover *is* the second
        // partition, which is what makes this primitive asymmetric.
        // SAFETY: both out-params are plain C structs the driver fills; zeroed
        // is a valid initial state.
        let mut group: sys::CUdevResource = unsafe { std::mem::zeroed() };
        let mut remaining: sys::CUdevResource = unsafe { std::mem::zeroed() };
        let mut nb_groups: c_uint = 1;
        check(op, unsafe {
            sys::cuDevSmResourceSplitByCount(
                &mut group,
                &mut nb_groups,
                input,
                &mut remaining,
                0,
                units,
            )
        })?;
        if nb_groups < 1 {
            return Err(KernelError::UnsupportedConfig {
                op,
                detail: format!("cannot carve {units} SMs out of {total_units}"),
            });
        }

        // Read the actual allocation after the driver's alignment rules.
        let count = |res: &sys::CUdevResource| {
            if res.type_ == sys::CUdevResourceType::CU_DEV_RESOURCE_TYPE_SM {
                // SAFETY: the resource type discriminant identifies the SM member.
                unsafe { res.__bindgen_anon_1.sm.smCount }
            } else {
                0
            }
        };
        let (taken, rest) = (count(&group), count(&remaining));
        if taken < units || rest == 0 {
            return Err(KernelError::UnsupportedConfig {
                op,
                detail: format!(
                    "requested {units} of {total_units} SMs, driver split returned {taken} and {rest}",
                ),
            });
        }
        Ok((
            self.green_context(op, group, taken)?,
            self.green_context(op, remaining, rest)?,
        ))
    }
}

pub(crate) struct CudaRootPartition {
    cut: Arc<CutCtx>,
    total_units: u32,
    /// Whole-device SM resource, probed once: it is the root every cut starts
    /// from, and re-querying it per call bought nothing.
    resource: sys::CUdevResource,
}

impl CudaRootPartition {
    pub(crate) fn new(
        device: DeviceId,
        ctx: Arc<CudaContext>,
        cu_device: sys::CUdevice,
        total_units: u32,
        priorities: PriorityRange,
    ) -> Result<Self> {
        const OP: &str = "compute_partitioning";
        ctx.bind_to_thread().map_err(|e| map_driver(OP, e))?;
        let resource = sm_resource(OP, cu_device)?;
        // Ask for the finest split the device allows; the group count it comes
        // back with is what its SM granularity actually is. Plain division, not
        // `div_ceil`: with 132 SMs at a granularity of 8 the driver reports 16
        // groups (16 x 8 = 128, 4 left over), and rounding up would answer 9
        // where the true minimum is 8 — which would make callers skip a legal
        // partition size. A device that reports nothing usable is treated as
        // having no constraint.
        let finest = group_count(OP, &resource, 1).unwrap_or(0);
        // `checked_div` folds in the "device reported nothing usable" case
        // (`finest == 0`), which means no constraint, hence 1.
        let min_units = total_units.checked_div(finest).unwrap_or(0).max(1);
        Ok(Self {
            cut: Arc::new(CutCtx {
                device,
                ctx,
                cu_device,
                min_units,
                priorities,
            }),
            total_units,
            resource,
        })
    }
}

impl ComputePartition for CudaRootPartition {
    fn device(&self) -> DeviceId {
        self.cut.device
    }

    fn compute_units(&self) -> u32 {
        self.total_units
    }

    fn min_partition_units(&self) -> u32 {
        self.cut.min_units
    }

    /// The root owns every SM, so there is nothing to confine work to and no
    /// green context is created for it: an ordinary stream already covers the
    /// whole device.
    fn create_stream(&self, priority: StreamPriority) -> Result<Arc<dyn Stream>> {
        const OP: &str = "root_partition.create_stream";
        self.cut.bind(OP)?;
        CudaStreamHandle::create(
            OP,
            self.cut.device,
            priority,
            self.cut.priorities,
            self.cut.ctx.clone(),
        )
    }

    fn split_off(
        &self,
        units: u32,
    ) -> Result<(Arc<dyn ComputePartition>, Arc<dyn ComputePartition>)> {
        self.cut.cut(
            "root_partition.split_off",
            &self.resource,
            self.total_units,
            units,
        )
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

struct CudaPartition {
    cut: Arc<CutCtx>,
    units: u32,
    green: Arc<GreenCtx>,
}

impl ComputePartition for CudaPartition {
    fn device(&self) -> DeviceId {
        self.cut.device
    }

    /// The SM count returned by the driver after rounding the split.
    fn compute_units(&self) -> u32 {
        self.units
    }

    fn min_partition_units(&self) -> u32 {
        self.cut.min_units
    }

    fn create_stream(&self, priority: StreamPriority) -> Result<Arc<dyn Stream>> {
        const OP: &str = "partition.create_stream";
        let mut raw: sys::CUstream = std::ptr::null_mut();
        // `CU_STREAM_NON_BLOCKING` is mandatory here, not a choice.
        check(OP, unsafe {
            sys::cuGreenCtxStreamCreate(
                &mut raw,
                self.green.raw,
                STREAM_NON_BLOCKING,
                self.cut.priorities.value(priority),
            )
        })?;
        Ok(Arc::new(CudaStreamHandle::new(
            self.cut.device,
            priority,
            raw,
            self.green.clone(),
        )))
    }

    fn split_off(
        &self,
        units: u32,
    ) -> Result<(Arc<dyn ComputePartition>, Arc<dyn ComputePartition>)> {
        const OP: &str = "partition.split_off";
        self.cut.bind(OP)?;
        // Split results cannot be split again directly. Query the resource of
        // the instantiated context to obtain a valid input for the next cut.
        let mut resource: sys::CUdevResource = unsafe { std::mem::zeroed() };
        check(OP, unsafe {
            sys::cuGreenCtxGetDevResource(self.green.raw, &mut resource, sys::CUdevResourceType::CU_DEV_RESOURCE_TYPE_SM)
        })?;
        self.cut.cut(OP, &resource, self.units, units)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}
