//! Compile-time checks for public threading boundaries and implementor trait objects.
//! These tests do not stand in for future execution conformance tests.

use std::sync::Arc;
use velos_runtime::backend::*;
use velos_runtime::interop::{CommandEncoder, ReplayCommand};
use velos_runtime::*;

fn shared<T: Send + Sync + Clone + 'static>() {}

#[test]
fn shared_handle_thread_contracts() {
    shared::<Device>();
    shared::<Region>();
    shared::<BufferSlice>();
    shared::<Stream>();
    shared::<Event>();
    shared::<TimedEvent>();
    shared::<GraphPool>();
    shared::<Graph>();
    shared::<GraphExec>();
    shared::<Module>();
    shared::<Function>();
    shared::<KernelArgs>();
}

#[test]
fn backend_contracts_are_dyn_compatible() {
    let _: Option<Arc<dyn DeviceBackend>> = None;
    let _: Option<Arc<dyn RegionBackend>> = None;
    let _: Option<Arc<dyn StreamBackend>> = None;
    let _: Option<Arc<dyn EventBackend>> = None;
    let _: Option<Arc<dyn TimedEventBackend>> = None;
    let _: Option<Arc<dyn GraphPoolBackend>> = None;
    let _: Option<Box<dyn RecordingBackend>> = None;
    let _: Option<Arc<dyn GraphBackend>> = None;
    let _: Option<Arc<dyn GraphExecBackend>> = None;
    let _: Option<Arc<dyn ModuleBackend>> = None;
    let _: Option<Arc<dyn FunctionBackend>> = None;
    let _: Option<Arc<dyn ReplayCommand>> = None;
    let _: Option<&mut dyn CommandEncoder> = None;
    let _: Option<&dyn Platform> = None;
}
