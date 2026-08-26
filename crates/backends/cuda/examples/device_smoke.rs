//! Plumbing smoke test for the CUDA backend (no kernels involved).
//!
//! Exercises the whole driver-API path this crate implements — discovery,
//! primary-context creation, the raw allocator, memory reporting, stream
//! synchronisation — without touching any operator (`rms_norm` is still a
//! stub). It is deliberately harmless off-GPU: with no CUDA device visible it
//! prints a line and exits `Ok`.
//!
//! Run on a CUDA host with:
//!
//! ```text
//! cargo run -p hal_api_cuda --features cuda --example device_smoke
//! ```

use hal_api::backend::KernelBackend;
use hal_api::error::Result;
use hal_api::memory::MemoryKind;
use hal_api_cuda::CudaBackend;

fn main() -> Result<()> {
    // 1. Discovery — empty (not an error) when no driver/GPU is present.
    let backend = CudaBackend;
    let devices = backend.devices()?;
    let Some(&device) = devices.first() else {
        println!("no CUDA device visible — plumbing compiled, nothing to exercise");
        return Ok(());
    };

    // 2. Static properties without opening a context.
    let props = backend.device_properties(device)?;
    println!("device   : {:?}", device);
    println!("name     : {} ({})", props.name, props.arch);
    println!("memory   : {} MiB, {} SMs", props.total_memory >> 20, props.compute_units);

    // 3. Open the device — explicit primary-context creation.
    let ctx = backend.open(device)?;
    println!("caps     : op_groups={:?}", ctx.capabilities().op_groups);

    // 4. Raw allocate → report → deallocate (memory owned by the caller;
    //    Allocation has no Drop, §3.2).
    let alloc = ctx.allocator();
    let buf = alloc.allocate(1 << 20, 256, MemoryKind::Device)?;
    let info = alloc.memory_info()?;
    println!(
        "alloc    : {} bytes @ base=0x{:x}; device free {} MiB / {} MiB",
        buf.size,
        buf.ptr.base,
        info.available >> 20,
        info.total >> 20,
    );

    // 5. Async contract close-out on the default stream, then release.
    ctx.default_stream().synchronize()?;
    unsafe { alloc.deallocate(buf)? };

    println!("smoke OK : discovery -> open -> alloc -> sync -> free");
    Ok(())
}
