//! Build script for the root `velos-kernel` package — whose only artifacts are
//! the centralized operator tests under `tests/`.
//!
//! Its sole job is a runtime-path fix for NCCL, and only for the override case.
//! `hal_api_cuda`'s build script, when `NCCL_LIB_DIR`/`NCCL_HOME` points it at a
//! pip wheel or custom prefix, links `libnccl.so.2` verbatim and bakes an rpath
//! — but `cargo:rustc-link-arg` is package-local: it reaches that crate's own
//! artifacts, never a *downstream* binary. The binary that actually dlopens
//! NCCL at run time is `tests/collective_all_reduce.rs`, compiled as part of
//! THIS package — so without re-emitting the rpath here it fails with
//! `libnccl.so.2: cannot open shared object file` unless the caller exports
//! `LD_LIBRARY_PATH`. We mirror the backend's override resolution and emit
//! `rustc-link-arg-tests` (test targets only) so `cargo test --features nccl`
//! works out of the box, matching the backend script's "without LD_LIBRARY_PATH"
//! intent.
//!
//! With no override set, the backend links the *system* package (bare
//! `libnccl.so` on the standard search path, registered with ldconfig): the
//! loader finds it on its own, so there is no rpath to propagate and this script
//! emits nothing. It also emits nothing on a default (non-`nccl`) build.

use std::path::PathBuf;

fn main() {
    if std::env::var_os("CARGO_FEATURE_NCCL").is_none() {
        return;
    }

    println!("cargo:rerun-if-env-changed=NCCL_LIB_DIR");
    println!("cargo:rerun-if-env-changed=NCCL_HOME");

    // Same precedence as crates/backends/cuda/build.rs: an explicit
    // NCCL_LIB_DIR, else NCCL_HOME/lib. With neither set the backend links the
    // system package, which ldconfig resolves at run time with no rpath — so
    // there is nothing to propagate to the test binaries here.
    let Some(lib_dir) = std::env::var_os("NCCL_LIB_DIR")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("NCCL_HOME").map(|h| PathBuf::from(h).join("lib")))
    else {
        return;
    };

    // If the dir is absent the backend build script has already failed with a
    // pointed message, so stay quiet rather than double-reporting.
    if lib_dir.join("libnccl.so.2").exists() {
        // Test binaries only — the root package ships no lib or bin target.
        println!("cargo:rustc-link-arg-tests=-Wl,-rpath,{}", lib_dir.display());
    }
}
