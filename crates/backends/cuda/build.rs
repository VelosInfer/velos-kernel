//! Thin build script for the optional `flashinfer` feature.
//!
//! The heavy nvcc compilation lives in `scripts/build_flashinfer.sh`, not here:
//! a `cargo build` must never silently kick off a multi-minute CUDA compile, and
//! CI / toolkit-less hosts must stay buildable. So this script only *links* a
//! prebuilt artifact and, when it is absent, fails with an actionable message
//! pointing at the script. With the `flashinfer` feature off it does nothing.

use std::path::PathBuf;

fn main() {
    if std::env::var_os("CARGO_FEATURE_FLASHINFER").is_none() {
        return;
    }

    // Target arch we ship for. Single-arch for now (H20 / Hopper = sm90).
    let arch = std::env::var("FLASHINFER_ARCH").unwrap_or_else(|_| "sm90".to_string());

    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    // Allow an out-of-tree cache (CI artifact download) to override the default.
    let prebuilt_dir = std::env::var_os("FLASHINFER_PREBUILT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest_dir.join("prebuilt").join(&arch));

    let lib = prebuilt_dir.join("libflashinfer_ffi.a");
    let stamp = prebuilt_dir.join("stamp.txt");

    // Rebuild only when the artifact or its stamp changes — never on source edits,
    // since the script owns compilation.
    println!("cargo:rerun-if-changed={}", stamp.display());
    println!("cargo:rerun-if-env-changed=FLASHINFER_PREBUILT_DIR");
    println!("cargo:rerun-if-env-changed=FLASHINFER_ARCH");

    if !lib.exists() {
        panic!(
            "\n\
             flashinfer feature is on but the prebuilt library is missing:\n  \
             {}\n\n\
             Build it once (needs the CUDA toolkit + a populated submodule):\n  \
             ./scripts/build_flashinfer.sh {arch}\n\n\
             It caches the result under prebuilt/{arch}/ and is skipped on later\n\
             builds. `cargo clean` does not remove it.\n",
            lib.display()
        );
    }

    println!("cargo:rustc-link-search=native={}", prebuilt_dir.display());
    println!("cargo:rustc-link-lib=static=flashinfer_ffi");
    // The wrapper is CUDA C++: it needs the C++ runtime and the CUDA runtime.
    // This is why the dependency is quarantined behind the `flashinfer` feature —
    // the default `cuda` build stays dlopen-only / zero-toolkit.
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-link-lib=dylib=cudart");
    if let Ok(cuda_home) = std::env::var("CUDA_HOME").or_else(|_| std::env::var("CUDA_PATH")) {
        println!("cargo:rustc-link-search=native={}/lib64", cuda_home);
    } else {
        println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    }
}
