//! Thin build script for the optional `flashinfer` and `deepgemm` features.
//!
//! The heavy nvcc compilation lives in `scripts/build_*.sh`, not here: a
//! `cargo build` must never silently kick off a multi-minute CUDA compile, and
//! CI / toolkit-less hosts must stay buildable. So this script only *links*
//! prebuilt artifacts and, when one is absent, fails with an actionable message
//! pointing at the relevant script. With both features off it does nothing.

use std::path::PathBuf;

fn main() {
    link_flashinfer();
    link_deepgemm();
}

/// Links the offline-compiled FlashInfer attention archive under the
/// `flashinfer` feature.
fn link_flashinfer() {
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
    // Per-feature stamp: flashinfer and deepgemm cache into the same prebuilt/
    // dir, so each owns its own stamp file — a shared stamp.txt would let one
    // feature's build invalidate the other's cache on every alternating build.
    let stamp = prebuilt_dir.join("stamp.flashinfer.txt");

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
    link_cuda_runtime_dir();
}

/// Links the offline-compiled DeepGEMM grouped-FP8-GEMM archive under the
/// `deepgemm` feature, and exports the path of the generated routing table
/// (`deepgemm_variants.rs`) that `src/deepgemm.rs` `include!`s.
fn link_deepgemm() {
    if std::env::var_os("CARGO_FEATURE_DEEPGEMM").is_none() {
        return;
    }

    let arch = std::env::var("DEEPGEMM_ARCH").unwrap_or_else(|_| "sm90".to_string());

    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let prebuilt_dir = std::env::var_os("DEEPGEMM_PREBUILT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest_dir.join("prebuilt").join(&arch));

    let lib = prebuilt_dir.join("libdeepgemm_ffi.a");
    // Per-feature stamp (see link_flashinfer): its own file, not the shared
    // stamp.txt, so alternating flashinfer/deepgemm builds don't thrash caches.
    let stamp = prebuilt_dir.join("stamp.deepgemm.txt");
    // The routing table captured from DeepGEMM's SM90 heuristic, `include!`d by
    // src/deepgemm.rs via the DEEPGEMM_VARIANTS_RS env var set below.
    let variants = prebuilt_dir.join("deepgemm_variants.rs");

    println!("cargo:rerun-if-changed={}", stamp.display());
    println!("cargo:rerun-if-changed={}", variants.display());
    println!("cargo:rerun-if-env-changed=DEEPGEMM_PREBUILT_DIR");
    println!("cargo:rerun-if-env-changed=DEEPGEMM_ARCH");

    if !lib.exists() || !variants.exists() {
        panic!(
            "\n\
             deepgemm feature is on but the prebuilt artifacts are missing:\n  \
             {}\n  {}\n\n\
             Build them once (needs the CUDA toolkit + Python + torch + DeepGEMM):\n  \
             ./scripts/build_deepgemm.sh {arch}\n\n\
             It drives DeepGEMM's SM90 JIT offline, compiles the emitted kernels\n\
             into the archive, and captures the m->variant routing table. Results\n\
             cache under prebuilt/{arch}/ and are skipped on later builds;\n\
             `cargo clean` does not remove them.\n",
            lib.display(),
            variants.display()
        );
    }

    // src/deepgemm.rs: `include!(env!(\"DEEPGEMM_VARIANTS_RS\"))`.
    println!("cargo:rustc-env=DEEPGEMM_VARIANTS_RS={}", variants.display());

    println!("cargo:rustc-link-search=native={}", prebuilt_dir.display());
    println!("cargo:rustc-link-lib=static=deepgemm_ffi");
    // Same toolkit-linking rationale as flashinfer: offline-AOT C++/CUDA, so the
    // C++ + CUDA runtimes are pulled in only behind this opt-in feature.
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-link-lib=dylib=cudart");
    // Unlike flashinfer, the generated launchers build their TMA descriptors with
    // the CUDA *driver* API (`cuTensorMapEncodeTiled`), which lives in libcuda.so,
    // not cudart — so the driver library must be linked too.
    println!("cargo:rustc-link-lib=dylib=cuda");
    link_cuda_runtime_dir();
}

/// Adds the CUDA runtime library directory to the link search path, from
/// `CUDA_HOME`/`CUDA_PATH` or the conventional default.
fn link_cuda_runtime_dir() {
    if let Ok(cuda_home) = std::env::var("CUDA_HOME").or_else(|_| std::env::var("CUDA_PATH")) {
        println!("cargo:rustc-link-search=native={cuda_home}/lib64");
    } else {
        println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    }
}
