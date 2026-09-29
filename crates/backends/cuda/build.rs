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
    link_native_kernels();
    link_velos_kernels();
    link_deepgemm();
    link_nccl();
}

/// Links the archive produced by `scripts/build_cuda_kernels.sh`.  This is
/// separate from the older `velos_kernels` feature: the upstream archive only
/// contains the elementwise/transform/quant shim, while this archive also
/// contains the native Gated Delta and RMSNorm translation units.
fn link_native_kernels() {
    if std::env::var_os("CARGO_FEATURE_NATIVE_KERNELS").is_none() {
        return;
    }

    let arch = std::env::var("VELOS_CUDA_ARCH")
        .or_else(|_| std::env::var("FLASHINFER_ARCH"))
        .unwrap_or_else(|_| "sm90".to_string());
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let prebuilt_dir = std::env::var_os("VELOS_PREBUILT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest_dir.join("prebuilt").join(&arch));
    let lib = prebuilt_dir.join("libvelos_gdn_kernels.a");
    let stamp = prebuilt_dir.join("stamp.gdn.txt");

    println!("cargo:rerun-if-changed={}", stamp.display());
    println!("cargo:rerun-if-env-changed=VELOS_PREBUILT_DIR");
    println!("cargo:rerun-if-env-changed=VELOS_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=FLASHINFER_ARCH");
    if !lib.exists() {
        panic!(
            "\n\
             native-kernels feature is on but the prebuilt library is missing:\n  \
             {}\n\n\
             Build it once (needs the CUDA toolkit):\n  \
             ./scripts/build_cuda_kernels.sh {arch}\n\n\
             It caches the result under prebuilt/{arch}/.\n",
            lib.display()
        );
    }

    println!("cargo:rustc-link-search=native={}", prebuilt_dir.display());
    println!("cargo:rustc-link-lib=static=velos_gdn_kernels");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-link-lib=dylib=cudart");
    link_cuda_runtime_dir();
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

/// Links the offline-compiled Velos hand-written kernels archive under the
/// `velos_kernels` feature.
///
/// Same offline-AOT model as flashinfer, but our own kernels
/// (`csrc/velos_kernels.cu`, currently the vectorised elementwise add). It needs
/// none of FlashInfer's include tree, so its build is a plain seconds-long nvcc
/// compile — kept independent of the `flashinfer` feature on purpose.
fn link_velos_kernels() {
    if std::env::var_os("CARGO_FEATURE_VELOS_KERNELS").is_none() {
        return;
    }

    let arch = std::env::var("VELOS_KERNELS_ARCH").unwrap_or_else(|_| "sm90".to_string());

    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let prebuilt_dir = std::env::var_os("VELOS_KERNELS_PREBUILT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest_dir.join("prebuilt").join(&arch));

    let lib = prebuilt_dir.join("libvelos_kernels.a");
    // Per-feature stamp (see link_flashinfer): its own file so alternating builds
    // between features don't thrash each other's cache.
    let stamp = prebuilt_dir.join("stamp.velos_kernels.txt");

    println!("cargo:rerun-if-changed={}", stamp.display());
    println!("cargo:rerun-if-env-changed=VELOS_KERNELS_PREBUILT_DIR");
    println!("cargo:rerun-if-env-changed=VELOS_KERNELS_ARCH");

    if !lib.exists() {
        panic!(
            "\n\
             velos_kernels feature is on but the prebuilt library is missing:\n  \
             {}\n\n\
             Build it once (needs the CUDA toolkit only — no submodules):\n  \
             ./scripts/build_velos_kernels.sh {arch}\n\n\
             It caches the result under prebuilt/{arch}/ and is skipped on later\n\
             builds. `cargo clean` does not remove it.\n",
            lib.display()
        );
    }

    println!("cargo:rustc-link-search=native={}", prebuilt_dir.display());
    println!("cargo:rustc-link-lib=static=velos_kernels");
    // CUDA C++: needs the C++ runtime and the CUDA runtime, same as flashinfer.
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

/// Links NCCL for the `nccl` (Collective) feature.
///
/// Unlike flashinfer / deepgemm there is no offline nvcc archive: NCCL ships a
/// plain C ABI in `libnccl.so.2`, so this just points the linker at it. Two
/// paths:
///
/// * **default — the system package** (`libnccl2` + `libnccl-dev`, e.g. from
///   NVIDIA's CUDA apt repo). It installs into the linker's standard search
///   path, registers with ldconfig, and ships a bare `libnccl.so` symlink, so a
///   plain `-lnccl` resolves at link time and the loader finds the runtime on
///   its own — no search path, no rpath.
/// * **override — `NCCL_LIB_DIR` / `NCCL_HOME`** for a pip wheel or a custom
///   prefix. Those layouts ship only the versioned SONAME `libnccl.so.2` (no
///   bare `.so`) and sit outside the default search path, so it is linked
///   verbatim and its directory is baked into the rpath so it loads without
///   `LD_LIBRARY_PATH`.
fn link_nccl() {
    if std::env::var_os("CARGO_FEATURE_NCCL").is_none() {
        return;
    }

    println!("cargo:rerun-if-env-changed=NCCL_LIB_DIR");
    println!("cargo:rerun-if-env-changed=NCCL_HOME");

    // Explicit override: a pip wheel or a non-standard prefix. `NCCL_HOME`
    // points at a prefix with `lib/` under it.
    let override_dir = std::env::var_os("NCCL_LIB_DIR")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("NCCL_HOME").map(|h| PathBuf::from(h).join("lib")));

    let Some(lib_dir) = override_dir else {
        // Default: the system package, on the standard search path and in
        // ldconfig, with a bare `libnccl.so`. Plain link, nothing to bake.
        println!("cargo:rustc-link-lib=dylib=nccl");
        return;
    };

    let lib = lib_dir.join("libnccl.so.2");
    if !lib.exists() {
        panic!(
            "\n\
             nccl feature is on and NCCL_LIB_DIR/NCCL_HOME is set, but\n  \
             {}\n\
             does not exist.\n\n\
             Point the build at your NCCL install:\n  \
             NCCL_LIB_DIR=/path/to/nccl/lib   (dir containing libnccl.so.2), or\n  \
             NCCL_HOME=/path/to/nccl          (prefix with lib/ under it)\n\n\
             Or unset both to link the system package (libnccl2 + libnccl-dev).\n",
            lib.display()
        );
    }

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    // Verbatim: the wheel ships only the SONAME `libnccl.so.2`, so the usual
    // `-lnccl` (which looks for `libnccl.so`) would not resolve.
    println!("cargo:rustc-link-lib=dylib:+verbatim=libnccl.so.2");
    // Bake the directory into the rpath so the versioned .so.2 loads at run time
    // without the caller setting LD_LIBRARY_PATH.
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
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
