#!/usr/bin/env bash
# Ensure the system NCCL package is present for the `nccl` (Collective) feature.
#
# NCCL, unlike the flashinfer / deepgemm / velos_kernels archives, has no
# offline nvcc build — build.rs just links it (see crates/backends/cuda/build.rs
# link_nccl). Its default, no-env path links the *system* package: a bare
# `libnccl.so` on the linker's standard search path plus `libnccl.so.2`
# registered with ldconfig, so `-lnccl` resolves at link time and the loader
# finds the runtime with no rpath. This script is the provisioning step for that
# default — it installs the system package when it is missing.
#
# It is deliberately NOT invoked from `cargo build` (that must stay zero-toolkit
# and must never apt-install behind your back) nor from build_kernels.sh (which
# only drives the rootless offline nvcc archives). Run it by hand, once, on a
# fresh GPU host.
#
# Idempotent: a no-op when both packages are already installed, so re-running is
# cheap. For a pip wheel or a custom NCCL instead, set NCCL_LIB_DIR / NCCL_HOME
# and skip this entirely — build.rs's override path handles those.
#
# Requires: root (or sudo), apt (Debian/Ubuntu), and the NVIDIA CUDA apt repo
# already configured (the same repo the CUDA toolkit came from — that is where
# the CUDA-matched libnccl2 / libnccl-dev builds live).
set -euo pipefail

# The two packages build.rs's default path needs: the runtime (libnccl2 ships
# libnccl.so.2) and the dev bits (libnccl-dev ships the bare libnccl.so that
# `-lnccl` links against). `dpkg -s` is the exact idempotency check — it matches
# precisely what we install, unlike `ldconfig -p`, which does not list the bare
# `.so` on every host.
have_pkg() { dpkg -s "$1" >/dev/null 2>&1; }

if have_pkg libnccl2 && have_pkg libnccl-dev; then
  echo ">> system NCCL already present:"
  echo "   $(ldconfig -p | grep 'libnccl.so.2' | head -1 | sed 's/^[[:space:]]*//')"
  exit 0
fi

echo ">> system NCCL missing; installing libnccl2 + libnccl-dev"

# apt needs root; escalate with sudo only when we are not already root.
SUDO=""
if [ "$(id -u)" -ne 0 ]; then
  if command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
  else
    echo "!! not root and no sudo available; re-run this script as root" >&2
    exit 1
  fi
fi

if ! command -v apt-get >/dev/null 2>&1; then
  echo "!! apt-get not found; this script targets Debian/Ubuntu." >&2
  echo "   Install NCCL by hand, or set NCCL_LIB_DIR / NCCL_HOME to a custom install." >&2
  exit 1
fi

# Install; refresh the package index and retry once if the first attempt fails
# (typically a stale index on a fresh host).
install_pkgs() { $SUDO apt-get install -y libnccl2 libnccl-dev; }
if ! install_pkgs; then
  echo ">> first attempt failed; refreshing package index and retrying"
  $SUDO apt-get update
  if ! install_pkgs; then
    echo "" >&2
    echo "!! could not install libnccl2 / libnccl-dev via apt." >&2
    echo "   They live in NVIDIA's CUDA apt repo — make sure it is configured" >&2
    echo "   (the same repo your CUDA toolkit came from):" >&2
    echo "     https://developer.nvidia.com/cuda-downloads" >&2
    echo "   Or point the build at a custom NCCL with NCCL_LIB_DIR / NCCL_HOME." >&2
    exit 1
  fi
fi

# Refresh the linker cache so the freshly-installed libnccl.so.2 resolves at
# run time without LD_LIBRARY_PATH.
$SUDO ldconfig

echo ""
echo ">> system NCCL installed:"
echo "   $(ldconfig -p | grep 'libnccl.so.2' | head -1 | sed 's/^[[:space:]]*//')"
