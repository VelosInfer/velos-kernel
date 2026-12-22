#!/usr/bin/env bash
# Builds all Velos hand-written CUDA kernels into one cached static library.
#
# These are OUR kernels (`csrc/velos_kernels.cu`, `csrc/gated_delta.cu`,
# `csrc/gated_delta_chunk.cu`, `csrc/gated_delta_scan_sm90.cu`, `csrc/gdn_aux.cu`,
# `csrc/qwen4_kernels.cu`, `csrc/moe.cu`) plus the vLLM router top-k port (`csrc/vllm_topk_softmax.cu`), not
# a vendored library, so unlike build_flashinfer.sh / build_deepgemm.sh this builds
# no submodule: it needs the CUDA toolkit and, for the WGMMA scan only, the CUTLASS/
# CuTe headers of `third_party/cutlass` (header-only). It is a short compile, kept
# in its own archive so it stays independent of the (multi-minute) flashinfer
# build. Everything is built for sm_90a, which the WGMMA kernel needs.
#
# Two paths, like the other build scripts:
#   * no artifact / stale       -> compile, then cache it
#   * artifact up to date        -> skip entirely and reuse
#
# "Up to date" = the cached stamp matches (arch, CUDA version, and a hash of all
# custom CUDA sources). Editing either `.cu` or `common.cuh` recompiles;
# otherwise it is a no-op. Kept out of
# build.rs on purpose: nvcc needs the toolkit, so it must be an explicit step,
# not a side effect of `cargo build`.
#
# Usage: scripts/build_velos_kernels.sh [arch]   (arch defaults to sm90 / Hopper)
set -euo pipefail

ARCH="${1:-sm90}"
SM="${ARCH#sm}"                                  # sm90 -> 90

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CRATE_DIR="$REPO_ROOT/crates/backends/cuda"
CSRC_DIR="$CRATE_DIR/csrc"
OUT_DIR="$CRATE_DIR/prebuilt/$ARCH"
LIB="$OUT_DIR/libvelos_kernels.a"
STAMP="$OUT_DIR/stamp.velos_kernels.txt"

SOURCES=(
  "$CSRC_DIR/velos_kernels.cu"
  "$CSRC_DIR/gated_delta.cu"
  "$CSRC_DIR/gated_delta_chunk.cu"
  "$CSRC_DIR/gated_delta_scan_sm90.cu"
  "$CSRC_DIR/gdn_aux.cu"
  "$CSRC_DIR/qwen4_kernels.cu"
  "$CSRC_DIR/moe.cu"
  "$CSRC_DIR/vllm_topk_softmax.cu"
)
if [ ! -f "$REPO_ROOT/third_party/cutlass/include/cute/tensor.hpp" ]; then
  echo "!! third_party/cutlass is missing (git submodule update --init third_party/cutlass)" >&2
  exit 1
fi
for src in "${SOURCES[@]}"; do
  if [ ! -f "$src" ]; then
    echo "!! custom CUDA source not found: $src" >&2
    exit 1
  fi
done

# 1. Compute the stamp identifying this exact build input. The shim source is
#    hashed alongside arch + cuda so that editing the .cu invalidates the cache
#    even though nothing else moved (mirrors build_flashinfer.sh's src= term).
CUDA_VER="$(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p' | head -1)"
SRC_HASH="$(cat "$CSRC_DIR/common.cuh" "${SOURCES[@]}" | sha256sum | cut -c1-16)"
WANT="kernels=velos+gdn arch=$ARCH cuda=$CUDA_VER src=$SRC_HASH"

# 2. Skip if the cached artifact already matches.
if [ -f "$LIB" ] && [ -f "$STAMP" ] && [ "$(cat "$STAMP")" = "$WANT" ]; then
  echo ">> up to date, reusing cached artifact:"
  echo "   $LIB"
  echo "   ($WANT)"
  exit 0
fi

echo ">> building velos_kernels archive"
echo "   $WANT"
mkdir -p "$OUT_DIR"

# A failed compile must not leave the previous archive in place. Otherwise the
# next Cargo build could link stale kernels after a source edit failed to compile.
trap 'rm -f "$LIB" "$STAMP"' ERR

# 3. Plain nvcc compile — just the CUDA headers, no third-party includes.
OBJS=()
for src in "${SOURCES[@]}"; do
  obj="$OUT_DIR/$(basename "${src%.cu}").o"
  nvcc -std=c++17 -O3 \
    -gencode "arch=compute_${SM}a,code=sm_${SM}a" \
    -I "$REPO_ROOT/third_party/cutlass/include" \
    --expt-relaxed-constexpr --expt-extended-lambda \
    -lineinfo \
    -Xcompiler -fPIC \
    -c "$src" -o "$obj"
  OBJS+=("$obj")
done

# Recreate the archive so removed kernels cannot survive as old members.
rm -f "$LIB"
ar rcs "$LIB" "${OBJS[@]}"
rm -f "${OBJS[@]}"

echo "$WANT" > "$STAMP"
echo ">> done: $LIB"
