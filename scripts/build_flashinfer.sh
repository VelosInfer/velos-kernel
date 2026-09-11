#!/usr/bin/env bash
# Builds the FlashInfer FFI wrapper into a cached static library.
#
# Two paths, as requested:
#   * no artifact  -> compile from scratch, then cache it
#   * artifact up to date -> skip entirely and reuse
#
# "Up to date" = the cached stamp matches (flashinfer commit, arch, cuda version).
# Bump the submodule, change arch, or change CUDA and it recompiles; otherwise
# it is a no-op. Kept out of build.rs on purpose: nvcc here can take minutes and
# needs the toolkit, so it must be an explicit step, not a side effect of
# `cargo build`.
#
# Usage: scripts/build_flashinfer.sh [arch]   (arch defaults to sm90 / Hopper)
set -euo pipefail

ARCH="${1:-sm90}"
SM="${ARCH#sm}"                                  # sm90 -> 90

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CRATE_DIR="$REPO_ROOT/crates/backends/cuda"
FI_DIR="$REPO_ROOT/third_party/flashinfer"
CSRC="$CRATE_DIR/csrc/flashinfer_ffi.cu"
OUT_DIR="$CRATE_DIR/prebuilt/$ARCH"
LIB="$OUT_DIR/libflashinfer_ffi.a"
STAMP="$OUT_DIR/stamp.txt"

# 1. Make sure the submodule (and its nested submodules, e.g. cutlass) is present.
if [ ! -f "$FI_DIR/include/flashinfer/attention/decode.cuh" ] \
   && [ ! -d "$FI_DIR/include/flashinfer" ]; then
  echo ">> flashinfer submodule looks empty, initialising..."
  git -C "$REPO_ROOT" submodule update --init --recursive -- \
    "third_party/flashinfer"
fi

# 2. Compute the stamp that identifies this exact build input.
FI_SHA="$(git -C "$FI_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
CUDA_VER="$(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p' | head -1)"
WANT="flashinfer=$FI_SHA arch=$ARCH cuda=$CUDA_VER"

# 3. Skip if the cached artifact already matches.
if [ -f "$LIB" ] && [ -f "$STAMP" ] && [ "$(cat "$STAMP")" = "$WANT" ]; then
  echo ">> up to date, reusing cached artifact:"
  echo "   $LIB"
  echo "   ($WANT)"
  exit 0
fi

echo ">> building flashinfer FFI wrapper"
echo "   $WANT"
mkdir -p "$OUT_DIR"

# 4. Compile the wrapper against FlashInfer's (header-only) kernel templates.
#    Only the instantiations our wrapper names are compiled, so this is far
#    smaller than a full FlashInfer AOT build.
INCLUDES=(
  -I "$FI_DIR/include"
  -I "$FI_DIR/3rdparty/cutlass/include"
  -I "$FI_DIR/3rdparty/cutlass/tools/util/include"
)

OBJ="$OUT_DIR/flashinfer_ffi.o"
nvcc -std=c++17 -O3 \
  -gencode "arch=compute_${SM},code=sm_${SM}" \
  --expt-relaxed-constexpr --expt-extended-lambda \
  -Xcompiler -fPIC \
  "${INCLUDES[@]}" \
  -c "$CSRC" -o "$OBJ"

ar rcs "$LIB" "$OBJ"
rm -f "$OBJ"

echo "$WANT" > "$STAMP"
echo ">> done: $LIB"
