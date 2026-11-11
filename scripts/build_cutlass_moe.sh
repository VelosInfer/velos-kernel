#!/usr/bin/env bash
# Builds the CUTLASS grouped-GEMM MoE expert kernels (csrc/cutlass_moe.cu, a
# bf16/f16 port of vLLM's FP8 grouped GEMM) into a cached static library.
#
# Two paths, like the other build scripts:
#   * no artifact / stale stamp -> compile, then cache it
#   * artifact up to date       -> skip entirely and reuse
#
# "Up to date" = the cached stamp matches (cutlass commit, arch, CUDA version,
# host compiler, and a hash of the sources). The hash also covers this script,
# which holds the nvcc flags, so changing a flag rebuilds too. Kept out of
# build.rs on purpose: the CUTLASS instantiations take minutes to compile and
# need the toolkit, so it must be an explicit step, not a side effect of
# `cargo build`. The archive needs only cudart (and libstdc++) at link time:
# CUTLASS resolves cuTensorMapEncodeTiled through cudaGetDriverEntryPoint.
#
# Usage: scripts/build_cutlass_moe.sh [arch]   (arch defaults to sm90; sm90 only)
set -euo pipefail

ARCH="${1:-sm90}"

if [ "$ARCH" != "sm90" ]; then
  echo "!! only sm90 (Hopper) is supported: the kernels need sm_90a WGMMA/TMA, got $ARCH" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CRATE_DIR="$REPO_ROOT/crates/backends/cuda"
# Shared top-level cutlass submodule (pinned to the v4.6.0 release tag, commit
# e6233cb), the same tree build_flashinfer.sh and build_deepgemm.sh use.
CUT_DIR="$REPO_ROOT/third_party/cutlass"
CSRC_DIR="$CRATE_DIR/csrc"
CSRC="$CSRC_DIR/cutlass_moe.cu"
SOURCES=("$CSRC" "$CSRC_DIR/cutlass_moe.cuh")
OUT_DIR="$CRATE_DIR/prebuilt/$ARCH"
LIB="$OUT_DIR/libcutlass_moe.a"
STAMP="$OUT_DIR/stamp.cutlass_moe.txt"
OBJ="$OUT_DIR/cutlass_moe.o"

# 1. Make sure the cutlass submodule is present: include/ (cutlass + cute) and
#    tools/util/include/ (packed_stride.hpp).
if [ ! -d "$CUT_DIR/include/cutlass" ]; then
  echo ">> cutlass submodule looks empty, initialising..."
  git -C "$REPO_ROOT" submodule update --init third_party/cutlass
fi
if [ ! -d "$CUT_DIR/include/cute" ] \
   || [ ! -f "$CUT_DIR/tools/util/include/cutlass/util/packed_stride.hpp" ]; then
  echo "!! $CUT_DIR lacks include/cute or tools/util/include." >&2
  echo "   Init the shared submodule: git submodule update --init third_party/cutlass" >&2
  exit 1
fi
for src in "${SOURCES[@]}"; do
  if [ ! -f "$src" ]; then
    echo "!! source not found: $src" >&2
    exit 1
  fi
done

# 2. Compute the stamp that identifies this exact build input.
CUT_SHA="$(git -C "$CUT_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
CUDA_VER="$(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p' | head -1)"
HOST_CXX="$(g++ -dumpfullversion 2>/dev/null || echo unknown)"
SRC_HASH="$(cat "${SOURCES[@]}" "${BASH_SOURCE[0]}" | sha1sum | cut -c1-12)"
WANT="cutlass=$CUT_SHA arch=$ARCH cuda=$CUDA_VER gcc=$HOST_CXX src=$SRC_HASH"

# 3. Skip if the cached artifact already matches.
if [ -f "$LIB" ] && [ -f "$STAMP" ] && [ "$(cat "$STAMP")" = "$WANT" ]; then
  echo ">> up to date, reusing cached artifact:"
  echo "   $LIB"
  echo "   ($WANT)"
  exit 0
fi

echo ">> building cutlass_moe archive"
echo "   $WANT"
mkdir -p "$OUT_DIR"

# A failed compile must not leave the previous archive in place (a later Cargo
# build would link stale kernels after a source edit failed to compile).
trap 'rm -f "$LIB" "$STAMP" "$OBJ"' ERR

# 4. Compile. sm_90a (not sm_90) is required for WGMMA and TMA multicast.
#    CUTLASS_ENABLE_GDC_FOR_SM90 makes the CUTLASS kernels execute
#    griddepcontrol.wait before reading the per-expert arguments, which the
#    programmatic dependent launch in cutlass_moe.cuh relies on (the header also
#    defines it, so the source is correct on its own).
nvcc -std=c++17 -O3 -DNDEBUG \
  -gencode arch=compute_90a,code=sm_90a \
  --expt-relaxed-constexpr --expt-extended-lambda \
  -Xcompiler -fPIC \
  -DCUTLASS_ENABLE_GDC_FOR_SM90 \
  -I "$CUT_DIR/include" \
  -I "$CUT_DIR/tools/util/include" \
  -c "$CSRC" -o "$OBJ"

# Recreate the archive so removed kernels cannot survive as old members.
rm -f "$LIB"
ar rcs "$LIB" "$OBJ"
rm -f "$OBJ"

echo "$WANT" > "$STAMP"
echo ">> done: $LIB"
