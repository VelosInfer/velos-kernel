#!/usr/bin/env bash
# Builds the Velos hand-written CUDA kernels into a cached static library.
#
# These are OUR kernels (csrc/velos_kernels.cu — currently the vectorised
# elementwise add), not a vendored library, so unlike build_flashinfer.sh /
# build_deepgemm.sh this needs NO submodules and NO third-party include tree:
# just the CUDA toolkit. It is therefore a seconds-long compile, kept in its own
# archive so it stays independent of the (multi-minute) flashinfer build.
#
# Two paths, like the other build scripts:
#   * no artifact / stale       -> compile, then cache it
#   * artifact up to date        -> skip entirely and reuse
#
# "Up to date" = the cached stamp matches (arch, cuda version, and a hash of the
# shim source). Editing the .cu recompiles; otherwise it is a no-op. Kept out of
# build.rs on purpose: nvcc needs the toolkit, so it must be an explicit step,
# not a side effect of `cargo build`.
#
# Usage: scripts/build_velos_kernels.sh [arch]   (arch defaults to sm90 / Hopper)
set -euo pipefail

ARCH="${1:-sm90}"
SM="${ARCH#sm}"                                  # sm90 -> 90

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CRATE_DIR="$REPO_ROOT/crates/backends/cuda"
CSRC="$CRATE_DIR/csrc/velos_kernels.cu"
OUT_DIR="$CRATE_DIR/prebuilt/$ARCH"
LIB="$OUT_DIR/libvelos_kernels.a"
STAMP="$OUT_DIR/stamp.velos_kernels.txt"

# 1. Compute the stamp identifying this exact build input. The shim source is
#    hashed alongside arch + cuda so that editing the .cu invalidates the cache
#    even though nothing else moved (mirrors build_flashinfer.sh's src= term).
CUDA_VER="$(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p' | head -1)"
SRC_HASH="$(sha1sum "$CSRC" | cut -c1-12)"
WANT="arch=$ARCH cuda=$CUDA_VER src=$SRC_HASH"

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

# 3. Plain nvcc compile — just the CUDA headers, no third-party includes.
OBJ="$OUT_DIR/velos_kernels.o"
nvcc -std=c++17 -O3 \
  -gencode "arch=compute_${SM},code=sm_${SM}" \
  --expt-relaxed-constexpr --expt-extended-lambda \
  -Xcompiler -fPIC \
  -c "$CSRC" -o "$OBJ"

ar rcs "$LIB" "$OBJ"
rm -f "$OBJ"

echo "$WANT" > "$STAMP"
echo ">> done: $LIB"
