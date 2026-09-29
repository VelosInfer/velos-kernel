#!/usr/bin/env bash
# Builds this backend's own hand-written CUDA kernels into a cached static
# library, the counterpart of scripts/build_flashinfer.sh.
#
# Two paths, as that script has:
#   * no artifact  -> compile from scratch, then cache it
#   * artifact up to date -> skip entirely and reuse
#
# The split from the FlashInfer script is deliberate. FlashInfer's GDN kernels
# are CuTe-DSL Python (JIT-compiled at run time), not includable C++ templates,
# so gated delta is implemented here directly rather than bound — and since that
# implementation needs nothing from the FlashInfer tree, this script needs no
# submodule, no CCCL and no cutlass: only nvcc. Keeping it separate means the
# `native-kernels` feature stays buildable on a host that has a toolkit but has
# never checked out third_party/flashinfer.
#
# Like the FlashInfer script, kept out of build.rs on purpose: nvcc can take
# minutes and needs a toolkit, so it must be an explicit step rather than a side
# effect of `cargo build`.
#
# Usage: scripts/build_cuda_kernels.sh [arch]   (arch defaults to sm90 / Hopper)
set -euo pipefail

ARCH="${1:-sm90}"
SM="${ARCH#sm}"                                  # sm90 -> 90

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CRATE_DIR="$REPO_ROOT/crates/backends/cuda"
CSRC_DIR="$CRATE_DIR/csrc"
OUT_DIR="$CRATE_DIR/prebuilt/$ARCH"
LIB="$OUT_DIR/libvelos_gdn_kernels.a"
STAMP="$OUT_DIR/stamp.gdn.txt"

# 1. The Gated Delta/RMSNorm translation units. The repository also contains
#    the older `velos_kernels.cu` elementwise archive and the DeepGEMM/FlashInfer
#    wrappers; those belong to their own build scripts and must not be folded
#    into this archive.
SOURCES=()
for src in "$CSRC_DIR"/*.cu; do
  case "$(basename "$src")" in
    gated_delta.cu|norm.cu) ;;
    *) continue ;;
  esac
  SOURCES+=("$src")
done

if [ "${#SOURCES[@]}" -eq 0 ]; then
  echo "!! no kernel sources found under $CSRC_DIR" >&2
  exit 1
fi

# 2. The stamp that identifies this exact build input. The source hash is what
#    makes an edit rebuild; the arch and CUDA version cover the rest of what
#    changes the emitted code.
SRC_HASH="$(cat "$CSRC_DIR/common.cuh" "${SOURCES[@]}" | sha256sum | cut -c1-16)"
CUDA_VER="$(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p' | head -1)"
WANT="kernels=velos arch=$ARCH cuda=$CUDA_VER src=$SRC_HASH"

# 3. Skip if the cached artifact already matches.
if [ -f "$LIB" ] && [ -f "$STAMP" ] && [ "$(cat "$STAMP")" = "$WANT" ]; then
  echo ">> up to date, reusing cached artifact:"
  echo "   $LIB"
  echo "   ($WANT)"
  exit 0
fi

echo ">> building velos CUDA kernels"
echo "   $WANT"
mkdir -p "$OUT_DIR"

# A failed compile must not leave the previous archive in place. It otherwise
# does: `set -e` aborts before `ar`, the stale $LIB survives, and the next
# `cargo build` links it happily — so a broken kernel edit shows up as tests
# passing against the *old* kernels, which is far worse than a build error.
trap 'rm -f "$LIB" "$STAMP"' ERR

# 4. Compile and archive. -lineinfo keeps the artifact debuggable under a
#    profiler without changing codegen; -fmad is left at its default (contraction
#    on) since the reference tolerances allow it.
OBJS=()
for src in "${SOURCES[@]}"; do
  obj="$OUT_DIR/$(basename "${src%.cu}").o"
  nvcc -std=c++17 -O3 \
    -gencode "arch=compute_${SM},code=sm_${SM}" \
    -lineinfo \
    -Xcompiler -fPIC \
    -c "$src" -o "$obj"
  OBJS+=("$obj")
done

ar rcs "$LIB" "${OBJS[@]}"
rm -f "${OBJS[@]}"

echo "$WANT" > "$STAMP"
echo ">> done: $LIB"
