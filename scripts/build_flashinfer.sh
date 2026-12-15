#!/usr/bin/env bash
# Builds the FlashInfer FFI wrapper into a cached static library.
#
# Two paths, as requested:
#   * no artifact  -> compile from scratch, then cache it
#   * artifact up to date -> skip entirely and reuse
#
# "Up to date" = the cached stamp matches (flashinfer commit, cutlass commit,
# arch, cuda version, and a hash of the shim and patched headers). Bump the submodule,
# change arch, change CUDA, or edit the .cu shim and it recompiles; otherwise it
# is a no-op. Hashing the shim matters because adding a symbol to it (e.g. the
# norm/add wrappers alongside the attention one) changes neither submodule SHA,
# so without the source hash a stale archive would silently miss the new symbols
# at link time. Kept out of build.rs on purpose: nvcc here can take minutes and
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
# cutlass now lives as a top-level shared submodule (pinned to the v4.6.0 release
# tag, commit e6233cb), referenced by BOTH this script and build_deepgemm.sh
# instead of flashinfer's nested 3rdparty/cutlass — one cutlass for the repo.
CUT_DIR="$REPO_ROOT/third_party/cutlass"
CSRC="$CRATE_DIR/csrc/flashinfer_ffi.cu"
# The Hopper (FA3-style) prefill lives in its own translation unit, in a renamed
# namespace, because its params/dispatch names clash with the FA2 ones (see the file).
CSRC_SM90="$CRATE_DIR/csrc/flashinfer_sm90_ffi.cu"
OUT_DIR="$CRATE_DIR/prebuilt/$ARCH"
LIB="$OUT_DIR/libflashinfer_ffi.a"
STAMP="$OUT_DIR/stamp.flashinfer.txt"

# 1. Make sure the submodule (and its nested submodules, e.g. cutlass) is present.
if [ ! -f "$FI_DIR/include/flashinfer/attention/decode.cuh" ] \
   && [ ! -d "$FI_DIR/include/flashinfer" ]; then
  echo ">> flashinfer submodule looks empty, initialising..."
  git -C "$REPO_ROOT" submodule update --init --recursive -- \
    "third_party/flashinfer"
fi

# 1a. Make sure the shared cutlass submodule is present (its include tree is the
#     cutlass both build chains compile against now).
if [ ! -d "$CUT_DIR/include/cutlass" ]; then
  echo ">> cutlass submodule looks empty, initialising..."
  git -C "$REPO_ROOT" submodule update --init third_party/cutlass
fi

# The Graph whitelist relies on these dependency waits. Apply the Velos patch
# on a fresh submodule too, and keep unrelated local FlashInfer edits intact.
PDL_PATCH="$REPO_ROOT/scripts/patches/flashinfer_pdl.patch"
if ! git -C "$FI_DIR" apply --reverse --check "$PDL_PATCH" >/dev/null 2>&1; then
  git -C "$FI_DIR" apply --check "$PDL_PATCH"
  git -C "$FI_DIR" apply "$PDL_PATCH"
fi

# Give the Hopper planner and dispatcher the same Green Context SM count.
PARTITION_PATCH="$REPO_ROOT/scripts/patches/flashinfer_partition_sms.patch"
if ! git -C "$FI_DIR" apply --reverse --check "$PARTITION_PATCH" >/dev/null 2>&1; then
  git -C "$FI_DIR" apply --check "$PARTITION_PATCH"
  git -C "$FI_DIR" apply "$PARTITION_PATCH"
fi

# 1b. Locate a CCCL that provides cuda::fast_mod_div.
#     FlashInfer v0.6.18's fastdiv.cuh wraps cuda::fast_mod_div (<cuda/cmath>),
#     which ships in a CCCL newer than the one bundled with the CUDA 13.0
#     toolkit. Prefer the pinned nested submodule; fall back to a pip-installed
#     flashinfer's version-matched bundle (same standard layout). Both expose
#     libcudacxx/include + cub + thrust as three include roots.
find_cccl() {
  local root
  for root in \
      "$FI_DIR/3rdparty/cccl" \
      "$(python3 -c 'import flashinfer, os; print(os.path.join(os.path.dirname(flashinfer.__file__), "data", "cccl"))' 2>/dev/null)"; do
    if [ -n "$root" ] && [ -f "$root/libcudacxx/include/cuda/cmath" ]; then
      echo "$root"
      return 0
    fi
  done
  return 1
}

if ! CCCL_ROOT="$(find_cccl)"; then
  echo "!! no CCCL providing cuda::fast_mod_div found." >&2
  echo "   Populate third_party/flashinfer/3rdparty/cccl (git submodule update" >&2
  echo "   --init --recursive) or 'pip install flashinfer-python'." >&2
  exit 1
fi
echo ">> using CCCL at $CCCL_ROOT"

# 2. Compute the stamp that identifies this exact build input. The shim source
#    is hashed alongside the submodule SHAs so that editing the .cu (adding the
#    norm/add symbols, say) invalidates the cache even though no submodule moved
#    — mirrors build_deepgemm.sh's `src=` component.
FI_SHA="$(git -C "$FI_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
CUT_SHA="$(git -C "$CUT_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
CUDA_VER="$(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p' | head -1)"
PATCHED_HEADERS=(
  "$FI_DIR/include/flashinfer/pos_enc.cuh"
  "$FI_DIR/include/flashinfer/attention/prefill.cuh"
  "$FI_DIR/include/flashinfer/attention/hopper/prefill_sm90.cuh"
  "$FI_DIR/include/flashinfer/attention/scheduler.cuh"
  "$FI_DIR/include/flashinfer/attention/cascade.cuh"
)
SRC_HASH="$(cat "$CSRC" "$CSRC_SM90" "$CRATE_DIR/csrc/launch_lock.h" "${PATCHED_HEADERS[@]}" | sha1sum | cut -c1-12)"
WANT="flashinfer=$FI_SHA cutlass=$CUT_SHA arch=$ARCH cuda=$CUDA_VER src=$SRC_HASH"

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

# A failed rebuild must remove the archive whose kernels may lack the PDL waits.
OBJ="$OUT_DIR/flashinfer_ffi.o"
OBJ_SM90="$OUT_DIR/flashinfer_sm90_ffi.o"
trap 'rm -f "$LIB" "$STAMP" "$OBJ" "$OBJ_SM90"' ERR

# 4. Compile the wrapper against FlashInfer's (header-only) kernel templates.
#    Only the instantiations our wrapper names are compiled, so this is far
#    smaller than a full FlashInfer AOT build.
INCLUDES=(
  -I "$CCCL_ROOT/libcudacxx/include"
  -I "$CCCL_ROOT/cub"
  -I "$CCCL_ROOT/thrust"
  -I "$FI_DIR/include"
  -I "$CUT_DIR/include"
  -I "$CUT_DIR/tools/util/include"
)

nvcc -std=c++17 -O3 \
  -gencode "arch=compute_${SM},code=sm_${SM}" \
  --expt-relaxed-constexpr --expt-extended-lambda \
  -Xcompiler -fPIC \
  "${INCLUDES[@]}" \
  -c "$CSRC" -o "$OBJ"

# The Hopper unit needs the arch-specific sm_90a target (WGMMA / TMA).
nvcc -std=c++17 -O3 \
  -gencode "arch=compute_${SM}a,code=sm_${SM}a" \
  --expt-relaxed-constexpr --expt-extended-lambda \
  -Xcompiler -fPIC \
  "${INCLUDES[@]}" \
  -c "$CSRC_SM90" -o "$OBJ_SM90"

rm -f "$LIB"
ar rcs "$LIB" "$OBJ" "$OBJ_SM90"
rm -f "$OBJ" "$OBJ_SM90"

echo "$WANT" > "$STAMP"
echo ">> done: $LIB"
