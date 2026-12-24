#!/usr/bin/env bash
# Builds the DeepGEMM SM90 m-grouped FP8 GEMM FFI into a cached static library.
#
# Same two-path model as scripts/build_flashinfer.sh:
#   * no artifact / stale stamp -> generate + compile, then cache
#   * artifact up to date       -> skip entirely and reuse
#
# What makes this different from flashinfer is a *codegen* step first. DeepGEMM
# is JIT/Python-oriented, so we freeze its real SM90 config heuristic offline:
#
#   1. nvcc-compile scripts/dg_heuristic_probe.cu against the pinned submodule's
#      header-only get_best_config<SM90ArchSpec> -> the dg_heuristic_probe binary
#      (the SAME heuristic DeepGEMM's own JIT runs, just read out at build time).
#   2. scripts/deepgemm_codegen.py runs that probe once per (form, shape, M) to
#      capture the distinct GemmConfig set and emit:
#        gen/variant_<id>.cu       one specialized launcher per distinct config
#        gen/deepgemm_dispatch.inc  variant_id -> launcher switch (shim #includes)
#        deepgemm_variants.rs       (form,n,k,num_groups,m_bucket) -> variant_id
#   3. nvcc-compile the emitted variants + the hand-written shim
#      (csrc/deepgemm_ffi.cu) into libdeepgemm_ffi.a.
#
# NO runtime compilation: the heuristic ran HERE, the kernels were nvcc'd HERE.
# The shipped archive is precompiled kernels behind an integer switch; build.rs
# only links it.
#
# Build-time deps (NOT needed to `cargo build` a normal checkout): the CUDA
# toolkit (nvcc), the pinned third_party/DeepGEMM submodule (device kernel +
# heuristic headers), a cutlass/cute include tree, and libtorch host headers
# (the probe pulls in at::ScalarType). Populate the submodule with:
#   git submodule update --init third_party/DeepGEMM
#
# Usage: scripts/build_deepgemm.sh [arch]        (arch defaults to sm90 / Hopper)
set -euo pipefail

ARCH="${1:-sm90}"
SM="${ARCH#sm}"                                  # sm90 -> 90

if [ "$ARCH" != "sm90" ]; then
  echo "!! only sm90 (Hopper) is supported today, got $ARCH" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CRATE_DIR="$REPO_ROOT/crates/backends/cuda"
# Shared top-level cutlass submodule (pinned to the v4.6.0 release tag, commit
# e6233cb), the single cutlass both build chains compile against.
CUT_DIR="$REPO_ROOT/third_party/cutlass"
CSRC_DIR="$CRATE_DIR/csrc"
CSRC="$CSRC_DIR/deepgemm_ffi.cu"
CODEGEN="$REPO_ROOT/scripts/deepgemm_codegen.py"
PROBE_SRC="$REPO_ROOT/scripts/dg_heuristic_probe.cu"
OUT_DIR="$CRATE_DIR/prebuilt/$ARCH"
GEN_DIR="$OUT_DIR/gen"
PROBE_BIN="$OUT_DIR/dg_heuristic_probe"
LIB="$OUT_DIR/libdeepgemm_ffi.a"
STAMP="$OUT_DIR/stamp.deepgemm.txt"
VARIANTS_RS="$OUT_DIR/deepgemm_variants.rs"

# 1. Locate the pinned DeepGEMM source tree. The probe #includes the submodule's
#    csrc/ heuristic headers (source-only, never installed), so a bare
#    `pip install deep_gemm` is NOT enough here — we need the checkout. Order:
#    explicit $DEEPGEMM_DIR override, then the pinned submodule.
find_deepgemm() {
  local root
  for root in "${DEEPGEMM_DIR:-}" "$REPO_ROOT/third_party/DeepGEMM"; do
    if [ -n "$root" ] && [ -f "$root/csrc/jit_kernels/heuristics/sm90.hpp" ] \
       && [ -f "$root/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh" ]; then
      echo "$root"
      return 0
    fi
  done
  return 1
}

if ! DG="$(find_deepgemm)"; then
  echo "!! no DeepGEMM source tree with the SM90 heuristic + device kernel found." >&2
  echo "   Populate the pinned submodule (reproducible):" >&2
  echo "     git submodule update --init third_party/DeepGEMM" >&2
  echo "   or set \$DEEPGEMM_DIR to such a checkout." >&2
  exit 1
fi
echo ">> using DeepGEMM at $DG"

# 2. Locate a cutlass/cute include tree. Standard source is the shared top-level
#    submodule ($CUT_DIR); we init it on demand. $CUTLASS_DIR still overrides
#    (escape hatch), and the pinned DeepGEMM's own nested cutlass is accepted if
#    someone checked it out recursively. The old vLLM-bundle fallback is gone: it
#    shipped a DIFFERENT cutlass (4.2.1 vs the submodule's 4.6.0), a silent
#    version skew now that the repo pins one cutlass.
if [ ! -d "$CUT_DIR/include/cutlass" ]; then
  echo ">> cutlass submodule looks empty, initialising..."
  git -C "$REPO_ROOT" submodule update --init third_party/cutlass || true
fi
find_cutlass() {
  local c
  for c in "${CUTLASS_DIR:-}/include" \
           "$CUT_DIR/include" \
           "$DG/third-party/cutlass/include"; do
    if [ -d "$c/cutlass" ] && [ -d "$c/cute" ]; then
      echo "$c"
      return 0
    fi
  done
  return 1
}

if ! CUT="$(find_cutlass)"; then
  echo "!! no cutlass/cute include tree found." >&2
  echo "   Init the shared submodule (reproducible):" >&2
  echo "     git submodule update --init third_party/cutlass" >&2
  echo "   or set \$CUTLASS_DIR to a cutlass checkout." >&2
  exit 1
fi
echo ">> using cutlass/cute at $CUT"

# 3. Resolve libtorch (host-only; the probe needs at::ScalarType) + Python +
#    the nvidia pip include roots the probe's torch headers transitively need.
read -r TORCH_INC TORCH_LIB TORCH_ABI < <(python3 - <<'PY'
import os, torch
p = os.path.dirname(torch.__file__)
print(os.path.join(p, "include"), os.path.join(p, "lib"),
      1 if torch._C._GLIBCXX_USE_CXX11_ABI else 0)
PY
)
PY_INC="$(python3 -c 'import sysconfig;print(sysconfig.get_path("include"))')"
NV_INC=()
for d in /usr/local/lib/python3.12/dist-packages/nvidia/*/include; do
  [ -d "$d" ] && NV_INC+=(-I "$d")
done
echo ">> libtorch at $TORCH_LIB (CXX11 ABI=$TORCH_ABI)"

# 4. Compute the stamp identifying this exact build input. Any change to the
#    pinned DeepGEMM, the arch, the CUDA toolkit, or ANY of our hand-written
#    sources (codegen, probe, shim, launch header, shared contract) invalidates
#    the cache — so editing the shape sweep or a launcher template rebuilds.
DG_SHA="$(git -C "$DG" rev-parse --short HEAD 2>/dev/null || echo unknown)"
CUT_SHA="$(git -C "$CUT_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
CUDA_VER="$(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p' | head -1)"
SRC_HASH="$(cat "$CODEGEN" "$PROBE_SRC" "$CSRC" \
  "$CSRC_DIR/deepgemm_ffi.cuh" "$CSRC_DIR/deepgemm_launch.cuh" \
  | sha1sum | cut -c1-12)"
WANT="deepgemm=$DG_SHA cutlass=$CUT_SHA arch=$ARCH cuda=$CUDA_VER src=$SRC_HASH"

# 5. Skip if the cached artifact already matches.
if [ -f "$LIB" ] && [ -f "$VARIANTS_RS" ] && [ -f "$STAMP" ] && [ "$(cat "$STAMP")" = "$WANT" ]; then
  echo ">> up to date, reusing cached artifact:"
  echo "   $LIB"
  echo "   ($WANT)"
  exit 0
fi

echo ">> building deepgemm FFI wrapper"
echo "   $WANT"
rm -rf "$GEN_DIR"
mkdir -p "$GEN_DIR"

# 6. Compile the heuristic probe. Host-side C++ that links the header-only
#    get_best_config<SM90ArchSpec>; -O1 keeps constexpr-heavy cutlass headers
#    fast to compile. PyTorch >= 2.10 ATen headers require C++20; the emitted
#    device variants below are torch-free and stay on C++17. No device code is
#    emitted here, but deep_gemm/cutlass headers demand sm_90a + relaxed constexpr.
echo "   nvcc dg_heuristic_probe.cu"
nvcc -std=c++20 -O1 --expt-relaxed-constexpr --expt-extended-lambda \
  -gencode "arch=compute_${SM}a,code=sm_${SM}a" \
  -D_GLIBCXX_USE_CXX11_ABI="$TORCH_ABI" \
  -I "$DG" -I "$DG/deep_gemm/include" -I "$CUT" \
  -I "$PY_INC" -I "$TORCH_INC" -I "$TORCH_INC/torch/csrc/api/include" \
  "${NV_INC[@]}" \
  -L "$TORCH_LIB" -L /usr/local/cuda/lib64 \
  -ltorch -ltorch_cpu -lc10 -lc10_cuda -lcudart -lcublas -lcublasLt \
  "$PROBE_SRC" -o "$PROBE_BIN"

# 7. Codegen: run the probe once per (form, shape, M-bucket), dedup to the
#    distinct configs, and emit the launchers + dispatch .inc + routing table.
#    LD_LIBRARY_PATH lets the just-built probe find libtorch at run time.
echo "   deepgemm_codegen.py"
LD_LIBRARY_PATH="$TORCH_LIB:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}" \
python3 "$CODEGEN" \
  --arch "$ARCH" \
  --probe-bin "$PROBE_BIN" \
  --gen-dir "$GEN_DIR" \
  --variants-rs "$VARIANTS_RS"

# 8. Compile the emitted kernels + the hand-written shim into one archive.
#    -I GEN_DIR lets the shim find deepgemm_dispatch.inc; -I CSRC_DIR lets each
#    variant find deepgemm_ffi.cuh + deepgemm_launch.cuh.
INCLUDES=(-I "$GEN_DIR" -I "$CSRC_DIR" -I "$DG/deep_gemm/include" -I "$CUT")

OBJS=()
compile() {  # compile <src> <obj>
  echo "   nvcc $(basename "$1")"
  nvcc -std=c++17 -O3 \
    -gencode "arch=compute_${SM}a,code=sm_${SM}a" \
    --expt-relaxed-constexpr --expt-extended-lambda \
    -Xcompiler -fPIC \
    "${INCLUDES[@]}" \
    -c "$1" -o "$2"
  OBJS+=("$2")
}

JOBS="${DEEPGEMM_JOBS:-1}"
shopt -s nullglob
if [ "$JOBS" -gt 1 ]; then
  PIDS=()
  for cu in "$GEN_DIR"/*.cu; do
    obj="${cu%.cu}.o"
    OBJS+=("$obj")
    compile "$cu" "$obj" &
    PIDS+=($!)
    if [ "${#PIDS[@]}" -ge "$JOBS" ]; then
      wait "${PIDS[0]}"
      PIDS=("${PIDS[@]:1}")
    fi
  done
  for pid in "${PIDS[@]}"; do
    wait "$pid"
  done
else
  for cu in "$GEN_DIR"/*.cu; do
    compile "$cu" "${cu%.cu}.o"
  done
fi
shopt -u nullglob
compile "$CSRC" "$GEN_DIR/deepgemm_ffi.o"

ar rcs "$LIB" "${OBJS[@]}"
rm -f "${OBJS[@]}"

echo "$WANT" > "$STAMP"
echo ">> done: $LIB"
echo ">>       $VARIANTS_RS"
