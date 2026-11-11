#!/usr/bin/env bash
# Unified entry point for the CUDA backend's kernel dependencies.
#
# The backend links five feature-gated kernel deps, each produced by its own
# script (they differ wildly in cost and prerequisites, so they stay separate
# underneath):
#
#   velos_kernels -> build_velos_kernels.sh   our own nvcc kernels, seconds
#   flashinfer    -> build_flashinfer.sh      submodule + CCCL, minutes
#   deepgemm      -> build_deepgemm.sh        Python + torch + DeepGEMM JIT
#   cutlass_moe   -> build_cutlass_moe.sh     CUTLASS grouped-GEMM MoE, minutes
#   nccl          -> install_nccl.sh          system package (apt), no nvcc
#
# The first four are offline nvcc archives cached under prebuilt/<arch>/. NCCL
# has no offline compile — build.rs links the system libnccl.so (see link_nccl
# in crates/backends/cuda/build.rs), so its "build" is just provisioning that
# system package; it is arch-independent, so the arch arg does not apply to it.
#
# This wrapper just dispatches so you have one command to build any or all.
# Each underlying step is idempotent — the nvcc archives keep their own stamp
# cache and the nccl step checks dpkg first — so re-running, or building "all"
# repeatedly, is cheap.
#
# Note: on a host that still needs NCCL, the nccl step apt-installs it and so
# needs root/sudo; the four archive builds are rootless. When NCCL is already
# present the nccl step is a no-op and needs no root.
#
# Usage:
#   scripts/build_kernels.sh [arch] [lib ...]
#
#   arch      optional, defaults to sm90 (Hopper). Anything starting with "sm".
#             Applies to the nvcc archives; ignored by nccl. cutlass_moe only
#             supports sm90 and exits with an error for any other arch.
#   lib ...   optional subset of: velos_kernels flashinfer deepgemm cutlass_moe nccl
#             (omitted = all five)
#
# Examples:
#   scripts/build_kernels.sh                          # all five, sm90
#   scripts/build_kernels.sh sm90                     # all five, sm90 (explicit)
#   scripts/build_kernels.sh velos_kernels            # just ours, sm90
#   scripts/build_kernels.sh nccl                     # just provision system NCCL
#   scripts/build_kernels.sh sm90 velos_kernels deepgemm
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ALL="velos_kernels flashinfer deepgemm cutlass_moe nccl"

# First arg is the arch iff it looks like one (sm*); otherwise arch defaults and
# every arg is a lib name. This keeps both `... sm90 velos_kernels` and the
# shorthand `... velos_kernels` unambiguous.
ARCH="sm90"
if [ "$#" -gt 0 ] && [[ "$1" == sm* ]]; then
  ARCH="$1"
  shift
fi

# Remaining args are the requested libs; none means all five.
if [ "$#" -eq 0 ]; then
  LIBS="$ALL"
else
  LIBS="$*"
fi

# Validate every requested name up front, so a typo fails before we spend
# minutes on the first archive.
for lib in $LIBS; do
  case " $ALL " in
    *" $lib "*) ;;
    *)
      echo "!! unknown kernel lib '$lib'; valid: $ALL" >&2
      exit 2
      ;;
  esac
done

echo ">> building [$LIBS] for $ARCH"
for lib in $LIBS; do
  echo ""
  echo "==== $lib ===="
  if [ "$lib" = "nccl" ]; then
    # No offline nvcc archive: NCCL is a system package, so this provisions it
    # (arch-independent — no arch arg).
    "$SCRIPT_DIR/install_nccl.sh"
  else
    "$SCRIPT_DIR/build_${lib}.sh" "$ARCH"
  fi
done
echo ""
echo ">> all requested kernel deps ready for $ARCH"
