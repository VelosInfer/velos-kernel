#!/usr/bin/env python3
"""Offline DeepGEMM SM90 codegen: freeze the real heuristic's choices into AOT.

Build-time half of the DeepGEMM integration (run by scripts/build_deepgemm.sh,
never by ``cargo build``). For each (form × gemm-shape × M-bucket) it runs the
pinned DeepGEMM v2.1.1.post3 SM90 config heuristic — via the compiled C++ probe
``dg_heuristic_probe`` (which links the header-only
``get_best_config<SM90ArchSpec>``, the SAME heuristic DeepGEMM's own JIT runs) —
captures the flat ``GemmConfig`` it picks, de-duplicates to the distinct set,
and emits:

1.  ``variant_<id>.cu`` per distinct config: instantiates the 17-parameter
    ``sm90_fp8_gemm_1d2d_impl<...>`` device kernel and defines
    ``velos_deepgemm::launch_variant_<id>(const GroupedGemmArgs&)``, which builds
    the four TMA descriptors via the torch-free ``deepgemm_launch.cuh`` and
    launches with ``cudaLaunchKernelExC``. This mirrors, byte-for-byte in intent,
    DeepGEMM's own host launcher (``sm90_fp8_gemm_1d2d.hpp``) — verified
    bit-exact against DeepGEMM's output on H20 for the contiguous down GEMM.
2.  ``deepgemm_dispatch.inc``: the C++ ``variant_id -> launcher`` switch bodies
    (``dispatch_contiguous`` / ``dispatch_masked`` / ``dispatch_dense``)
    #include'd by the FFI shim.
3.  ``deepgemm_variants.rs``: the Rust ``(form, n, k, num_groups, m_bucket) ->
    variant_id`` routing table include!'d by ``crate::deepgemm``.

NO runtime compilation results: the heuristic runs HERE (in the probe), nvcc
runs HERE (in build_deepgemm.sh). The shipped archive is precompiled kernels
behind an integer switch.
"""

from __future__ import annotations

import argparse
import dataclasses
import pathlib
import subprocess
import sys

# ── defaults: Qwen3.5-35B-A3B MoE expert GEMMs ──────────────────────────────
# K-major FP8 e4m3, per-token 1x128 activation scale + 128x128 weight block
# scale, bf16 out. num_groups = expert count. Only M varies at run time, which
# is why runtime routing collapses to a step-function lookup over M buckets.
# tp1 shards first, then tp2 (moe_intermediate 512 split over two ranks), then
# the small shapes the engine's FP8 MoE unit test runs (hidden 256, 8 experts,
# intermediate 128).
DEFAULT_PROBLEMS = (
    "gate_up:1024:2048:256,down:2048:512:256,"
    "gate_up_tp2:512:2048:256,down_tp2:2048:256:256,"
    "gate_up_tp4:256:2048:256,down_tp4:2048:128:256,"
    "test_gate_up:256:256:8,test_down:256:128:8,"
    "test_tiny_gate_up:512:256:4,test_tiny_down:256:256:4"
)
# Dense (num_groups == 1) GEMMs: the model's plain projections. Seeded from
# config.json (hidden=2048, heads=16x256, kv=2x256, experts=256, vocab=248320);
# refine the fused qkv / lm_head shapes before an H20 rebuild.
DEFAULT_DENSE_PROBLEMS = (
    "qkv:5120:2048:1,o_proj:2048:4096:1,router:256:2048:1,lm_head:248320:2048:1,"
    # Gated DeltaNet fused [q|k|v|z] and out projections, tp1 then tp2 shards.
    "gdn_in_proj:12288:2048:1,gdn_in_proj_tp2:6144:2048:1,gdn_out_proj_tp2:2048:2048:1"
)
DEFAULT_M_BUCKETS = "128,256,384,512,768,1024,1536,2048,3072,4096,8192"
FORMS = ("contiguous", "masked", "dense")
BLOCK_K = 128

GEMM_TYPE = {
    "contiguous": "GemmType::MGroupedContiguous",
    "masked": "GemmType::MGroupedMasked",
    "dense": "GemmType::Normal",
}


@dataclasses.dataclass(frozen=True)
class Problem:
    """A GEMM shape family the heuristic is swept over. ``n``/``k``/``num_groups``
    are compile-time template params of the kernel, so they are part of a
    variant's identity."""
    name: str
    n: int
    k: int
    num_groups: int


@dataclasses.dataclass(frozen=True)
class Config:
    """The distinct SM90 1d2d kernel configuration the heuristic picks, exactly
    the fields ``sm90_fp8_gemm_1d2d.hpp``'s ``generate_impl`` bakes into the
    template + the launch config. Captured verbatim from the probe."""
    block_m: int
    block_n: int
    block_k: int
    swizzle_cd: int
    swizzle_ab: int
    num_stages: int
    num_last_stages: int
    num_tma_threads: int
    num_math_threads: int
    num_threads: int
    num_multicast: int
    is_multicast_on_a: bool
    num_sms: int
    smem_size: int


@dataclasses.dataclass(frozen=True)
class Variant:
    """One compiled kernel: the form it serves, the problem shape it specializes
    on, and the heuristic Config it bakes in. Dedup key is the whole triple —
    two problems that yield the same Config still need different kernels because
    n/k/num_groups are template params."""
    form: str
    problem: Problem
    config: Config


@dataclasses.dataclass(frozen=True)
class Bucket:
    """A routing-table row before dedup: which variant a probe resolved to."""
    form: str
    problem: Problem
    m_bucket: int
    variant_id: int


def align(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def run_probe(probe_bin: str, form: str, m: int, prob: Problem) -> Config:
    """Runs the compiled heuristic probe for one (form, shape, M) and parses its
    single ``CFG ...`` line into a Config. Raises on any deviation so the build
    fails loudly rather than baking a wrong config."""
    argv = [probe_bin, {"masked": "m", "dense": "n"}.get(form, "c"),
            str(m), str(prob.n), str(prob.k), str(prob.num_groups)]
    out = subprocess.run(argv, capture_output=True, text=True, check=True).stdout
    line = next((ln for ln in out.splitlines() if ln.startswith("CFG ")), None)
    if line is None:
        raise RuntimeError(f"probe emitted no CFG line for {argv}:\n{out}")
    kv = dict(tok.split("=", 1) for tok in line[len("CFG "):].split())
    swz_a, swz_b = int(kv["swz_a"]), int(kv["swz_b"])
    if swz_a != swz_b:
        raise RuntimeError(f"probe: swizzle_a {swz_a} != swizzle_b {swz_b} for {argv}")
    return Config(
        block_m=int(kv["block_m"]), block_n=int(kv["block_n"]), block_k=int(kv["block_k"]),
        swizzle_cd=int(kv["swz_cd"]), swizzle_ab=swz_a,
        num_stages=int(kv["num_stages"]), num_last_stages=int(kv["num_last_stages"]),
        num_tma_threads=int(kv["num_tma"]), num_math_threads=int(kv["num_math"]),
        num_threads=int(kv["num_threads"]),
        num_multicast=int(kv["num_multicast"]), is_multicast_on_a=bool(int(kv["on_a"])),
        num_sms=int(kv["num_sms"]), smem_size=int(kv["smem"]),
    )


# ── variant .cu emission (mirrors DeepGEMM's sm90_fp8_gemm_1d2d.hpp launcher) ─

# Descriptor group counts differ by form. For contiguous, A/D/sfa are single
# concatenated [m,·] tensors (num_groups applies only to B); for masked they are
# 3D [G,·,·] so num_groups applies to A/D/sfa too. This mirrors the host
# launcher's make_tma_{a,cd,sf}_desc num_groups arguments exactly.
_VARIANT_TEMPLATE = """\
// GENERATED by scripts/deepgemm_codegen.py — do not edit.
// variant @@ID@@ : @@FORM@@  @@NAME@@  n=@@N@@ k=@@K@@ num_groups=@@G@@
//   block_m=@@BM@@ block_n=@@BN@@ block_k=@@BK@@ stages=@@ST@@ last=@@LAST@@
//   multicast=@@MC@@ on_a=@@ONA@@ num_sms=@@SMS@@ threads=@@THR@@ smem=@@SMEM@@
//   swizzle_ab=@@SWZAB@@ swizzle_cd=@@SWZCD@@
#include <deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh>

#include "deepgemm_launch.cuh"
#include "deepgemm_ffi.cuh"

using namespace deep_gemm;

// Force-instantiate the concrete device kernel (compiled_dims 'nk' => SHAPE_M=0
// dynamic; SHAPE_N/SHAPE_K baked). Taking its address emits the sm_90a entry.
static auto* const kKernel_@@ID@@ = &sm90_fp8_gemm_1d2d_impl<
    /*SHAPE_M*/ 0, /*SHAPE_N*/ @@N@@, /*SHAPE_K*/ @@KALIGN@@,
    /*kNumGroups*/ @@G@@,
    /*BLOCK_M*/ @@BM@@, /*BLOCK_N*/ @@BN@@, /*BLOCK_K*/ @@BK@@,
    /*kSwizzleDMode*/ @@SWZCD@@,
    /*kNumStages*/ @@ST@@, /*kNumLastStages*/ @@LAST@@,
    /*kNumTMAThreads*/ @@TMATHR@@, /*kNumMathThreads*/ @@MATHTHR@@,
    /*kNumTMAMulticast*/ @@MC@@, /*kIsTMAMulticastOnA*/ @@ONA@@,
    /*kNumSMs*/ @@SMS@@, @@GEMMTYPE@@, EpilogueIdentity>;

namespace velos_deepgemm {

cudaError_t launch_variant_@@ID@@(const GroupedGemmArgs& g) {
    const int m = (int)g.m, n = (int)g.n, k = (int)g.k, ng = (int)g.num_groups;
    CUtensorMap ta, tb, td, tsfa;
    if (dg_desc_a(&ta, g.a, m, k, @@BM@@, @@BK@@, @@AG@@, @@SWZAB@@) != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    if (dg_desc_b(&tb, g.b, n, k, @@BN@@, @@BK@@, ng, @@SWZAB@@) != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    if (dg_desc_d(&td, g.d, m, n, @@BM@@, @@BN@@, @@AG@@, @@SWZCD@@) != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    if (dg_desc_sfa(&tsfa, g.sfa, m, k, @@BM@@, @@BK@@, @@AG@@) != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    return dg_launch((const void*)kKernel_@@ID@@, @@SMS@@, @@THR@@, @@SMEM@@, @@MC@@,
                     const_cast<float*>(g.sfb), const_cast<int*>(g.grouping),
                     g.m, g.n, g.k, ta, tb, td, tsfa, g.stream);
}

}  // namespace velos_deepgemm
"""


def emit_variant_cu(vid: int, v: Variant) -> str:
    c = v.config
    # A/D/sfa carry num_groups only in the masked (3D) form; contiguous and
    # dense are single [m,·] tensors (num_groups applies only to B), so = 1.
    a_groups = "ng" if v.form == "masked" else "1"
    subs = {
        "@@ID@@": str(vid), "@@FORM@@": v.form, "@@NAME@@": v.problem.name,
        "@@N@@": str(v.problem.n), "@@K@@": str(v.problem.k),
        "@@KALIGN@@": str(align(v.problem.k, 128)), "@@G@@": str(v.problem.num_groups),
        "@@BM@@": str(c.block_m), "@@BN@@": str(c.block_n), "@@BK@@": str(c.block_k),
        "@@ST@@": str(c.num_stages), "@@LAST@@": str(c.num_last_stages),
        "@@TMATHR@@": str(c.num_tma_threads), "@@MATHTHR@@": str(c.num_math_threads),
        "@@THR@@": str(c.num_threads), "@@MC@@": str(c.num_multicast),
        "@@ONA@@": "true" if c.is_multicast_on_a else "false",
        "@@SMS@@": str(c.num_sms), "@@SMEM@@": str(c.smem_size),
        "@@SWZAB@@": str(c.swizzle_ab), "@@SWZCD@@": str(c.swizzle_cd),
        "@@GEMMTYPE@@": GEMM_TYPE[v.form], "@@AG@@": a_groups,
    }
    src = _VARIANT_TEMPLATE
    for token, val in subs.items():
        src = src.replace(token, val)
    return src


# ── sweep + dedup ────────────────────────────────────────────────────────────

def sweep(probe_bin: str, form_problems: dict[str, list[Problem]], m_buckets: list[int],
          forms: tuple[str, ...]) -> tuple[list[Variant], list[Bucket]]:
    """Probes every (form, problem, M-bucket) and dedups. ``variants[i]`` is the
    i-th distinct kernel (index == variant id); ``buckets`` is one routing row
    per probe, resolved to a variant id. Each form draws from its own problem set
    (``form_problems[form]``) — dense shapes are num_groups=1, the grouped forms
    carry the real expert count. The M ladder has many rungs but the heuristic
    yields only a handful of distinct configs, so we compile few."""
    variants: list[Variant] = []
    index: dict[Variant, int] = {}
    buckets: list[Bucket] = []
    for form in forms:
        for prob in form_problems.get(form, []):
            for m in m_buckets:
                cfg = run_probe(probe_bin, form, m, prob)
                variant = Variant(form=form, problem=prob, config=cfg)
                vid = index.get(variant)
                if vid is None:
                    vid = len(variants)
                    index[variant] = vid
                    variants.append(variant)
                buckets.append(Bucket(form=form, problem=prob, m_bucket=m, variant_id=vid))
    return variants, buckets


# ── artifact writers (define the seam contract) ─────────────────────────────

def write_launchers(gen_dir: pathlib.Path, variants: list[Variant]) -> None:
    for vid, v in enumerate(variants):
        (gen_dir / f"variant_{vid}.cu").write_text(emit_variant_cu(vid, v))


def write_dispatch_inc(gen_dir: pathlib.Path, variants: list[Variant]) -> None:
    """The C++ ``deepgemm_dispatch.inc`` #include'd by deepgemm_ffi.cu: declares
    every launcher and defines the three form dispatch switches. A variant id
    handed to the wrong form's switch hits the -1 default rather than launching
    a mismatched kernel."""
    lines = [
        "// GENERATED by scripts/deepgemm_codegen.py — do not edit.",
        "// Per-variant launcher declarations + the three form dispatch switches.",
        "namespace velos_deepgemm {",
        "",
    ]
    for vid in range(len(variants)):
        lines.append(f"cudaError_t launch_variant_{vid}(const GroupedGemmArgs&);")
    lines.append("")
    for form, fn in (("contiguous", "dispatch_contiguous"), ("masked", "dispatch_masked"),
                     ("dense", "dispatch_dense")):
        lines.append(f"int {fn}(int variant_id, const GroupedGemmArgs& args) {{")
        lines.append("    switch (variant_id) {")
        for vid, v in enumerate(variants):
            if v.form == form:
                lines.append(f"        case {vid}: "
                             f"return static_cast<int>(launch_variant_{vid}(args));")
        lines.append("        default: return -1;  // no launcher for this variant id")
        lines.append("    }")
        lines.append("}")
        lines.append("")
    lines.append("}  // namespace velos_deepgemm")
    (gen_dir / "deepgemm_dispatch.inc").write_text("\n".join(lines) + "\n")


def write_variants_rs(path: pathlib.Path, buckets: list[Bucket]) -> None:
    """The Rust routing table crate::deepgemm ``include!``s: one row per probe,
    mapping (form, n, k, num_groups, m_bucket) to the resolved variant id.
    select_variant() reads it as a step function in M."""
    lines = [
        "// GENERATED by scripts/deepgemm_codegen.py — do not edit.",
        "// (form, n, k, num_groups, m_bucket) -> precompiled variant id.",
        "static DEEPGEMM_VARIANTS: &[VariantEntry] = &[",
    ]
    for b in buckets:
        form = {
            "contiguous": "Form::Contiguous",
            "masked": "Form::Masked",
            "dense": "Form::Dense",
        }[b.form]
        lines.append(
            f"    VariantEntry {{ form: {form}, n: {b.problem.n}, k: {b.problem.k}, "
            f"num_groups: {b.problem.num_groups}, m_bucket: {b.m_bucket}, "
            f"variant_id: {b.variant_id} }},"
        )
    lines.append("];")
    path.write_text("\n".join(lines) + "\n")


# ── entry point ──────────────────────────────────────────────────────────────

def parse_problems(spec: str) -> list[Problem]:
    problems = []
    for item in spec.split(","):
        name, n, k, g = item.split(":")
        problems.append(Problem(name=name, n=int(n), k=int(k), num_groups=int(g)))
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arch", default="sm90",
                    help="target arch (only sm90/Hopper is supported today)")
    ap.add_argument("--probe-bin", required=True,
                    help="path to the compiled dg_heuristic_probe binary")
    ap.add_argument("--gen-dir", required=True, type=pathlib.Path,
                    help="output dir for variant_*.cu + deepgemm_dispatch.inc")
    ap.add_argument("--variants-rs", required=True, type=pathlib.Path,
                    help="output path for the generated deepgemm_variants.rs")
    ap.add_argument("--problems", default=DEFAULT_PROBLEMS,
                    help="comma list of name:n:k:num_groups for the grouped forms "
                         "(default: model MoE GEMMs)")
    ap.add_argument("--dense-problems", default=DEFAULT_DENSE_PROBLEMS,
                    help="comma list of name:n:k:num_groups for the dense form "
                         "(num_groups should be 1; default: model dense projections)")
    ap.add_argument("--m-buckets", default=DEFAULT_M_BUCKETS,
                    help="comma list of 128-aligned M buckets to probe")
    ap.add_argument("--forms", default=",".join(FORMS),
                    help="comma list of forms to generate (contiguous,masked,dense)")
    args = ap.parse_args()

    if args.arch != "sm90":
        print(f"!! only sm90 is supported, got {args.arch!r}", file=sys.stderr)
        return 2

    problems = parse_problems(args.problems)
    dense_problems = parse_problems(args.dense_problems)
    m_buckets = [int(x) for x in args.m_buckets.split(",")]
    forms = tuple(f.strip() for f in args.forms.split(",") if f.strip())

    # Each form draws from its own problem set: the grouped forms share the
    # expert GEMM shapes, dense uses the num_groups=1 projections.
    form_problems = {
        "contiguous": problems,
        "masked": problems,
        "dense": dense_problems,
    }

    variants, buckets = sweep(args.probe_bin, form_problems, m_buckets, forms)
    print(f">> {len(buckets)} probes collapsed to {len(variants)} distinct variants")

    args.gen_dir.mkdir(parents=True, exist_ok=True)
    write_launchers(args.gen_dir, variants)
    write_dispatch_inc(args.gen_dir, variants)
    args.variants_rs.parent.mkdir(parents=True, exist_ok=True)
    write_variants_rs(args.variants_rs, buckets)

    print(f">> wrote {len(variants)} launchers + deepgemm_dispatch.inc to {args.gen_dir}")
    print(f">> wrote routing table to {args.variants_rs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
