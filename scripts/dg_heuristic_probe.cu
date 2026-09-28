// Offline SM90 config probe for DeepGEMM v2.1.1.post3 (pinned submodule).
//
// This is the *build-time* half of DeepGEMM's config heuristic, compiled and
// run once per (form, gemm-shape, M-bucket) by scripts/deepgemm_codegen.py to
// freeze the heuristic's choices into a routing table. It links against the
// pinned submodule's header-only `get_best_config<SM90ArchSpec>` (the SAME
// heuristic DeepGEMM's own JIT runs), so the flat GemmConfig it prints matches
// the 17-parameter `sm90_fp8_gemm_1d2d_impl<...>` device kernel the generated
// AOT variants instantiate. NO device code and NO runtime compilation: it only
// reads the heuristic and prints a machine-parseable line.
//
// Build (see scripts/build_deepgemm.sh for the full flag set): needs the pinned
// DeepGEMM headers, cutlass/cute, libtorch (host-only, for at::ScalarType), and
// the CUDA/nvidia pip includes. Run: `./dg_heuristic_probe <c|m> m n k groups`.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <torch/python.h>
#include "csrc/utils/system.hpp"
#include "csrc/jit_kernels/heuristics/sm90.hpp"

using namespace deep_gemm;

// argv: form(c|m|n) m n k groups
//   contiguous: heuristic num_groups arg = 1, gemm_type = MGroupedContiguous
//   masked:     heuristic num_groups arg = groups, gemm_type = MGroupedMasked
//   dense:      heuristic num_groups arg = 1, gemm_type = Normal
// (The device-kernel template kNumGroups is the real expert count for the
//  grouped forms and 1 for dense; that is baked by the codegen, not chosen here.)
int main(int argc, char** argv) {
    int num_sms = device_runtime->get_num_sms();
    const char* form = argc > 1 ? argv[1] : "c";
    int m = argc > 2 ? atoi(argv[2]) : 512;
    int n = argc > 3 ? atoi(argv[3]) : 1024;
    int k = argc > 4 ? atoi(argv[4]) : 2048;
    int groups = argc > 5 ? atoi(argv[5]) : 1;
    GemmType gt = (form[0] == 'm') ? GemmType::MGroupedMasked
                : (form[0] == 'n') ? GemmType::Normal
                                   : GemmType::MGroupedContiguous;
    int heur_groups = (form[0] == 'm') ? groups : 1;
    auto cfg = get_best_config<SM90ArchSpec>(
        gt, KernelType::Kernel1D2D, m, n, k, heur_groups,
        cute::UMMA::Major::K, cute::UMMA::Major::K,
        torch::kFloat8_e4m3fn, torch::kBFloat16, false, num_sms);
    printf("CFG block_m=%d block_n=%d block_k=%d num_stages=%d num_last_stages=%d "
           "num_multicast=%d on_a=%d num_sms=%d smem=%d swz_a=%d swz_b=%d swz_cd=%d "
           "num_threads=%d num_tma=%d num_math=%d\n",
           cfg.block_m, cfg.block_n, cfg.block_k, cfg.num_stages, cfg.num_last_stages,
           cfg.multicast_config.num_multicast, (int)cfg.multicast_config.is_multicast_on_a,
           cfg.num_sms, cfg.smem_config.smem_size, cfg.smem_config.swizzle_a_mode,
           cfg.smem_config.swizzle_b_mode, cfg.smem_config.swizzle_cd_mode,
           cfg.thread_config.num_threads, cfg.thread_config.num_tma_threads,
           cfg.thread_config.num_math_threads);
    return 0;
}
