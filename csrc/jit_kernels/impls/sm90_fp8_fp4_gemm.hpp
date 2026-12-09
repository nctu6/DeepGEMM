#pragma once

#include <algorithm>
#include <format>
#include <torch/python.h>

#include "../../runtime/runtime.hpp"
#include "../../utils/exception.hpp"
#include "runtime_utils.hpp"

namespace deep_gemm {

// SM90 grouped GEMM of FP8 E4M3 activations (one fp32 scale per token) against packed FP4 E2M1 weights with 1x32 UE8M0
// scales. The kernel and the packed weight layout are described in `sm90_fp8_fp4_gemm.cuh`.
class SM90FP8FP4GemmRuntime final {
public:
    struct Args {
        int num_groups, block_m, num_stages, num_sms, num_ctas_per_sm;
        bool wide_tile;
        GemmType gemm_type;
        int m, n, k;
        deep_jit::cuda::LaunchOptions options;
        const void *w, *w_sf, *sfa;
        void *grouped_layout, *d;
        CUtensorMap tensor_map_a, tensor_map_d;
    };

    static void compile_and_launch(const std::string& tag, const Args& args) {
        // Only the tile and the pipeline are compiled in; shapes are runtime arguments
        const auto kernel = jit->compile(tag, std::format(R"(
#include <deep_gemm/impls/sm90_fp8_fp4_gemm.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm90_fp8_fp4_gemm_impl<
        {}, {}, {}, {}, {}, {}, {}
    >);
}};
)",
        args.num_groups, args.block_m, args.num_stages, args.num_sms, to_string(args.gemm_type), args.num_ctas_per_sm,
        args.wide_tile ? "true" : "false"));

        jit->launch(kernel, args.options,
                    args.w, args.w_sf, args.sfa, args.grouped_layout, args.d,
                    static_cast<uint32_t>(args.m), static_cast<uint32_t>(args.n), static_cast<uint32_t>(args.k),
                    args.tensor_map_a, args.tensor_map_d);
    }
};

static constexpr int kSM90FP4SmemCapacity = 232448;
static constexpr int kSM90FP4BlockN = 128;
static constexpr int kSM90FP4BlockK = 128;

// Tiles of up to 32 tokens leave the math warps short of independent work (two warps per scheduler): two CTAs per SM
// double them, which is 15-20 % faster for the V4.1 MoE shapes on H200 at 1-64 tokens per expert. Wider tiles need
// the register file of one CTA (two CTAs cap the kernel at 112 registers per thread)
static int get_sm90_fp8_fp4_num_ctas_per_sm(const int& block_m) {
    return block_m <= 64 ? 2 : 1;
}
// Tiles of 64 rows and more store their output with TMA and read the token scales from shared memory (see
// `sm90_fp8_fp4_gemm.cuh`)
static bool get_sm90_fp8_fp4_wide_tile(const int& block_m) {
    return block_m % 64 == 0;
}
// Output staging: small tiles transpose through a padded `[block_m][128 + 8]` bf16 area, wide tiles stage two
// `[block_m][64]` bf16 halves (TMA 128B swizzle)
static int get_sm90_fp8_fp4_smem_d(const int& block_m) {
    return get_sm90_fp8_fp4_wide_tile(block_m) ? block_m * kSM90FP4BlockN * 2 : align(block_m * (kSM90FP4BlockN + 8) * 2, 1024);
}
// Per stage: tokens, packed weights, weight scales and, for wide tiles, the token scales of the tile
static int get_sm90_fp8_fp4_smem_per_stage(const int& block_m) {
    return block_m * kSM90FP4BlockK + kSM90FP4BlockN * kSM90FP4BlockK / 2 + kSM90FP4BlockN * 4 +
           (get_sm90_fp8_fp4_wide_tile(block_m) ? block_m * 4 : 0);
}
static int get_sm90_fp8_fp4_num_stages(const int& block_m, const int& num_ctas_per_sm) {
    const int smem_d = get_sm90_fp8_fp4_smem_d(block_m);
    const int smem_per_stage = get_sm90_fp8_fp4_smem_per_stage(block_m);
    const int smem_barriers = 1024;
    // Each CTA keeps 1 KB of the SM's shared memory for the system
    const int capacity = (kSM90FP4SmemCapacity + 1024) / num_ctas_per_sm - 1024;
    return std::min((capacity - smem_d - smem_barriers) / smem_per_stage, 8);
}

static int get_sm90_fp8_fp4_smem_size(const int& block_m, const int& num_stages) {
    return get_sm90_fp8_fp4_smem_d(block_m) + num_stages * get_sm90_fp8_fp4_smem_per_stage(block_m) + num_stages * 2 * 8;
}

static void check_sm90_fp8_fp4_operands(const torch::Tensor& a, const torch::Tensor& sfa,
                                        const torch::Tensor& w, const torch::Tensor& w_sf,
                                        const torch::Tensor& d, const int& block_m,
                                        const int& num_groups, const int& n, const int& k) {
    DG_HOST_ASSERT(jit->device.get_arch_major() == 9);
    DG_HOST_ASSERT(block_m % 8 == 0 and block_m >= 8 and block_m <= 256);
    DG_HOST_ASSERT(a.scalar_type() == torch::kFloat8_e4m3fn and a.stride(-1) == 1);
    DG_HOST_ASSERT(sfa.scalar_type() == torch::kFloat and sfa.is_contiguous());
    DG_HOST_ASSERT(w.scalar_type() == torch::kByte or w.scalar_type() == torch::kChar);
    DG_HOST_ASSERT(w.is_contiguous() and w_sf.scalar_type() == torch::kByte and w_sf.is_contiguous());
    DG_HOST_ASSERT(d.scalar_type() == torch::kBFloat16 and d.is_contiguous());
    // `n` is a whole number of 128-row weight blocks and `k` a whole number of 64-element halves of a K block
    DG_HOST_ASSERT(n % kSM90FP4BlockN == 0 and k % 64 == 0 and n > 0 and k > 0);
    DG_HOST_ASSERT(static_cast<int64_t>(w.numel()) == static_cast<int64_t>(num_groups) * n * (k / 2));
    DG_HOST_ASSERT(static_cast<int64_t>(w_sf.numel()) ==
                   static_cast<int64_t>(num_groups) * n * ceil_div(k, kSM90FP4BlockK) * 4);
    DG_HOST_ASSERT(reinterpret_cast<std::uintptr_t>(w.data_ptr()) % 16 == 0 and
                   reinterpret_cast<std::uintptr_t>(w_sf.data_ptr()) % 16 == 0 and
                   reinterpret_cast<std::uintptr_t>(d.data_ptr()) % 16 == 0 and
                   reinterpret_cast<std::uintptr_t>(sfa.data_ptr()) % 16 == 0);
}

// `a` is `[M, K]` (`M` a multiple of `block_m`), `sfa` is `[M]`, `d` is `[M, N]`; `grouped_layout[i]` is the group of row `i`
// (-1 for padding rows) and every group starts at a multiple of `block_m`
static void sm90_m_grouped_fp8_fp4_gemm_contiguous(const torch::Tensor& a, const torch::Tensor& sfa,
                                                   const torch::Tensor& w, const torch::Tensor& w_sf,
                                                   const torch::Tensor& d, const torch::Tensor& grouped_layout,
                                                   const int& num_groups, const int& n, const int& k,
                                                   const int& block_m) {
    const int m = static_cast<int>(a.size(0));
    check_sm90_fp8_fp4_operands(a, sfa, w, w_sf, d, block_m, num_groups, n, k);
    DG_HOST_ASSERT(a.dim() == 2 and a.size(1) == k and sfa.numel() == m and d.size(0) == m and d.size(1) == n);
    DG_HOST_ASSERT(grouped_layout.scalar_type() == torch::kInt and grouped_layout.is_contiguous() and grouped_layout.numel() == m);
    DG_HOST_ASSERT(m % block_m == 0);
    if (m == 0)
        return;

    const int num_ctas_per_sm = get_sm90_fp8_fp4_num_ctas_per_sm(block_m);
    const int num_stages = get_sm90_fp8_fp4_num_stages(block_m, num_ctas_per_sm);
    DG_HOST_ASSERT(num_stages >= 2);
    const int num_sms = runtime->get_num_sms() * num_ctas_per_sm;
    const auto tensor_map_a = make_tma_a_desc(cute::UMMA::Major::K, a, m, k, block_m, kSM90FP4BlockK,
                                              static_cast<int>(a.stride(0)), 1, kSM90FP4BlockK);
    // Wide tiles store each math warp group's 64 output columns with one TMA store (128B swizzle)
    const auto tensor_map_d = make_tma_cd_desc(d, m, n, block_m, kSM90FP4BlockN / 2, n, 1, 128);
    SM90FP8FP4GemmRuntime::compile_and_launch("sm90_m_grouped_fp8_fp4_gemm_contiguous", {
        // The group count is only read by the masked scheduler; keep it out of the contiguous kernel's compile key
        .num_groups = 0, .block_m = block_m, .num_stages = num_stages, .num_sms = num_sms, .num_ctas_per_sm = num_ctas_per_sm,
        .wide_tile = get_sm90_fp8_fp4_wide_tile(block_m),
        .gemm_type = GemmType::MGroupedContiguous,
        .m = m, .n = n, .k = k,
        .options = {
            .num_smem_bytes = get_sm90_fp8_fp4_smem_size(block_m, num_stages),
            .grid_dim = dim3(num_sms, 1, 1),
            .block_dim = dim3(256 + (num_ctas_per_sm == 1 ? 128 : 32), 1, 1),
            .cluster_dim = dim3(1, 1, 1),
        },
        .w = w.data_ptr(), .w_sf = w_sf.data_ptr(), .sfa = sfa.data_ptr(),
        .grouped_layout = grouped_layout.data_ptr(), .d = d.data_ptr(),
        .tensor_map_a = tensor_map_a, .tensor_map_d = tensor_map_d,
    });
}

// `a` is `[G, M, K]` (`M` a multiple of `block_m`), `sfa` is `[G, M]`, `d` is `[G, M, N]`; group `g` computes its first
// `masked_m[g]` rows
static void sm90_m_grouped_fp8_fp4_gemm_masked(const torch::Tensor& a, const torch::Tensor& sfa,
                                               const torch::Tensor& w, const torch::Tensor& w_sf,
                                               const torch::Tensor& d, const torch::Tensor& masked_m,
                                               const int& n, const int& k, const int& block_m) {
    DG_HOST_ASSERT(a.dim() == 3);
    const int num_groups = static_cast<int>(a.size(0)), m = static_cast<int>(a.size(1));
    check_sm90_fp8_fp4_operands(a, sfa, w, w_sf, d, block_m, num_groups, n, k);
    DG_HOST_ASSERT(a.size(2) == k and sfa.numel() == static_cast<int64_t>(num_groups) * m);
    DG_HOST_ASSERT(d.dim() == 3 and d.size(0) == num_groups and d.size(1) == m and d.size(2) == n);
    DG_HOST_ASSERT(masked_m.scalar_type() == torch::kInt and masked_m.is_contiguous() and masked_m.numel() == num_groups);
    DG_HOST_ASSERT(m % block_m == 0 and m > 0);

    const int num_ctas_per_sm = get_sm90_fp8_fp4_num_ctas_per_sm(block_m);
    const int num_stages = get_sm90_fp8_fp4_num_stages(block_m, num_ctas_per_sm);
    DG_HOST_ASSERT(num_stages >= 2);
    const int num_sms = runtime->get_num_sms() * num_ctas_per_sm;
    const auto tensor_map_a = make_tma_a_desc(cute::UMMA::Major::K, a, m, k, block_m, kSM90FP4BlockK,
                                              static_cast<int>(a.stride(1)), num_groups, kSM90FP4BlockK);
    const auto tensor_map_d = make_tma_cd_desc(d, m, n, block_m, kSM90FP4BlockN / 2, n, num_groups, 128);
    SM90FP8FP4GemmRuntime::compile_and_launch("sm90_m_grouped_fp8_fp4_gemm_masked", {
        .num_groups = num_groups, .block_m = block_m, .num_stages = num_stages, .num_sms = num_sms, .num_ctas_per_sm = num_ctas_per_sm,
        .wide_tile = get_sm90_fp8_fp4_wide_tile(block_m),
        .gemm_type = GemmType::MGroupedMasked,
        .m = m, .n = n, .k = k,
        .options = {
            .num_smem_bytes = get_sm90_fp8_fp4_smem_size(block_m, num_stages),
            .grid_dim = dim3(num_sms, 1, 1),
            .block_dim = dim3(256 + (num_ctas_per_sm == 1 ? 128 : 32), 1, 1),
            .cluster_dim = dim3(1, 1, 1),
        },
        .w = w.data_ptr(), .w_sf = w_sf.data_ptr(), .sfa = sfa.data_ptr(),
        .grouped_layout = masked_m.data_ptr(), .d = d.data_ptr(),
        .tensor_map_a = tensor_map_a, .tensor_map_d = tensor_map_d,
    });
}

} // namespace deep_gemm
