#pragma once

#include <cstdio>
#include <format>

#include <deep_gemm/layout/mega_mhc.cuh>
#include <deep_gemm/layout/sm90_mega_mhc.cuh>

#include "../../runtime/jit.hpp"
#include "../heuristics/sm90.hpp"
#include "runtime_utils.hpp"

namespace deep_gemm {

// Split-K of the HC projection. One task is an (m-block, split) pair; the persistent grid walks
// them in order. Choose the split count that minimizes the longest CTA's share of K blocks.
static uint32_t get_sm90_mega_mhc_num_splits(const uint32_t num_m_blocks, const uint32_t num_k_blocks,
                                             const uint32_t num_sms) {
    namespace mhc_layout = layout::mega_mhc;
    const uint32_t max_splits = std::min(mhc_layout::kNumMaxSplits, num_k_blocks);
    uint32_t best_splits = 1;
    uint64_t best_cost = UINT64_MAX;
    for (uint32_t splits = 1; splits <= max_splits; ++ splits) {
        // Longest CTA: ceil(tasks / CTAs) tasks of ceil(K blocks / splits) blocks
        const uint64_t num_tasks = static_cast<uint64_t>(num_m_blocks) * splits;
        const uint64_t cost = ceil_div<uint64_t>(num_tasks, num_sms) * ceil_div<uint64_t>(num_k_blocks, splits);
        // Fewer splits win ties: they move less partial data
        if (cost < best_cost) {
            best_cost = cost;
            best_splits = splits;
        }
    }
    return best_splits;
}

static void sm90_mega_mhc(
    const torch::Tensor& x, const torch::Tensor& residual,
    const torch::Tensor& post_mix, const torch::Tensor& comb_res_mix,
    const torch::Tensor& shifted_prev_mix, const torch::Tensor& fn,
    const torch::Tensor& mix_scales, const torch::Tensor& mix_bases,
    const float& hc_norm_eps, const float& hc_pre_eps, const float& hc_post_scale,
    const float& sinkhorn_eps, const int& num_sinkhorn_iters,
    const torch::Tensor& rmsnorm_weight, const float& rmsnorm_eps,
    const torch::Tensor& new_residual,
    const torch::Tensor& new_prev_mix, const torch::Tensor& new_post_mix,
    const torch::Tensor& new_comb_res_mix, const torch::Tensor& y_bf16,
    const float& rmsnorm_scale,
    const int& num_tokens, const int& hidden, const int& num_splits, const int& num_sms) {
    namespace mhc_layout = layout::mega_mhc;
    namespace sm90_layout = layout::sm90_mega_mhc;
    const auto smem_size = static_cast<int>(sizeof(sm90_layout::SharedStorage));
    DG_HOST_ASSERT(smem_size <= SM90ArchSpec::smem_capacity);

    const auto make_hidden_tma_desc = [&](const torch::Tensor& tensor) {
        return make_tma_2d_desc(tensor, hidden, num_tokens, mhc_layout::BLOCK_K, mhc_layout::BLOCK_M,
                                static_cast<int>(tensor.stride(0)), mhc_layout::kSwizzleMode);
    };
    const auto make_residual_tma_desc = [&](const torch::Tensor& tensor) {
        return make_tma_3d_desc(
            tensor, hidden, num_tokens, mhc_layout::kNumRoutes,
            mhc_layout::BLOCK_K, mhc_layout::BLOCK_M, mhc_layout::kNumRoutes,
            static_cast<int>(tensor.stride(0)), static_cast<int>(tensor.stride(1)), mhc_layout::kSwizzleMode);
    };
    const auto tensor_map_residual = make_residual_tma_desc(residual);
    const auto tensor_map_x = make_hidden_tma_desc(x);
    const auto tensor_map_fn = make_tma_3d_desc(
        fn,
        hidden, mhc_layout::kNumHCOutputs, mhc_layout::kNumRoutes,
        mhc_layout::BLOCK_K, mhc_layout::kNumHCOutputs, mhc_layout::kNumRoutes,
        static_cast<int>(fn.stride(0)), hidden,
        mhc_layout::kSwizzleMode, 0, true);
    const auto tensor_map_new_residual = make_residual_tma_desc(new_residual);
    const auto tensor_map_y_bf16 = make_hidden_tma_desc(y_bf16);

    const auto num_m_blocks = ceil_div(num_tokens, static_cast<int>(mhc_layout::BLOCK_M));
    const auto num_tasks = num_m_blocks * num_splits;
    const auto num_ctas = std::min(num_tasks, num_sms);

    // Split partials: [task, 64, 24] projections plus two [task, 64] squared-sum rows
    const auto num_scratch_floats = static_cast<int64_t>(num_tasks) *
        (mhc_layout::kNumGemmPartialElementsPerTask + 2 * mhc_layout::kNumSqrSumPartialElementsPerTask);
    const auto scratch = torch::empty({num_scratch_floats}, x.options().dtype(torch::kFloat));
    const auto gemm_partials = scratch.data_ptr<float>();
    const auto hc_norm_sqr_partials = gemm_partials + static_cast<int64_t>(num_tasks) * mhc_layout::kNumGemmPartialElementsPerTask;
    const auto x1_sqr_partials = hc_norm_sqr_partials + static_cast<int64_t>(num_tasks) * mhc_layout::kNumSqrSumPartialElementsPerTask;

    if (deep_jit::get_env<int>("DG_PRINT_CONFIGS")) {
        printf("Mega shifted mHC (sm90): T=%d, H=%d, splits=%d, tasks=%d, CTAs=%d, shared memory=%d\n",
               num_tokens, hidden, num_splits, num_tasks, num_ctas, smem_size);
    }

    const mhc_layout::MixArgs mix_args = {
        .scales = mix_scales.data_ptr<float>(),
        .bases = mix_bases.data_ptr<float>(),
        .new_prev_mix = new_prev_mix.data_ptr<float>(),
        .new_post_mix = new_post_mix.data_ptr<float>(),
        .new_comb_res_mix = new_comb_res_mix.data_ptr<float>(),
        .hc_norm_eps = hc_norm_eps,
        .hc_pre_eps = hc_pre_eps,
        .hc_post_scale = hc_post_scale,
        .sinkhorn_eps = sinkhorn_eps,
        .num_sinkhorn_iters = static_cast<uint32_t>(num_sinkhorn_iters),
    };
    const mhc_layout::NormArgs norm_args = {
        .num_tokens = static_cast<uint32_t>(num_tokens),
        .weight = reinterpret_cast<const nv_bfloat16*>(rmsnorm_weight.data_ptr()),
        .new_residual = reinterpret_cast<const nv_bfloat16*>(new_residual.data_ptr()),
        .eps = rmsnorm_eps,
        .scale = rmsnorm_scale,
        .y_bf16 = reinterpret_cast<nv_bfloat16*>(y_bf16.data_ptr()),
        .y_fp8 = nullptr,
        .y_primary_sf = nullptr,
        .y_primary_sf_stride_token = 0,
        .y_primary_sf_stride_word = 0,
        .y_shared_sf = nullptr,
        .y_shared_sf_stride_word = 0,
    };

    const auto post_kernel = jit->compile("sm90_mega_mhc_post_gemm", std::format(R"(
#include <deep_gemm/impls/sm90_mega_mhc.cuh>
using namespace deep_gemm;
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm90_mega_mhc_post_gemm_impl<{}>);
}};
)", hidden));
    const auto mix_kernel = jit->compile("sm90_mega_mhc_mix_norm", std::format(R"(
#include <deep_gemm/impls/sm90_mega_mhc.cuh>
using namespace deep_gemm;
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm90_mega_mhc_mix_norm_impl<{}>);
}};
)", hidden));

    jit->launch(
        post_kernel, {
            .num_smem_bytes = smem_size,
            .grid_dim = dim3(num_ctas, 1, 1),
            .block_dim = dim3(sm90_layout::kNumPostThreads, 1, 1),
        },
        tensor_map_residual, tensor_map_x, tensor_map_fn, tensor_map_new_residual, tensor_map_y_bf16,
        reinterpret_cast<const float*>(post_mix.data_ptr()),
        reinterpret_cast<const float*>(comb_res_mix.data_ptr()),
        reinterpret_cast<const float*>(shifted_prev_mix.data_ptr()),
        gemm_partials, hc_norm_sqr_partials, x1_sqr_partials,
        static_cast<uint32_t>(num_tokens), static_cast<uint32_t>(num_splits));
    jit->launch(
        mix_kernel, {
            .num_smem_bytes = 0,
            .grid_dim = dim3(num_tokens, 1, 1),
            .block_dim = dim3(sm90_layout::kNumMixThreads, 1, 1),
        },
        mix_args, norm_args,
        static_cast<const float*>(gemm_partials), static_cast<const float*>(hc_norm_sqr_partials),
        static_cast<const float*>(x1_sqr_partials), static_cast<uint32_t>(num_splits));
}

} // namespace deep_gemm
