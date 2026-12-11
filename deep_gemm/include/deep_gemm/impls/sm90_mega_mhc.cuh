#pragma once
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"

#include <cute/arch/copy_sm90_tma.hpp>
#include <cutlass/arch/barrier.h>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/layout/mega_mhc.cuh>
#include <deep_gemm/layout/sm90_mega_mhc.cuh>
#include <deep_gemm/mma/sm90.cuh>
#include <deep_gemm/ptx/utils.cuh>
#include <deep_gemm/ptx/wgmma.cuh>

namespace deep_gemm {

// Hopper shifted mega mHC, split into two ordinary launches (no cross-CTA barrier, so it is
// CUDA-graph safe by construction):
//
//   1. `sm90_mega_mhc_post_gemm_impl`: persistent over (m-block, K-split) tasks. Per hidden block the
//      Post math (new residual = post * x + comb^T * residual, BF16-rounded, and the shifted input
//      X1 = sum_route pre * new residual) runs on the tile in shared memory, the BF16-rounded new
//      residual feeds the TF32 HC projection through register-A WGMMA, and a store warp writes the
//      new residual and X1 back with TMA. Every task writes its split partials (HC GEMM outputs and
//      the two squared-sum rows) to scratch.
//   2. `sm90_mega_mhc_mix_norm_impl`: one CTA per token reduces the split partials in a fixed
//      order, derives the next pre/post/comb coefficients, and normalizes X1 in place.
namespace sm90_mhc {

using namespace layout::sm90_mega_mhc;

// Element offset of `(row, col)` inside one 64 x 64 BF16 tile with 128B swizzle
CUTLASS_DEVICE uint32_t get_tile_offset(const uint32_t& row, const uint32_t& col) {
    return row * BLOCK_K + (((col >> 3) ^ (row & 7)) << 3) + (col & 7);
}

CUTLASS_DEVICE uint32_t get_num_k_blocks(const uint32_t& num_total_k_blocks, const uint32_t& num_splits,
                                         const uint32_t& split_idx) {
    return num_total_k_blocks / num_splits + (split_idx < num_total_k_blocks % num_splits);
}

CUTLASS_DEVICE uint32_t get_first_k_block(const uint32_t& num_total_k_blocks, const uint32_t& num_splits,
                                          const uint32_t& split_idx) {
    return split_idx * (num_total_k_blocks / num_splits) + cute::min(split_idx, num_total_k_blocks % num_splits);
}

} // namespace sm90_mhc

template <uint32_t kHidden>
CUTLASS_GLOBAL void __launch_bounds__(sm90_mhc::kNumPostThreads, 1)
sm90_mega_mhc_post_gemm_impl(const __grid_constant__ cute::TmaDescriptor tensor_map_residual,
                             const __grid_constant__ cute::TmaDescriptor tensor_map_x,
                             const __grid_constant__ cute::TmaDescriptor tensor_map_fn,
                             const __grid_constant__ cute::TmaDescriptor tensor_map_new_residual,
                             const __grid_constant__ cute::TmaDescriptor tensor_map_y_bf16,
                             const float* post_mix, const float* comb_res_mix, const float* pre_mix,
                             float* gemm_partials, float* hc_norm_sqr_partials, float* x1_sqr_partials,
                             const uint32_t num_tokens, const uint32_t num_splits) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900)) or defined(__CLION_IDE__)
    using namespace sm90_mhc;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;

    DG_STATIC_ASSERT(kHidden % BLOCK_K == 0, "Invalid hidden size");
    constexpr uint32_t kNumTotalKBlocks = kHidden / BLOCK_K;
    constexpr uint32_t kNumTMABytesPerStage = sizeof(layout::sm90_mega_mhc::SharedStorage::residual[0]) +
                                              sizeof(layout::sm90_mega_mhc::SharedStorage::x[0]) +
                                              sizeof(layout::sm90_mega_mhc::SharedStorage::fn[0]);

    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
    const uint32_t lane_idx = ptx::get_lane_idx();

    extern __shared__ __align__(1024) uint8_t smem_buffer[];
    auto& smem = *reinterpret_cast<layout::sm90_mega_mhc::SharedStorage*>(smem_buffer);

    if (warp_idx == 0 and cute::elect_one_sync()) {
        for (const auto& tensor_map: {&tensor_map_residual, &tensor_map_x, &tensor_map_fn,
                                      &tensor_map_new_residual, &tensor_map_y_bf16})
            cute::prefetch_tma_descriptor(tensor_map);
        #pragma unroll
        for (uint32_t i = 0; i < kNumStages; ++ i) {
            smem.full_barriers[i].init(1);
            smem.ready_barriers[i].init(kNumMathThreads);
            smem.empty_barriers[i].init(1);
        }
        cutlass::arch::fence_barrier_init();
    }
    __syncthreads();

    // Under PDL this kernel may start before its producers finish: every global input is read below
    cudaGridDependencySynchronize();

    const uint32_t num_m_blocks = math::ceil_div(num_tokens, BLOCK_M);
    const uint32_t num_tasks = num_m_blocks * num_splits;

    if (warp_idx == kNumMathThreads / 32) {
        // TMA load warp
        uint32_t iter_idx = 0;
        for (uint32_t task_idx = blockIdx.x; task_idx < num_tasks; task_idx += gridDim.x) {
            const uint32_t split_idx = task_idx % num_splits;
            const uint32_t m_idx = task_idx / num_splits * BLOCK_M;
            const uint32_t first_k_block = get_first_k_block(kNumTotalKBlocks, num_splits, split_idx);
            const uint32_t num_k_blocks = get_num_k_blocks(kNumTotalKBlocks, num_splits, split_idx);
            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; ++ k_block_idx, ++ iter_idx) {
                const uint32_t stage_idx = iter_idx % kNumStages;
                const uint32_t k_idx = (first_k_block + k_block_idx) * BLOCK_K;
                if (cute::elect_one_sync()) {
                    smem.empty_barriers[stage_idx].wait(((iter_idx / kNumStages) & 1) ^ 1);
                    tma::copy<BLOCK_K, BLOCK_M, kSwizzleMode, nv_bfloat16, true>(
                        &tensor_map_residual, &smem.full_barriers[stage_idx],
                        smem.residual[stage_idx][0], k_idx, m_idx);
                    tma::copy<BLOCK_K, BLOCK_M, kSwizzleMode, nv_bfloat16>(
                        &tensor_map_x, &smem.full_barriers[stage_idx], smem.x[stage_idx], k_idx, m_idx);
                    tma::copy<BLOCK_K, kNumRoutes * kNumHCOutputs, kSwizzleMode, float, true>(
                        &tensor_map_fn, &smem.full_barriers[stage_idx],
                        smem.fn[stage_idx][0][0], k_idx, 0u);
                    smem.full_barriers[stage_idx].arrive_and_expect_tx(kNumTMABytesPerStage);
                }
                __syncwarp();
            }
        }
    } else if (warp_idx == kNumMathThreads / 32 + 1) {
        // TMA store warp: new residual and X1 leave shared memory as soon as the Post math is done
        uint32_t iter_idx = 0;
        for (uint32_t task_idx = blockIdx.x; task_idx < num_tasks; task_idx += gridDim.x) {
            const uint32_t split_idx = task_idx % num_splits;
            const uint32_t m_idx = task_idx / num_splits * BLOCK_M;
            const uint32_t first_k_block = get_first_k_block(kNumTotalKBlocks, num_splits, split_idx);
            const uint32_t num_k_blocks = get_num_k_blocks(kNumTotalKBlocks, num_splits, split_idx);
            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; ++ k_block_idx, ++ iter_idx) {
                const uint32_t stage_idx = iter_idx % kNumStages;
                const uint32_t k_idx = (first_k_block + k_block_idx) * BLOCK_K;
                smem.ready_barriers[stage_idx].wait((iter_idx / kNumStages) & 1);
                if (cute::elect_one_sync()) {
                    cute::SM90_TMA_STORE_3D::copy(&tensor_map_new_residual, smem.residual[stage_idx][0],
                                                  k_idx, m_idx, 0);
                    cute::SM90_TMA_STORE_2D::copy(&tensor_map_y_bf16, smem.x[stage_idx], k_idx, m_idx);
                    cute::tma_store_arrive();
                    // The stage is reusable once the TMA engine has read it
                    cute::tma_store_wait<0>();
                    smem.empty_barriers[stage_idx].arrive();
                }
                __syncwarp();
            }
        }
    } else if (warp_idx < kNumMathThreads / 32) {
        // Math warpgroup
        using WGMMA = typename mma::sm90::TF32MMASelector<kNumWgmmaN, true>::type;
        DG_STATIC_ASSERT(WGMMA::kNumAccum == 16, "Unexpected accumulator count");
        const uint32_t row_group_idx = lane_idx / 4;
        const uint32_t col_idx_in_group = lane_idx % 4;
        // Rows owned by this thread: the upper and lower WGMMA fragment halves
        const uint32_t rows[2] = {warp_idx * 16 + row_group_idx, warp_idx * 16 + row_group_idx + 8};

        float accum[WGMMA::kNumAccum] = {};
        uint32_t iter_idx = 0;
        for (uint32_t task_idx = blockIdx.x; task_idx < num_tasks; task_idx += gridDim.x) {
            const uint32_t split_idx = task_idx % num_splits;
            const uint32_t m_block_idx = task_idx / num_splits;
            const uint32_t num_k_blocks = get_num_k_blocks(kNumTotalKBlocks, num_splits, split_idx);

            // Per-row coefficients stay in registers for the whole task
            float pre[2][kNumRoutes], post[2][kNumRoutes], comb[2][kNumRoutes * kNumRoutes];
            #pragma unroll
            for (uint32_t row = 0; row < 2; ++ row) {
                const uint64_t token_idx = static_cast<uint64_t>(m_block_idx) * BLOCK_M + rows[row];
                const bool valid = token_idx < num_tokens;
                const float4 zero4 = {0.0f, 0.0f, 0.0f, 0.0f};
                const auto load4 = [&](const float* base, const uint32_t stride, const uint32_t idx) {
                    return valid ? *reinterpret_cast<const float4*>(base + token_idx * stride + idx * 4) : zero4;
                };
                #pragma unroll
                for (uint32_t i = 0; i < kNumRoutes * kNumRoutes / 4; ++ i) {
                    const float4 value = load4(comb_res_mix, kNumRoutes * kNumRoutes, i);
                    comb[row][i * 4 + 0] = value.x, comb[row][i * 4 + 1] = value.y;
                    comb[row][i * 4 + 2] = value.z, comb[row][i * 4 + 3] = value.w;
                }
                const float4 post_value = load4(post_mix, kNumRoutes, 0);
                const float4 pre_value = load4(pre_mix, kNumRoutes, 0);
                post[row][0] = post_value.x, post[row][1] = post_value.y;
                post[row][2] = post_value.z, post[row][3] = post_value.w;
                pre[row][0] = pre_value.x, pre[row][1] = pre_value.y;
                pre[row][2] = pre_value.z, pre[row][3] = pre_value.w;
            }

            float hc_norm_sqr_sums[2] = {0.0f, 0.0f};
            float x1_sqr_sums[2] = {0.0f, 0.0f};

            #pragma unroll 1
            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; ++ k_block_idx, ++ iter_idx) {
                const uint32_t stage_idx = iter_idx % kNumStages;
                smem.full_barriers[stage_idx].wait((iter_idx / kNumStages) & 1);

                // Two A fragment buffers: WGMMA reads them asynchronously
                float a_fragments[2][kNumRoutes * 4];
                #pragma unroll
                for (uint32_t step_idx = 0; step_idx < kNumKStepsPerBlock; ++ step_idx) {
                    auto& a = a_fragments[step_idx & 1];
                    // This thread owns hidden columns `step * 8 + t` and `step * 8 + t + 4` of both rows
                    float x_values[2][2], residual_values[2][2][kNumRoutes];
                    #pragma unroll
                    for (uint32_t row = 0; row < 2; ++ row) {
                        #pragma unroll
                        for (uint32_t col = 0; col < 2; ++ col) {
                            const uint32_t offset = get_tile_offset(rows[row], step_idx * 8 + col_idx_in_group + col * 4);
                            x_values[row][col] = __bfloat162float(smem.x[stage_idx][offset]);
                            #pragma unroll
                            for (uint32_t route_idx = 0; route_idx < kNumRoutes; ++ route_idx)
                                residual_values[row][col][route_idx] =
                                    __bfloat162float(smem.residual[stage_idx][route_idx][offset]);
                        }
                    }

                    float x1_values[2][2] = {};
                    #pragma unroll
                    for (uint32_t row = 0; row < 2; ++ row) {
                        #pragma unroll
                        for (uint32_t col = 0; col < 2; ++ col) {
                            const uint32_t offset = get_tile_offset(rows[row], step_idx * 8 + col_idx_in_group + col * 4);
                            #pragma unroll
                            for (uint32_t output_route_idx = 0; output_route_idx < kNumRoutes; ++ output_route_idx) {
                                float value = __fmul_rn(x_values[row][col], post[row][output_route_idx]);
                                #pragma unroll
                                for (uint32_t input_route_idx = 0; input_route_idx < kNumRoutes; ++ input_route_idx)
                                    value = __fmaf_rn(residual_values[row][col][input_route_idx],
                                                      comb[row][input_route_idx * kNumRoutes + output_route_idx], value);
                                // The BF16 round is the numerical boundary shared by every consumer
                                const nv_bfloat16 value_bf16 = __float2bfloat16_rn(value);
                                value = __bfloat162float(value_bf16);
                                smem.residual[stage_idx][output_route_idx][offset] = value_bf16;
                                hc_norm_sqr_sums[row] = __fmaf_rn(value, value, hc_norm_sqr_sums[row]);
                                x1_values[row][col] = __fmaf_rn(value, pre[row][output_route_idx], x1_values[row][col]);
                                // WGMMA A fragment: (upper, t), (lower, t), (upper, t + 4), (lower, t + 4)
                                a[output_route_idx * 4 + col * 2 + row] = value;
                            }
                            const nv_bfloat16 x1_bf16 = __float2bfloat16_rn(x1_values[row][col]);
                            const float x1 = __bfloat162float(x1_bf16);
                            x1_sqr_sums[row] = __fmaf_rn(x1, x1, x1_sqr_sums[row]);
                            smem.x[stage_idx][offset] = x1_bf16;
                        }
                    }

                    // HC projection of this step: route-major K blocks of Fn
                    #pragma unroll
                    for (uint32_t i = 0; i < WGMMA::kNumAccum; ++ i)
                        ptx::warpgroup_fence_operand(accum[i]);
                    ptx::warpgroup_arrive();
                    #pragma unroll
                    for (uint32_t route_idx = 0; route_idx < kNumRoutes; ++ route_idx) {
                        constexpr uint32_t kStepsPerAtom = kFnAtomK / 8;
                        const auto b_desc = mma::sm90::make_smem_desc(
                            smem.fn[stage_idx][step_idx / kStepsPerAtom][route_idx] + (step_idx % kStepsPerAtom) * 8, 1);
                        WGMMA::wgmma(a + route_idx * 4, b_desc, accum, 1);
                    }
                    ptx::warpgroup_commit_batch();
                    #pragma unroll
                    for (uint32_t i = 0; i < WGMMA::kNumAccum; ++ i)
                        ptx::warpgroup_fence_operand(accum[i]);
                    // The other fragment buffer is rewritten next step
                    ptx::warpgroup_wait<1>();
                }
                ptx::warpgroup_wait<0>();

                // Generic-proxy writes of the new residual and X1 must be visible to the TMA store
                cute::tma_store_fence();
                smem.ready_barriers[stage_idx].arrive();
            }

            // Publish this task's split partials. Four lanes own the columns of one row.
            #pragma unroll
            for (uint32_t row = 0; row < 2; ++ row) {
                hc_norm_sqr_sums[row] = math::warp_reduce_sum<4>(hc_norm_sqr_sums[row]);
                x1_sqr_sums[row] = math::warp_reduce_sum<4>(x1_sqr_sums[row]);
            }
            const uint64_t task_base = static_cast<uint64_t>(task_idx);
            if (col_idx_in_group == 0) {
                #pragma unroll
                for (uint32_t row = 0; row < 2; ++ row) {
                    hc_norm_sqr_partials[task_base * BLOCK_M + rows[row]] = hc_norm_sqr_sums[row];
                    x1_sqr_partials[task_base * BLOCK_M + rows[row]] = x1_sqr_sums[row];
                }
            }
            // WGMMA D fragment: N block `c`, element pairs (2t, 2t + 1) of the upper and lower rows
            #pragma unroll
            for (uint32_t block = 0; block < kNumHCOutputs / 8; ++ block) {
                #pragma unroll
                for (uint32_t row = 0; row < 2; ++ row) {
                    *reinterpret_cast<float2*>(gemm_partials + task_base * (BLOCK_M * kNumHCOutputs) +
                                               rows[row] * kNumHCOutputs + block * 8 + col_idx_in_group * 2) =
                        {accum[block * 4 + row * 2], accum[block * 4 + row * 2 + 1]};
                }
            }
            #pragma unroll
            for (uint32_t i = 0; i < WGMMA::kNumAccum; ++ i)
                accum[i] = 0.0f;
        }
    }
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "This kernel only supports sm_90a");
#endif
}

// Reduce one token's split partials and produce its next coefficients (warp-wide).
CUTLASS_DEVICE void sm90_mega_mhc_run_mix(const float* gemm_partials, const float* hc_norm_sqr_partials,
                                          const layout::mega_mhc::MixArgs& mix_args,
                                          const uint32_t& token_idx, const uint32_t& lane_idx,
                                          const uint32_t& num_splits, const uint32_t& hidden) {
    using namespace layout::mega_mhc;
    const uint32_t m_block_idx = token_idx / BLOCK_M;
    const uint32_t row_idx = token_idx % BLOCK_M;
    const uint64_t first_task_idx = static_cast<uint64_t>(m_block_idx) * num_splits;

    const bool is_hc_output_lane = lane_idx < kNumHCOutputs;
    float hc_norm_sqr_sum = 0.0f;
    for (uint32_t split_idx = lane_idx; split_idx < num_splits; split_idx += 32)
        hc_norm_sqr_sum += hc_norm_sqr_partials[(first_task_idx + split_idx) * BLOCK_M + row_idx];
    hc_norm_sqr_sum = math::warp_reduce_sum(hc_norm_sqr_sum);

    const uint32_t safe_hc_output_idx = cute::min(lane_idx, kNumHCOutputs - 1);
    float hc_output = 0.0f;
    for (uint32_t split_idx = 0; split_idx < num_splits; ++ split_idx)
        hc_output += gemm_partials[(first_task_idx + split_idx) * (BLOCK_M * kNumHCOutputs) +
                                   row_idx * kNumHCOutputs + safe_hc_output_idx];
    hc_output = is_hc_output_lane ? hc_output : 0.0f;
    const float hc_rms_scale = rsqrtf(hc_norm_sqr_sum * (1.0f / static_cast<float>(kNumRoutes * hidden)) + mix_args.hc_norm_eps);

    // Warp lanes map to [Pre routes | Post routes | Comb routes x routes | inactive].
    constexpr uint32_t kFirstCombLane = 2 * kNumRoutes;
    const bool is_pre_lane = lane_idx < kNumRoutes;
    const bool is_pre_or_post_lane = lane_idx < kFirstCombLane;
    const bool is_comb_lane = is_hc_output_lane and not is_pre_or_post_lane;
    float mix_value = 0.0f;
    if (is_hc_output_lane) {
        const uint32_t mix_scale_idx = is_pre_lane ? 0u : is_pre_or_post_lane ? 1u : 2u;
        const float affine_value = hc_output * hc_rms_scale * mix_args.scales[mix_scale_idx] + mix_args.bases[lane_idx];
        if (is_pre_or_post_lane) {
            const float sigmoid = math::fast_rcp(1.0f + __expf(-affine_value));
            mix_value = is_pre_lane ? sigmoid + mix_args.hc_pre_eps : sigmoid * mix_args.hc_post_scale;
        } else {
            mix_value = affine_value;
        }
    }
    __syncwarp();

    float value = is_comb_lane ? mix_value : 0.0f;
    const float row_max = math::warp_reduce_max<kNumRoutes>(value);
    value = __expf(value - row_max);
    float row_sum = math::warp_reduce_sum<kNumRoutes>(value);
    value = value * math::fast_rcp(row_sum) + mix_args.sinkhorn_eps;
    const auto get_col_sum = [](const float& element) {
        // For four routes, these XORs combine adjacent rows, then the two row pairs.
        float sum = element + __shfl_xor_sync(0xffffffff, element, kNumRoutes);
        sum += __shfl_xor_sync(0xffffffff, sum, 6 * kNumRoutes);
        return sum;
    };
    value *= math::fast_rcp(get_col_sum(value) + mix_args.sinkhorn_eps);
    #pragma unroll 1
    for (uint32_t iteration = 1; iteration < mix_args.num_sinkhorn_iters; ++ iteration) {
        row_sum = math::warp_reduce_sum<kNumRoutes>(value);
        value *= math::fast_rcp(row_sum + mix_args.sinkhorn_eps);
        value *= math::fast_rcp(get_col_sum(value) + mix_args.sinkhorn_eps);
    }

    if (is_hc_output_lane) {
        float* mix_output = is_pre_lane ? mix_args.new_prev_mix :
                            is_comb_lane ? mix_args.new_comb_res_mix : mix_args.new_post_mix;
        const uint32_t mix_output_stride = is_comb_lane ? kNumRoutes * kNumRoutes : kNumRoutes;
        const uint32_t mix_output_idx = is_comb_lane ? lane_idx - kFirstCombLane : lane_idx & (kNumRoutes - 1);
        mix_output[static_cast<uint64_t>(token_idx) * mix_output_stride + mix_output_idx] =
            is_comb_lane ? value : mix_value;
    }
}

template <uint32_t kHidden>
CUTLASS_GLOBAL void __launch_bounds__(sm90_mhc::kNumMixThreads)
sm90_mega_mhc_mix_norm_impl(const __grid_constant__ layout::mega_mhc::MixArgs mix_args,
                            const __grid_constant__ layout::mega_mhc::NormArgs norm_args,
                            const float* gemm_partials, const float* hc_norm_sqr_partials,
                            const float* x1_sqr_partials, const uint32_t num_splits) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900)) or defined(__CLION_IDE__)
    using namespace layout::mega_mhc;
    DG_STATIC_ASSERT(kHidden % 1024 == 0, "Invalid hidden size");
    const uint32_t token_idx = blockIdx.x;
    const uint32_t warp_idx = threadIdx.x / 32;
    const uint32_t lane_idx = threadIdx.x % 32;

    // Wait for the Post kernel's partials and X1
    cudaGridDependencySynchronize();

    if (warp_idx == 0)
        sm90_mega_mhc_run_mix(gemm_partials, hc_norm_sqr_partials, mix_args, token_idx, lane_idx,
                              num_splits, kHidden);

    // RMS of X1 (BF16-rounded, accumulated by the Post tasks) in a fixed split order
    const uint64_t first_task_idx = static_cast<uint64_t>(token_idx / BLOCK_M) * num_splits;
    float x1_sqr_sum = 0.0f;
    for (uint32_t split_idx = 0; split_idx < num_splits; ++ split_idx)
        x1_sqr_sum += x1_sqr_partials[(first_task_idx + split_idx) * BLOCK_M + token_idx % BLOCK_M];
    const float rms_scale = rsqrtf(x1_sqr_sum * (1.0f / static_cast<float>(kHidden)) + norm_args.eps) * norm_args.scale;

    const uint64_t row_offset = static_cast<uint64_t>(token_idx) * kHidden;
    #pragma unroll 1
    for (uint32_t hidden_idx = threadIdx.x * 8; hidden_idx < kHidden; hidden_idx += sm90_mhc::kNumMixThreads * 8) {
        const uint4 input = *reinterpret_cast<const uint4*>(norm_args.y_bf16 + row_offset + hidden_idx);
        const uint4 weight = *reinterpret_cast<const uint4*>(norm_args.weight + hidden_idx);
        uint4 output;
        const auto input_pairs = reinterpret_cast<const nv_bfloat162*>(&input);
        const auto weight_pairs = reinterpret_cast<const nv_bfloat162*>(&weight);
        auto output_pairs = reinterpret_cast<nv_bfloat162*>(&output);
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++ i) {
            const float2 x = __bfloat1622float2(input_pairs[i]);
            const float2 w = __bfloat1622float2(weight_pairs[i]);
            output_pairs[i] = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(x.x, rms_scale), w.x),
                                                    __fmul_rn(__fmul_rn(x.y, rms_scale), w.y));
        }
        *reinterpret_cast<uint4*>(norm_args.y_bf16 + row_offset + hidden_idx) = output;
    }
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "This kernel only supports sm_90a");
#endif
}

} // namespace deep_gemm
#pragma clang diagnostic pop
