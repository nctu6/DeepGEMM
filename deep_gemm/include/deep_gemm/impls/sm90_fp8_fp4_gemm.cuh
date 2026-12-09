#pragma once

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"

#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/copy_sm90_tma.hpp>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/mma/sm90.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/utils.cuh>
#include <deep_gemm/ptx/wgmma.cuh>
#include <deep_gemm/scheduler/gemm.cuh>

// SM90 grouped GEMM, FP8 activations x FP4 (E2M1) weights with 1x32 UE8M0 weight scales.
//
// Hopper has no FP4 tensor core, so the weights stay packed in global and shared memory and are widened to E4M3 in
// registers right before each `wgmma`. The operands are swapped relative to the dense FP8 kernel: the weights are the
// `A` operand of `wgmma` (64 weight rows per warp group, `A` fed from registers) and the tokens are the `B` operand
// (`N = BLOCK_M` tokens, K-major in shared memory, 128B swizzle). Then
//  - a weight row's 1x32 scale is a per-accumulator-row scalar, so it is applied exactly after every K=32 `wgmma`
//    (`final += accum * 2^e`), whatever the spread of the exponents inside a row;
//  - the per-token activation scale is constant along K and is applied once in the epilogue.
//
// An E2M1 code `s e1 e0 m` becomes the E4M3 byte `s 0 0 e1 e0 m 0 0`, which is the exact value times 2^-6 (the
// sub-normal `0.5` included), so the widening is a few bit ops and `2^6` is folded into the epilogue scale.
//
// Packed layout (produced by `deep_gemm.sm90_pack_fp4_weights`): for every group, 128-row block of weights and K block of
// 128, one contiguous chunk `[128 rows][4 lanes q][S steps][4 bytes]` where the 4 bytes of (row, q, step j) hold the
// elements `32 j + 4 q + b` (low nibbles) and `32 j + 16 + 4 q + b` (high nibbles), `b` the byte index. `S` is 4, or 2
// for a K tail of 64. Each chunk is moved with one bulk copy and each thread reads its own 16 contiguous bytes.
// The scales travel as `[group][128-row block][K block][128 rows][4 bytes]` (one byte per 32 K, zero padded).
//
// Tiles of 64 rows and more (`kWideTile`, prefill) stage the output per math warp group and store it with TMA, read the
// token scales from shared memory (bulk copy with the tile's last K block) and read the next tile's group id while the
// current one computes; with one CTA per SM (128 rows) they also keep two accumulator sets. The arithmetic (widening,
// one `wgmma` per K=32 step, exact FP32 promotion per step) is the same on every tile, so all tiles give identical
// results; folding several steps into one tensor-core accumulation was tried and loses precision (Hopper FP8 `wgmma`
// keeps a reduced-precision running sum).

namespace deep_gemm {

template <uint32_t kNumGroups,
          uint32_t BLOCK_M,
          uint32_t kNumStages,
          uint32_t kNumSMs,
          GemmType kGemmType,
          uint32_t kNumCTAsPerSM,
          bool kWideTile>
CUTLASS_GLOBAL __launch_bounds__(256 + (kNumCTAsPerSM == 1 ? 128 : 32), kNumCTAsPerSM) void
sm90_fp8_fp4_gemm_impl(const uint8_t* w_packed, const uint8_t* w_scales, const float* sfa,
                       int* grouped_layout, __nv_bfloat16* d,
                       uint32_t shape_m, uint32_t shape_n, uint32_t shape_k,
                       const __grid_constant__ cute::TmaDescriptor tensor_map_a,
                       const __grid_constant__ cute::TmaDescriptor tensor_map_d) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900)) or defined(__CLION_IDE__)
    static constexpr uint32_t BLOCK_N = 128;
    static constexpr uint32_t BLOCK_K = 128;
    // One CTA per SM: a whole producer warp group that gives its registers to the math warp groups. Two CTAs per SM
    // (small tiles): one producer warp and no register reconfiguration, so the SM holds twice the math warps
    static constexpr uint32_t kNumTMAThreads = kNumCTAsPerSM == 1 ? 128 : 32;
    DG_STATIC_ASSERT(kNumCTAsPerSM == 1 or kNumCTAsPerSM == 2, "One or two CTAs per SM");
    static constexpr uint32_t kNumMathThreads = 256;
    static constexpr uint32_t kSwizzleAMode = 128;
    DG_STATIC_ASSERT(kGemmType == GemmType::MGroupedContiguous or kGemmType == GemmType::MGroupedMasked, "Invalid GEMM type");
    DG_STATIC_ASSERT(BLOCK_M % 8 == 0 and BLOCK_M >= 8 and BLOCK_M <= 256, "Invalid BLOCK_M");

    using WGMMA = typename mma::sm90::FP8MMARSSelector<BLOCK_M>::type;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    static constexpr uint32_t kNumAccum = WGMMA::kNumAccum;

    DG_STATIC_ASSERT(not kWideTile or BLOCK_M % 64 == 0, "Wide tiles stage whole 1024-byte swizzle atoms");

    // Shared memory. Small tiles transpose the output through a padded `[BLOCK_M][BLOCK_N + 8]` area; wide tiles
    // stage `BLOCK_M` token rows of 64 columns (128 B, TMA 128B swizzle) per math warp group
    static constexpr uint32_t SMEM_D_STRIDE = BLOCK_N + 8;  // bf16 elements per token row, padded against bank conflicts
    static constexpr uint32_t kWGOutCols = BLOCK_N / 2;
    static constexpr uint32_t SMEM_D_PER_WG = BLOCK_M * kWGOutCols * static_cast<uint32_t>(sizeof(__nv_bfloat16));
    static constexpr uint32_t SMEM_D_SIZE = kWideTile ? 2 * SMEM_D_PER_WG :
        math::constexpr_align(BLOCK_M * SMEM_D_STRIDE * static_cast<uint32_t>(sizeof(__nv_bfloat16)), 1024u);
    static constexpr uint32_t SMEM_SFA_SIZE_PER_STAGE = kWideTile ? BLOCK_M * 4 : 0;
    static constexpr uint32_t SMEM_ACT_SIZE_PER_STAGE = BLOCK_M * BLOCK_K;
    static constexpr uint32_t SMEM_W_SIZE_PER_STAGE = BLOCK_N * BLOCK_K / 2;
    static constexpr uint32_t SMEM_SF_SIZE_PER_STAGE = BLOCK_N * 4;
    DG_STATIC_ASSERT(SMEM_ACT_SIZE_PER_STAGE % 1024 == 0, "Swizzle-128B needs 1024-byte aligned stages");

    // Runtime shape; `shape_k` is a multiple of 64
    const uint32_t num_k_blocks = math::ceil_div(shape_k, BLOCK_K);
    const uint32_t last_steps = shape_k % BLOCK_K == 0 ? 4 : (shape_k % BLOCK_K) / 32;
    const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
    const uint32_t lane_idx = ptx::get_lane_idx();

    if (warp_idx == kNumMathThreads / 32 and cute::elect_one_sync()) {
        cute::prefetch_tma_descriptor(&tensor_map_a);
        if constexpr (kWideTile)
            cute::prefetch_tma_descriptor(&tensor_map_d);
    }
    __syncwarp();

    extern __shared__ __align__(1024) uint8_t smem_buffer[];
    auto smem_d = reinterpret_cast<__nv_bfloat16*>(smem_buffer);
    auto smem_act = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<__nv_fp8_e4m3*>(smem_buffer + SMEM_D_SIZE + i * SMEM_ACT_SIZE_PER_STAGE);
    });
    auto smem_w = utils::PatternVisitor([&](const uint32_t& i) {
        return smem_buffer + SMEM_D_SIZE + kNumStages * SMEM_ACT_SIZE_PER_STAGE + i * SMEM_W_SIZE_PER_STAGE;
    });
    auto smem_sf = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<uint32_t*>(smem_buffer + SMEM_D_SIZE + kNumStages * (SMEM_ACT_SIZE_PER_STAGE + SMEM_W_SIZE_PER_STAGE) +
                                           i * SMEM_SF_SIZE_PER_STAGE);
    });
    // Wide tiles: the token scales of the tile, loaded with its last K block
    auto smem_sfa = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<float*>(smem_buffer + SMEM_D_SIZE + kNumStages * (SMEM_ACT_SIZE_PER_STAGE + SMEM_W_SIZE_PER_STAGE + SMEM_SF_SIZE_PER_STAGE) +
                                        i * SMEM_SFA_SIZE_PER_STAGE);
    });
    auto barrier_start_ptr = reinterpret_cast<Barrier*>(smem_buffer + SMEM_D_SIZE +
                                                        kNumStages * (SMEM_ACT_SIZE_PER_STAGE + SMEM_W_SIZE_PER_STAGE + SMEM_SF_SIZE_PER_STAGE + SMEM_SFA_SIZE_PER_STAGE));
    auto full_barriers  = utils::PatternVisitor([&](const uint32_t& i) { return barrier_start_ptr + i; });
    auto empty_barriers = utils::PatternVisitor([&](const uint32_t& i) { return barrier_start_ptr + kNumStages + i; });

    if (warp_idx == kNumMathThreads / 32 + (kNumCTAsPerSM == 1 ? 1 : 0) and cute::elect_one_sync()) {
        #pragma unroll
        for (uint32_t i = 0; i < kNumStages; ++ i) {
            full_barriers[i]->init(1);
            empty_barriers[i]->init(kNumMathThreads / 32);
        }
        cutlass::arch::fence_barrier_init();
    }
    __syncthreads();

    constexpr uint32_t kNumTMARegisters = 40;
    constexpr uint32_t kNumMathRegisters = 232;

    cudaGridDependencySynchronize();

    uint32_t m_block_idx, n_block_idx;
    auto scheduler = sched::Scheduler<kGemmType, BLOCK_M, BLOCK_N, kNumGroups, 1, false, kNumSMs>(shape_m, shape_n, shape_k, grouped_layout);

    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++ k_block_idx;
        stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };

    if (warp_idx >= kNumMathThreads / 32) {
        // TMA warp group
        if constexpr (kNumCTAsPerSM == 1)
            cutlass::arch::warpgroup_reg_dealloc<kNumTMARegisters>();
        if (warp_idx == kNumMathThreads / 32 + (kNumCTAsPerSM == 1 ? 2 : 0) and cute::elect_one_sync()) {
            while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
                // Blocks of padding rows (contiguous layout) or past `masked_m` read nothing
                if (not scheduler.is_computation_valid(m_block_idx, 0))
                    continue;
                constexpr bool kWithGroupOffsetA = kGemmType == GemmType::MGroupedMasked;
                const uint64_t row_start = scheduler.template get_global_idx<true>(shape_n, BLOCK_N, n_block_idx, m_block_idx);
                const uint8_t* w_base = w_packed + row_start * (shape_k / 2);
                const uint8_t* sf_base = w_scales + row_start * num_k_blocks * 4;
                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                    empty_barriers[stage_idx]->wait(phase ^ 1);
                    auto& full_barrier = *full_barriers[stage_idx];
                    const uint32_t w_bytes = (k_block_idx == num_k_blocks - 1 ? last_steps : 4) * 2048;
                    tma::copy<BLOCK_K, BLOCK_M, kSwizzleAMode, __nv_fp8_e4m3, false>(&tensor_map_a, &full_barrier,
                             smem_act[stage_idx], k_block_idx * BLOCK_K,
                             scheduler.template get_global_idx<kWithGroupOffsetA>(shape_m, BLOCK_M, m_block_idx), 1, 0);
                    cute::SM90_BULK_COPY_G2S::copy(w_base + static_cast<uint64_t>(k_block_idx) * SMEM_W_SIZE_PER_STAGE,
                                                   reinterpret_cast<uint64_t*>(&full_barrier), smem_w[stage_idx], w_bytes);
                    cute::SM90_BULK_COPY_G2S::copy(sf_base + static_cast<uint64_t>(k_block_idx) * SMEM_SF_SIZE_PER_STAGE,
                                                   reinterpret_cast<uint64_t*>(&full_barrier), smem_sf[stage_idx], SMEM_SF_SIZE_PER_STAGE);
                    uint32_t tx_bytes = SMEM_ACT_SIZE_PER_STAGE + w_bytes + SMEM_SF_SIZE_PER_STAGE;
                    if constexpr (kWideTile) {
                        // The token scales of the tile ride with its last K block
                        if (k_block_idx == num_k_blocks - 1) {
                            constexpr bool kWithGroupOffsetSfa = kGemmType == GemmType::MGroupedMasked;
                            const uint64_t sfa_row = scheduler.template get_global_idx<kWithGroupOffsetSfa>(shape_m, BLOCK_M, m_block_idx);
                            cute::SM90_BULK_COPY_G2S::copy(sfa + sfa_row, reinterpret_cast<uint64_t*>(&full_barrier),
                                                           smem_sfa[stage_idx], SMEM_SFA_SIZE_PER_STAGE);
                            tx_bytes += SMEM_SFA_SIZE_PER_STAGE;
                        }
                    }
                    full_barrier.arrive_and_expect_tx(tx_bytes);
                }
            }
        }
    } else {
        // Two math warp groups, each owning 64 weight rows of the 128-row block
        if constexpr (kNumCTAsPerSM == 1)
            cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();

        const auto math_wg_idx = __shfl_sync(0xffffffff, threadIdx.x / 128, 0);
        const uint32_t g = lane_idx / 4, q = lane_idx % 4;
        // Weight rows (inside the 128-row block) this thread owns: `row0` and `row0 + 8`
        const uint32_t row0 = math_wg_idx * 64 + (warp_idx % 4) * 16 + g;
        auto b_desc = mma::sm90::make_smem_desc(smem_act[0], 1);
        const uint32_t b_desc_lo = __shfl_sync(0xffffffff, b_desc.reg32_[0], 0);

        // E2M1 -> E4M3 x 2^-6: `lo` takes the low nibble of each byte, `hi` the high nibble
        auto widen = [](const uint32_t& w, uint32_t& lo, uint32_t& hi) {
            lo = ((w << 2) & 0x1C1C1C1Cu) | ((w << 4) & 0x80808080u);
            hi = ((w >> 2) & 0x1C1C1C1Cu) | (w & 0x80808080u);
        };

        if constexpr (kWideTile) {
            const bool is_store_thread = threadIdx.x % 128 == 0;

            // Contiguous layout: the group of a tile is read from global memory, so read the next tile's one while this
            // tile computes instead of stalling on it at the tile switch
            int layout_ahead = 0;
            auto peek_layout = [&]() {
                if constexpr (kGemmType == GemmType::MGroupedContiguous) {
                    auto peek = scheduler;
                    uint32_t next_m, next_n;
                    if (peek.get_next_block(next_m, next_n))
                        layout_ahead = __ldcg(grouped_layout + next_m * BLOCK_M);
                }
            };
            peek_layout();

            while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
                bool computation_valid;
                if constexpr (kGemmType == GemmType::MGroupedContiguous) {
                    computation_valid = layout_ahead >= 0;
                    peek_layout();
                } else {
                    computation_valid = scheduler.is_computation_valid(m_block_idx, 0);
                }
                if (not computation_valid)
                    continue;

                float final_accum[kNumAccum] = {0};
                // Two accumulator sets let the next K=32 `wgmma` run while the previous one is promoted (one CTA per SM);
                // the 64-row tile runs two CTAs per SM and keeps one set to stay within 112 registers
                constexpr uint32_t kAccumSets = kNumCTAsPerSM == 1 ? 2 : 1;
                float accum[kAccumSets][kNumAccum];

                // `kSteps` K=32 steps of one K block of the stage
                auto process_block = [&](auto steps_c, const uint32_t& stage, const bool& release) {
                    constexpr uint32_t kSteps = decltype(steps_c)::value;
                    const uint8_t* w_row0 = smem_w[stage] + row0 * (16 * kSteps) + q * (4 * kSteps);
                    const uint8_t* w_row1 = w_row0 + 8 * (16 * kSteps);
                    uint32_t w0[kSteps], w1[kSteps];
                    if constexpr (kSteps == 4) {
                        const auto v0 = ptx::ld_shared(reinterpret_cast<const uint4*>(w_row0));
                        const auto v1 = ptx::ld_shared(reinterpret_cast<const uint4*>(w_row1));
                        w0[0] = v0.x, w0[1] = v0.y, w0[2] = v0.z, w0[3] = v0.w;
                        w1[0] = v1.x, w1[1] = v1.y, w1[2] = v1.z, w1[3] = v1.w;
                    } else {
                        uint32_t x0, y0, x1, y1;
                        asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(x0), "=r"(y0) : "l"(__cvta_generic_to_shared(w_row0)));
                        asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(x1), "=r"(y1) : "l"(__cvta_generic_to_shared(w_row1)));
                        w0[0] = x0, w0[1] = y0, w1[0] = x1, w1[1] = y1;
                    }
                    const uint32_t sf0 = ptx::ld_shared(smem_sf[stage] + row0);
                    const uint32_t sf1 = ptx::ld_shared(smem_sf[stage] + row0 + 8);
                    const auto b_desc_stage = b_desc_lo + stage * (SMEM_ACT_SIZE_PER_STAGE / 16);

                    // Promote step `j` with the exact row scales (2^e, the byte is the biased exponent)
                    auto promote = [&](const uint32_t& j, float* acc) {
                        const float s0 = __uint_as_float(((sf0 >> (8 * j)) & 0xffu) << 23);
                        const float s1 = __uint_as_float(((sf1 >> (8 * j)) & 0xffu) << 23);
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumAccum / 4; ++ i) {
                            final_accum[i * 4 + 0] += s0 * acc[i * 4 + 0];
                            final_accum[i * 4 + 1] += s0 * acc[i * 4 + 1];
                            final_accum[i * 4 + 2] += s1 * acc[i * 4 + 2];
                            final_accum[i * 4 + 3] += s1 * acc[i * 4 + 3];
                        }
                    };

                    uint32_t a_reg[kSteps][4];
                    #pragma unroll
                    for (uint32_t j = 0; j < kSteps; ++ j) {
                        float* acc = accum[j % kAccumSets];
                        widen(w0[j], a_reg[j][0], a_reg[j][2]);
                        widen(w1[j], a_reg[j][1], a_reg[j][3]);
                        #pragma unroll
                        for (uint32_t i = 0; i < 4; ++ i)
                            asm volatile("" : "+r"(a_reg[j][i]) :: "memory");
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumAccum; ++ i)
                            ptx::warpgroup_fence_operand(acc[i]);
                        ptx::warpgroup_arrive();
                        b_desc.reg32_[0] = b_desc_stage + j * (32 / 16);
                        WGMMA::wgmma(a_reg[j], b_desc, acc, false);
                        ptx::warpgroup_commit_batch();
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumAccum; ++ i)
                            ptx::warpgroup_fence_operand(acc[i]);

                        if constexpr (kAccumSets == 2) {
                            // Step j-1 finished once at most this one is in flight
                            if (j >= 1) {
                                ptx::warpgroup_wait<1>();
                                // Keep the registers `wgmma` reads alive until it has finished
                                #pragma unroll
                                for (uint32_t i = 0; i < 4; ++ i)
                                    asm volatile("" : "+r"(a_reg[j - 1][i]) :: "memory");
                                float* prev = accum[(j - 1) % kAccumSets];
                                #pragma unroll
                                for (uint32_t i = 0; i < kNumAccum; ++ i)
                                    ptx::warpgroup_fence_operand(prev[i]);
                                promote(j - 1, prev);
                            }
                        } else {
                            ptx::warpgroup_wait<0>();
                            #pragma unroll
                            for (uint32_t i = 0; i < 4; ++ i)
                                asm volatile("" : "+r"(a_reg[j][i]) :: "memory");
                            #pragma unroll
                            for (uint32_t i = 0; i < kNumAccum; ++ i)
                                ptx::warpgroup_fence_operand(acc[i]);
                            promote(j, acc);
                        }
                    }
                    if constexpr (kAccumSets == 2) {
                        ptx::warpgroup_wait<0>();
                        #pragma unroll
                        for (uint32_t i = 0; i < 4; ++ i)
                            asm volatile("" : "+r"(a_reg[kSteps - 1][i]) :: "memory");
                        float* last = accum[(kSteps - 1) % kAccumSets];
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumAccum; ++ i)
                            ptx::warpgroup_fence_operand(last[i]);
                        promote(kSteps - 1, last);
                    }
                    // All reads of this stage are done; the last stage of a tile also holds the token scales for the epilogue
                    if (release and lane_idx == 0)
                        empty_barriers[stage]->arrive();
                };

                uint32_t last_stage = 0;
                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                    full_barriers[stage_idx]->wait(phase);
                    const bool is_last_block = k_block_idx == num_k_blocks - 1;
                    if (is_last_block)
                        last_stage = stage_idx;
                    if (is_last_block and last_steps == 2)
                        process_block(cute::Int<2>{}, stage_idx, false);
                    else
                        process_block(cute::Int<4>{}, stage_idx, not is_last_block);
                }

                // Epilogue: scale by the token scale (and 2^6 of the widening), transpose this warp group's 64 weight
                // rows (64 contiguous output columns) through shared memory, store them with one TMA store
                constexpr bool kWithGroupOffsetD = kGemmType == GemmType::MGroupedMasked;
                const uint32_t m_row0 = scheduler.template get_global_idx<kWithGroupOffsetD>(shape_m, BLOCK_M, m_block_idx);
                // The previous tile's store has finished reading the staging area
                if (is_store_thread)
                    cute::tma_store_wait<0>();
                cutlass::arch::NamedBarrier::sync(128, 1 + math_wg_idx);
                // Column `c` of a token row is at 16-byte chunk `(c / 8) ^ (token % 8)`
                const uint32_t lr0 = (warp_idx % 4) * 16 + g;
                const uint32_t lr1 = lr0 + 8;
                auto smem_d_wg = smem_buffer + math_wg_idx * SMEM_D_PER_WG;
                auto store_smem_d = [&](const uint32_t& token, const uint32_t& lr, const float& v) {
                    auto ptr = smem_d_wg + token * 128 + (((lr / 8) ^ (token % 8)) * 16) + (lr % 8) * 2;
                    *reinterpret_cast<__nv_bfloat16*>(ptr) = __float2bfloat16_rn(v);
                };
                #pragma unroll
                for (uint32_t i = 0; i < kNumAccum / 4; ++ i) {
                    const uint32_t col = i * 8 + q * 2;
                    const auto ts = *reinterpret_cast<const float2*>(smem_sfa[last_stage] + col);
                    const float t0 = ts.x * 64.0f, t1 = ts.y * 64.0f;
                    store_smem_d(col + 0, lr0, final_accum[i * 4 + 0] * t0);
                    store_smem_d(col + 1, lr0, final_accum[i * 4 + 1] * t1);
                    store_smem_d(col + 0, lr1, final_accum[i * 4 + 2] * t0);
                    store_smem_d(col + 1, lr1, final_accum[i * 4 + 3] * t1);
                }
                // The token scales are read; give the last stage back
                if (lane_idx == 0)
                    empty_barriers[last_stage]->arrive();
                cute::tma_store_fence();
                cutlass::arch::NamedBarrier::sync(128, 1 + math_wg_idx);
                if (is_store_thread) {
                    cute::SM90_TMA_STORE_2D::copy(&tensor_map_d, smem_d_wg, n_block_idx * BLOCK_N + math_wg_idx * kWGOutCols, m_row0);
                    cute::tma_store_arrive();
                }
            }
            // The staging area must outlive the last store
            if (is_store_thread)
                cute::tma_store_wait<0>();
        } else {
            while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
                if (not scheduler.is_computation_valid(m_block_idx, 0))
                    continue;

                float final_accum[kNumAccum] = {0};
                // Two accumulator sets let the next K=32 `wgmma` run while the previous one is promoted; the widest tile
                // keeps one set to stay inside the register file
                constexpr uint32_t kAccumSets = (BLOCK_M <= 32 or (BLOCK_M <= 96 and kNumCTAsPerSM == 1)) ? 2 : 1;
                float accum[kAccumSets][kNumAccum];

                // `kSteps` K=32 steps of one K block of the stage
                auto process_block = [&](auto steps_c, const uint32_t& stage) {
                    constexpr uint32_t kSteps = decltype(steps_c)::value;
                    const uint8_t* w_row0 = smem_w[stage] + row0 * (16 * kSteps) + q * (4 * kSteps);
                    const uint8_t* w_row1 = w_row0 + 8 * (16 * kSteps);
                    uint32_t w0[kSteps], w1[kSteps];
                    if constexpr (kSteps == 4) {
                        const auto v0 = ptx::ld_shared(reinterpret_cast<const uint4*>(w_row0));
                        const auto v1 = ptx::ld_shared(reinterpret_cast<const uint4*>(w_row1));
                        w0[0] = v0.x, w0[1] = v0.y, w0[2] = v0.z, w0[3] = v0.w;
                        w1[0] = v1.x, w1[1] = v1.y, w1[2] = v1.z, w1[3] = v1.w;
                    } else {
                        uint32_t x0, y0, x1, y1;
                        asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(x0), "=r"(y0) : "l"(__cvta_generic_to_shared(w_row0)));
                        asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(x1), "=r"(y1) : "l"(__cvta_generic_to_shared(w_row1)));
                        w0[0] = x0, w0[1] = y0, w1[0] = x1, w1[1] = y1;
                    }
                    const uint32_t sf0 = ptx::ld_shared(smem_sf[stage] + row0);
                    const uint32_t sf1 = ptx::ld_shared(smem_sf[stage] + row0 + 8);
                    const auto b_desc_stage = b_desc_lo + stage * (SMEM_ACT_SIZE_PER_STAGE / 16);

                    // Promote step `j` with the exact row scales (2^e, the byte is the biased exponent)
                    auto promote = [&](const uint32_t& j, float* acc) {
                        const float s0 = __uint_as_float(((sf0 >> (8 * j)) & 0xffu) << 23);
                        const float s1 = __uint_as_float(((sf1 >> (8 * j)) & 0xffu) << 23);
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumAccum / 4; ++ i) {
                            final_accum[i * 4 + 0] += s0 * acc[i * 4 + 0];
                            final_accum[i * 4 + 1] += s0 * acc[i * 4 + 1];
                            final_accum[i * 4 + 2] += s1 * acc[i * 4 + 2];
                            final_accum[i * 4 + 3] += s1 * acc[i * 4 + 3];
                        }
                    };

                    uint32_t a_reg[kSteps][4];
                    #pragma unroll
                    for (uint32_t j = 0; j < kSteps; ++ j) {
                        float* acc = accum[j % kAccumSets];
                        widen(w0[j], a_reg[j][0], a_reg[j][2]);
                        widen(w1[j], a_reg[j][1], a_reg[j][3]);
                        #pragma unroll
                        for (uint32_t i = 0; i < 4; ++ i)
                            asm volatile("" : "+r"(a_reg[j][i]) :: "memory");
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumAccum; ++ i)
                            ptx::warpgroup_fence_operand(acc[i]);
                        ptx::warpgroup_arrive();
                        b_desc.reg32_[0] = b_desc_stage + j * (32 / 16);
                        WGMMA::wgmma(a_reg[j], b_desc, acc, false);
                        ptx::warpgroup_commit_batch();
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumAccum; ++ i)
                            ptx::warpgroup_fence_operand(acc[i]);

                        if constexpr (kAccumSets == 2) {
                            // Step j-1 finished once at most this one is in flight
                            if (j >= 1) {
                                ptx::warpgroup_wait<1>();
                                // Keep the registers `wgmma` reads alive until it has finished
                                #pragma unroll
                                for (uint32_t i = 0; i < 4; ++ i)
                                    asm volatile("" : "+r"(a_reg[j - 1][i]) :: "memory");
                                float* prev = accum[(j - 1) % kAccumSets];
                                #pragma unroll
                                for (uint32_t i = 0; i < kNumAccum; ++ i)
                                    ptx::warpgroup_fence_operand(prev[i]);
                                promote(j - 1, prev);
                            }
                        } else {
                            ptx::warpgroup_wait<0>();
                            #pragma unroll
                            for (uint32_t i = 0; i < 4; ++ i)
                                asm volatile("" : "+r"(a_reg[j][i]) :: "memory");
                            #pragma unroll
                            for (uint32_t i = 0; i < kNumAccum; ++ i)
                                ptx::warpgroup_fence_operand(acc[i]);
                            promote(j, acc);
                        }
                    }
                    if constexpr (kAccumSets == 2) {
                        ptx::warpgroup_wait<0>();
                        #pragma unroll
                        for (uint32_t i = 0; i < 4; ++ i)
                            asm volatile("" : "+r"(a_reg[kSteps - 1][i]) :: "memory");
                        float* last = accum[(kSteps - 1) % kAccumSets];
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumAccum; ++ i)
                            ptx::warpgroup_fence_operand(last[i]);
                        promote(kSteps - 1, last);
                    }
                    // All reads of this stage are done
                    if (lane_idx == 0)
                        empty_barriers[stage]->arrive();
                };

                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                    full_barriers[stage_idx]->wait(phase);
                    if (k_block_idx == num_k_blocks - 1 and last_steps == 2)
                        process_block(cute::Int<2>{}, stage_idx);
                    else
                        process_block(cute::Int<4>{}, stage_idx);
                }

                // Epilogue: scale by the token scale (and 2^6 of the widening), transpose through shared memory, store
                constexpr bool kWithGroupOffsetD = kGemmType == GemmType::MGroupedMasked;
                const uint32_t m_row0 = scheduler.template get_global_idx<kWithGroupOffsetD>(shape_m, BLOCK_M, m_block_idx);
                const uint32_t row1 = row0 + 8;
                #pragma unroll
                for (uint32_t i = 0; i < kNumAccum / 4; ++ i) {
                    const uint32_t col = i * 8 + q * 2;
                    const auto ts = *reinterpret_cast<const float2*>(sfa + m_row0 + col);
                    const float t0 = ts.x * 64.0f, t1 = ts.y * 64.0f;
                    smem_d[(col + 0) * SMEM_D_STRIDE + row0] = __float2bfloat16_rn(final_accum[i * 4 + 0] * t0);
                    smem_d[(col + 1) * SMEM_D_STRIDE + row0] = __float2bfloat16_rn(final_accum[i * 4 + 1] * t1);
                    smem_d[(col + 0) * SMEM_D_STRIDE + row1] = __float2bfloat16_rn(final_accum[i * 4 + 2] * t0);
                    smem_d[(col + 1) * SMEM_D_STRIDE + row1] = __float2bfloat16_rn(final_accum[i * 4 + 3] * t1);
                }
                cutlass::arch::NamedBarrier::sync(kNumMathThreads, 1);

                // 16-byte coalesced stores of `BLOCK_M` rows of 128 bf16 (`shape_m` is a multiple of `BLOCK_M`)
                for (uint32_t v = threadIdx.x; v < BLOCK_M * (BLOCK_N / 8); v += kNumMathThreads) {
                    const uint32_t row = v / (BLOCK_N / 8), c8 = v % (BLOCK_N / 8);
                    const auto val = ptx::ld_shared(reinterpret_cast<const uint4*>(smem_d + row * SMEM_D_STRIDE + c8 * 8));
                    auto dst = d + static_cast<uint64_t>(m_row0 + row) * shape_n + n_block_idx * BLOCK_N + c8 * 8;
                    *reinterpret_cast<uint4*>(dst) = val;
                }
                cutlass::arch::NamedBarrier::sync(kNumMathThreads, 1);
            }
        }
    }
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "This kernel only support sm_90a");
#endif
}

};  // namespace deep_gemm

#pragma clang diagnostic pop
