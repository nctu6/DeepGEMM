#pragma once

#include <cuda_bf16.h>
#include <cutlass/arch/barrier.h>

#include <deep_gemm/layout/mega_mhc.cuh>

namespace deep_gemm::layout::sm90_mega_mhc {

using namespace layout::mega_mhc;

static constexpr uint32_t kNumStages = 3;
static constexpr uint32_t kNumMathThreads = 128;
// Math warpgroup, TMA load warp and TMA store warp
static constexpr uint32_t kNumPostThreads = kNumMathThreads + 64;
static constexpr uint32_t kNumMixThreads = 256;
// kFnAtomK (mega_mhc layout): floats per 128B swizzle atom of the TF32 projection weight
static constexpr uint32_t kNumFnAtoms = BLOCK_K / kFnAtomK;
// BF16 columns per WGMMA K step
static constexpr uint32_t kNumKStepsPerBlock = BLOCK_K / 8;
// 24 projection outputs, padded to the WGMMA N granule
static constexpr uint32_t kNumWgmmaN = 32;

struct SharedStorage {
    using Barrier = cutlass::arch::ClusterTransactionBarrier;

    // TMA-native 128B-swizzled tiles: [route][64 rows][64 columns]
    alignas(1024) nv_bfloat16 residual[kNumStages][kNumRoutes][BLOCK_M * BLOCK_K];
    alignas(1024) nv_bfloat16 x[kNumStages][BLOCK_M * BLOCK_K];
    // Fn atoms: [atom][route][24 rows x 32 floats]; padding keeps the padded WGMMA rows in bounds
    alignas(1024) float fn[kNumStages][kNumFnAtoms][kNumRoutes][kNumHCOutputs * kFnAtomK];
    alignas(1024) float fn_padding[kNumWgmmaN * kFnAtomK];

    alignas(Barrier) Barrier full_barriers[kNumStages];
    alignas(Barrier) Barrier ready_barriers[kNumStages];
    alignas(Barrier) Barrier empty_barriers[kNumStages];
};

} // namespace deep_gemm::layout::sm90_mega_mhc
