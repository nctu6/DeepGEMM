#pragma once
#include <cstdint>
#include <format>
#include <optional>
#include <torch/python.h>
#include "../../runtime/jit.hpp"
#include "../../utils/exception.hpp"
#include "runtime_utils.hpp"
namespace deep_gemm {
// Host mirror of `sparse_mla::Params` in impls/sm90_sparse_mla_decode.cuh
// (same field order and sizes; the JIT passes it to the kernel by value).
struct SparseMlaDecodeParams {
    const void* q;
    const void* swa_cache;
    const void* swa_slots;
    const void* swa_lens;
    const void* glb_cache;
    const void* glb_slots;
    const void* glb_lens;
    const void* sink;
    void* out;
    void* part_o;
    void* part_ml;
    int64_t swa_page_stride;
    int64_t glb_page_stride;
    int64_t swa_slot_stride;
    int64_t glb_slot_stride;
    int64_t q_row_stride;
    float scale_log2;
    int32_t swa_cap;
    int32_t glb_cap;
    int32_t nsplit;
};
static_assert(sizeof(SparseMlaDecodeParams) == 144, "keep in sync with sparse_mla::Params");
// `sparse_mla::kSmemBytes`
constexpr int kSparseMlaDecodeSmemBytes = 2 * (64 * 592 + 64 * 8) + 2 * 16 * 72 * 4 + 16 * 512 * 2 + 16 + 16 * 4 + 32;
// `sparse_mla::kThreads`: four compute warps and one gather warp
constexpr int kSparseMlaDecodeThreads = 160;
constexpr int kSparseMlaHeads = 16;
constexpr int kSparseMlaDim = 512;
constexpr int kSparseMlaRowBytes = 584;
static void check_sparse_mla_cache(const torch::Tensor& cache, const char* name) {
    DG_HOST_ASSERT(cache.is_cuda() and cache.scalar_type() == torch::kUInt8 and cache.dim() == 3);
    DG_HOST_ASSERT(cache.size(1) == 64 and cache.size(2) == kSparseMlaRowBytes);
    DG_HOST_ASSERT(cache.stride(2) == 1 and cache.stride(1) == kSparseMlaRowBytes);
    DG_HOST_ASSERT(cache.stride(0) >= 64 * kSparseMlaRowBytes and cache.stride(0) % 16 == 0);
    DG_HOST_ASSERT(reinterpret_cast<uintptr_t>(cache.data_ptr()) % 16 == 0);
}
static void check_sparse_mla_slots(const torch::Tensor& slots, const torch::Tensor& lens, const int64_t rows) {
    DG_HOST_ASSERT(slots.is_cuda() and slots.scalar_type() == torch::kInt32 and slots.dim() == 2);
    DG_HOST_ASSERT(slots.size(0) == rows and slots.size(1) >= 1 and slots.stride(1) == 1);
    DG_HOST_ASSERT(lens.is_cuda() and lens.scalar_type() == torch::kInt32 and lens.dim() == 1);
    DG_HOST_ASSERT(lens.size(0) == rows and lens.is_contiguous());
}
static void sm90_sparse_mla_decode_h16(const torch::Tensor& q, const torch::Tensor& out,
                                       const torch::Tensor& swa_cache, const torch::Tensor& swa_slots,
                                       const torch::Tensor& swa_lens,
                                       const std::optional<torch::Tensor>& glb_cache,
                                       const std::optional<torch::Tensor>& glb_slots,
                                       const std::optional<torch::Tensor>& glb_lens,
                                       const std::optional<torch::Tensor>& sink, const float& softmax_scale,
                                       const std::optional<torch::Tensor>& part_o,
                                       const std::optional<torch::Tensor>& part_ml, const int& num_splits) {
    DG_HOST_ASSERT(jit->device.get_arch_major() == 9);
    DG_HOST_ASSERT(q.is_cuda() and q.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(q.dim() == 3 and q.size(1) == kSparseMlaHeads and q.size(2) == kSparseMlaDim);
    // Rows may be strided (a 16-head view of padded queries); heads and dims are contiguous
    DG_HOST_ASSERT(q.stride(2) == 1 and q.stride(1) == kSparseMlaDim and q.stride(0) % 8 == 0);
    DG_HOST_ASSERT(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0);
    const int64_t rows = q.size(0);
    DG_HOST_ASSERT(out.is_cuda() and out.scalar_type() == torch::kBFloat16 and out.is_contiguous());
    DG_HOST_ASSERT(out.sizes() == q.sizes());
    DG_HOST_ASSERT(num_splits >= 1 and num_splits <= 64);
    if (rows == 0)
        return;
    check_sparse_mla_cache(swa_cache, "swa");
    check_sparse_mla_slots(swa_slots, swa_lens, rows);
    const bool has_glb = glb_cache.has_value();
    DG_HOST_ASSERT(has_glb == glb_slots.has_value() and has_glb == glb_lens.has_value());
    if (has_glb) {
        check_sparse_mla_cache(*glb_cache, "global");
        check_sparse_mla_slots(*glb_slots, *glb_lens, rows);
    }
    if (sink.has_value()) {
        DG_HOST_ASSERT(sink->is_cuda() and sink->scalar_type() == torch::kFloat32);
        DG_HOST_ASSERT(sink->numel() == kSparseMlaHeads and sink->is_contiguous());
    }
    if (num_splits > 1) {
        DG_HOST_ASSERT(part_o.has_value() and part_ml.has_value());
        DG_HOST_ASSERT(part_o->scalar_type() == torch::kFloat32 and part_o->is_contiguous());
        DG_HOST_ASSERT(part_o->numel() >= rows * num_splits * kSparseMlaHeads * kSparseMlaDim);
        DG_HOST_ASSERT(part_ml->scalar_type() == torch::kFloat32 and part_ml->is_contiguous());
        DG_HOST_ASSERT(part_ml->numel() >= rows * num_splits * kSparseMlaHeads * 2);
    }
    // The grid's x extent is rows; y is splits
    DG_HOST_ASSERT(rows <= 2147483647);
    SparseMlaDecodeParams params{};
    params.q = q.data_ptr();
    params.swa_cache = swa_cache.data_ptr();
    params.swa_slots = swa_slots.data_ptr();
    params.swa_lens = swa_lens.data_ptr();
    params.glb_cache = has_glb ? glb_cache->data_ptr() : nullptr;
    params.glb_slots = has_glb ? glb_slots->data_ptr() : nullptr;
    params.glb_lens = has_glb ? glb_lens->data_ptr() : nullptr;
    params.sink = sink.has_value() ? sink->data_ptr() : nullptr;
    params.out = out.data_ptr();
    params.part_o = num_splits > 1 ? part_o->data_ptr() : nullptr;
    params.part_ml = num_splits > 1 ? part_ml->data_ptr() : nullptr;
    params.swa_page_stride = swa_cache.stride(0);
    params.glb_page_stride = has_glb ? glb_cache->stride(0) : 0;
    params.swa_slot_stride = swa_slots.stride(0);
    params.glb_slot_stride = has_glb ? glb_slots->stride(0) : 0;
    params.q_row_stride = q.stride(0);
    params.scale_log2 = softmax_scale * 1.4426950408889634f;
    params.swa_cap = static_cast<int32_t>(swa_slots.size(1));
    params.glb_cap = has_glb ? static_cast<int32_t>(glb_slots->size(1)) : 0;
    params.nsplit = num_splits;
    const auto kernel = jit->compile("sm90_sparse_mla_decode", std::format(R"(
#include <deep_gemm/impls/sm90_sparse_mla_decode.cuh>
using namespace deep_gemm;
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm90_sparse_mla_decode_impl<{}>);
}};
)", kSparseMlaHeads));
    jit->launch(kernel, {
        .num_smem_bytes = kSparseMlaDecodeSmemBytes,
        .grid_dim = dim3(static_cast<unsigned>(rows), static_cast<unsigned>(num_splits), 1),
        .block_dim = dim3(kSparseMlaDecodeThreads, 1, 1),
    }, params);
    if (num_splits > 1) {
        const auto combine = jit->compile("sm90_sparse_mla_combine", std::format(R"(
#include <deep_gemm/impls/sm90_sparse_mla_decode.cuh>
using namespace deep_gemm;
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm90_sparse_mla_combine_impl<{}>);
}};
)", kSparseMlaHeads));
        jit->launch(combine, {
            .num_smem_bytes = 0,
            .grid_dim = dim3(static_cast<unsigned>(rows), kSparseMlaHeads, 1),
            .block_dim = dim3(128, 1, 1),
        }, params);
    }
}
} // namespace deep_gemm
