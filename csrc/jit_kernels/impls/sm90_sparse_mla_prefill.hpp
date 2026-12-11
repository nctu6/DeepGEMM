#pragma once
#include <cstdint>
#include <format>
#include <optional>
#include <torch/python.h>
#include "../../runtime/jit.hpp"
#include "../../runtime/runtime.hpp"
#include "../../utils/exception.hpp"
#include "runtime_utils.hpp"
namespace deep_gemm {
// Host mirror of `sparse_prefill::Params` in impls/sm90_sparse_mla_prefill.cuh
// (same field order and sizes; the JIT passes it to the kernels by value).
struct SparseMlaPrefillParams {
    const void* q;
    const void* kv;
    const void* indices;
    void* union_idx;
    void* union_mask;
    void* union_len;
    const void* sink;
    void* out;
    int64_t q_row_stride;
    int64_t kv_row_stride;
    int64_t idx_row_stride;
    int64_t union_stride;
    float scale_log2;
    int32_t tokens;
    int32_t cap;
};
static_assert(sizeof(SparseMlaPrefillParams) == 112, "keep in sync with sparse_prefill::Params");
// `sparse_prefill::kSmemBytes`: Q, two K stages, P, row exchanges, barriers, alignment slack
constexpr int kSparseMlaPrefillSmemBytes = 8 * 8192 + 2 * 8 * 8192 + 8192 + 2 * 64 * 4 + 2 * 64 * 4 + 64 + 1024;
// `sparse_prefill::kPreSmemBytes`
constexpr int kSparseMlaPrefillPreSmemBytes = 8192 * 4 * 2 + 64 * 4;
constexpr int kSparseMlaPrefillThreads = 384;
constexpr int kSparseMlaPrefillPreThreads = 512;
constexpr int kSparseMlaPrefillGroup = 4;
constexpr int kSparseMlaPrefillMaxCap = 1024;
constexpr int kSparseMlaPrefillHeads = 16;
constexpr int kSparseMlaPrefillDim = 512;
static void sm90_sparse_mla_prefill_h16(const torch::Tensor& q, const torch::Tensor& kv,
                                        const torch::Tensor& indices, const torch::Tensor& out,
                                        const std::optional<torch::Tensor>& sink, const float& softmax_scale) {
    DG_HOST_ASSERT(jit->device.get_arch_major() == 9);
    DG_HOST_ASSERT(q.is_cuda() and q.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(q.dim() == 3 and q.size(1) == kSparseMlaPrefillHeads and q.size(2) == kSparseMlaPrefillDim);
    // Rows may be strided (a 16-head view of padded queries); heads and dims are contiguous
    DG_HOST_ASSERT(q.stride(2) == 1 and q.stride(1) == kSparseMlaPrefillDim and q.stride(0) % 8 == 0);
    DG_HOST_ASSERT(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0);
    const int64_t tokens = q.size(0);
    DG_HOST_ASSERT(out.is_cuda() and out.scalar_type() == torch::kBFloat16 and out.is_contiguous());
    DG_HOST_ASSERT(out.sizes() == q.sizes());
    // KV workspace rows: [rows, 512] or [rows, 1, 512], rows 16-byte aligned
    DG_HOST_ASSERT(kv.is_cuda() and kv.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT((kv.dim() == 2 and kv.size(1) == kSparseMlaPrefillDim) or
                   (kv.dim() == 3 and kv.size(1) == 1 and kv.size(2) == kSparseMlaPrefillDim));
    DG_HOST_ASSERT(kv.stride(kv.dim() - 1) == 1 and kv.stride(0) >= kSparseMlaPrefillDim and kv.stride(0) % 8 == 0);
    DG_HOST_ASSERT(reinterpret_cast<uintptr_t>(kv.data_ptr()) % 16 == 0);
    DG_HOST_ASSERT(indices.is_cuda() and indices.scalar_type() == torch::kInt32 and indices.dim() == 2);
    DG_HOST_ASSERT(indices.size(0) == tokens and indices.stride(1) == 1);
    const int64_t cap = indices.size(1);
    DG_HOST_ASSERT(cap >= 1 and cap <= kSparseMlaPrefillMaxCap);
    if (sink.has_value()) {
        DG_HOST_ASSERT(sink->is_cuda() and sink->scalar_type() == torch::kFloat32);
        DG_HOST_ASSERT(sink->numel() == kSparseMlaPrefillHeads and sink->is_contiguous());
    }
    if (tokens == 0)
        return;
    const int64_t groups = (tokens + kSparseMlaPrefillGroup - 1) / kSparseMlaPrefillGroup;
    // The grid's x extent is the number of groups
    DG_HOST_ASSERT(groups <= 2147483647);
    const int64_t union_stride = (kSparseMlaPrefillGroup * cap + 63) / 64 * 64;
    const auto i32 = q.options().dtype(torch::kInt32);
    const auto u8 = q.options().dtype(torch::kUInt8);
    const auto union_idx = torch::empty({groups, union_stride}, i32);
    const auto union_mask = torch::empty({groups, union_stride}, u8);
    const auto union_len = torch::empty({groups}, i32);
    SparseMlaPrefillParams params{};
    params.q = q.data_ptr();
    params.kv = kv.data_ptr();
    params.indices = indices.data_ptr();
    params.union_idx = union_idx.data_ptr();
    params.union_mask = union_mask.data_ptr();
    params.union_len = union_len.data_ptr();
    params.sink = sink.has_value() ? sink->data_ptr() : nullptr;
    params.out = out.data_ptr();
    params.q_row_stride = q.stride(0);
    params.kv_row_stride = kv.stride(0);
    params.idx_row_stride = indices.stride(0);
    params.union_stride = union_stride;
    params.scale_log2 = softmax_scale * 1.4426950408889634f;
    params.tokens = static_cast<int32_t>(tokens);
    params.cap = static_cast<int32_t>(cap);
    const auto pre = jit->compile("sm90_sparse_mla_prefill_union", std::format(R"(
#include <deep_gemm/impls/sm90_sparse_mla_prefill.cuh>
using namespace deep_gemm;
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm90_sparse_mla_prefill_union_impl<{}>);
}};
)", kSparseMlaPrefillGroup));
    jit->launch(pre, {
        .num_smem_bytes = kSparseMlaPrefillPreSmemBytes,
        .grid_dim = dim3(static_cast<unsigned>(groups), 1, 1),
        .block_dim = dim3(kSparseMlaPrefillPreThreads, 1, 1),
    }, params);
    const auto kernel = jit->compile("sm90_sparse_mla_prefill", std::format(R"(
#include <deep_gemm/impls/sm90_sparse_mla_prefill.cuh>
using namespace deep_gemm;
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm90_sparse_mla_prefill_impl<{}>);
}};
)", kSparseMlaPrefillHeads));
    // Persistent: each CTA walks groups blockIdx.x, blockIdx.x + grid, ... so the next group's
    // Q and first K tile load while the current group finishes.
    const int64_t ctas = std::min<int64_t>(groups, runtime->get_num_sms());
    jit->launch(kernel, {
        .num_smem_bytes = kSparseMlaPrefillSmemBytes,
        .grid_dim = dim3(static_cast<unsigned>(ctas), 1, 1),
        .block_dim = dim3(kSparseMlaPrefillThreads, 1, 1),
    }, params);
}
} // namespace deep_gemm
