#pragma once
// Sparse MLA prefill for 16 query heads on SM90 over a BF16 KV workspace.
//
// FlashMLA's sparse prefill works on 64 heads per tile and pads a 16-head rank to 64, so three
// quarters of every WGMMA is wasted. Here the 64 rows of one WGMMA are four consecutive query
// tokens times their 16 heads. The tokens of a group do not select identical KV rows, so a
// prepass builds, per group, the deduplicated union of the four index lists together with a
// 4-bit token mask per union row (`sm90_sparse_mla_prefill_union_impl`). The main kernel walks
// the union in 64-row tiles; token t of the group only sees the rows whose mask has bit t.
// Neighbouring tokens share most of their sliding-window rows and, at short and medium
// contexts, most of their selected compressed rows, so the union is far smaller than four
// lists and each gathered row serves up to four tokens.
//
// Main kernel (`sm90_sparse_mla_prefill_impl`, 384 threads, persistent over groups, 1 CTA per SM):
//   warpgroups 0 and 1 compute, warpgroup 2 gathers.
//   Q [64 rows x 512] and two K stages [64 rows x 512] sit in shared memory in the 128-byte swizzle
//   (8 slabs of 64 dims). The gather warpgroup copies each live union row with 16-byte cp.async and
//   arrives on the stage's `full` mbarrier when its copies land (consumers release a stage through
//   `empty`). It issues the first K tile of the next group before that group's Q, which it loads
//   as soon as the consumers signal `q_free` after the last S of the current group.
//   S = Q K^T: warpgroup w takes tile keys [32 w, 32 w + 32) (SS wgmma m64n32k16, 32 steps).
//   Row maxima are exchanged between the two warpgroups through shared memory so both use the
//   same running maximum; each warpgroup keeps its own partial row sums.
//   P (BF16) goes to shared memory; O_w += P V with SS wgmma m64n256k16 where V is the K tile read
//   as an MN-major B operand: warpgroup w owns output dims [256 w, 256 w + 256).
//   The sink logit is the initial (max, sum) pair, so it only enlarges the denominator. The
//   epilogue transposes 4 x 4 BF16 pairs across each quad so every lane stores 16 bytes.
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/mma/sm90.cuh>
#include <deep_gemm/ptx/wgmma.cuh>
namespace deep_gemm {
namespace sparse_prefill {
constexpr int kThreads = 384;
constexpr int kHeads = 16;
constexpr int kGroup = 4;         // query tokens per CTA
constexpr int kRows = 64;         // WGMMA M = kGroup * kHeads
constexpr int kDim = 512;
constexpr int kTile = 64;         // union rows per tile
constexpr int kSlabBytes = 64 * 128;
constexpr int kQBytes = 8 * kSlabBytes;
constexpr int kStageBytes = 8 * kSlabBytes;
constexpr int kPBytes = kSlabBytes;
constexpr int kQOffset = 0;
constexpr int kStageOffset = kQOffset + kQBytes;
constexpr int kPOffset = kStageOffset + 2 * kStageBytes;
constexpr int kMxOffset = kPOffset + kPBytes;        // float [2 warpgroups][64 rows]
constexpr int kLsOffset = kMxOffset + 2 * 64 * 4;    // float [2][64]
constexpr int kBarOffset = kLsOffset + 2 * 64 * 4;   // full[2], empty[2], q_full, q_free
constexpr int kSmemBytes = kBarOffset + 64 + 1024;   // + alignment slack for the 1024-byte swizzle atoms
// setmaxnreg can only redistribute the 168 x 384 registers granted at launch:
// 128 * kProducerRegs + 256 * kConsumerRegs <= 64512. 96 / 192 measured fastest
// (64 / 216 and 56 / 224 within 2 %); the producer must not spill.
constexpr int kProducerRegs = 96;
constexpr int kConsumerRegs = 192;
static_assert(128 * kProducerRegs + 256 * kConsumerRegs <= 168 * kThreads, "register split exceeds the launch grant");
// Prepass
constexpr int kHashSlots = 8192;
constexpr int kPreThreads = 512;
constexpr int kMaxPerThread = 8;                      // 4 * cap <= kPreThreads * kMaxPerThread
constexpr int kMaxCap = kPreThreads * kMaxPerThread / kGroup;
constexpr int kPreSmemBytes = kHashSlots * 4 * 2 + 64 * 4;
struct Params {
    const __nv_bfloat16* q;        // [tokens, 16, 512], rows `q_row_stride` apart
    const __nv_bfloat16* kv;       // [rows, 512], `kv_row_stride` elements apart
    const int32_t* indices;        // [tokens, cap], rows `idx_row_stride` apart, -1 = none
    int32_t* union_idx;            // [groups, union_stride]
    uint8_t* union_mask;           // [groups, union_stride]
    int32_t* union_len;            // [groups]
    const float* sink;             // [16] natural-log sink logits or null
    __nv_bfloat16* out;            // [tokens, 16, 512]
    int64_t q_row_stride;
    int64_t kv_row_stride;
    int64_t idx_row_stride;
    int64_t union_stride;          // multiple of 64, >= 4 * cap rounded up to 64
    float scale_log2;              // softmax_scale * log2(e)
    int32_t tokens;
    int32_t cap;
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "LAB_WAIT:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@P1 bra DONE;\n"
        "bra LAB_WAIT;\n"
        "DONE:\n"
        "}\n" ::"r"(bar),
        "r"(parity)
        : "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async16_zfill(uint32_t dst, const void* src, uint32_t src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void fence_proxy_async() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void named_barrier(int id, int threads) {
    asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(threads) : "memory");
}
__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}
// Byte offset of 16-byte chunk `chunk16` (0..7) of row `row` inside a 64-row 128-byte-swizzled slab.
__device__ __forceinline__ uint32_t swz(int row, int chunk16) {
    return static_cast<uint32_t>(row * 128 + ((chunk16 ^ (row & 7)) << 4));
}
}  // namespace sparse_prefill

// Prepass: one CTA per group of four query tokens. Builds the union of the four index lists in
// token-major first-occurrence order (deterministic), the token mask of every union row, and pads
// the union with (-1, 0) up to a multiple of the tile size.
template <int kGroupT>
__global__ void __launch_bounds__(sparse_prefill::kPreThreads)
sm90_sparse_mla_prefill_union_impl(const sparse_prefill::Params p) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900))
    using namespace sparse_prefill;
    static_assert(kGroupT == kGroup, "the kernels group exactly four query tokens");
    extern __shared__ __align__(16) uint8_t smem[];
    int32_t* const keys = reinterpret_cast<int32_t*>(smem);
    uint32_t* const words = reinterpret_cast<uint32_t*>(smem + kHashSlots * 4);
    int32_t* const wsum = reinterpret_cast<int32_t*>(smem + kHashSlots * 8);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int64_t group = blockIdx.x;
    const int cap = p.cap;
    const int n = kGroup * cap;
    const int per = (n + kPreThreads - 1) / kPreThreads;
    for (int i = tid; i < kHashSlots; i += kPreThreads) {
        keys[i] = -1;
        words[i] = 0xFFFFFF00u;  // first entry (24 bits) | token mask (low 8 bits)
    }
    __syncthreads();
    int vals[kMaxPerThread];
    int slots[kMaxPerThread];
    const int begin = min(tid * per, n);
    const int end = min(begin + per, n);
#pragma unroll
    for (int k = 0; k < kMaxPerThread; ++k) {
        vals[k] = -1;
        slots[k] = 0;
        const int e = begin + k;
        if (e < end) {
            const int j = e / cap;
            const int pos = e - j * cap;
            const int64_t t = group * kGroup + j;
            const int v = t < p.tokens ? __ldg(p.indices + t * p.idx_row_stride + pos) : -1;
            vals[k] = v;
            if (v >= 0) {
                uint32_t slot = (static_cast<uint32_t>(v) * 2654435761u) >> 19;
                while (true) {
                    const int old = atomicCAS(&keys[slot], -1, v);
                    if (old == -1 or old == v)
                        break;
                    slot = (slot + 1) & (kHashSlots - 1);
                }
                slots[k] = static_cast<int>(slot);
                // word = min(first entry) << 8 | mask
                uint32_t cur = words[slot];
                while (true) {
                    const uint32_t first = min(cur >> 8, static_cast<uint32_t>(e));
                    const uint32_t next = (first << 8) | ((cur & 0xFFu) | (1u << j));
                    const uint32_t seen = atomicCAS(&words[slot], cur, next);
                    if (seen == cur)
                        break;
                    cur = seen;
                }
            }
        }
    }
    __syncthreads();
    int count = 0;
#pragma unroll
    for (int k = 0; k < kMaxPerThread; ++k)
        if (vals[k] >= 0 and (words[slots[k]] >> 8) == static_cast<uint32_t>(begin + k))
            ++count;
    int incl = count;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, incl, d);
        if (lane >= d)
            incl += up;
    }
    if (lane == 31)
        wsum[w] = incl;
    __syncthreads();
    int base = 0, total = 0;
#pragma unroll
    for (int i = 0; i < kPreThreads / 32; ++i) {
        const int s = wsum[i];
        base += i < w ? s : 0;
        total += s;
    }
    int off = base + incl - count;
    int32_t* const uidx = p.union_idx + group * p.union_stride;
    uint8_t* const umask = p.union_mask + group * p.union_stride;
#pragma unroll
    for (int k = 0; k < kMaxPerThread; ++k) {
        if (vals[k] >= 0) {
            const uint32_t word = words[slots[k]];
            if ((word >> 8) == static_cast<uint32_t>(begin + k)) {
                uidx[off] = vals[k];
                umask[off] = static_cast<uint8_t>(word & 0xFFu);
                ++off;
            }
        }
    }
    const int padded = (total + kTile - 1) / kTile * kTile;
    for (int i = total + tid; i < padded; i += kPreThreads) {
        uidx[i] = -1;
        umask[i] = 0;
    }
    if (tid == 0)
        p.union_len[group] = total;
#endif
}

template <int kHeadsT>
__global__ void __launch_bounds__(sparse_prefill::kThreads, 1)
sm90_sparse_mla_prefill_impl(const sparse_prefill::Params p) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900))
    using namespace sparse_prefill;
    static_assert(kHeadsT == 16, "the kernel holds exactly 16 heads");
    using WGMMA_S = typename mma::sm90::BF16MMASelector<32, cute::UMMA::Major::K, cute::UMMA::Major::K>::type;
    using WGMMA_O = typename mma::sm90::BF16MMASelector<256, cute::UMMA::Major::K, cute::UMMA::Major::MN>::type;
    static_assert(WGMMA_S::kNumAccum == 16 and WGMMA_O::kNumAccum == 128, "unexpected accumulator sizes");
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr float kNegInf = -__builtin_huge_valf();
    constexpr float kNoSink = -1e30f;
    extern __shared__ uint8_t smem_raw[];
    uint8_t* const smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
    float* const s_mx = reinterpret_cast<float*>(smem + kMxOffset);
    float* const s_ls = reinterpret_cast<float*>(smem + kLsOffset);
    const uint32_t smem_base = smem_u32(smem);
    const uint32_t bar_full = smem_base + kBarOffset;     // 2 x 8 bytes
    const uint32_t bar_empty = bar_full + 16;             // 2 x 8 bytes
    const uint32_t bar_qfull = bar_full + 32;
    const uint32_t bar_qfree = bar_full + 40;
    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int64_t num_groups = (static_cast<int64_t>(p.tokens) + kGroup - 1) / kGroup;
    // Zero both K stages so rows that are never gathered hold finite bytes; the masks drop their scores.
    {
        uint4* z = reinterpret_cast<uint4*>(smem + kStageOffset);
        for (int i = tid; i < 2 * kStageBytes / 16; i += kThreads)
            z[i] = make_uint4(0u, 0u, 0u, 0u);
        if (tid == 0) {
            mbar_init(bar_full, 128);
            mbar_init(bar_full + 8, 128);
            mbar_init(bar_empty, 8);
            mbar_init(bar_empty + 8, 8);
            mbar_init(bar_qfull, 128);
            mbar_init(bar_qfree, 8);
            asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        }
        __syncthreads();
    }
    if (wg == 2) {
        // ---------------- gather warpgroup ----------------
        cutlass::arch::warpgroup_reg_dealloc<kProducerRegs>();
        const int tp = tid - 256;
        const int chunk = tp & 63;
        const int rowsel = tp >> 6;
        int gt = 0;   // tiles issued so far by this CTA (ring position)
        int qit = 0;  // query tiles issued so far
        for (int64_t group = blockIdx.x; group < num_groups; group += gridDim.x) {
            const int nunion = __ldg(p.union_len + group);
            const int ntiles = (nunion + kTile - 1) / kTile;
            const int32_t* const uidx = p.union_idx + group * p.union_stride;
            for (int t = 0; t < ntiles; ++t, ++gt) {
                const int s = gt & 1;
                const uint32_t stage = smem_base + kStageOffset + s * kStageBytes;
                // Rows in four chunks of 8 keep the producer's live registers small; the first
                // chunk's indices are read before waiting for the stage to drain.
#pragma unroll 1
                for (int c = 0; c < 4; ++c) {
                    int rows[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        rows[i] = __ldg(uidx + t * kTile + 2 * (8 * c + i) + rowsel);
                    if (c == 0 and gt >= 2)
                        mbar_wait(bar_empty + 8 * s, ((gt >> 1) - 1) & 1);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (rows[i] >= 0) {
                            const int r = 2 * (8 * c + i) + rowsel;
                            cp_async16(stage + (chunk >> 3) * kSlabBytes + swz(r, chunk & 7),
                                       p.kv + static_cast<int64_t>(rows[i]) * p.kv_row_stride + chunk * 8);
                        }
                    }
                }
                asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar_full + 8 * s) : "memory");
                if (t == 0 and ntiles > 0) {
                    // Q of this group, once the consumers have finished with the previous one. The
                    // first tile of the group is already in flight, so this wait is off its path.
                    if (qit > 0)
                        mbar_wait(bar_qfree, (qit - 1) & 1);
#pragma unroll 4
                    for (int i = 0; i < 32; ++i) {
                        const int r = 2 * i + rowsel;
                        const int64_t token = group * kGroup + (r >> 4);
                        const bool live = token < p.tokens;
                        const void* src = live ? static_cast<const void*>(
                                                     p.q + token * p.q_row_stride + (r & 15) * kDim + chunk * 8)
                                               : static_cast<const void*>(p.q);
                        cp_async16_zfill(smem_base + kQOffset + (chunk >> 3) * kSlabBytes + swz(r, chunk & 7), src,
                                         live ? 16u : 0u);
                    }
                    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar_qfull) : "memory");
                    ++qit;
                }
            }
        }
    } else {
        // ---------------- compute warpgroups ----------------
        cutlass::arch::warpgroup_reg_alloc<kConsumerRegs>();
        const int cw = wg;
        const int ctid = tid & 127;
        const int wi = ctid >> 5;          // warp within the warpgroup = token within the group
        const int lane = tid & 31;
        const int gq = lane >> 2;
        const int tq = lane & 3;
        const int row0 = 16 * wi + gq;
        const int row1 = row0 + 8;
        const uint32_t token_bit = 1u << wi;
        // Descriptors: only the low 32 bits (start address) change between instructions.
        auto q_desc = mma::sm90::make_gmma_desc<cute::UMMA::Major::K, 64, 64, 128>(
            reinterpret_cast<__nv_bfloat16*>(smem + kQOffset), 0, 0);
        auto k_desc = mma::sm90::make_gmma_desc<cute::UMMA::Major::K, 64, 64, 128>(
            reinterpret_cast<__nv_bfloat16*>(smem + kStageOffset), 32 * cw, 0);
        auto p_desc = mma::sm90::make_gmma_desc<cute::UMMA::Major::K, 64, 64, 128>(
            reinterpret_cast<__nv_bfloat16*>(smem + kPOffset), 0, 0);
        auto v_desc = mma::sm90::make_gmma_desc<cute::UMMA::Major::MN, 256, 64, 128>(
            reinterpret_cast<__nv_bfloat16*>(smem + kStageOffset), 0, 0);
        const uint32_t q_lo = q_desc.reg32_[0];
        const uint32_t k_lo = k_desc.reg32_[0];
        const uint32_t p_lo = p_desc.reg32_[0];
        const uint32_t v_lo = v_desc.reg32_[0];
        int gt = 0;
        int qit = 0;
        for (int64_t group = blockIdx.x; group < num_groups; group += gridDim.x) {
            const int nunion = __ldg(p.union_len + group);
            const int ntiles = (nunion + kTile - 1) / kTile;
            const uint8_t* const umask = p.union_mask + group * p.union_stride;
            float m0 = kNoSink, m1 = kNoSink, l0 = 0.f, l1 = 0.f;
            if (p.sink != nullptr) {
                m0 = __ldg(p.sink + gq) * kLog2e;
                m1 = __ldg(p.sink + gq + 8) * kLog2e;
                // The quad's four lanes are summed in the epilogue, so only one of them carries the sink.
                if (cw == 0 and tq == 0) {
                    l0 = 1.f;
                    l1 = 1.f;
                }
            }
            float o[WGMMA_O::kNumAccum];
#pragma unroll
            for (int i = 0; i < WGMMA_O::kNumAccum; ++i)
                o[i] = 0.f;
            uint32_t mk[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                mk[i] = ntiles > 0 ? *reinterpret_cast<const uint16_t*>(umask + 32 * cw + 8 * i + 2 * tq) : 0u;
            if (ntiles > 0)
                mbar_wait(bar_qfull, qit & 1);
            for (int t = 0; t < ntiles; ++t, ++gt) {
                const int s = gt & 1;
                mbar_wait(bar_full + 8 * s, (gt >> 1) & 1);
                fence_proxy_async();
                uint32_t mk_next[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    mk_next[i] = t + 1 < ntiles ? *reinterpret_cast<const uint16_t*>(umask + (t + 1) * kTile + 32 * cw + 8 * i + 2 * tq) : 0u;
                // ---- S = Q K^T over this warpgroup's 32 keys
                float sacc[WGMMA_S::kNumAccum];
#pragma unroll
                for (int i = 0; i < WGMMA_S::kNumAccum; ++i)
                    ptx::warpgroup_fence_operand(sacc[i]);
                ptx::warpgroup_arrive();
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    const int slab = j >> 2;
                    const int kk = (j & 3) * 16;
                    q_desc.reg32_[0] = mma::sm90::advance_gmma_desc_lo<cute::UMMA::Major::K, 64, 64, 128, nv_bfloat16>(
                        q_lo, 0, kk, slab * 64 * 64);
                    k_desc.reg32_[0] = mma::sm90::advance_gmma_desc_lo<cute::UMMA::Major::K, 32, 64, 128, nv_bfloat16>(
                        k_lo + s * (kStageBytes / 16), 0, kk, slab * 64 * 64);
                    WGMMA_S::wgmma(q_desc, k_desc, sacc, j > 0);
                }
                ptx::warpgroup_commit_batch();
#pragma unroll
                for (int i = 0; i < WGMMA_S::kNumAccum; ++i)
                    ptx::warpgroup_fence_operand(sacc[i]);
                ptx::warpgroup_wait<0>();
                if (t == ntiles - 1 and lane == 0)
                    mbar_arrive(bar_qfree);  // Q is dead for this group: the gather warpgroup may refill it
                // ---- mask, scale, row maxima
                float rm0 = kNegInf, rm1 = kNegInf;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const bool ok = (mk[i] >> (8 * e)) & token_bit;
                        float a = ok ? sacc[4 * i + e] * p.scale_log2 : kNegInf;
                        float b = ok ? sacc[4 * i + 2 + e] * p.scale_log2 : kNegInf;
                        sacc[4 * i + e] = a;
                        sacc[4 * i + 2 + e] = b;
                        rm0 = fmaxf(rm0, a);
                        rm1 = fmaxf(rm1, b);
                    }
                }
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
                if (tq == 0) {
                    s_mx[cw * 64 + row0] = rm0;
                    s_mx[cw * 64 + row1] = rm1;
                }
                named_barrier(1, 256);
                const float mn0 = fmaxf(m0, fmaxf(rm0, s_mx[(cw ^ 1) * 64 + row0]));
                const float mn1 = fmaxf(m1, fmaxf(rm1, s_mx[(cw ^ 1) * 64 + row1]));
                const float al0 = fast_exp2(m0 - mn0);
                const float al1 = fast_exp2(m1 - mn1);
                m0 = mn0;
                m1 = mn1;
                float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float p00 = fast_exp2(sacc[4 * i + 0] - mn0);
                    const float p01 = fast_exp2(sacc[4 * i + 1] - mn0);
                    const float p10 = fast_exp2(sacc[4 * i + 2] - mn1);
                    const float p11 = fast_exp2(sacc[4 * i + 3] - mn1);
                    ps0 += p00 + p01;
                    ps1 += p10 + p11;
                    const int c = 32 * cw + 8 * i + 2 * tq;  // first key column of this thread's pair
                    uint8_t* const pr = smem + kPOffset;
                    *reinterpret_cast<uint32_t*>(pr + swz(row0, c >> 3) + (c & 7) * 2) = pack_bf16(p00, p01);
                    *reinterpret_cast<uint32_t*>(pr + swz(row1, c >> 3) + (c & 7) * 2) = pack_bf16(p10, p11);
                }
                l0 = l0 * al0 + ps0;
                l1 = l1 * al1 + ps1;
                // The running maximum rarely moves once a few tiles are in, so skip the 128 multiplies then.
                if (__any_sync(0xffffffffu, al0 != 1.f or al1 != 1.f)) {
#pragma unroll
                    for (int i = 0; i < 32; ++i) {
                        o[4 * i + 0] *= al0;
                        o[4 * i + 1] *= al0;
                        o[4 * i + 2] *= al1;
                        o[4 * i + 3] *= al1;
                    }
                }
                fence_proxy_async();
                named_barrier(2, 256);
                // ---- O += P V over all 64 keys of the tile
#pragma unroll
                for (int i = 0; i < WGMMA_O::kNumAccum; ++i)
                    ptx::warpgroup_fence_operand(o[i]);
                ptx::warpgroup_arrive();
#pragma unroll
                for (int jp = 0; jp < 4; ++jp) {
                    p_desc.reg32_[0] = mma::sm90::advance_gmma_desc_lo<cute::UMMA::Major::K, 64, 64, 128, nv_bfloat16>(
                        p_lo, 0, 16 * jp, 0);
                    v_desc.reg32_[0] = mma::sm90::advance_gmma_desc_lo<cute::UMMA::Major::MN, 256, 64, 128, nv_bfloat16>(
                        v_lo + s * (kStageBytes / 16) + 4 * cw * (kSlabBytes / 16), 0, 16 * jp, 0);
                    WGMMA_O::wgmma(p_desc, v_desc, o, 1);
                }
                ptx::warpgroup_commit_batch();
#pragma unroll
                for (int i = 0; i < WGMMA_O::kNumAccum; ++i)
                    ptx::warpgroup_fence_operand(o[i]);
                ptx::warpgroup_wait<0>();
                if (lane == 0)
                    mbar_arrive(bar_empty + 8 * s);
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    mk[i] = mk_next[i];
            }
            if (ntiles > 0)
                ++qit;
            // ---- epilogue: combine the two warpgroups' row sums, normalize, store BF16
            l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
            l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
            l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
            l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
            if (tq == 0) {
                s_ls[cw * 64 + row0] = l0;
                s_ls[cw * 64 + row1] = l1;
            }
            named_barrier(3, 256);
            const float t0 = l0 + s_ls[(cw ^ 1) * 64 + row0];
            const float t1 = l1 + s_ls[(cw ^ 1) * 64 + row1];
            const float inv0 = t0 > 0.f ? 1.f / t0 : 0.f;
            const float inv1 = t1 > 0.f ? 1.f / t1 : 0.f;
            // Each lane holds two adjacent dims of every 8-dim block. A 4 x 4 transpose across the
            // quad turns four such blocks into one 16-byte run per lane, so the stores of a warp
            // write 64 contiguous bytes of each of 8 rows.
            const int64_t token = group * kGroup + wi;
            if (token < p.tokens) {
                __nv_bfloat16* const orow = p.out + token * (kHeads * kDim) + 256 * cw;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const float inv = half ? inv1 : inv0;
                    __nv_bfloat16* const hrow = orow + (gq + 8 * half) * kDim;
#pragma unroll
                    for (int blk = 0; blk < 8; ++blk) {
                        uint32_t r[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            r[j] = pack_bf16(o[4 * (4 * blk + j) + 2 * half] * inv, o[4 * (4 * blk + j) + 2 * half + 1] * inv);
#pragma unroll
                        for (int m = 2; m >= 1; m >>= 1) {
                            const bool hi = tq & m;
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                if (j & m)
                                    continue;
                                const uint32_t send = hi ? r[j] : r[j + m];
                                const uint32_t got = __shfl_xor_sync(0xffffffffu, send, m);
                                if (hi)
                                    r[j] = got;
                                else
                                    r[j + m] = got;
                            }
                        }
                        *reinterpret_cast<uint4*>(hrow + 8 * (4 * blk + tq)) = make_uint4(r[0], r[1], r[2], r[3]);
                    }
                }
            }
        }
    }
#endif
}
}  // namespace deep_gemm
