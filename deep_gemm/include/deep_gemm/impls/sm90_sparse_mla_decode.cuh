#pragma once
// Sparse MLA decode for 16 query heads on SM90 over V4 packed cache rows.
//
// FlashMLA's sparse decode works on 64 heads per tile and pads a 16-head rank
// to 64, so it does 4x the MMA work. Here the 16 heads are the M dimension of
// `mma.sync.m16n8k16` (no padding) and the selected KV tokens are the N / K
// dimension, FlashAttention-2 style:
//   S[16 heads, 64 tokens] = Q K^T      (K read as the B operand)
//   O[16 heads, 512 dims] += P V        (P stays in registers as the A operand)
//
// Cache rows (V4, 584 bytes): per 64-row page, 64 data rows of 576 bytes (448
// E4M3 values, then 64 BF16 RoPE values) followed by 64 scale rows of 8 bytes
// (7 UE8M0 exponents for the 64-wide groups of the E4M3 values, one pad byte).
// K and V are the same 512 dequantized values of a row (MQA).
//
// One CTA takes one query row and a range of 64-token tiles of its [SWA | global]
// selection. Warp 4 (the producer) gathers the tiles into a two-stage shared
// ring: each live row is one 576-byte bulk copy, the 8 scale bytes use cp.async,
// and per stage a `full` mbarrier (expect_tx + cp.async arrivals) and an `empty`
// mbarrier (one arrival per compute warp) hand the stage back and forth; the
// slot indices are read one tile ahead. Warps 0..3 compute. For Q K^T warp w
// takes tokens [16 w, 16 w + 16) over all 512 dims (Q sits in shared memory in
// MMA fragment order) and writes its scores to a double-buffered score tile;
// after one 128-thread named barrier every warp reads all 64 scores, so all
// warps see identical scores. For P V warp w owns dims [128 w, 128 w + 128) of O.
// The E4M3 dims are exact in FP16, so they run
// through FP16 MMAs on the raw codes (`cvt.rn.f16x2.e4m3x2`) and the per-(token,
// 64-dim group) scale 2^(ue8m0 - 127) is applied to the FP32 scores (Q K) and
// to the FP32 probabilities before their FP16 conversion (P V); the BF16 RoPE
// dims use BF16 MMAs. Queries must lie in the FP16
// range. The kernel writes the final BF16 output (one split) or FP32 partials
// with their (max, sum) pairs; `sm90_sparse_mla_combine_impl` merges the splits.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace deep_gemm {
namespace sparse_mla {

constexpr int kDim = 512;
constexpr int kTile = 64;
constexpr int kDataRowBytes = 576;
constexpr int kPageDataBytes = 64 * kDataRowBytes;
constexpr int kScaleRowBytes = 8;
// Shared row pitch: 148 words makes the V reads (one word per lane, tokens 2t)
// and most of the K reads conflict free.
constexpr int kSmemRow = 592;
constexpr int kStageBytes = kTile * kSmemRow + kTile * kScaleRowBytes;
// Scores of a tile, [16 heads][kPartStride] FP32 (each warp writes its 16 tokens).
constexpr int kPartStride = 72;
constexpr int kPartBytes = 16 * kPartStride * 4;  // one buffer; two alternate by tile parity
// Q in MMA A-fragment order (FP16 for the E4M3 dims, BF16 for the RoPE dims): for each 32-dim
// chunk c and half m, lane (g, t) reads one 16-byte quad {Q[g][8t+4m ..+1], Q[g+8][same],
// Q[g][8t+4m+2 ..+3], Q[g+8][same+2 ..]} at ((2c + m) * 32 + lane) * 16, the four A registers of
// one m16n8k16 MMA in consecutive registers.
constexpr int kQBytes = 16 * 512 * 2;
constexpr int kQOffset = 2 * kStageBytes + 2 * kPartBytes;
constexpr int kValidOffset = kQOffset + kQBytes;
constexpr int kFinOffset = kValidOffset + 16;
constexpr int kBarOffset = kFinOffset + 16 * 4;  // full[2] then empty[2] mbarriers
constexpr int kSmemBytes = kBarOffset + 32;
constexpr int kConsumers = 128;              // warps 0..3 compute
constexpr int kThreads = kConsumers + 32;    // warp 4 gathers the tiles
constexpr int kStageStride = kDim + 4;  // fp32 staging row, 16-byte aligned rows
static_assert(16 * kStageStride * 4 <= 2 * kStageBytes, "staging must fit");

struct Params {
    const __nv_bfloat16* q;        // [rows, 16, 512]
    const uint8_t* swa_cache;      // V4 pages
    const int32_t* swa_slots;      // [rows, swa_slot_stride]
    const int32_t* swa_lens;       // [rows]
    const uint8_t* glb_cache;      // V4 pages or null
    const int32_t* glb_slots;
    const int32_t* glb_lens;
    const float* sink;             // [16] natural-log sink logits or null
    __nv_bfloat16* out;            // [rows, 16, 512]
    float* part_o;                 // [rows, nsplit, 16, 512]
    float2* part_ml;               // [rows, nsplit, 16] (max, sum) in the log2 domain
    int64_t swa_page_stride;       // bytes
    int64_t glb_page_stride;
    int64_t swa_slot_stride;       // elements
    int64_t glb_slot_stride;
    int64_t q_row_stride;          // elements between query rows (heads are contiguous)
    float scale_log2;              // softmax_scale * log2(e)
    int32_t swa_cap;
    int32_t glb_cap;
    int32_t nsplit;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, uint32_t src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async8(uint32_t dst, const void* src, uint32_t src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count));
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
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

// One contiguous row (16-byte aligned, multiple of 16 bytes) global -> shared, completing on `bar`.
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(dst),
                 "l"(src), "r"(bytes), "r"(bar)
                 : "memory");
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }

// Two E4M3 codes in bytes 1 and 3 of `t` (bytes 0 and 2 are ignored) to BF16x2
// times `scale2` (BF16x2 holding 2^(ue8m0 - 7)). Placing the 7 exponent and
// mantissa bits at BF16 bits [10:4] reads an E4M3 value as a BF16 one 2^120
// too small (subnormals included), which the scale's 2^-7 .. 2^+120 part undoes.
__device__ __forceinline__ uint32_t e4m3x2_scaled(uint32_t t, uint32_t scale2) {
    const uint32_t r = ((t >> 4) & 0x07F007F0u) | (t & 0x80008000u);
    uint32_t out;
    asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(out) : "r"(r), "r"(scale2));
    return out;
}

__device__ __forceinline__ uint32_t scale_pair(uint32_t lo_byte, uint32_t hi_byte) {
    const uint32_t lo = (min(lo_byte + 120u, 254u)) << 7;
    const uint32_t hi = (min(hi_byte + 120u, 254u)) << 7;
    return lo | (hi << 16);
}

__device__ __forceinline__ void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// E4M3 values are exact in FP16, so the nope dims run through FP16 MMAs on the
// raw codes and the per-(token, 64-dim group) 2^(ue8m0 - 127) scale is applied
// to the FP32 scores (Q K) and to the FP32 probabilities (P V) instead of to K / V.
__device__ __forceinline__ void mma16816_f16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1) {
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Four E4M3 codes (bytes 0..3 of `w`) to two FP16x2 registers (bytes 0,1 and bytes 2,3).
__device__ __forceinline__ void cvt_e4m3x4(uint32_t w, uint32_t& lo, uint32_t& hi) {
    asm("{ .reg .b16 a, b; mov.b32 {a, b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }\n"
        : "=r"(lo), "=r"(hi)
        : "r"(w));
}

__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
    const __half2 v = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t v) {
    return pack_f16(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u));
}

// 2^(ue8m0 - 127) from the scale byte: the byte is the FP32 exponent field.
__device__ __forceinline__ float scale_f32(uint32_t byte) { return __uint_as_float(byte << 23); }

__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

}  // namespace sparse_mla

template <int kHeads>
__global__ void __launch_bounds__(sparse_mla::kThreads, 2) sm90_sparse_mla_decode_impl(const sparse_mla::Params p) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900))
    using namespace sparse_mla;
    static_assert(kHeads == 16, "the kernel holds exactly 16 heads");
    constexpr float kNegInf = -__builtin_huge_valf();
    constexpr float kLog2e = 1.4426950408889634f;

    extern __shared__ __align__(128) uint8_t smem[];
    float* const s_part0 = reinterpret_cast<float*>(smem + 2 * kStageBytes);
    uint8_t* const s_q = smem + kQOffset;
    uint64_t* const s_valid = reinterpret_cast<uint64_t*>(smem + kValidOffset);
    float* const s_fin = reinterpret_cast<float*>(smem + kFinOffset);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int64_t row = blockIdx.x;
    const int split = blockIdx.y;

    const bool has_glb = p.glb_cache != nullptr;
    const int swa_len = min(max(p.swa_lens[row], 0), p.swa_cap);
    const int glb_len = has_glb ? min(max(p.glb_lens[row], 0), p.glb_cap) : 0;
    const int n_swa = (swa_len + kTile - 1) / kTile;
    const int n_glb = (glb_len + kTile - 1) / kTile;
    const int total = n_swa + n_glb;
    const int t0 = split * total / p.nsplit;
    const int t1 = (split + 1) * total / p.nsplit;

    const uint32_t bar_full = smem_u32(smem) + kBarOffset;
    const uint32_t bar_empty = bar_full + 16;

    // Q to shared in fragment order (FP16 for the E4M3 dims, raw BF16 for the RoPE dims 448..511).
    {
        const uint4* qsrc = reinterpret_cast<const uint4*>(p.q + row * p.q_row_stride);
        uint32_t* const sq32 = reinterpret_cast<uint32_t*>(s_q);
#pragma unroll
        for (int i = 0; i < 8 && w < 4; ++i) {
            const int idx = tid + 128 * i;  // head * 64 + dim / 8
            const int head = idx >> 6;
            const int c8 = idx & 63;
            uint4 v = __ldg(qsrc + head * (kDim / 8) + c8);
            if (c8 < 56) {
                v.x = bf16x2_to_f16x2(v.x);
                v.y = bf16x2_to_f16x2(v.y);
                v.z = bf16x2_to_f16x2(v.z);
                v.w = bf16x2_to_f16x2(v.w);
            }
            const uint32_t vv[4] = {v.x, v.y, v.z, v.w};
            const int lane_q = (head & 7) * 4 + (c8 & 3);
#pragma unroll
            for (int k = 0; k < 4; ++k)
                sq32[(((c8 >> 2) * 2 + (k >> 1)) * 32 + lane_q) * 4 + 2 * (k & 1) + (head >> 3)] = vv[k];
        }
    }

    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i)
        o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = kNegInf, m1 = kNegInf, l0 = 0.f, l1 = 0.f;

    {
        uint4* z = reinterpret_cast<uint4*>(smem);
        for (int i = tid; i < 2 * kStageBytes / 16; i += kThreads)
            z[i] = make_uint4(0u, 0u, 0u, 0u);
        if (tid == 0) {
            // full: the producer's expect_tx arrival + 32 cp.async (scale bytes) arrivals; empty: 4 consumer warps
            mbar_init(bar_full, 33);
            mbar_init(bar_full + 8, 33);
            mbar_init(bar_empty, 4);
            mbar_init(bar_empty + 8, 4);
            asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        }
        __syncthreads();
    }
    if (w == 4) {
        // ---- producer: gather the tiles into the two-stage ring. Lane l owns rows l and l + 32.
        auto fetch = [&](int tile, int r) {
            int slot = -1;
            if (tile < t1) {
                const bool is_swa = tile < n_swa;
                const int32_t* slots =
                    is_swa ? p.swa_slots + row * p.swa_slot_stride : p.glb_slots + row * p.glb_slot_stride;
                const int len = is_swa ? swa_len : glb_len;
                const int pos = (is_swa ? tile : tile - n_swa) * kTile + r;
                if (pos < len)
                    slot = __ldg(slots + pos);
            }
            return slot;
        };
        // Slots are read one tile ahead, so their global latency is off the gather's path.
        int nx0 = fetch(t0, lane), nx1 = fetch(t0, lane + 32);
        for (int tile = t0; tile < t1; ++tile) {
            const int k = tile - t0;
            const int stg = k & 1;
            const int s0 = nx0, s1 = nx1;
            nx0 = fetch(tile + 1, lane);
            nx1 = fetch(tile + 1, lane + 32);
            if (k >= 2)
                mbar_wait(bar_empty + stg * 8, ((k >> 1) + 1) & 1);
            const bool is_swa = tile < n_swa;
            const uint8_t* cache = is_swa ? p.swa_cache : p.glb_cache;
            const int64_t pstride = is_swa ? p.swa_page_stride : p.glb_page_stride;
            const uint32_t v0 = __ballot_sync(0xffffffffu, s0 >= 0);
            const uint32_t v1 = __ballot_sync(0xffffffffu, s1 >= 0);
            const uint32_t kv_s = smem_u32(smem) + stg * kStageBytes;
            const uint32_t full = bar_full + stg * 8;
            if (lane == 0) {
                s_valid[stg] = static_cast<uint64_t>(v0) | (static_cast<uint64_t>(v1) << 32);
                mbar_arrive_expect_tx(full, (__popc(v0) + __popc(v1)) * kDataRowBytes);
            }
            __syncwarp();
            // Each live row is one 576-byte bulk copy; dead rows keep the finite bytes of an
            // earlier tile (the stages are zeroed at start) and are masked by `valid`.
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int slot = h ? s1 : s0;
                const int r = lane + 32 * h;
                const uint8_t* rowp = cache + static_cast<int64_t>(slot >> 6) * pstride;
                if (slot >= 0)
                    bulk_g2s(kv_s + r * kSmemRow, rowp + (slot & 63) * kDataRowBytes, kDataRowBytes, full);
                cp_async8(kv_s + kTile * kSmemRow + r * kScaleRowBytes,
                          slot >= 0 ? rowp + kPageDataBytes + (slot & 63) * kScaleRowBytes : cache, slot >= 0 ? 8u : 0u);
            }
            asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(full) : "memory");
        }
    }
    for (int tile = t0; tile < t1 && w < 4; ++tile) {
        const int stg = (tile - t0) & 1;
        mbar_wait(bar_full + stg * 8, ((tile - t0) >> 1) & 1);
        float* const s_part = s_part0 + ((tile - t0) & 1) * (kPartBytes / 4);
        const uint8_t* const kv = smem + stg * kStageBytes;
        const uint8_t* const scl = kv + kTile * kSmemRow;

        // Scale bytes of the 16 tokens this lane's PV fragments cover (2w, 2w + 1 are the two
        // 64-dim groups of this warp's dims): token 8 n + 2 t + e at index 2 n + e.
        uint32_t scv[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const int tau = 8 * (k >> 1) + 2 * t + (k & 1);
            scv[k] = *reinterpret_cast<const uint16_t*>(scl + tau * kScaleRowBytes + 2 * w);
        }

        // ---- S[:, my 16 tokens] = Q K^T over all 512 dims. Warp w owns tokens 16 w .. 16 w + 15
        // (two n-tiles); score column (n, 2 t + e) is token 16 w + 8 n + 2 t + e.
        float sacc[2][4];
        {
            uint2 scol[2][2];
#pragma unroll
            for (int n = 0; n < 2; ++n)
#pragma unroll
                for (int e = 0; e < 2; ++e)
                    scol[n][e] = *reinterpret_cast<const uint2*>(scl + (16 * w + 8 * n + 2 * t + e) * kScaleRowBytes);
            float tmp[7][2][4];
#pragma unroll
            for (int gi = 0; gi < 7; ++gi)
#pragma unroll
                for (int n = 0; n < 2; ++n)
                    tmp[gi][n][0] = tmp[gi][n][1] = tmp[gi][n][2] = tmp[gi][n][3] = 0.f;
#pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
#pragma unroll
                for (int gi = 0; gi < 7; ++gi) {
                    const int c = 2 * gi + cc;
                    const uint4 qm0 = *reinterpret_cast<const uint4*>(s_q + ((2 * c) * 32 + lane) * 16);
                    const uint4 qm1 = *reinterpret_cast<const uint4*>(s_q + ((2 * c + 1) * 32 + lane) * 16);
#pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        const uint2 raw = *reinterpret_cast<const uint2*>(kv + (16 * w + 8 * n + g) * kSmemRow + 32 * c + 8 * t);
                        uint32_t b0, b1, b2, b3;
                        cvt_e4m3x4(raw.x, b0, b1);
                        cvt_e4m3x4(raw.y, b2, b3);
                        mma16816_f16(tmp[gi][n], qm0.x, qm0.y, qm0.z, qm0.w, b0, b1);
                        mma16816_f16(tmp[gi][n], qm1.x, qm1.y, qm1.z, qm1.w, b2, b3);
                    }
                }
            }
#pragma unroll
            for (int n = 0; n < 2; ++n)
                sacc[n][0] = sacc[n][1] = sacc[n][2] = sacc[n][3] = 0.f;
#pragma unroll
            for (int gi = 0; gi < 7; ++gi) {
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const uint32_t b0 = gi < 4 ? scol[n][0].x : scol[n][0].y;
                    const uint32_t b1 = gi < 4 ? scol[n][1].x : scol[n][1].y;
                    const float s0 = scale_f32((b0 >> (8 * (gi & 3))) & 0xffu);
                    const float s1 = scale_f32((b1 >> (8 * (gi & 3))) & 0xffu);
                    sacc[n][0] = fmaf(tmp[gi][n][0], s0, sacc[n][0]);
                    sacc[n][1] = fmaf(tmp[gi][n][1], s1, sacc[n][1]);
                    sacc[n][2] = fmaf(tmp[gi][n][2], s0, sacc[n][2]);
                    sacc[n][3] = fmaf(tmp[gi][n][3], s1, sacc[n][3]);
                }
            }
#pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
                const int c = 14 + cc;
                const uint4 qm0 = *reinterpret_cast<const uint4*>(s_q + ((2 * c) * 32 + lane) * 16);
                const uint4 qm1 = *reinterpret_cast<const uint4*>(s_q + ((2 * c + 1) * 32 + lane) * 16);
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(kv + (16 * w + 8 * n + g) * kSmemRow + 448 + 64 * cc + 16 * t);
                    mma16816(sacc[n], qm0.x, qm0.y, qm0.z, qm0.w, raw.x, raw.y);
                    mma16816(sacc[n], qm1.x, qm1.y, qm1.z, qm1.w, raw.z, raw.w);
                }
            }
        }
        {
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                *reinterpret_cast<float2*>(s_part + g * kPartStride + 16 * w + 8 * n + 2 * t) =
                    make_float2(sacc[n][0], sacc[n][1]);
                *reinterpret_cast<float2*>(s_part + (g + 8) * kPartStride + 16 * w + 8 * n + 2 * t) =
                    make_float2(sacc[n][2], sacc[n][3]);
            }
        }
        // The four consumer warps exchange scores (named barrier 1; the producer is not part of it).
        // Scores alternate between two buffers, so a warp writing tile k + 1 cannot overwrite tile k
        // before every warp has passed this barrier for tile k + 1, i.e. finished reading tile k.
        asm volatile("bar.sync 1, %0;\n" ::"n"(kConsumers) : "memory");

        // ---- read the scores of all 64 tokens, scale, mask
        float sv[8][4];
        float mx0 = kNegInf, mx1 = kNegInf;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const float2 a0 = *reinterpret_cast<const float2*>(s_part + g * kPartStride + 8 * n + 2 * t);
            const float2 a1 = *reinterpret_cast<const float2*>(s_part + (g + 8) * kPartStride + 8 * n + 2 * t);
            sv[n][0] = a0.x;
            sv[n][1] = a0.y;
            sv[n][2] = a1.x;
            sv[n][3] = a1.y;
        }
        const uint64_t vmask = s_valid[stg];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int tau = 8 * n + 2 * t + e;
                const bool ok = (vmask >> tau) & 1ull;
                sv[n][e] = ok ? sv[n][e] * p.scale_log2 : kNegInf;
                sv[n][2 + e] = ok ? sv[n][2 + e] * p.scale_log2 : kNegInf;
                mx0 = fmaxf(mx0, sv[n][e]);
                mx1 = fmaxf(mx1, sv[n][2 + e]);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float safe0 = mn0 == kNegInf ? 0.f : mn0;
        const float safe1 = mn1 == kNegInf ? 0.f : mn1;
        const float alpha0 = fast_exp2(m0 - safe0), alpha1 = fast_exp2(m1 - safe1);
        m0 = mn0;
        m1 = mn1;
        float ls0 = 0.f, ls1 = 0.f;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            sv[n][0] = fast_exp2(sv[n][0] - safe0);
            sv[n][1] = fast_exp2(sv[n][1] - safe0);
            sv[n][2] = fast_exp2(sv[n][2] - safe1);
            sv[n][3] = fast_exp2(sv[n][3] - safe1);
            ls0 += sv[n][0] + sv[n][1];
            ls1 += sv[n][2] + sv[n][3];
        }
        l0 = l0 * alpha0 + ls0;
        l1 = l1 * alpha1 + ls1;
        // Rescale O only when some row's running max moved (alpha is exactly 1 otherwise).
        if (__any_sync(0xffffffffu, alpha0 != 1.f || alpha1 != 1.f)) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                o[i][0] *= alpha0;
                o[i][1] *= alpha0;
                o[i][2] *= alpha1;
                o[i][3] *= alpha1;
            }
        }

        // ---- O[:, my dims] += P V[:, my dims]
        // Segment seg is the 64-dim scale group 2 w + seg. Output column n of n-tile (seg, i)
        // is dim 128 w + 64 seg + 8 n + i. The nope groups scale P (FP32) before the FP16
        // conversion; the RoPE dims take BF16 P.
#pragma unroll
        for (int seg = 0; seg < 2; ++seg) {
            const bool rope_seg = (w == 3) && (seg == 1);
            uint32_t pa[4][4];
            if (!rope_seg) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float sa0 = scale_f32((scv[4 * j + 0] >> (8 * seg)) & 0xffu);
                    const float sa1 = scale_f32((scv[4 * j + 1] >> (8 * seg)) & 0xffu);
                    const float sb0 = scale_f32((scv[4 * j + 2] >> (8 * seg)) & 0xffu);
                    const float sb1 = scale_f32((scv[4 * j + 3] >> (8 * seg)) & 0xffu);
                    pa[j][0] = pack_f16(sv[2 * j][0] * sa0, sv[2 * j][1] * sa1);
                    pa[j][1] = pack_f16(sv[2 * j][2] * sa0, sv[2 * j][3] * sa1);
                    pa[j][2] = pack_f16(sv[2 * j + 1][0] * sb0, sv[2 * j + 1][1] * sb1);
                    pa[j][3] = pack_f16(sv[2 * j + 1][2] * sb0, sv[2 * j + 1][3] * sb1);
                }
                const int off = 128 * w + 64 * seg + 8 * g;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int ta = 16 * j + 2 * t;
                    const uint2 ra = *reinterpret_cast<const uint2*>(kv + ta * kSmemRow + off);
                    const uint2 rb = *reinterpret_cast<const uint2*>(kv + (ta + 1) * kSmemRow + off);
                    const uint2 rc = *reinterpret_cast<const uint2*>(kv + (ta + 8) * kSmemRow + off);
                    const uint2 rd = *reinterpret_cast<const uint2*>(kv + (ta + 9) * kSmemRow + off);
                    // (A.b0, B.b0, A.b1, B.b1) and (A.b2, B.b2, A.b3, B.b3): each FP16x2 pair
                    // holds one dim of two tokens, as the B fragment wants.
                    uint32_t ab[8], cd[8];
                    cvt_e4m3x4(__byte_perm(ra.x, rb.x, 0x5140), ab[0], ab[1]);
                    cvt_e4m3x4(__byte_perm(ra.x, rb.x, 0x7362), ab[2], ab[3]);
                    cvt_e4m3x4(__byte_perm(ra.y, rb.y, 0x5140), ab[4], ab[5]);
                    cvt_e4m3x4(__byte_perm(ra.y, rb.y, 0x7362), ab[6], ab[7]);
                    cvt_e4m3x4(__byte_perm(rc.x, rd.x, 0x5140), cd[0], cd[1]);
                    cvt_e4m3x4(__byte_perm(rc.x, rd.x, 0x7362), cd[2], cd[3]);
                    cvt_e4m3x4(__byte_perm(rc.y, rd.y, 0x5140), cd[4], cd[5]);
                    cvt_e4m3x4(__byte_perm(rc.y, rd.y, 0x7362), cd[6], cd[7]);
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        mma16816_f16(o[seg * 8 + i], pa[j][0], pa[j][1], pa[j][2], pa[j][3], ab[i], cd[i]);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    pa[j][0] = pack_bf16(sv[2 * j][0], sv[2 * j][1]);
                    pa[j][1] = pack_bf16(sv[2 * j][2], sv[2 * j][3]);
                    pa[j][2] = pack_bf16(sv[2 * j + 1][0], sv[2 * j + 1][1]);
                    pa[j][3] = pack_bf16(sv[2 * j + 1][2], sv[2 * j + 1][3]);
                }
                const int off = 448 + 16 * g;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int ta = 16 * j + 2 * t;
                    const uint4 ra = *reinterpret_cast<const uint4*>(kv + ta * kSmemRow + off);
                    const uint4 rb = *reinterpret_cast<const uint4*>(kv + (ta + 1) * kSmemRow + off);
                    const uint4 rc = *reinterpret_cast<const uint4*>(kv + (ta + 8) * kSmemRow + off);
                    const uint4 rd = *reinterpret_cast<const uint4*>(kv + (ta + 9) * kSmemRow + off);
                    const uint32_t a0[4] = {ra.x, ra.y, ra.z, ra.w}, b0[4] = {rb.x, rb.y, rb.z, rb.w};
                    const uint32_t c0[4] = {rc.x, rc.y, rc.z, rc.w}, d0[4] = {rd.x, rd.y, rd.z, rd.w};
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t sel = (i & 1) ? 0x7632u : 0x5410u;
                        mma16816(o[8 + i], pa[j][0], pa[j][1], pa[j][2], pa[j][3], __byte_perm(a0[i >> 1], b0[i >> 1], sel),
                                 __byte_perm(c0[i >> 1], d0[i >> 1], sel));
                    }
                }
            }
        }
        // This warp is done with the stage; the producer may refill it.
        __syncwarp();
        if (lane == 0)
            asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar_empty + stg * 8) : "memory");
    }

    // ---- epilogue (the producer warp only joins the block barriers)
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    __syncthreads();
    float* const stage_f = reinterpret_cast<float*>(smem);
#pragma unroll
    for (int seg = 0; seg < 2 && w < 4; ++seg) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = 128 * w + 64 * seg + 16 * t + i;
            stage_f[g * kStageStride + d] = o[seg * 8 + i][0];
            stage_f[g * kStageStride + d + 8] = o[seg * 8 + i][1];
            stage_f[(g + 8) * kStageStride + d] = o[seg * 8 + i][2];
            stage_f[(g + 8) * kStageStride + d + 8] = o[seg * 8 + i][3];
        }
    }
    if (t == 0 && w == 0) {
        if (p.nsplit == 1) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int head = g + 8 * r;
                const float mm = r ? m1 : m0;
                const float ll = r ? l1 : l0;
                const float sk = p.sink ? __ldg(p.sink + head) * kLog2e : kNegInf;
                const float mt = fmaxf(mm, sk);
                float fs = 0.f;
                if (mt != kNegInf) {
                    const float f = fast_exp2(mm - mt);
                    fs = f / (ll * f + fast_exp2(sk - mt));
                }
                s_fin[head] = fs;
            }
        }
    }
    if (p.nsplit > 1 && t == 0 && w == 0) {
        float2* ml = p.part_ml + (row * p.nsplit + split) * kHeads;
        ml[g] = make_float2(m0, l0);
        ml[g + 8] = make_float2(m1, l1);
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < 8 && w < 4; ++c) {
        const int idx = tid + 128 * c;
        const int head = idx >> 6;
        const int d8 = (idx & 63) * 8;
        const float4 v0 = *reinterpret_cast<const float4*>(stage_f + head * kStageStride + d8);
        const float4 v1 = *reinterpret_cast<const float4*>(stage_f + head * kStageStride + d8 + 4);
        if (p.nsplit == 1) {
            const float fs = s_fin[head];
            uint4 packed;
            packed.x = pack_bf16(v0.x * fs, v0.y * fs);
            packed.y = pack_bf16(v0.z * fs, v0.w * fs);
            packed.z = pack_bf16(v1.x * fs, v1.y * fs);
            packed.w = pack_bf16(v1.z * fs, v1.w * fs);
            *reinterpret_cast<uint4*>(p.out + (row * kHeads + head) * kDim + d8) = packed;
        } else {
            float* dst = p.part_o + ((row * p.nsplit + split) * kHeads + head) * kDim + d8;
            *reinterpret_cast<float4*>(dst) = v0;
            *reinterpret_cast<float4*>(dst + 4) = v1;
        }
    }
#endif
}

// Merge the splits of one (row, head): grid (rows, heads), 128 threads of 4 dims.
template <int kHeads>
__global__ void __launch_bounds__(128) sm90_sparse_mla_combine_impl(const sparse_mla::Params p) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900))
    using namespace sparse_mla;
    constexpr float kNegInf = -__builtin_huge_valf();
    constexpr float kLog2e = 1.4426950408889634f;
    const int64_t row = blockIdx.x;
    const int head = blockIdx.y;
    const int d = threadIdx.x * 4;
    const float2* ml = p.part_ml + row * p.nsplit * kHeads + head;
    float mmax = kNegInf;
    for (int s = 0; s < p.nsplit; ++s)
        mmax = fmaxf(mmax, ml[s * kHeads].x);
    float lsum = 0.f;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    if (mmax != kNegInf) {
        for (int s = 0; s < p.nsplit; ++s) {
            const float2 v = ml[s * kHeads];
            if (v.x == kNegInf)
                continue;
            const float f = fast_exp2(v.x - mmax);
            lsum += v.y * f;
            const float4 u = *reinterpret_cast<const float4*>(p.part_o + ((row * p.nsplit + s) * kHeads + head) * kDim + d);
            acc.x += u.x * f;
            acc.y += u.y * f;
            acc.z += u.z * f;
            acc.w += u.w * f;
        }
    }
    const float sk = p.sink ? __ldg(p.sink + head) * kLog2e : kNegInf;
    const float mt = fmaxf(mmax, sk);
    float fs = 0.f;
    if (mt != kNegInf) {
        const float f = fast_exp2(mmax - mt);
        fs = f / (lsum * f + fast_exp2(sk - mt));
    }
    uint2 packed;
    packed.x = pack_bf16(acc.x * fs, acc.y * fs);
    packed.y = pack_bf16(acc.z * fs, acc.w * fs);
    *reinterpret_cast<uint2*>(p.out + (row * kHeads + head) * kDim + d) = packed;
#endif
}

}  // namespace deep_gemm
