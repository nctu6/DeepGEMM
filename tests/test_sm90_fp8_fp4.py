import random
import sys

import torch

import deep_gemm
from deep_gemm.testing import bench_kineto, calc_diff, get_arch_major


def make_weights(num_groups: int, n: int, k: int, exp_lo: int = 116, exp_hi: int = 132):
    w = torch.randint(0, 256, (num_groups, n, k // 2), dtype=torch.uint8, device="cuda")
    scale = torch.randint(exp_lo, exp_hi + 1, (num_groups, n, k // 32), dtype=torch.uint8, device="cuda")
    return w, scale


def build_contiguous(counts: list[int], k: int, block_m: int):
    """Rows of every group padded to a multiple of `block_m`; returns activations, layout and the real row mask."""
    rows, layout, real = 0, [], []
    for g, count in enumerate(counts):
        padded = -(-count // block_m) * block_m
        layout += [g] * padded
        real += [True] * count + [False] * (padded - count)
        rows += padded
    layout_t = torch.tensor(layout, dtype=torch.int32, device="cuda")
    x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
    return x, layout_t, torch.tensor(real, device="cuda")


def reference(a_q, sfa, w_deq, layout):
    out = torch.zeros(a_q.shape[0], w_deq.shape[1], dtype=torch.float32, device="cuda")
    a = a_q.float() * sfa[:, None]
    for g in range(w_deq.shape[0]):
        rows = (layout == g).nonzero().flatten()
        if rows.numel():
            out[rows] = a[rows] @ w_deq[g].T
    return out


def test_contiguous(counts, n, k, block_m, seed=0):
    torch.manual_seed(seed)
    num_groups = len(counts)
    w, w_scale = make_weights(num_groups, n, k)
    w_tiles, sf_tiles = deep_gemm.sm90_pack_fp4_weights(w, w_scale)
    w_deq = deep_gemm.sm90_dequantize_fp4_weights(w, w_scale)
    x, layout, real = build_contiguous(counts, k, block_m)
    a_q, sfa = deep_gemm.sm90_per_token_cast_to_fp8(x)
    d = torch.zeros(x.shape[0], n, dtype=torch.bfloat16, device="cuda")
    deep_gemm.sm90_m_grouped_fp8_fp4_gemm_contiguous(a_q, sfa, w_tiles, sf_tiles, d, layout, num_groups, n, k, block_m)
    ref = reference(a_q, sfa, w_deq, layout)
    diff = calc_diff(d[real].float(), ref[real])
    assert diff < 2e-5, f"contiguous {counts=} {n=} {k=} {block_m=} diff={diff:.3e}"
    # Relative error per element against the row scale of the reference, tighter than `calc_diff` on outliers
    err = (d[real].float() - ref[real]).abs().max() / ref[real].abs().max()
    assert err < 8e-3, f"contiguous {counts=} {n=} {k=} {block_m=} max rel err={err:.3e}"
    return diff


def test_masked(counts, max_m, n, k, block_m, seed=0):
    torch.manual_seed(seed)
    num_groups = len(counts)
    w, w_scale = make_weights(num_groups, n, k)
    w_tiles, sf_tiles = deep_gemm.sm90_pack_fp4_weights(w, w_scale)
    w_deq = deep_gemm.sm90_dequantize_fp4_weights(w, w_scale)
    x = torch.randn(num_groups, max_m, k, device="cuda", dtype=torch.bfloat16)
    a_q, sfa = deep_gemm.sm90_per_token_cast_to_fp8(x.view(-1, k))
    a_q, sfa = a_q.view(num_groups, max_m, k), sfa.view(num_groups, max_m)
    d = torch.zeros(num_groups, max_m, n, dtype=torch.bfloat16, device="cuda")
    masked_m = torch.tensor(counts, dtype=torch.int32, device="cuda")
    deep_gemm.sm90_m_grouped_fp8_fp4_gemm_masked(a_q, sfa, w_tiles, sf_tiles, d, masked_m, n, k, block_m)
    for g, count in enumerate(counts):
        if count == 0:
            continue
        ref = (a_q[g, :count].float() * sfa[g, :count, None]) @ w_deq[g].T
        diff = calc_diff(d[g, :count].float(), ref)
        assert diff < 2e-5, f"masked {counts=} {n=} {k=} {block_m=} group {g} diff={diff:.3e}"


def test_tiles_agree(n: int = 1152, k: int = 5120):
    """Wide tiles (TMA epilogue) run the same arithmetic as small ones: identical bf16 outputs for every block_m."""
    torch.manual_seed(2)
    counts = [130, 7, 0, 64, 255]
    w, w_scale = make_weights(len(counts), n, k)
    w_tiles, sf_tiles = deep_gemm.sm90_pack_fp4_weights(w, w_scale)
    outputs = []
    for block_m in (8, 32, 64, 128):
        x, layout, real = build_contiguous(counts, k, 128)  # one row layout for all, padded for the widest tile
        if block_m == 8:
            x_ref, layout_ref, real_ref = x, layout, real
        a_q, sfa = deep_gemm.sm90_per_token_cast_to_fp8(x_ref)
        d = torch.zeros(x_ref.shape[0], n, dtype=torch.bfloat16, device="cuda")
        deep_gemm.sm90_m_grouped_fp8_fp4_gemm_contiguous(a_q, sfa, w_tiles, sf_tiles, d, layout_ref, len(counts), n, k, block_m)
        outputs.append(d[real_ref])
    for block_m, out in zip((32, 64, 128), outputs[1:]):
        assert torch.equal(out, outputs[0]), f"block_m={block_m} differs from block_m=8"
    print("tiles agree: ok")


def main():
    assert get_arch_major() == 9, "SM90 only"
    test_tiles_agree()
    shapes = [(1152, 5120), (5120, 576), (256, 128), (128, 192), (384, 64)]
    for n, k in shapes:
        for block_m in (8, 32, 64, 128):
            counts = [0, 1, block_m - 1 if block_m > 1 else 1, block_m, 3 * block_m + 5, 0, 17, 2 * block_m]
            diff = test_contiguous(counts, n, k, block_m)
            print(f"contiguous n={n} k={k} block_m={block_m}: diff={diff:.2e}")
            test_masked(counts, 4 * block_m, n, k, block_m)
            print(f"masked     n={n} k={k} block_m={block_m}: ok")
    # Real DeepSeek-V4.1-Flash TP=4 shapes at larger group counts
    for count in (1, 40, 200, 700):
        counts = [count] * 16
        test_contiguous(counts, 1152, 5120, 64)
        test_contiguous(counts, 5120, 576, 64)
    print("all passed")


if __name__ == "__main__":
    main()
