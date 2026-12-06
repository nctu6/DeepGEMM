"""Microbenchmark of the SM90 FP8 x FP4 grouped GEMM at the DeepSeek-V4.1-Flash TP=4 expert shapes."""
import sys

import torch

import deep_gemm


def timeit(fn, iters=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters * 1e-3


def bench(n, k, num_groups, per_expert, block_m, masked=False):
    w = torch.randint(0, 256, (num_groups, n, k // 2), dtype=torch.uint8, device="cuda")
    ws = torch.randint(118, 130, (num_groups, n, k // 32), dtype=torch.uint8, device="cuda")
    w_tiles, sf_tiles = deep_gemm.sm90_pack_fp4_weights(w, ws)
    padded = -(-per_expert // block_m) * block_m
    rows = padded * num_groups
    x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
    a_q, sfa = deep_gemm.sm90_per_token_cast_to_fp8(x)
    d = torch.empty(rows, n, dtype=torch.bfloat16, device="cuda")
    if masked:
        a3, s3, d3 = a_q.view(num_groups, padded, k), sfa.view(num_groups, padded), d.view(num_groups, padded, n)
        masked_m = torch.full((num_groups,), per_expert, dtype=torch.int32, device="cuda")
        fn = lambda: deep_gemm.sm90_m_grouped_fp8_fp4_gemm_masked(a3, s3, w_tiles, sf_tiles, d3, masked_m, n, k, block_m)
    else:
        layout = torch.full((rows,), -1, dtype=torch.int32, device="cuda")
        layout.view(num_groups, padded)[:, :per_expert] = torch.arange(num_groups, dtype=torch.int32, device="cuda")[:, None]
        # Padding rows of a block belong to the block's group (only the first row of a block is read)
        layout.view(num_groups, padded)[:] = torch.arange(num_groups, dtype=torch.int32, device="cuda")[:, None]
        fn = lambda: deep_gemm.sm90_m_grouped_fp8_fp4_gemm_contiguous(a_q, sfa, w_tiles, sf_tiles, d, layout, num_groups, n, k, block_m)
    t = timeit(fn)
    flops = 2.0 * num_groups * per_expert * n * k
    weight_bytes = num_groups * n * k / 2
    return t, flops / t / 1e12, weight_bytes / t / 1e9


def main():
    num_groups = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    block_ms = [int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else [16, 32, 64, 128]
    counts = [int(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else [1, 4, 16, 64, 192, 512, 1024, 2048]
    for n, k, name in ((1152, 5120, "gemm1"), (5120, 576, "gemm2")):
        for per_expert in counts:
            row = []
            for block_m in block_ms:
                if block_m > max(16, 2 * per_expert) and block_m != block_ms[0]:
                    continue
                t, tflops, gbs = bench(n, k, num_groups, per_expert, block_m)
                row.append(f"bm{block_m}: {t * 1e6:8.1f}us {tflops:6.0f}TF {gbs:6.0f}GB/s")
            print(f"{name} groups={num_groups} m/expert={per_expert:5d} | " + " | ".join(row), flush=True)


if __name__ == "__main__":
    main()
