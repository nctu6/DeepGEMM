"""SM90 paged MQA logits schedule: batch sizes share power-of-two kernels and still schedule every row.

The schedule kernel takes its batch bound as a template argument. Callers whose batch varies per call (prefill that
batches requests, eager decode) must not compile a kernel per multiple of 32. Each case runs in a fresh JIT cache
directory, so the number of compiled `sm90_paged_mqa_logits_metadata` kernels is exactly what the calls produced.
The paged logits computed from those schedules are checked against a dequantized reference for batches that are not
powers of two.
"""
import os
import subprocess
import sys
import tempfile

import torch

CHILD = r'''
import sys
import torch
import deep_gemm
for batch in range(65, 129):
    lengths = torch.full((batch, 1), 300, dtype=torch.int32, device='cuda')
    deep_gemm.get_paged_mqa_logits_metadata(lengths, 64, deep_gemm.get_num_sms())
torch.cuda.synchronize()
'''


def compiled_schedule_kernels(cache_dir):
    names = []
    for root, dirs, _ in os.walk(cache_dir):
        names += [d for d in dirs if d.startswith('sm90_paged_mqa_logits_metadata')]
    return names


def test_batches_share_one_schedule_kernel_per_power_of_two():
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as cache_dir:
        env = dict(os.environ, DG_JIT_CACHE_DIR=cache_dir)
        subprocess.run([sys.executable, '-c', CHILD], env=env, check=True)
        # Batches 65..128 all round up to 128 (multiples of 32 would compile 96 and 128)
        assert len(compiled_schedule_kernels(cache_dir)) == 1, compiled_schedule_kernels(cache_dir)
    print('Paged schedule batch buckets OK')


def test_logits_of_non_power_of_two_batches():
    import deep_gemm
    from deep_gemm.testing import calc_diff
    from test_attention import kv_cache_cast_to_fp8, quantize_mqa_q, ref_paged_mqa_logits, to_mqa_weights
    torch.manual_seed(0)
    num_heads, head_dim, block_kv, max_blocks = 32, 128, 64, 8
    for batch in (33, 100, 257):
        num_blocks = batch * max_blocks
        q = torch.randn((batch, 1, num_heads, head_dim), device='cuda', dtype=torch.bfloat16)
        weights = to_mqa_weights(torch.randn((batch, num_heads), device='cuda', dtype=torch.float32))
        context_lens = torch.randint(1, max_blocks * block_kv + 1, (batch, 1), device='cuda', dtype=torch.int)
        block_table = torch.randperm(num_blocks, device='cuda', dtype=torch.int).view(batch, max_blocks)
        kv_cache = torch.randn((num_blocks, block_kv, 1, head_dim), device='cuda', dtype=torch.bfloat16)
        q_in, q_simulated = quantize_mqa_q(q, 'fp8')
        kv_in, kv_simulated = kv_cache_cast_to_fp8(kv_cache)
        max_len = max_blocks * block_kv
        ref = ref_paged_mqa_logits(q_simulated, kv_simulated, weights.float(), context_lens, block_table, max_len)
        schedule = deep_gemm.get_paged_mqa_logits_metadata(context_lens, block_kv, deep_gemm.get_num_sms())
        logits = deep_gemm.fp8_fp4_paged_mqa_logits(q_in, kv_in, weights, context_lens, block_table, schedule,
                                                    max_len, clean_logits=True).float()
        valid = torch.arange(max_len, device='cuda')[None, :] < context_lens
        assert torch.isneginf(logits[~valid]).all(), batch
        diff = calc_diff(logits[valid], ref[valid])
        assert diff < 1e-3, (batch, diff)
    print('Paged logits of non-power-of-two batches OK')


if __name__ == '__main__':
    if torch.cuda.get_device_capability()[0] != 9:
        print('Skipped: SM90 only')
        sys.exit(0)
    test_batches_share_one_schedule_kernel_per_power_of_two()
    test_logits_of_non_power_of_two_batches()
