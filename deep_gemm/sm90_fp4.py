"""Host helpers of the SM90 FP8 x FP4 grouped GEMM (`sm90_m_grouped_fp8_fp4_gemm_{contiguous,masked}`).

The kernel keeps the weights packed in FP4 (E2M1) and reads them in a tile layout, so the checkpoint tensors go through
`sm90_pack_fp4_weights` once at load time. The layout is documented in `impls/sm90_fp8_fp4_gemm.cuh`.
"""
import torch

SM90_FP4_BLOCK_N = 128
SM90_FP4_BLOCK_K = 128
SM90_FP4_SCALE_GROUP = 32

# Magnitudes of the E2M1 codes 0..7 (bit 3 is the sign)
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _unpack_nibbles(w: torch.Tensor) -> torch.Tensor:
    """`[..., K / 2]` bytes -> `[..., K]` codes; the low nibble holds the even element."""
    w = w.view(torch.uint8)
    return torch.stack((w & 0xF, w >> 4), dim=-1).flatten(-2)


def sm90_pack_fp4_weights(w: torch.Tensor, w_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rewrite checkpoint-order MXFP4 expert weights into the SM90 kernel's tile layout.

    Args:
        w: `[G, N, K / 2]` packed E2M1 bytes (low nibble = even `k`), `N % 128 == 0`, `K % 64 == 0`.
        w_scale: `[G, N, K / 32]` UE8M0 bytes (`2^(e - 127)` per 32 consecutive `k`).

    Returns:
        `(w_tiles, scale_tiles)`: `w_tiles` has the shape of `w` (uint8, same byte count) and `scale_tiles` is
        `[G, N / 128, ceil(K / 128), 128, 4]` uint8 (zero padded in the K tail).
    """
    num_groups, n, half_k = w.shape
    k = half_k * 2
    assert n % SM90_FP4_BLOCK_N == 0 and k % 64 == 0, f"unsupported weight shape {tuple(w.shape)}"
    assert w_scale.shape == (num_groups, n, k // SM90_FP4_SCALE_GROUP)
    nb, kb = n // SM90_FP4_BLOCK_N, -(-k // SM90_FP4_BLOCK_K)
    nibbles = _unpack_nibbles(w).view(num_groups, nb, SM90_FP4_BLOCK_N, k)

    chunks = []
    for block in range(kb):
        steps = min(4, (k - block * SM90_FP4_BLOCK_K) // 32)
        x = nibbles[..., block * SM90_FP4_BLOCK_K : block * SM90_FP4_BLOCK_K + steps * 32]
        # [.., rows, step j, half (lo/hi 16), lane q, byte b]
        x = x.reshape(num_groups, nb, SM90_FP4_BLOCK_N, steps, 2, 4, 4)
        # byte b of word (row, q, j): low nibble from the first half, high nibble from the second
        word = x[..., 0, :, :] | (x[..., 1, :, :] << 4)  # [G, nb, rows, j, q, b]
        word = word.permute(0, 1, 2, 4, 3, 5).contiguous()  # [G, nb, rows, q, j, b]
        chunks.append(word.reshape(num_groups, nb, -1))
    w_tiles = torch.cat(chunks, dim=-1).contiguous().view(num_groups, n, half_k)

    scale = w_scale.view(torch.uint8).view(num_groups, nb, SM90_FP4_BLOCK_N, k // SM90_FP4_SCALE_GROUP)
    padded = torch.zeros(num_groups, nb, SM90_FP4_BLOCK_N, kb * 4, dtype=torch.uint8, device=w.device)
    padded[..., : k // SM90_FP4_SCALE_GROUP] = scale
    scale_tiles = padded.view(num_groups, nb, SM90_FP4_BLOCK_N, kb, 4).permute(0, 1, 3, 2, 4).contiguous()
    return w_tiles, scale_tiles


def sm90_dequantize_fp4_weights(w: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    """Float32 `[G, N, K]` weights of checkpoint-order MXFP4 tensors (the numerical reference of the kernel)."""
    values = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=w.device)
    codes = _unpack_nibbles(w).long()
    magnitude = values[codes & 7]
    signed = torch.where((codes & 8) != 0, -magnitude, magnitude)
    scale = torch.exp2(w_scale.view(torch.uint8).float() - 127.0).repeat_interleave(SM90_FP4_SCALE_GROUP, dim=-1)
    return signed * scale


def sm90_per_token_cast_to_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[M, K]` rows to E4M3 with one fp32 scale per row (the activation contract of the SM90 kernel)."""
    amax = x.float().abs().amax(dim=-1).clamp(min=1e-4)
    scale = amax / 448.0
    return (x.float() / scale[:, None]).to(torch.float8_e4m3fn), scale
