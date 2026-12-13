"""Reference attention math, in plain PyTorch.

Every cache implementation ends up calling `attention_ref` once per sequence. It is written for
clarity, not speed: on a GPU you would replace it with FlashAttention or a Triton kernel (see
DESIGN.md, "Attention backends"). The tests use it as the ground truth.
"""

import math

import torch


def attention_ref(
    q: torch.Tensor,  # [Tq, H, D]   queries for the new tokens of ONE sequence
    k: torch.Tensor,  # [S, Hkv, D]  every key this sequence has, including the new ones
    v: torch.Tensor,  # [S, Hkv, D]
    q_positions: torch.Tensor,  # [Tq] absolute positions of the queries
) -> torch.Tensor:  # [Tq, H, D]
    H, Hkv = q.shape[1], k.shape[1]
    # Grouped-query attention: H/Hkv query heads share one k/v head. This is why the KV cache is
    # H/Hkv times smaller than the query activations (6x for Qwen2.5-1.5B: 12 heads, 2 kv heads).
    # Here we simply copy each kv head for its group; a real kernel indexes instead of copying.
    if Hkv != H:
        k = k.repeat_interleave(H // Hkv, dim=1)
        v = v.repeat_interleave(H // Hkv, dim=1)

    # [H, Tq, D] @ [H, D, S] -> [H, Tq, S]
    scores = torch.einsum("thd,shd->hts", q.float(), k.float()) / math.sqrt(q.shape[-1])

    # Causal mask by position, not by index: key at position p is visible to a query at position
    # t iff p <= t. Keys are stored in position order 0..S-1, so key index == key position.
    k_positions = torch.arange(k.shape[0], device=q.device)
    mask = k_positions[None, :] > q_positions[:, None]  # [Tq, S] True = hide
    scores = scores.masked_fill(mask[None], float("-inf"))

    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("hts,shd->thd", probs, v.float())
    return out.to(q.dtype)


def attention_sdpa(q, k, v, q_positions):
    """Same contract as attention_ref, using PyTorch's fused scaled_dot_product_attention, which
    picks an efficient kernel for the hardware (memory-efficient or math on sm_120). Still one call
    per sequence after a gather, so it removes the slow math but not the Python loop or the copy."""
    import torch.nn.functional as F

    Tq, S = q.shape[0], k.shape[0]
    if Tq == 1:
        mask = None  # one query at the newest position sees the whole context
    else:
        mask = torch.arange(S, device=q.device)[None, :] <= q_positions[:, None]  # True = may attend
    out = F.scaled_dot_product_attention(
        q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1),  # [heads, tokens, D]
        attn_mask=mask, enable_gqa=k.shape[1] != q.shape[1],
    )
    return out.transpose(0, 1)
