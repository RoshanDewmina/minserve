"""KV caches. The model calls `cache.attend(layer, q, k, v)` and does not know which one it has.

M0: ContiguousKVCache, one sequence, one big preallocated tensor.
M1: PagedKVCache (paged.py), many sequences sharing a pool of fixed-size blocks.

Why cache at all? Token t's key and value never change once computed (causal attention: later
tokens cannot affect earlier ones). Without a cache, generating n tokens recomputes k/v for the
whole prefix every step: O(n^2) work in the projections. With a cache each step computes k/v for
one new token and reads the rest from memory: O(n) compute, but now decode is limited by how fast
we can *read* the cache and the weights. That memory-bound decode is the fact the rest of this
project is built around.
"""

import torch

from .attention import attention_ref


class ContiguousKVCache:
    """Cache for a single sequence, preallocated to max_len.

    This is what HF's static cache and early serving systems do. Its problem shows up once you
    serve many requests: you must reserve max_len slots per request up front, because you do not
    know how long the answer will be. A request that stops after 20 tokens wastes the rest. vLLM's
    paper measured 60-80% of KV memory wasted this way in older systems. M1 fixes it.
    """

    def __init__(self, num_layers, num_kv_heads, head_dim, max_len, dtype, device="cpu"):
        shape = (num_layers, max_len, num_kv_heads, head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.max_len = max_len
        self.length = 0  # tokens committed to the cache by earlier forward passes
        self._positions = None

    def begin_forward(self, positions: torch.Tensor) -> None:
        """Called once per model forward, before any layer runs."""
        if positions[0].item() != self.length:
            raise ValueError("new tokens must continue exactly where the cache ends")
        if self.length + len(positions) > self.max_len:
            raise RuntimeError("sequence longer than the preallocated cache")
        self._positions = positions

    def attend(self, layer: int, q, k, v):
        start, T = self.length, q.shape[0]
        # 1. write: the new tokens' k/v go into their slots
        self.k[layer, start : start + T] = k
        self.v[layer, start : start + T] = v
        # 2. read: attend over the full prefix, old tokens plus the ones just written
        return attention_ref(q, self.k[layer, : start + T], self.v[layer, : start + T], self._positions)

    def end_forward(self) -> None:
        # Commit only after every layer has written, so all layers agree on the length.
        self.length += len(self._positions)
        self._positions = None
