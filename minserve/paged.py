"""M1: the paged KV cache's tensors, and attention that reads through block tables.

Physical layout per layer: k_cache[layer] has shape [num_blocks, block_size, Hkv, D]. Viewed flat it
is [num_blocks * block_size] "slots"; slot s = block * block_size + offset. For a token of some
sequence at position p:

    block  = block_table[p // block_size]
    offset = p % block_size
    slot   = block * block_size + offset

Writing the new tokens is one scatter into those slots (the "slot mapping"). Reading a sequence's
context is a gather of its slots in position order. vLLM's PagedAttention kernel does the gather
inside the attention kernel so the context is never copied; here we copy it with indexing because
it is easy to read and check. That copy is the main reason this backend is slow on a GPU.
"""

from dataclasses import dataclass

import torch

from .attention import attention_ref, attention_sdpa

BACKENDS = ("ref", "sdpa", "triton")


@dataclass
class SeqSlice:
    """Where one sequence's tokens sit inside the flattened batch."""

    q_start: int  # first row of this sequence in the batch's [T, ...] tensors
    q_end: int
    context_slots: torch.Tensor  # slots of positions 0 .. context_len-1, in order


class PagedKVCache:
    def __init__(self, num_layers, num_blocks, block_size, num_kv_heads, head_dim, dtype, device="cpu", attn_backend="ref"):
        """attn_backend: "ref" (gather + plain PyTorch, the test oracle), "sdpa" (gather + PyTorch's fused
        attention), "triton" (kernels/paged_attention.py, reads blocks in place, no gather)."""
        assert attn_backend in BACKENDS, attn_backend
        self.attn_backend = attn_backend
        shape = (num_layers, num_blocks * block_size, num_kv_heads, head_dim)  # stored flat by slot
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.block_size = block_size
        self.device = device

    @staticmethod
    def bytes_per_block(num_layers, block_size, num_kv_heads, head_dim, dtype) -> int:
        """2 (K and V) x layers x tokens x kv heads x head_dim x bytes. For Qwen2.5-1.5B in fp16 with
        16-token blocks: 2*28*16*2*128*2 = 458,752 bytes, about 28 KB per token."""
        return 2 * num_layers * block_size * num_kv_heads * head_dim * torch.finfo(dtype).bits // 8

    def slots_for(self, block_table: list[int], start: int, end: int) -> torch.Tensor:
        pos = torch.arange(start, end, device=self.device)
        blocks = torch.tensor(block_table, device=self.device)[pos // self.block_size]
        return blocks * self.block_size + pos % self.block_size

    def begin_forward(self, batch: list[tuple[list[int], int, int]], positions: torch.Tensor) -> None:
        """batch: per sequence (block_table, num_computed, total_len), in the same order as the
        tokens were concatenated. The sequence computes positions num_computed .. total_len-1."""
        self.positions = positions
        self.slices: list[SeqSlice] = []
        write_slots = []
        row = 0
        for block_table, start, end in batch:
            n = end - start
            write_slots.append(self.slots_for(block_table, start, end))
            self.slices.append(SeqSlice(row, row + n, self.slots_for(block_table, 0, end)))
            row += n
        self.slot_mapping = torch.cat(write_slots)  # [T]: where each new token's K/V goes
        if self.attn_backend == "triton":
            # The kernel needs the block tables as one padded int32 tensor, plus, per token, which
            # sequence it belongs to. Built once per step, shared by all layers.
            width = max(len(bt) for bt, _, _ in batch)
            tables = torch.zeros(len(batch), width, dtype=torch.int32)
            for i, (bt, _, _) in enumerate(batch):
                tables[i, : len(bt)] = torch.tensor(bt, dtype=torch.int32)
            self.block_tables = tables.to(self.device)
            self.seq_idx = torch.repeat_interleave(
                torch.arange(len(batch)), torch.tensor([end - start for _, start, end in batch])
            ).to(device=self.device, dtype=torch.int32)
            self.q_pos = positions.to(torch.int32)

    def attend(self, layer: int, q, k, v):
        # 1. write all new tokens of all sequences in one scatter
        self.k[layer].index_copy_(0, self.slot_mapping, k)
        self.v[layer].index_copy_(0, self.slot_mapping, v)
        if self.attn_backend == "triton":
            from .kernels.paged_attention import paged_attention

            return paged_attention(q, self.k[layer], self.v[layer], self.block_tables, self.seq_idx,
                                   self.q_pos, self.block_size)
        # 2. each sequence attends over its own context only. Sequences never see each other's
        #    tokens, which is why batching different requests together is safe.
        attn = attention_sdpa if self.attn_backend == "sdpa" else attention_ref
        out = torch.empty_like(q)
        for s in self.slices:
            ctx_k = self.k[layer, s.context_slots]  # gather through the block table
            ctx_v = self.v[layer, s.context_slots]
            out[s.q_start : s.q_end] = attn(q[s.q_start : s.q_end], ctx_k, ctx_v, self.positions[s.q_start : s.q_end])
        return out

    def end_forward(self) -> None:
        self.slices, self.slot_mapping, self.positions = [], None, None
