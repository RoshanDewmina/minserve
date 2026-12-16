"""M4: CUDA graph capture and replay for fixed-shape decode steps.

Why CUDA graphs? In decode, a 28-layer model launches hundreds of small CUDA kernels per token step
(norms, projections, RoPE, KV scatter, paged attention, MLP, lm_head). At small-to-medium batch
sizes, Python and CUDA driver launch overhead can rival or exceed GPU compute time. Capturing the
entire decode forward pass at fixed padded batch sizes turns ~300 host launches into 1 graph replay.

Padded dummy rows write their K/V to `cache.scratch_slot` (on dedicated `cache.scratch_block`) and
have `context_lens == 0`, so they never corrupt any real sequence's KV cache and execute zero
attention iterations.
"""

from __future__ import annotations

import torch

from .model import CausalLM
from .paged import PagedKVCache
from .sequence import Sequence

DEFAULT_GRAPH_BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64, 128)


def resolve_graph_batch_sizes(
    max_num_seqs: int,
    batch_sizes: list[int] | tuple[int, ...] | None = None,
) -> list[int]:
    """Return sorted unique capture batch sizes capped at max_num_seqs."""
    if max_num_seqs < 1:
        return []
    if batch_sizes is None:
        sizes = [s for s in DEFAULT_GRAPH_BATCH_SIZES if s <= max_num_seqs]
        if max_num_seqs not in sizes:
            sizes.append(max_num_seqs)
    else:
        sizes = sorted({int(s) for s in batch_sizes if 1 <= int(s) <= max_num_seqs})
    return sorted(sizes)


def pick_padded_batch_size(batch_size: int, capture_sizes: list[int]) -> int | None:
    """Smallest captured batch size >= batch_size, or None if batch_size exceeds all buckets."""
    for size in capture_sizes:
        if size >= batch_size:
            return size
    return None


def build_padded_decode_inputs(
    seqs: list[Sequence],
    padded_batch_size: int,
    block_size: int,
    scratch_block: int,
    scratch_slot: int,
    max_blocks: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Pack a decode-only batch into fixed-shape padded CPU tensors.

    Real rows 0..B-1 get their actual token, position, physical slot, block table and context_len.
    Dummy rows B..G-1 get token=0, position=0, slot=scratch_slot, block_table=[scratch_block, ...],
    and context_len=0 so they never read or overwrite any real sequence's KV blocks.

    Returns (input_ids [G], positions [G], slot_mapping [G], block_tables [G, width],
    context_lens [G], cur_width).
    """
    B = len(seqs)
    G = padded_batch_size
    if not (1 <= B <= G):
        raise ValueError(f"need 1 <= batch_size ({B}) <= padded_batch_size ({G})")

    cur_width = max(len(seq.block_table) for seq in seqs)
    width = cur_width if max_blocks is None else max_blocks
    if cur_width > width:
        raise ValueError(f"sequence needs {cur_width} blocks > max_blocks ({width})")

    input_ids = torch.zeros(G, dtype=torch.long)
    positions = torch.zeros(G, dtype=torch.long)
    slot_mapping = torch.full((G,), scratch_slot, dtype=torch.long)
    context_lens = torch.zeros(G, dtype=torch.int32)
    block_tables = torch.full((G, width), scratch_block, dtype=torch.int32)

    for i, seq in enumerate(seqs):
        if len(seq) - seq.num_computed != 1:
            raise ValueError("build_padded_decode_inputs requires decode-only sequences (1 new token each)")
        pos = seq.num_computed
        bt = seq.block_table
        input_ids[i] = seq.tokens[pos]
        positions[i] = pos
        slot_mapping[i] = bt[pos // block_size] * block_size + (pos % block_size)
        context_lens[i] = pos + 1
        block_tables[i, : len(bt)] = torch.tensor(bt, dtype=torch.int32)

    return input_ids, positions, slot_mapping, block_tables, context_lens, cur_width


class CUDAGraphRunner:
    """Captures and replays CUDA graphs for decode-only steps across fixed padded batch sizes.

    Uses a single shared set of static GPU I/O tensors (sliced to `[:G]`) and a single CUDA graph
    memory pool so capturing multiple batch sizes adds minimal VRAM overhead.
    """

    def __init__(
        self,
        model: CausalLM,
        cache: PagedKVCache,
        max_num_seqs: int,
        batch_sizes: list[int] | tuple[int, ...] | None = None,
        max_blocks_per_seq: int | None = None,
    ):
        self.model = model
        self.cache = cache
        self.device = model.lm_head.weight.device
        if self.device.type != "cuda":
            raise RuntimeError("CUDAGraphRunner requires a CUDA device")
        self.capture_sizes = resolve_graph_batch_sizes(max_num_seqs, batch_sizes)
        if not self.capture_sizes:
            raise ValueError("capture_sizes must be non-empty")

        self.max_batch_size = max(self.capture_sizes)
        self.max_blocks = min(cache.num_blocks, 2048) if max_blocks_per_seq is None else max_blocks_per_seq

        self._input_ids = torch.zeros(self.max_batch_size, dtype=torch.long, device=self.device)
        self._positions = torch.zeros(self.max_batch_size, dtype=torch.long, device=self.device)
        self._slot_mapping = torch.full((self.max_batch_size,), cache.scratch_slot, dtype=torch.long, device=self.device)
        self._context_lens = torch.zeros(self.max_batch_size, dtype=torch.int32, device=self.device)
        self._block_tables = torch.full(
            (self.max_batch_size, self.max_blocks), cache.scratch_block, dtype=torch.int32, device=self.device
        )
        self._logits = torch.empty((self.max_batch_size, model.cfg.vocab_size), dtype=torch.float32, device=self.device)

        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.graph_pool = torch.cuda.graphs.graph_pool_handle()

    def can_run(self, seqs: list[Sequence]) -> int | None:
        if not seqs:
            return None
        G = pick_padded_batch_size(len(seqs), self.capture_sizes)
        if G is None:
            return None
        if max(len(s.block_table) for s in seqs) > self.max_blocks:
            return None
        return G

    def _run_forward(self, G: int) -> torch.Tensor:
        self.cache.begin_decode(
            self._slot_mapping[:G],
            self._block_tables[:G],
            self._context_lens[:G],
        )
        hidden = self.model(self._input_ids[:G], self._positions[:G], self.cache)
        self.cache.end_forward()
        return self.model.compute_logits(hidden)

    def _capture_size(self, G: int) -> None:
        # Capture on safe dummy inputs pointing strictly at the scratch block/slot so capture is
        # safe both at startup and lazily mid-serving without touching real KV blocks.
        self._input_ids[:G].zero_()
        self._positions[:G].zero_()
        self._slot_mapping[:G].fill_(self.cache.scratch_slot)
        self._block_tables[:G, :1].fill_(self.cache.scratch_block)
        self._context_lens[:G].fill_(1)

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream), torch.inference_mode():
            for _ in range(3):
                self._run_forward(G)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.graph_pool), torch.inference_mode():
            self._logits[:G].copy_(self._run_forward(G))
        torch.cuda.synchronize(self.device)
        self.graphs[G] = graph

    def capture_all(self) -> None:
        """Pre-capture all configured batch sizes, largest first to minimize graph pool fragmentation."""
        for G in reversed(self.capture_sizes):
            if G not in self.graphs:
                self._capture_size(G)

    @torch.inference_mode()
    def replay(self, seqs: list[Sequence], padded_batch_size: int) -> torch.Tensor:
        G = padded_batch_size
        if G not in self.graphs:
            self._capture_size(G)

        B = len(seqs)
        input_ids, positions, slot_mapping, block_tables, context_lens, cur_width = build_padded_decode_inputs(
            seqs, G, self.cache.block_size, self.cache.scratch_block, self.cache.scratch_slot, max_blocks=None
        )
        self._input_ids[:G].copy_(input_ids)
        self._positions[:G].copy_(positions)
        self._slot_mapping[:G].copy_(slot_mapping)
        self._context_lens[:G].copy_(context_lens)
        self._block_tables[:B, :cur_width].copy_(block_tables[:B, :cur_width])

        self.graphs[G].replay()
        return self._logits[:B]
