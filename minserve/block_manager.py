"""M1: the paged KV cache's bookkeeping. Pure Python, no tensors: just who owns which block.

The idea is borrowed from operating systems' virtual memory. Instead of one contiguous region per
sequence sized for the worst case, the cache is a pool of small fixed-size blocks (e.g. 16 tokens
each). A sequence grabs a new block only when its current one fills up, so the waste per sequence
is at most one partly filled block (< 16 slots) instead of everything it never generated.

Blocks of one sequence do not need to be next to each other in memory. The block table maps
logical block -> physical block, and attention follows it. That indirection is the whole trick.
"""

from collections import deque

from .sequence import Sequence


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_blocks: deque[int] = deque(range(num_blocks))

    @property
    def num_free(self) -> int:
        return len(self.free_blocks)

    def blocks_needed(self, num_tokens: int) -> int:
        return -(-num_tokens // self.block_size)  # ceil division

    def extra_blocks_for(self, seq: Sequence) -> int:
        """Blocks seq must gain so that all len(seq) tokens have a slot."""
        return max(0, self.blocks_needed(len(seq)) - len(seq.block_table))

    def can_grow(self, seq: Sequence) -> bool:
        return self.extra_blocks_for(seq) <= self.num_free

    def grow(self, seq: Sequence) -> None:
        """Give seq enough blocks for its current length. In decode this is 0 blocks most steps
        and 1 block every block_size steps."""
        for _ in range(self.extra_blocks_for(seq)):
            seq.block_table.append(self.free_blocks.popleft())

    def release(self, seq: Sequence) -> None:
        self.free_blocks.extend(seq.block_table)
        seq.block_table = []
        seq.num_computed = 0  # its KV is gone; if it runs again it must recompute
