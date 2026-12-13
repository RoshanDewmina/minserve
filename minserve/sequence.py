"""One request's state as it moves through the engine."""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from enum import Enum

import torch

from .sampling import SamplingParams

_ids = itertools.count()


class Status(Enum):
    WAITING = "waiting"  # in the queue, no KV cache (new, or preempted and waiting to recompute)
    RUNNING = "running"  # owns blocks, gets one token per step
    FINISHED = "finished"


@dataclass
class Sequence:
    prompt_ids: list[int]
    params: SamplingParams
    seq_id: int = field(default_factory=lambda: next(_ids))
    output_ids: list[int] = field(default_factory=list)
    status: Status = Status.WAITING

    # Which physical cache blocks hold this sequence's KV, in order. Logical block i (tokens
    # i*B .. i*B+B-1) lives in physical block block_table[i]. This is the page table.
    block_table: list[int] = field(default_factory=list)

    # How many leading tokens already have their K/V in the cache. Everything after this index is
    # what the next forward pass must compute. This one number unifies the cases:
    #   new request:        0                  -> compute the whole prompt (prefill)
    #   running request:    len(tokens) - 1    -> compute only the last sampled token (decode)
    #   after preemption:   0 again            -> recompute prompt + outputs so far
    num_computed: int = 0

    finish_reason: str | None = None
    num_preemptions: int = 0
    arrival_time: float = field(default_factory=time.perf_counter)
    first_token_time: float | None = None
    token_times: list[float] = field(default_factory=list)
    generator: torch.Generator | None = None

    def __post_init__(self):
        if self.params.seed is not None:
            self.generator = torch.Generator().manual_seed(self.params.seed)

    @property
    def tokens(self) -> list[int]:
        return self.prompt_ids + self.output_ids

    def __len__(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)

    @property
    def num_to_compute(self) -> int:
        return len(self) - self.num_computed
