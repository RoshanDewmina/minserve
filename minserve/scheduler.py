"""M2: continuous batching. Decides, every step, which sequences run and how many tokens each.

Static batching (the old way): collect B requests, run them together until the *longest* one
finishes, then take the next B. Short requests sit idle in the batch and new arrivals wait for the
whole batch. Continuous (iteration-level) batching, from the Orca paper: the batch is re-formed
every step. A finished sequence leaves immediately and a waiting one can join on the very next step.

Policy here, one step at a time:
  1. Every RUNNING sequence gets its next token (1 token each). If the cache has no block for a
     sequence that needs one, preempt the newest running sequence (free its blocks, send it back
     to the queue to be recomputed later) and try again.
  2. Leftover token budget goes to WAITING sequences, first come first served, each admitted with
     its whole prompt (prefill) if the budget, the block pool and max_num_seqs allow.
Prefill and decode tokens share one forward pass (one flattened batch). There is no chunked
prefill yet: a prompt is admitted whole or not at all.
"""

from collections import deque
from dataclasses import dataclass

from .block_manager import BlockManager
from .sequence import Sequence, Status


@dataclass
class SchedulerConfig:
    max_num_seqs: int = 64  # cap on sequences in one batch
    max_num_batched_tokens: int = 2048  # cap on tokens in one forward (bounds activation memory and step time)


@dataclass
class SchedulerOutput:
    seqs: list[Sequence]  # in batch order; each computes seq.tokens[seq.num_computed:]
    num_prefill_tokens: int
    num_decode_tokens: int
    preempted: list[Sequence]


class Scheduler:
    def __init__(self, cfg: SchedulerConfig, block_manager: BlockManager):
        self.cfg = cfg
        self.bm = block_manager
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []  # admission order: oldest first, newest last

    def add(self, seq: Sequence) -> None:
        if len(seq) > self.cfg.max_num_batched_tokens:
            raise ValueError("prompt longer than max_num_batched_tokens (chunked prefill not implemented)")
        if self.bm.blocks_needed(len(seq) + seq.params.max_tokens) > self.bm.num_blocks:
            raise ValueError("request can never fit in the KV cache")
        self.waiting.append(seq)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def _preempt(self, seq: Sequence) -> None:
        # Recompute-style preemption: throw the KV away and recompute it later. The alternative,
        # swapping blocks to CPU memory, keeps the work but costs PCIe bandwidth and complexity.
        # For short-to-medium sequences recomputing is usually cheaper, which is why vLLM's V1
        # engine only recomputes.
        self.bm.release(seq)
        seq.status = Status.WAITING
        seq.num_preemptions += 1
        self.waiting.appendleft(seq)  # front of the queue: it was admitted before anyone waiting

    def schedule(self) -> SchedulerOutput:
        scheduled: list[Sequence] = []
        preempted: list[Sequence] = []
        budget = self.cfg.max_num_batched_tokens

        # 1. decode for everyone already running, oldest first
        survivors: list[Sequence] = []
        queue = list(self.running)
        while queue:
            seq = queue.pop(0)
            while not self.bm.can_grow(seq):
                if queue:
                    victim = queue.pop()  # newest running sequence loses its cache
                    self._preempt(victim)
                    preempted.append(victim)
                else:
                    self._preempt(seq)  # nobody left to evict: seq itself goes back to waiting
                    preempted.append(seq)
                    seq = None
                    break
            if seq is None:
                break
            self.bm.grow(seq)
            survivors.append(seq)
            budget -= seq.num_to_compute  # 1 for a running sequence
        self.running = survivors
        scheduled.extend(survivors)
        num_decode = len(survivors)

        # 2. admit waiting sequences with whatever budget is left (none if we just had to preempt:
        #    admitting new work while evicting old work would just thrash)
        num_prefill = 0
        while self.waiting and not preempted:
            seq = self.waiting[0]
            n = seq.num_to_compute
            # A recomputed (preempted) sequence can be longer than the budget; let it run alone
            # rather than never run at all.
            over_budget = n > budget and bool(scheduled)
            if len(scheduled) >= self.cfg.max_num_seqs or over_budget or not self.bm.can_grow(seq):
                break  # strict FCFS: do not let a short request jump a long one (no starvation)
            self.waiting.popleft()
            self.bm.grow(seq)
            seq.status = Status.RUNNING
            self.running.append(seq)
            scheduled.append(seq)
            budget -= n
            num_prefill += n

        return SchedulerOutput(scheduled, num_prefill, num_decode, preempted)

    def finish(self, seq: Sequence, reason: str) -> None:
        seq.status = Status.FINISHED
        seq.finish_reason = reason
        if seq in self.running:
            self.running.remove(seq)
        elif seq in self.waiting:
            self.waiting.remove(seq)
        self.bm.release(seq)
