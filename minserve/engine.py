"""M2: the engine loop. schedule -> build one flattened batch -> forward -> sample -> update.

    while there is work:
        out = scheduler.schedule()           # who runs this step, how many tokens each
        ids, positions = concat(new tokens)  # one row of T tokens, no padding
        hidden = model(ids, positions, cache)
        sample_batch(last-token logits)      # vectorized sampling, one transfer per step

Decode-only steps on CUDA with the Triton paged-attention backend can replay captured CUDA graphs
at fixed padded batch sizes unless `enforce_eager=True`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from .block_manager import BlockManager
from .cuda_graph import CUDAGraphRunner
from .model import CausalLM
from .paged import PagedKVCache
from .sampling import SamplingParams, sample_batch
from .scheduler import Scheduler, SchedulerConfig
from .sequence import Sequence, Status


@dataclass
class StepEvent:
    seq_id: int
    token: int
    finished: bool
    finish_reason: str | None


@dataclass
class StepStats:
    num_seqs: int
    num_prefill_tokens: int
    num_decode_tokens: int
    num_preempted: int
    blocks_used: int


class LLMEngine:
    def __init__(
        self,
        model: CausalLM,
        num_blocks: int,
        block_size: int = 16,
        scheduler_config: SchedulerConfig | None = None,
        eos_token_id: int | None = None,
        attn_backend: str = "ref",
        enforce_eager: bool = False,
        graph_batch_sizes: list[int] | None = None,
    ):
        cfg = model.cfg
        self.model = model
        self.device = model.lm_head.weight.device
        dtype = model.lm_head.weight.dtype
        self.block_manager = BlockManager(num_blocks, block_size)
        self.cache = PagedKVCache(cfg.num_layers, num_blocks, block_size, cfg.num_kv_heads, cfg.head_dim, dtype, self.device, attn_backend)
        self.scheduler = Scheduler(scheduler_config or SchedulerConfig(), self.block_manager)
        self.eos_token_id = eos_token_id
        self.enforce_eager = enforce_eager
        self.seqs: dict[int, Sequence] = {}
        self.stats: list[StepStats] = []
        self.num_graph_steps = 0
        self.num_eager_steps = 0
        self.graph_runner: CUDAGraphRunner | None = None
        if not enforce_eager and self.device.type == "cuda" and attn_backend == "triton":
            self.graph_runner = CUDAGraphRunner(
                self.model, self.cache, self.scheduler.cfg.max_num_seqs, batch_sizes=graph_batch_sizes
            )

    @property
    def use_cuda_graph(self) -> bool:
        return self.graph_runner is not None

    def capture_graphs(self) -> None:
        """Pre-capture CUDA graphs for all decode batch sizes (no-op when eager or non-CUDA)."""
        if self.graph_runner is not None:
            self.graph_runner.capture_all()

    @staticmethod
    def num_blocks_for_memory(model: CausalLM, kv_cache_bytes: int, block_size: int = 16) -> int:
        """How many blocks fit in a memory budget. On a GPU the budget is what is left after
        weights and activations; that number decides the maximum batch size."""
        c = model.cfg
        per_block = PagedKVCache.bytes_per_block(c.num_layers, block_size, c.num_kv_heads, c.head_dim, model.lm_head.weight.dtype)
        return kv_cache_bytes // per_block

    def add_request(self, prompt_ids: list[int], params: SamplingParams) -> int:
        # Validate before anything touches the GPU. An empty prompt gives a step with nothing to
        # compute (it used to crash inside index_copy_), and an out-of-range token id makes the
        # embedding lookup fail with a CUDA device-side assert, which kills the whole process.
        if len(prompt_ids) == 0:
            raise ValueError("prompt is empty")
        vocab = self.model.cfg.vocab_size
        if any(not 0 <= int(t) < vocab for t in prompt_ids):
            raise ValueError(f"prompt has token ids outside [0, {vocab})")
        seq = Sequence([int(t) for t in prompt_ids], params)
        self.scheduler.add(seq)
        self.seqs[seq.seq_id] = seq
        return seq.seq_id

    def abort(self, seq_id: int) -> None:
        """Stop a request early (e.g. the client disconnected) and free its blocks at once.
        Without this, a closed browser tab would keep holding KV memory until max_tokens."""
        seq = self.seqs.get(seq_id)
        if seq is not None and seq.status != Status.FINISHED:
            self.scheduler.finish(seq, "abort")

    def has_unfinished(self) -> bool:
        return self.scheduler.has_work()

    def _forward_eager(self, seqs: list[Sequence]) -> torch.Tensor:
        ids, positions, meta, last_rows = [], [], [], []
        for seq in seqs:
            start, end = seq.num_computed, len(seq)
            ids.extend(seq.tokens[start:end])
            positions.extend(range(start, end))
            meta.append((seq.block_table, start, end))
            last_rows.append(len(ids) - 1)  # this sequence's last token predicts its next token
        ids_t = torch.tensor(ids, device=self.device)
        pos_t = torch.tensor(positions, device=self.device)

        self.cache.begin_forward(meta, pos_t)
        hidden = self.model(ids_t, pos_t, self.cache)
        self.cache.end_forward()
        return self.model.compute_logits(hidden[last_rows])  # [num_seqs, vocab]

    def step(self) -> list[StepEvent]:
        out = self.scheduler.schedule()
        self.stats.append(StepStats(
            len(out.seqs), out.num_prefill_tokens, out.num_decode_tokens, len(out.preempted),
            self.block_manager.num_blocks - self.block_manager.num_free,
        ))
        if not out.seqs:
            return []

        is_decode_only = out.num_prefill_tokens == 0 and out.num_decode_tokens == len(out.seqs)
        graph_size = self.graph_runner.can_run(out.seqs) if (self.graph_runner is not None and is_decode_only) else None
        if graph_size is not None:
            logits = self.graph_runner.replay(out.seqs, graph_size)
            self.num_graph_steps += 1
        else:
            logits = self._forward_eager(out.seqs)
            self.num_eager_steps += 1

        tokens = sample_batch(logits, [s.params for s in out.seqs], [s.generator for s in out.seqs])
        now = time.perf_counter()
        events = []
        for seq, token in zip(out.seqs, tokens):
            seq.num_computed = len(seq)  # everything up to here now has K/V in the cache
            seq.output_ids.append(token)
            if seq.first_token_time is None:
                seq.first_token_time = now
            seq.token_times.append(now)
            reason = self._finish_reason(seq, token)
            if reason:
                self.scheduler.finish(seq, reason)
            events.append(StepEvent(seq.seq_id, token, reason is not None, reason))
        return events

    def _finish_reason(self, seq: Sequence, token: int) -> str | None:
        p = seq.params
        if token in p.stop_token_ids or (token == self.eos_token_id and not p.ignore_eos):
            return "stop"
        if len(seq.output_ids) >= p.max_tokens:
            return "length"
        return None

    def generate(self, prompts: list[list[int]], params: SamplingParams | list[SamplingParams]) -> list[list[int]]:
        """Offline helper: submit everything, run until done, return outputs in input order."""
        if isinstance(params, SamplingParams):
            params = [params] * len(prompts)
        ids = [self.add_request(p, sp) for p, sp in zip(prompts, params)]
        while self.has_unfinished():
            self.step()
        return [self.seqs[i].output_ids for i in ids]
