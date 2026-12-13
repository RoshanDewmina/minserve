"""M1 + M2: paged cache and continuous batching must not change any request's output.

The strongest correctness check for a serving engine: run many requests through the batched,
paged, preempting engine with greedy decoding, and compare each one to running it alone with the
naive M0 generate. Batching is an optimization; it must be invisible in the outputs.

Engine tests run on the CPU and, when there is one, on the GPU. The naive reference always runs on
the CPU, so the GPU run is checked against an oracle that shares none of its device code.
"""

import copy

import torch

from minserve.block_manager import BlockManager
from minserve.engine import LLMEngine
from minserve.naive import generate
from minserve.paged import PagedKVCache
from minserve.sampling import SamplingParams
from minserve.scheduler import SchedulerConfig
from minserve.sequence import Sequence


def _requests(n=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    prompts, params = [], []
    for _ in range(n):
        plen = int(torch.randint(1, 40, (1,), generator=g))
        prompts.append(torch.randint(0, 128, (plen,), generator=g).tolist())
        params.append(SamplingParams(max_tokens=int(torch.randint(1, 30, (1,), generator=g))))
    return prompts, params


def _naive(model, prompts, params):
    return [generate(model, p, sp) for p, sp in zip(prompts, params)]


def _on(model, device):
    """A copy of the model on `device`, so the CPU original stays the naive reference."""
    return copy.deepcopy(model).to(device)


def test_batched_engine_matches_naive(models, device):
    _, ours = models
    prompts, params = _requests()
    engine = LLMEngine(_on(ours, device), num_blocks=256, block_size=4, scheduler_config=SchedulerConfig(max_num_seqs=8, max_num_batched_tokens=64))
    assert engine.generate(prompts, params) == _naive(ours, prompts, params)
    # it really did batch: some step ran several sequences, and some step mixed prefill with decode
    assert max(s.num_seqs for s in engine.stats) > 1
    assert any(s.num_prefill_tokens and s.num_decode_tokens for s in engine.stats)


def test_preemption_keeps_outputs_identical(models, device):
    """A cache too small for everyone forces preemption + recompute. Outputs must not change."""
    _, ours = models
    prompts, params = _requests(seed=1)
    engine = LLMEngine(_on(ours, device), num_blocks=20, block_size=4, scheduler_config=SchedulerConfig(max_num_seqs=8, max_num_batched_tokens=64))
    assert engine.generate(prompts, params) == _naive(ours, prompts, params)
    assert sum(s.num_preempted for s in engine.stats) > 0, "test is too easy: no preemption happened"


def test_blocks_are_all_returned(models, device):
    _, ours = models
    prompts, params = _requests(seed=2)
    engine = LLMEngine(_on(ours, device), num_blocks=40, block_size=4)
    engine.generate(prompts, params)
    assert engine.block_manager.num_free == 40
    assert engine.cache.k.device.type == device  # the KV cache really lives where we think


def test_block_table_slot_math():
    cache = PagedKVCache(1, num_blocks=10, block_size=4, num_kv_heads=1, head_dim=2, dtype=torch.float32)
    # sequence whose logical blocks 0,1,2 live in physical blocks 7,2,5
    slots = cache.slots_for([7, 2, 5], 0, 10).tolist()
    assert slots == [28, 29, 30, 31, 8, 9, 10, 11, 20, 21]


def test_block_manager_grows_one_block_at_a_time():
    bm = BlockManager(num_blocks=8, block_size=4)
    seq = Sequence([1, 2, 3, 4, 5], SamplingParams())
    bm.grow(seq)
    assert len(seq.block_table) == 2  # 5 tokens -> 2 blocks of 4
    for _ in range(3):  # tokens 6, 7, 8 fit in block 2
        seq.output_ids.append(0)
        bm.grow(seq)
    assert len(seq.block_table) == 2
    seq.output_ids.append(0)  # token 9 needs a third block
    bm.grow(seq)
    assert len(seq.block_table) == 3 and bm.num_free == 5
    bm.release(seq)
    assert bm.num_free == 8 and seq.num_computed == 0
