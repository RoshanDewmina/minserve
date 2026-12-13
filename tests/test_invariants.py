"""Rules that hold whatever the outputs are.

The other engine tests compare outputs with the naive reference, which catches anything that
changes tokens. These catch the rest: a scheduler that breaks its limits or picks the wrong victim
(outputs still identical, just slower or unfair), sampling knobs that don't do what they say
(greedy tests can't see them), stop conditions, and streaming text. Each test was added because a
deliberately planted bug of that kind passed the whole suite before.
"""

import torch

from minserve.block_manager import BlockManager
from minserve.engine import LLMEngine
from minserve.naive import generate
from minserve.sampling import SamplingParams, sample
from minserve.scheduler import Scheduler, SchedulerConfig
from minserve.sequence import Sequence
from minserve.server import IncrementalDetokenizer


# ---- scheduler ---------------------------------------------------------------------------------

def _load(n, seed, max_plen=40, max_out=30):
    g = torch.Generator().manual_seed(seed)
    prompts = [torch.randint(0, 128, (int(torch.randint(1, max_plen, (1,), generator=g)),), generator=g).tolist() for _ in range(n)]
    params = [SamplingParams(max_tokens=int(torch.randint(1, max_out, (1,), generator=g))) for _ in range(n)]
    return prompts, params


def test_every_step_respects_token_budget_and_max_seqs(models):
    _, model = models
    prompts, params = _load(20, seed=3)
    cfg = SchedulerConfig(max_num_seqs=4, max_num_batched_tokens=48)
    engine = LLMEngine(model, num_blocks=256, block_size=4, scheduler_config=cfg)
    engine.generate(prompts, params)
    for s in engine.stats:
        assert s.num_seqs <= cfg.max_num_seqs
        tokens = s.num_prefill_tokens + s.num_decode_tokens
        assert tokens <= cfg.max_num_batched_tokens or s.num_seqs == 1  # one long recompute may run alone
    assert max(s.num_seqs for s in engine.stats) == cfg.max_num_seqs  # the limits were actually reached
    assert max(s.num_prefill_tokens + s.num_decode_tokens for s in engine.stats) > cfg.max_num_batched_tokens // 2


def test_no_admission_in_a_step_that_preempts(models):
    _, model = models
    for seed in range(4):
        prompts, params = _load(16, seed=seed, max_out=40)
        engine = LLMEngine(model, num_blocks=24, block_size=4, scheduler_config=SchedulerConfig(8, 64))
        engine.generate(prompts, params)
        assert any(s.num_preempted for s in engine.stats)
        for s in engine.stats:
            if s.num_preempted:
                assert s.num_prefill_tokens == 0, "admitted new work in the same step it evicted old work"


def _computed(seqs):
    """Pretend a forward pass ran: each scheduled sequence's tokens now have K/V, plus one new token."""
    for s in seqs:
        s.num_computed = len(s)
        s.output_ids.append(0)


def test_preemption_evicts_newest_and_requeues_it_first():
    """Three running sequences outgrow the cache. The newest one (D) must be the victim, and go to
    the front of the waiting queue, ahead of a request (C) that arrived later than it."""
    bm = BlockManager(num_blocks=6, block_size=2)
    sched = Scheduler(SchedulerConfig(max_num_seqs=8, max_num_batched_tokens=100), bm)
    a, b, d = (Sequence([1, 2], SamplingParams(max_tokens=8)) for _ in range(3))
    for s in (a, b, d):
        sched.add(s)
    _computed(sched.schedule().seqs)  # prefill: 1 block each; afterwards each has 3 tokens
    _computed(sched.schedule().seqs)  # 3 tokens need 2 blocks each: all 6 blocks used; now 4 tokens
    c = Sequence([5, 6], SamplingParams(max_tokens=5))
    sched.add(c)
    _computed(sched.schedule().seqs)  # 4 tokens still fit in 2 blocks; c waits (no free block); now 5
    out = sched.schedule()            # a needs a 3rd block and none are free
    assert out.preempted == [d]
    assert out.seqs == [a, b]
    assert list(sched.waiting) == [d, c]
    assert d.num_computed == 0 and d.block_table == []


# ---- sampling ----------------------------------------------------------------------------------

def _draws(logits, params, n=4000):
    g = torch.Generator().manual_seed(0)
    return torch.tensor([sample(logits.clone(), params, g) for _ in range(n)])


def test_top_k_keeps_exactly_k_tokens():
    logits = torch.tensor([3.0, 2.9, 2.8, 0.0, -1.0])
    got = set(_draws(logits, SamplingParams(temperature=1.0, top_k=2), 600).tolist())
    assert got == {0, 1}


def test_top_p_keeps_the_smallest_set_reaching_p():
    probs = torch.tensor([0.5, 0.3, 0.2])
    # 0.5 < 0.6, so token 1 is needed to reach 0.6; token 2 is not
    got = set(_draws(probs.log(), SamplingParams(temperature=1.0, top_p=0.6), 600).tolist())
    assert got == {0, 1}


def test_temperature_sharpens_the_distribution():
    logits = torch.tensor([1.0, 0.0])
    freq = (_draws(logits, SamplingParams(temperature=0.5)) == 0).float().mean().item()
    assert abs(freq - torch.sigmoid(torch.tensor(2.0)).item()) < 0.03  # softmax([2, 0])[0] = 0.881


# ---- stop conditions ---------------------------------------------------------------------------

def test_stop_token_and_eos_end_a_request(models):
    _, model = models
    prompt = [3, 1, 4, 1, 5]
    full = generate(model, prompt, SamplingParams(max_tokens=12))
    stop = full[4]
    cut = full[: full.index(stop) + 1]  # the stop token itself is returned, then generation ends

    engine = LLMEngine(model, num_blocks=64, block_size=4)
    assert engine.generate([prompt], SamplingParams(max_tokens=12, stop_token_ids=[stop])) == [cut]

    engine = LLMEngine(model, num_blocks=64, block_size=4, eos_token_id=stop)
    assert engine.generate([prompt], SamplingParams(max_tokens=12)) == [cut]
    assert engine.generate([prompt], SamplingParams(max_tokens=12, ignore_eos=True)) == [full]


# ---- streaming text ----------------------------------------------------------------------------

class ByteTokenizer:
    """Token id = one UTF-8 byte, so a character like 'é' (2 bytes) or an emoji (4) spans tokens."""

    def decode(self, ids, **_):
        return bytes(ids).decode("utf-8", errors="replace")


def test_detokenizer_never_streams_half_a_character():
    text = "café \U0001f600 ok"
    detok = IncrementalDetokenizer(ByteTokenizer())
    deltas = [detok.add(b) for b in text.encode()]
    assert "".join(deltas) == text
    assert not any("�" in d for d in deltas)
