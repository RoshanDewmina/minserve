"""M4: batched sampling parity, padded decode graph-helper safety, and CUDA graph execution."""

import copy

import pytest
import torch

from conftest import CUDA, requires_cuda
from minserve.attention import attention_ref
from minserve.cuda_graph import (
    build_padded_decode_inputs,
    pick_padded_batch_size,
    resolve_graph_batch_sizes,
)
from minserve.engine import LLMEngine
from minserve.naive import generate
from minserve.paged import PagedKVCache
from minserve.sampling import SamplingParams, sample, sample_batch
from minserve.scheduler import SchedulerConfig
from minserve.sequence import Sequence

KERNEL_DEVICE = "cuda" if CUDA else "cpu"


# ---- batched sampling --------------------------------------------------------------------------


def test_sample_batch_empty():
    logits = torch.empty(0, 16)
    assert sample_batch(logits, []) == []


def test_sample_batch_all_greedy_matches_sample():
    torch.manual_seed(42)
    logits = torch.randn(8, 128)
    params = [SamplingParams(temperature=0.0) for _ in range(8)]
    want = [sample(logits[i], params[i]) for i in range(8)]
    got = sample_batch(logits, params)
    assert got == want


def test_sample_batch_homogeneous_seeded_matches_sample_exactly():
    torch.manual_seed(7)
    logits = torch.randn(6, 64)
    before = logits.clone()
    params = [SamplingParams(temperature=0.8, top_k=12, top_p=0.85, seed=100 + i) for i in range(6)]
    gens_ref = [torch.Generator().manual_seed(p.seed) for p in params]
    gens_bat = [torch.Generator().manual_seed(p.seed) for p in params]

    want = [sample(logits[i].clone(), params[i], gens_ref[i]) for i in range(6)]
    got = sample_batch(logits, params, gens_bat)
    assert got == want
    assert torch.equal(logits, before), "sample_batch must not mutate caller logits"


def test_sample_batch_heterogeneous_mixed_greedy_and_stochastic():
    torch.manual_seed(11)
    logits = torch.randn(7, 32)
    params = [
        SamplingParams(temperature=0.0),                                  # greedy
        SamplingParams(temperature=0.7, seed=1),                          # temp only
        SamplingParams(temperature=1.0, top_k=5, seed=2),                 # top-k only
        SamplingParams(temperature=1.0, top_p=0.6, seed=3),               # top-p only
        SamplingParams(temperature=1.2, top_k=8, top_p=0.8, seed=4),      # combined
        SamplingParams(temperature=0.0),                                  # greedy again
        SamplingParams(temperature=0.9, top_k=100, top_p=1.0, seed=5),    # top_k > vocab_size
    ]
    gens_ref = [torch.Generator().manual_seed(p.seed) if p.seed is not None else None for p in params]
    gens_bat = [torch.Generator().manual_seed(p.seed) if p.seed is not None else None for p in params]

    want = [
        sample(
            logits[i].clone(),
            SamplingParams(
                max_tokens=p.max_tokens,
                temperature=p.temperature,
                top_k=min(p.top_k, logits.shape[-1]),
                top_p=p.top_p,
                seed=p.seed,
            ),
            gens_ref[i],
        )
        for i, p in enumerate(params)
    ]
    got = sample_batch(logits, params, gens_bat)
    assert got == want


def test_sample_batch_unseeded_respects_topk_and_topp():
    # Row 0: greedy -> token 0; Row 1: top_k=2 -> {0, 1}; Row 2: top_p=0.6 on [0.5, 0.3, 0.2] -> {0, 1}
    logits = torch.stack([
        torch.tensor([5.0, 1.0, 0.0, -1.0, -2.0]),
        torch.tensor([3.0, 2.9, 0.0, -1.0, -2.0]),
        torch.tensor([0.5, 0.3, 0.2, 1e-6, 1e-6]).log(),
    ])
    params = [
        SamplingParams(temperature=0.0),
        SamplingParams(temperature=1.0, top_k=2),
        SamplingParams(temperature=1.0, top_p=0.6),
    ]
    seen = [set(), set(), set()]
    for _ in range(300):
        toks = sample_batch(logits, params)
        for i, t in enumerate(toks):
            seen[i].add(t)
    assert seen[0] == {0}
    assert seen[1] == {0, 1}
    assert seen[2] == {0, 1}


def test_engine_mixed_sampling_matches_naive(models):
    _, model = models
    prompts = [[1, 2, 3, 4], [5, 6], [7, 8, 9]]
    params = [
        SamplingParams(max_tokens=8, temperature=0.0),
        SamplingParams(max_tokens=8, temperature=0.8, top_k=10, top_p=0.9, seed=123),
        SamplingParams(max_tokens=8, temperature=1.1, top_p=0.75, seed=456),
    ]
    expected = [generate(model, p, sp) for p, sp in zip(prompts, params)]
    engine = LLMEngine(model, num_blocks=64, block_size=4)
    assert engine.generate(prompts, params) == expected


# ---- padded decode graph-helper & KV slot safety -----------------------------------------------


def test_graph_batch_size_resolution_and_picking():
    assert resolve_graph_batch_sizes(128) == [1, 2, 4, 8, 16, 32, 64, 128]
    assert resolve_graph_batch_sizes(12) == [1, 2, 4, 8, 12]
    assert resolve_graph_batch_sizes(1) == [1]
    assert resolve_graph_batch_sizes(64, [2, 6, 100]) == [2, 6]
    assert pick_padded_batch_size(1, [1, 2, 4, 8]) == 1
    assert pick_padded_batch_size(5, [1, 2, 4, 8]) == 8
    assert pick_padded_batch_size(9, [1, 2, 4, 8]) is None


def test_build_padded_decode_inputs_slot_and_mask_safety():
    # Sequence 0 owns physical block 0 (the prime target for 0-padding corruption bugs).
    s0 = Sequence([10, 11, 12, 13, 14], SamplingParams(max_tokens=4))
    s0.block_table = [0, 3]
    s0.num_computed = 4  # decoding position 4 -> block 3, offset 0 -> slot 12

    s1 = Sequence([20, 21, 22], SamplingParams(max_tokens=4))
    s1.block_table = [5]
    s1.num_computed = 2  # decoding position 2 -> block 5, offset 2 -> slot 22

    scratch_block, scratch_slot = 10, 40
    ids, pos, slots, bt, ctx, cur_w = build_padded_decode_inputs(
        [s0, s1], padded_batch_size=4, block_size=4,
        scratch_block=scratch_block, scratch_slot=scratch_slot, max_blocks=6,
    )
    assert cur_w == 2
    assert ids.tolist() == [14, 22, 0, 0]
    assert pos.tolist() == [4, 2, 0, 0]
    assert slots.tolist() == [12, 22, scratch_slot, scratch_slot]
    assert ctx.tolist() == [5, 3, 0, 0]
    assert bt.shape == (4, 6)
    assert bt[0].tolist() == [0, 3, scratch_block, scratch_block, scratch_block, scratch_block]
    assert bt[1].tolist() == [5, scratch_block, scratch_block, scratch_block, scratch_block, scratch_block]
    assert bt[2].tolist() == [scratch_block] * 6
    assert bt[3].tolist() == [scratch_block] * 6

    # Prefill sequence (num_computed == 0, len == 3) must be rejected.
    prefill_seq = Sequence([1, 2, 3], SamplingParams(max_tokens=4))
    prefill_seq.block_table = [1]
    with pytest.raises(ValueError, match="decode-only"):
        build_padded_decode_inputs([prefill_seq], 2, 4, scratch_block, scratch_slot)


def test_paged_attention_decode_kernel_handles_dummy_rows_without_nan():
    from minserve.kernels.paged_attention import paged_attention_decode

    torch.manual_seed(0)
    dev = KERNEL_DEVICE
    H, Hkv, D, block_size = 4, 2, 16, 4
    num_blocks = 8
    scratch_block = num_blocks
    k_cache = torch.randn((num_blocks + 1) * block_size, Hkv, D, device=dev)
    v_cache = torch.randn((num_blocks + 1) * block_size, Hkv, D, device=dev)
    q = torch.randn(4, H, D, device=dev)
    bt = torch.tensor([
        [0, 5, 2],
        [4, 1, scratch_block],
        [scratch_block, scratch_block, scratch_block],
        [scratch_block, scratch_block, scratch_block],
    ], dtype=torch.int32, device=dev)
    ctx_lens = torch.tensor([10, 6, 0, 0], dtype=torch.int32, device=dev)

    got = paged_attention_decode(q, k_cache, v_cache, bt, ctx_lens, block_size, block_n=4)
    assert torch.isfinite(got).all()
    assert torch.equal(got[2:], torch.zeros_like(got[2:]))

    for row, (table, ctx_len) in enumerate([([0, 5, 2], 10), ([4, 1], 6)]):
        slots = torch.tensor([table[j // block_size] * block_size + j % block_size for j in range(ctx_len)], device=dev)
        want = attention_ref(q[row : row + 1], k_cache[slots], v_cache[slots], torch.tensor([ctx_len - 1], device=dev))
        torch.testing.assert_close(got[row : row + 1], want, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("backend", ["ref", "sdpa", "triton"])
def test_padded_decode_matches_eager_and_preserves_real_kv_blocks(models, backend):
    import copy, os
    _, base_model = models
    use_cuda = backend == "triton" and torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1"
    if backend == "triton" and not use_cuda and os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("Triton needs CUDA or TRITON_INTERPRET=1")
    dev = torch.device("cuda" if use_cuda else "cpu")
    model = copy.deepcopy(base_model).to(dev)
    cfg = model.cfg
    block_size, num_blocks = 4, 16

    # Prefill two sequences into both an eager cache and a padded-decode cache; seq 0 owns block 0.
    s0 = Sequence([1, 2, 3, 4, 5], SamplingParams(max_tokens=4))
    s0.block_table = [0, 3]
    s1 = Sequence([6, 7, 8], SamplingParams(max_tokens=4))
    s1.block_table = [5]

    def prefill_into(cache):
        ids = torch.tensor(s0.tokens[:4] + s1.tokens[:2], dtype=torch.long, device=dev)
        pos = torch.tensor([0, 1, 2, 3, 0, 1], dtype=torch.long, device=dev)
        cache.begin_forward([(s0.block_table, 0, 4), (s1.block_table, 0, 2)], pos)
        model(ids, pos, cache)
        cache.end_forward()

    cache_eager = PagedKVCache(cfg.num_layers, num_blocks, block_size, cfg.num_kv_heads, cfg.head_dim, torch.float32, dev, backend)
    cache_pad = PagedKVCache(cfg.num_layers, num_blocks, block_size, cfg.num_kv_heads, cfg.head_dim, torch.float32, dev, backend)
    prefill_into(cache_eager)
    prefill_into(cache_pad)

    s0.num_computed = 4
    s1.num_computed = 2

    # Snapshot all real blocks (0 .. num_blocks*block_size - 1) before padded decode.
    real_slots = num_blocks * block_size
    k_before = cache_pad.k[:, :real_slots].clone()
    v_before = cache_pad.v[:, :real_slots].clone()

    # Eager decode for the 2 real sequences.
    ids_e = torch.tensor([s0.tokens[4], s1.tokens[2]], dtype=torch.long, device=dev)
    pos_e = torch.tensor([4, 2], dtype=torch.long, device=dev)
    cache_eager.begin_forward([(s0.block_table, 4, 5), (s1.block_table, 2, 3)], pos_e)
    logits_eager = model.compute_logits(model(ids_e, pos_e, cache_eager))
    cache_eager.end_forward()

    # Padded decode (B=2 padded to G=4 with 2 dummy rows).
    ids_p, pos_p, slots_p, bt_p, ctx_p, _ = build_padded_decode_inputs(
        [s0, s1], padded_batch_size=4, block_size=block_size,
        scratch_block=cache_pad.scratch_block, scratch_slot=cache_pad.scratch_slot, max_blocks=4,
    )
    ids_p, pos_p, slots_p, bt_p, ctx_p = (t.to(dev) for t in (ids_p, pos_p, slots_p, bt_p, ctx_p))
    cache_pad.begin_decode(slots_p, bt_p, ctx_p)
    logits_pad = model.compute_logits(model(ids_p, pos_p, cache_pad))
    cache_pad.end_forward()

    torch.testing.assert_close(logits_pad[:2], logits_eager, atol=1e-4, rtol=1e-4)

    # Every real KV slot except the 2 active write slots must be bit-for-bit untouched (especially block 0!).
    written = {int(slots_p[0]), int(slots_p[1])}
    for slot in range(real_slots):
        if slot in written:
            continue
        assert torch.equal(cache_pad.k[:, slot], k_before[:, slot]), f"real KV slot {slot} was corrupted"
        assert torch.equal(cache_pad.v[:, slot], v_before[:, slot]), f"real KV slot {slot} was corrupted"


@pytest.mark.gpu
@requires_cuda
def test_cuda_graph_decode_matches_eager_and_naive(models):
    _, model = models
    prompts = [[1, 2, 3, 4, 5, 6, 7], [8, 9, 10], [11, 12, 13, 14, 15]]
    params = SamplingParams(max_tokens=12, temperature=0.0)
    expected = [generate(model, p, params) for p in prompts]

    eng_eager = LLMEngine(
        copy.deepcopy(model).to("cuda"), num_blocks=64, block_size=4,
        scheduler_config=SchedulerConfig(max_num_seqs=8, max_num_batched_tokens=64),
        attn_backend="triton", enforce_eager=True,
    )
    eng_graph = LLMEngine(
        copy.deepcopy(model).to("cuda"), num_blocks=64, block_size=4,
        scheduler_config=SchedulerConfig(max_num_seqs=8, max_num_batched_tokens=64),
        attn_backend="triton", enforce_eager=False, graph_batch_sizes=[1, 2, 4, 8],
    )
    assert not eng_eager.use_cuda_graph
    assert eng_graph.use_cuda_graph
    eng_graph.capture_graphs()

    assert eng_eager.generate(prompts, params) == expected
    assert eng_graph.generate(prompts, params) == expected
    assert eng_graph.num_graph_steps > 0
    assert eng_graph.block_manager.num_free == 64
