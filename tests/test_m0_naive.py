"""M0: our hand-written model and naive generate agree with Hugging Face."""

import torch

from minserve.kv_cache import ContiguousKVCache
from minserve.naive import generate
from minserve.sampling import SamplingParams


def _full_forward(model, ids):
    """Forward the whole sequence from an empty cache; return logits for every position."""
    cfg = model.cfg
    cache = ContiguousKVCache(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim, len(ids), torch.float32)
    pos = torch.arange(len(ids))
    cache.begin_forward(pos)
    h = model(torch.tensor(ids), pos, cache)
    cache.end_forward()
    return model.compute_logits(h)


def test_logits_match_hf(models):
    hf, ours = models
    ids = torch.randint(0, 128, (37,)).tolist()
    expected = hf(torch.tensor([ids])).logits[0]
    torch.testing.assert_close(_full_forward(ours, ids), expected, atol=1e-4, rtol=1e-4)


def test_cached_decode_equals_recompute(models):
    """The KV cache is an optimization: decoding token by token from the cache must give the
    same logits as recomputing the whole prefix from scratch."""
    _, ours = models
    ids = torch.randint(0, 128, (20,)).tolist()
    reference = _full_forward(ours, ids)  # no reuse at all

    cfg = ours.cfg
    cache = ContiguousKVCache(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim, len(ids), torch.float32)
    split = 8  # prefill 8 tokens, then decode the remaining 12 one at a time
    pos = torch.arange(split)
    cache.begin_forward(pos)
    rows = [ours.compute_logits(ours(torch.tensor(ids[:split]), pos, cache))]
    cache.end_forward()
    for t in range(split, len(ids)):
        pos = torch.tensor([t])
        cache.begin_forward(pos)
        rows.append(ours.compute_logits(ours(torch.tensor([ids[t]]), pos, cache)))
        cache.end_forward()
    torch.testing.assert_close(torch.cat(rows), reference, atol=1e-4, rtol=1e-4)


def test_greedy_generate_matches_hf(models):
    hf, ours = models
    prompt = torch.randint(0, 128, (12,)).tolist()
    expected = hf.generate(
        torch.tensor([prompt]), max_new_tokens=24, do_sample=False,
        eos_token_id=None, pad_token_id=0,
    )[0, len(prompt):].tolist()
    got = generate(ours, prompt, SamplingParams(max_tokens=24, temperature=0.0))
    assert got == expected


def test_sampling_is_reproducible_with_seed(models):
    _, ours = models
    prompt = [1, 2, 3, 4]
    p = SamplingParams(max_tokens=16, temperature=0.8, top_k=50, top_p=0.9, seed=123)
    assert generate(ours, prompt, p) == generate(ours, prompt, p)


def test_stops_on_stop_token(models):
    _, ours = models
    prompt = [5, 6, 7]
    first = generate(ours, prompt, SamplingParams(max_tokens=10))
    stop_at = first[3]
    out = generate(ours, prompt, SamplingParams(max_tokens=10, stop_token_ids=[stop_at]))
    assert out[-1] == stop_at and len(out) == first.index(stop_at) + 1


def test_rope_angles_stay_exact_in_fp16(models):
    """model.half() used to round RoPE's inverse frequencies to fp16. The angle is position times
    frequency, so the error grows with position: wrong tokens on long prompts. The cos/sin must
    match a float64 computation to fp16 output precision at any position."""
    _, ours = models
    half = ours.to(torch.float16)
    rot = half.model.rotary
    pos = torch.tensor([0, 1, 1000, 4000, 32000])
    cos, sin = rot(pos, torch.float16)
    D, theta = rot.head_dim, rot.theta
    inv = 1.0 / theta ** (torch.arange(0, D, 2, dtype=torch.float64) / D)
    ang = pos.double()[:, None] * inv[None, :]
    ang = torch.cat([ang, ang], dim=-1)
    torch.testing.assert_close(cos.double(), ang.cos(), atol=2e-3, rtol=0)
    torch.testing.assert_close(sin.double(), ang.sin(), atol=2e-3, rtol=0)
