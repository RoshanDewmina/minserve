"""M0: generate for one request at a time. The baseline everything else is measured against.

Two phases, which have very different performance and which every later milestone treats
separately:

  prefill  one forward over the whole prompt (T = prompt length). Lots of tokens at once, so the
           matmuls are big and the GPU is busy computing: compute-bound. Produces the first token,
           so its duration is most of the time-to-first-token (TTFT).
  decode   one forward per new token (T = 1). Each step reads every weight and the whole KV cache
           to do a tiny amount of math: memory-bound. Its duration is the time-per-output-token
           (TPOT).

The serving problem in one sentence: decode wastes the GPU's compute, so we want many sequences
decoding together (batching), and the thing that limits how many is KV cache memory (paging).
"""

import torch

from .kv_cache import ContiguousKVCache
from .model import CausalLM
from .sampling import SamplingParams, sample


def generate(model: CausalLM, prompt_ids: list[int], params: SamplingParams, eos_token_id=None) -> list[int]:
    cfg = model.cfg
    device = model.lm_head.weight.device
    dtype = model.lm_head.weight.dtype
    cache = ContiguousKVCache(
        cfg.num_layers, cfg.num_kv_heads, cfg.head_dim,
        max_len=len(prompt_ids) + params.max_tokens, dtype=dtype, device=device,
    )
    gen = torch.Generator(device=device).manual_seed(params.seed) if params.seed is not None else None
    stop = set(params.stop_token_ids)
    if eos_token_id is not None and not params.ignore_eos:
        stop.add(eos_token_id)

    output: list[int] = []
    input_ids = torch.tensor(prompt_ids, device=device)  # prefill: the whole prompt at once
    positions = torch.arange(len(prompt_ids), device=device)
    while True:
        cache.begin_forward(positions)
        hidden = model(input_ids, positions, cache)
        cache.end_forward()
        logits = model.compute_logits(hidden[-1])  # only the last token predicts the next one
        token = sample(logits, params, gen)
        output.append(token)
        if token in stop or len(output) >= params.max_tokens:
            return output
        # decode: feed back just the new token, at the next position
        input_ids = torch.tensor([token], device=device)
        positions = torch.tensor([cache.length], device=device)
