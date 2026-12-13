"""Turning logits into the next token."""

from dataclasses import dataclass, field

import torch


@dataclass
class SamplingParams:
    max_tokens: int = 64
    temperature: float = 0.0  # 0 means greedy (argmax)
    top_k: int = 0  # 0 = off
    top_p: float = 1.0  # 1.0 = off
    stop_token_ids: list[int] = field(default_factory=list)
    ignore_eos: bool = False  # benchmarks set this so every request produces exactly max_tokens
    seed: int | None = None

    def __post_init__(self):
        # Reject nonsense at the door. A bad value that gets into a running batch either crashes
        # the step (and with it every other request) or silently does something odd.
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0 (0 = off)")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")


def sample(logits: torch.Tensor, params: SamplingParams, generator: torch.Generator | None = None) -> int:
    """logits: [vocab] fp32 for ONE sequence. Returns a token id.

    Kept per-sequence on purpose: each request can have different sampling settings. A batched
    sampler is a later optimization.
    """
    if params.temperature == 0.0:
        return int(torch.argmax(logits))
    logits = logits / params.temperature
    if params.top_k > 0:
        kth = torch.topk(logits, params.top_k).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if params.top_p < 1.0:
        sorted_logits, idx = torch.sort(logits, descending=True)
        cum = torch.softmax(sorted_logits, dim=-1).cumsum(-1)
        # drop tokens once the mass *before* them already reaches top_p (always keeps the top one)
        drop = (cum - torch.softmax(sorted_logits, dim=-1)) >= params.top_p
        logits[idx[drop]] = float("-inf")
    probs = torch.softmax(logits, dim=-1)
    if generator is not None and generator.device != probs.device:
        probs = probs.cpu()  # a request's seeded generator lives on the CPU; sample where it lives
    return int(torch.multinomial(probs, 1, generator=generator))
