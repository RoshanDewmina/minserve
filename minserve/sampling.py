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

    Single-sequence reference used by naive.py and unit tests. Engine steps call `sample_batch`
    to sample a whole decode/prefill batch in vectorized tensor ops with one device-to-host sync.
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


def sample_batch(
    logits: torch.Tensor,
    params_list: list[SamplingParams],
    generators: list[torch.Generator | None] | None = None,
) -> list[int]:
    """Vectorized batched sampling for [B, vocab] logits.

    Does one device-to-host transfer (`.tolist()`) per step for greedy and unseeded stochastic
    batches, avoiding N separate kernel launches and N `.item()` syncs. Preserves exact per-sequence
    `SamplingParams` (including mixed greedy + stochastic and seeded per-request generators).
    """
    B = logits.shape[0]
    if B == 0:
        return []
    assert len(params_list) == B
    if generators is not None:
        assert len(generators) == B

    # Fast path: all greedy -> single argmax kernel + single .tolist() transfer.
    is_greedy = [p.temperature == 0.0 for p in params_list]
    if all(is_greedy):
        return logits.argmax(dim=-1).tolist()

    device = logits.device
    V = logits.shape[-1]
    stoch_indices = [i for i, g in enumerate(is_greedy) if not g]
    all_stoch = len(stoch_indices) == B
    work = logits if all_stoch else logits[stoch_indices]

    # 1. Temperature scaling (vectorized across stochastic rows).
    temps = [params_list[i].temperature for i in stoch_indices]
    if all(t == temps[0] for t in temps):
        if temps[0] != 1.0:
            work = work / temps[0]
    else:
        t_tensor = torch.tensor(temps, device=device, dtype=work.dtype)[:, None]
        work = work / t_tensor

    # 2. Top-k filtering (vectorized).
    ks = [params_list[i].top_k for i in stoch_indices]
    if any(k > 0 for k in ks):
        if all(k == ks[0] for k in ks):
            k_eff = min(ks[0], V)
            kth = torch.topk(work, k_eff, dim=-1).values[:, -1:]
            work = work.masked_fill(work < kth, float("-inf"))
        else:
            max_k = min(max(ks), V)
            top_vals = torch.topk(work, max_k, dim=-1).values
            k_idx = torch.tensor([min(k, V) - 1 if k > 0 else 0 for k in ks], device=device, dtype=torch.long)
            kth = top_vals[torch.arange(len(stoch_indices), device=device), k_idx].unsqueeze(-1)
            has_topk = torch.tensor([k > 0 for k in ks], device=device, dtype=torch.bool).unsqueeze(-1)
            work = work.masked_fill(has_topk & (work < kth), float("-inf"))

    # 3. Top-p (nucleus) filtering (vectorized, scattering back to original vocab order).
    ps = [params_list[i].top_p for i in stoch_indices]
    if any(p < 1.0 for p in ps):
        sorted_logits, sorted_idx = torch.sort(work, dim=-1, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cum = sorted_probs.cumsum(dim=-1)
        if all(p == ps[0] for p in ps):
            drop = (cum - sorted_probs) >= ps[0]
        else:
            p_thresh = torch.tensor(ps, device=device, dtype=sorted_probs.dtype)[:, None]
            drop = ((cum - sorted_probs) >= p_thresh) & (p_thresh < 1.0)
        drop_mask = torch.zeros_like(drop).scatter_(1, sorted_idx, drop)
        work = work.masked_fill(drop_mask, float("-inf"))

    probs = torch.softmax(work, dim=-1)

    stoch_gens = [None] * len(stoch_indices) if generators is None else [generators[i] for i in stoch_indices]
    if all(g is None for g in stoch_gens):
        sampled = torch.multinomial(probs, 1).squeeze(-1)
        if all_stoch:
            return sampled.tolist()
        out = logits.argmax(dim=-1)
        out[torch.tensor(stoch_indices, device=device, dtype=torch.long)] = sampled
        return out.tolist()

    # Seeded rows need per-request torch.Generator calls; batch everything else on device.
    result = [0] * B
    greedy_indices = [i for i, g in enumerate(is_greedy) if g]
    if greedy_indices:
        greedy_toks = logits[greedy_indices].argmax(dim=-1).tolist()
        for i, tok in zip(greedy_indices, greedy_toks):
            result[i] = tok

    unseeded_pos = [j for j, g in enumerate(stoch_gens) if g is None]
    if unseeded_pos:
        unseeded_toks = torch.multinomial(probs[unseeded_pos], 1).squeeze(-1).tolist()
        for j, tok in zip(unseeded_pos, unseeded_toks):
            result[stoch_indices[j]] = tok

    seeded_pos = [j for j, g in enumerate(stoch_gens) if g is not None]
    # Bulk-transfer any rows whose generator lives on a different device (typically CPU) in one sync.
    diff_dev = [j for j in seeded_pos if stoch_gens[j].device != probs.device]
    cpu_probs_map: dict[int, torch.Tensor] = {}
    if diff_dev:
        transferred = probs[diff_dev].cpu()
        for idx_k, j in enumerate(diff_dev):
            cpu_probs_map[j] = transferred[idx_k]

    for j in seeded_pos:
        row_probs = cpu_probs_map.get(j, probs[j])
        result[stoch_indices[j]] = int(torch.multinomial(row_probs, 1, generator=stoch_gens[j]))

    return result
