"""A Llama/Qwen2-style decoder written out by hand.

Why not just call Hugging Face's model? Because the whole point of a serving engine is to control
how attention reads and writes the KV cache. HF's model owns its own cache format. Ours delegates
every attention call to a `kv_cache` object (see kv_cache.py), so we can swap a contiguous cache
(M0) for a paged one (M1) without touching this file.

Module names deliberately mirror HF's (`model.layers.0.self_attn.q_proj`, ...) so HF weights load
with a plain `load_state_dict`.

Shapes in this file use a "flattened" layout with no batch dimension:
    T = number of tokens in this forward pass (all sequences concatenated)
    H = query heads, Hkv = key/value heads (GQA: Hkv divides H), D = head_dim
A batch of sequences is just one long row of tokens plus metadata saying which token belongs to
which sequence. That is how vLLM does it, and it is why we never pad.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    attention_bias: bool  # Qwen2 has biases on q/k/v; Llama does not
    tie_word_embeddings: bool  # small models reuse the embedding matrix as the output layer

    @classmethod
    def from_hf(cls, hf_config) -> "ModelConfig":
        if hf_config.model_type not in ("llama", "qwen2"):
            raise ValueError(f"unsupported model_type {hf_config.model_type!r}")
        rope = getattr(hf_config, "rope_parameters", None) or {}
        if rope.get("rope_type", "default") != "default":
            # Llama 3.x uses a scaled RoPE ("llama3"); not implemented yet, so fail loudly
            # instead of silently producing wrong logits.
            raise NotImplementedError(f"rope_type {rope.get('rope_type')!r} not supported yet")
        theta = rope.get("rope_theta", getattr(hf_config, "rope_theta", 10000.0))
        heads = hf_config.num_attention_heads
        head_dim = getattr(hf_config, "head_dim", None) or hf_config.hidden_size // heads
        if hf_config.model_type == "qwen2":
            bias = True
        else:
            bias = getattr(hf_config, "attention_bias", False)
        return cls(
            vocab_size=hf_config.vocab_size,
            hidden_size=hf_config.hidden_size,
            intermediate_size=hf_config.intermediate_size,
            num_layers=hf_config.num_hidden_layers,
            num_heads=heads,
            num_kv_heads=hf_config.num_key_value_heads,
            head_dim=head_dim,
            rms_norm_eps=hf_config.rms_norm_eps,
            rope_theta=theta,
            attention_bias=bias,
            tie_word_embeddings=getattr(hf_config, "tie_word_embeddings", False),
        )


class RMSNorm(nn.Module):
    """x / rms(x) * weight. Cheaper than LayerNorm: no mean subtraction, no bias.

    Computed in fp32 because squaring fp16 activations can overflow.
    """

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


class RotaryEmbedding(nn.Module):
    """Rotary position embedding (RoPE).

    Position is not added to the token embedding. Instead each pair of channels in q and k is
    rotated by an angle proportional to the token's position. The dot product q.k then depends
    only on the *difference* of positions, which is what attention cares about.

    Serving consequence: k is rotated once, when it is written to the cache, using that token's
    absolute position. So every token must be given its true position, even in a batch where
    sequences are at different lengths. That is why `positions` is an explicit input everywhere.
    """

    def __init__(self, head_dim: int, theta: float):
        super().__init__()
        self.head_dim, self.theta = head_dim, theta
        # Not a registered buffer on purpose: model.half() / .to(torch.float16) casts every buffer,
        # and an fp16 inv_freq is off by up to ~0.05% per channel. The angle is position * inv_freq,
        # so that error grows with position: at a few thousand tokens the rotation is visibly wrong
        # and long prompts decode to different tokens. Kept in fp32, cached per device.
        self._inv_freq: dict[torch.device, torch.Tensor] = {}

    def inv_freq(self, device) -> torch.Tensor:
        device = torch.device(device)
        if device not in self._inv_freq:
            exponents = torch.arange(0, self.head_dim, 2, dtype=torch.float64) / self.head_dim
            self._inv_freq[device] = (1.0 / self.theta ** exponents).float().to(device)
        return self._inv_freq[device]

    def forward(self, positions: torch.Tensor, dtype: torch.dtype):
        # fp32 angles: positions up to 2^24 are exact in fp32, and fp32 sin/cos of large angles is
        # what Hugging Face computes too.
        freqs = positions.float()[:, None] * self.inv_freq(positions.device)[None, :]  # [T, D/2]
        emb = torch.cat([freqs, freqs], dim=-1)  # [T, D] (HF's "rotate_half" layout)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [T, heads, D]; cos/sin: [T, D] -> broadcast over heads
    return x * cos[:, None, :] + rotate_half(x) * sin[:, None, :]


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.h, self.hkv, self.d = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, self.h * self.d, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, self.hkv * self.d, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, self.hkv * self.d, bias=cfg.attention_bias)
        self.o_proj = nn.Linear(self.h * self.d, cfg.hidden_size, bias=False)

    def forward(self, x, cos, sin, kv_cache):
        T = x.shape[0]
        q = self.q_proj(x).view(T, self.h, self.d)
        k = self.k_proj(x).view(T, self.hkv, self.d)
        v = self.v_proj(x).view(T, self.hkv, self.d)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        # The cache object stores this step's k/v and returns attention over everything the
        # sequence has seen so far. This one call is where M0, M1 and M2 differ.
        out = kv_cache.attend(self.layer_idx, q, k, v)  # [T, H, D]
        return self.o_proj(out.reshape(T, self.h * self.d))


class MLP(nn.Module):
    """SwiGLU: down(silu(gate(x)) * up(x))."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.self_attn = Attention(cfg, layer_idx)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, x, cos, sin, kv_cache):
        # Pre-norm residual blocks: x + f(norm(x)).
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, kv_cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class Backbone(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(cfg, i) for i in range(cfg.num_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.rotary = RotaryEmbedding(cfg.head_dim, cfg.rope_theta)


class CausalLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.model = Backbone(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, kv_cache) -> torch.Tensor:
        """input_ids, positions: [T] (int64). Returns final hidden states [T, hidden].

        Returns hidden states, not logits: in prefill we only need logits for the *last* token of
        each sequence. Projecting all T tokens onto a 150k-word vocabulary would be the single
        biggest waste in the forward pass. Call `compute_logits` on the rows you need.
        """
        x = self.model.embed_tokens(input_ids)
        cos, sin = self.model.rotary(positions, x.dtype)
        for layer in self.model.layers:
            x = layer(x, cos, sin, kv_cache)
        return self.model.norm(x)

    @torch.inference_mode()
    def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden).float()

    @classmethod
    def from_hf_model(cls, hf_model) -> "CausalLM":
        """Copy weights out of an already-loaded HF model (same parameter names)."""
        cfg = ModelConfig.from_hf(hf_model.config)
        model = cls(cfg).to(dtype=hf_model.dtype)
        state = {k: v for k, v in hf_model.state_dict().items() if "rotary_emb" not in k}
        if cfg.tie_word_embeddings:
            state.pop("lm_head.weight", None)
        missing, unexpected = model.load_state_dict(state, strict=False)
        missing = [m for m in missing if not (cfg.tie_word_embeddings and m == "lm_head.weight")]
        if missing or unexpected:
            raise RuntimeError(f"weight mismatch: missing={missing} unexpected={unexpected}")
        return model.eval()

    @classmethod
    def from_pretrained(cls, name_or_path: str, dtype=torch.float16, device="cpu") -> "CausalLM":
        from transformers import AutoModelForCausalLM

        hf = AutoModelForCausalLM.from_pretrained(name_or_path, dtype=dtype, low_cpu_mem_usage=True)
        cfg = ModelConfig.from_hf(hf.config)
        with torch.device("meta"):
            model = cls(cfg)
        state = {k: v for k, v in hf.state_dict().items() if "rotary_emb" not in k}
        if cfg.tie_word_embeddings:
            state.pop("lm_head.weight", None)
        missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
        missing = [m for m in missing if not (cfg.tie_word_embeddings and m == "lm_head.weight")]
        if missing or unexpected:
            raise RuntimeError(f"weight mismatch: missing={missing} unexpected={unexpected}")
        if cfg.tie_word_embeddings:
            model.lm_head.weight = model.model.embed_tokens.weight
        del hf, state
        return model.to(device).eval()
