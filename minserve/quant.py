"""4-bit weight-only quantization: reference format and Triton kernel integration (KERNEL_INTERFACE.md).

Reference path (`backend="ref"`) defines the packed format and is slow on purpose.
Triton path (`backend="triton"`) calls `w4a16-triton-kernel` (`triton_kernel.configs.quant_linear_auto`
when available, picking tuned or heuristic configs across both tensor-core `quant_linear` and
decode `quant_linear_gemv`, with fallback to `triton_kernel.quant_linear`).

Why weight-only 4-bit? In decode, each step reads every weight once to multiply it by a handful of
activations. Time is dominated by bytes moved, not flops. Storing weights in 4 bits instead of 16
moves 4x fewer bytes, so a good kernel can be up to ~4x faster on the weight-reading part. The
activations stay fp16, so accuracy loss comes only from rounding the weights.
"""

from __future__ import annotations

import gc
import os
import sys
from pathlib import Path

import torch
from torch import nn

QUANT_BACKENDS = ("ref", "triton")


def quantize_weight(weight: torch.Tensor, group_size: int = 128):
    """weight: [N, K] (nn.Linear layout). Returns (qweight [K//8, N] int32, scales [K//G, N], qzeros [K//G, N] uint8).

    Asymmetric min/max quantization per group of `group_size` input channels:
        scale = (max - min) / 15,  zero = round(-min / scale),  q = clamp(round(w / scale) + zero, 0, 15)
    so dequant is (q - zero) * scale. Per-group scales matter: one outlier weight only hurts the
    precision of its own 128 neighbours, not the whole row.
    """
    N, K = weight.shape
    assert K % group_size == 0 and K % 8 == 0 and N % 8 == 0, "K must divide by group_size and 8, N by 8"
    w = weight.float().t().contiguous()  # [K, N]: kernel-friendly layout, groups run along K
    wg = w.view(K // group_size, group_size, N)
    w_min = wg.amin(dim=1).clamp(max=0)  # include 0 in the range so zero stays exactly representable
    w_max = wg.amax(dim=1).clamp(min=0)
    scales = ((w_max - w_min) / 15).clamp(min=1e-8)  # [K//G, N]
    zeros = torch.round(-w_min / scales).clamp(0, 15)
    q = torch.clamp(torch.round(wg / scales[:, None, :]) + zeros[:, None, :], 0, 15).to(torch.int32)
    q = q.view(K, N)

    # Pack 8 consecutive k-rows into one int32: row 8p+i goes to bits 4i..4i+3 of qweight[p].
    q = q.view(K // 8, 8, N)
    qweight = torch.zeros(K // 8, N, dtype=torch.int32, device=weight.device)
    for i in range(8):
        qweight |= q[:, i, :] << (4 * i)  # for i=7 this sets the sign bit; that is fine, it is just bits
    return qweight, scales.to(weight.dtype), zeros.to(torch.uint8)


def unpack_int4(qweight: torch.Tensor) -> torch.Tensor:
    """[K//8, N] int32 -> [K, N] int32 with values 0..15."""
    shifts = torch.arange(0, 32, 4, device=qweight.device, dtype=torch.int32)  # [8]
    q = (qweight[:, None, :] >> shifts[None, :, None]) & 0xF  # [K//8, 8, N]; & removes sign extension
    return q.reshape(-1, qweight.shape[1])


def dequantize_weight(qweight, scales, qzeros, group_size: int = 128) -> torch.Tensor:
    """Returns w [K, N] in fp32, where y = x @ w."""
    q = unpack_int4(qweight).float()
    g = torch.arange(q.shape[0], device=q.device) // group_size  # group index of each k-row
    return (q - qzeros.float()[g]) * scales.float()[g]


def quant_linear_ref(x, qweight, scales, qzeros, group_size: int = 128, bias=None) -> torch.Tensor:
    """The contract: y = x @ dequant(W) + bias, accumulated in fp32, returned in x.dtype."""
    y = x.float() @ dequantize_weight(qweight, scales, qzeros, group_size)
    if bias is not None:
        y = y + bias.float()
    return y.to(x.dtype)


def _import_triton_kernel():
    """Import `triton_kernel`, falling back to W4A16_KERNEL_DIR or sibling `w4a16-triton-kernel`."""
    try:
        import triton_kernel  # type: ignore
        return triton_kernel
    except ImportError:
        candidates: list[Path] = []
        env_dir = os.environ.get("W4A16_KERNEL_DIR")
        if env_dir:
            candidates.append(Path(env_dir))
        candidates.append(Path(__file__).resolve().parents[2] / "w4a16-triton-kernel")
        for cand in candidates:
            if (cand / "triton_kernel" / "__init__.py").is_file():
                s = str(cand)
                if s not in sys.path:
                    sys.path.insert(0, s)
                import triton_kernel  # type: ignore
                return triton_kernel
        raise ImportError(
            "triton_kernel not found; install w4a16-triton-kernel, add it to PYTHONPATH, "
            "or set W4A16_KERNEL_DIR"
        ) from None


def _resolve_triton_fn(tuned_table: str | dict | None = None):
    """Return (fn, uses_auto, loaded_table) for the W4A16 Triton backend."""
    _import_triton_kernel()
    try:
        from triton_kernel.configs import load_table, quant_linear_auto  # type: ignore
    except ImportError:
        from triton_kernel import quant_linear  # type: ignore
        if tuned_table is not None:
            raise RuntimeError("installed triton_kernel does not support tuned tables (missing triton_kernel.configs)")
        return quant_linear, False, None
    # Validate explicit path (or W4A16_TUNED env var) eagerly so a bad path fails at startup.
    loaded = load_table(tuned_table)
    return quant_linear_auto, True, loaded


class QuantLinear(nn.Module):
    """Drop-in for nn.Linear holding 4-bit weights. `backend` picks the matmul implementation."""

    def __init__(
        self,
        linear: nn.Linear,
        group_size: int = 128,
        backend: str = "ref",
        tuned_table: str | dict | None = None,
        allow_split_k: bool = True,
    ):
        super().__init__()
        if backend not in QUANT_BACKENDS:
            raise ValueError(f"unsupported quant backend {backend!r}; expected one of {QUANT_BACKENDS}")
        qweight, scales, qzeros = quantize_weight(linear.weight.data, group_size)
        self.register_buffer("qweight", qweight)
        self.register_buffer("scales", scales)
        self.register_buffer("qzeros", qzeros)
        self.register_buffer("bias", None if linear.bias is None else linear.bias.data.clone())
        self.group_size, self.out_features = group_size, linear.out_features
        self.backend = backend
        self._allow_split_k = allow_split_k
        self._tuned_table = None
        self._uses_auto = False
        if backend == "triton":
            fn, uses_auto, loaded = _resolve_triton_fn(tuned_table)
            self._fn = fn
            self._uses_auto = uses_auto
            self._tuned_table = loaded
        else:
            self._fn = quant_linear_ref

    def forward(self, x):
        shape = x.shape
        x_2d = x.reshape(-1, shape[-1]).contiguous()
        if self._uses_auto:
            y = self._fn(
                x_2d, self.qweight, self.scales, self.qzeros, self.group_size, self.bias,
                table=self._tuned_table, allow_split_k=self._allow_split_k,
            )
        else:
            y = self._fn(x_2d, self.qweight, self.scales, self.qzeros, self.group_size, self.bias)
        return y.view(*shape[:-1], self.out_features)


def quantize_model(
    model: nn.Module,
    group_size: int = 128,
    backend: str = "ref",
    device: str | torch.device | None = None,
    tuned_table: str | dict | None = None,
    allow_split_k: bool = True,
) -> nn.Module:
    """Swap every linear inside the decoder layers for QuantLinear layer-by-layer.

    Embeddings and lm_head stay fp16 (sensitive to rounding, and lm_head is tied with embeddings
    in small models). When `device` is given (e.g. "cuda"), each quantized layer is moved to
    `device` immediately and its fp16 weight is freed before the next layer is quantized, so
    7B models quantize on CPU and fit cleanly on a 12 GB GPU without ever putting fp16 weights
    on the GPU.
    """
    if backend not in QUANT_BACKENDS:
        raise ValueError(f"unsupported quant backend {backend!r}; expected one of {QUANT_BACKENDS}")
    loaded_table = None
    if backend == "triton":
        _, _, loaded_table = _resolve_triton_fn(tuned_table)

    for layer in model.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear):
                    q_lin = QuantLinear(
                        child, group_size=group_size, backend=backend,
                        tuned_table=loaded_table, allow_split_k=allow_split_k,
                    )
                    if device is not None:
                        q_lin = q_lin.to(device)
                    setattr(parent, name, q_lin)
                    del child
        if device is not None:
            layer.input_layernorm.to(device)
            layer.post_attention_layernorm.to(device)

    if device is not None:
        model.model.embed_tokens.to(device)
        model.model.norm.to(device)
        model.lm_head.to(device)
        if getattr(model, "cfg", None) is not None and model.cfg.tie_word_embeddings:
            model.lm_head.weight = model.model.embed_tokens.weight

    return model


def load_quantized_model(
    name_or_path: str,
    dtype: torch.dtype = torch.float16,
    device: str | torch.device = "cpu",
    group_size: int = 128,
    backend: str = "triton",
    tuned_table: str | dict | None = None,
    allow_split_k: bool = True,
):
    """Load a Hugging Face model on CPU, quantize decoder linears layer-by-layer, and move to `device`.

    Peak GPU memory never exceeds the quantized model size (critical for 7B on a 12 GB GPU).
    """
    from .model import CausalLM

    # Validate backend / tuned table before spending time loading multi-GB checkpoints.
    if backend not in QUANT_BACKENDS:
        raise ValueError(f"unsupported quant backend {backend!r}; expected one of {QUANT_BACKENDS}")
    if backend == "triton":
        _resolve_triton_fn(tuned_table)

    model = CausalLM.from_pretrained(name_or_path, dtype=dtype, device="cpu")
    quantize_model(
        model, group_size=group_size, backend=backend, device=device,
        tuned_table=tuned_table, allow_split_k=allow_split_k,
    )
    gc.collect()
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    return model.eval()
