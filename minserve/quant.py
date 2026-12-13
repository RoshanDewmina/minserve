"""4-bit weight-only quantization: the reference for KERNEL_INTERFACE.md.

Everything here is slow on purpose. It defines the packed format; the Triton kernel in
/mnt/project-files/triton-kernel/ must match `quant_linear_ref` exactly on the same inputs.

Why weight-only 4-bit? In decode, each step reads every weight once to multiply it by a handful of
activations. Time is dominated by bytes moved, not flops. Storing weights in 4 bits instead of 16
moves 4x fewer bytes, so a good kernel can be up to ~4x faster on the weight-reading part. The
activations stay fp16, so accuracy loss comes only from rounding the weights.
"""

import torch
from torch import nn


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


class QuantLinear(nn.Module):
    """Drop-in for nn.Linear holding 4-bit weights. `backend` picks the matmul implementation."""

    def __init__(self, linear: nn.Linear, group_size: int = 128, backend: str = "ref"):
        super().__init__()
        qweight, scales, qzeros = quantize_weight(linear.weight.data, group_size)
        self.register_buffer("qweight", qweight)
        self.register_buffer("scales", scales)
        self.register_buffer("qzeros", qzeros)
        self.register_buffer("bias", None if linear.bias is None else linear.bias.data.clone())
        self.group_size, self.out_features = group_size, linear.out_features
        if backend == "triton":
            from triton_kernel import quant_linear  # provided by the kernel project
            self._fn = quant_linear
        else:
            self._fn = quant_linear_ref

    def forward(self, x):
        shape = x.shape
        y = self._fn(x.reshape(-1, shape[-1]), self.qweight, self.scales, self.qzeros, self.group_size, self.bias)
        return y.view(*shape[:-1], self.out_features)


def quantize_model(model: nn.Module, group_size: int = 128, backend: str = "ref") -> nn.Module:
    """Swap every linear inside the decoder layers for QuantLinear. Embeddings and lm_head stay fp16
    (standard practice: they are sensitive to rounding and lm_head is shared with embeddings in small models)."""
    for layer in model.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear):
                    setattr(parent, name, QuantLinear(child, group_size, backend))
    return model
