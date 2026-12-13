"""The 4-bit reference format in KERNEL_INTERFACE.md."""

import torch

from minserve.quant import dequantize_weight, quant_linear_ref, quantize_weight, unpack_int4


def test_bit_layout_matches_spec():
    # Hand-built weight whose quantized values are known: row k gets value k % 16.
    K, N, G = 128, 8, 128
    q_expected = (torch.arange(K) % 16)[:, None].expand(K, N).to(torch.int32)
    qweight = torch.zeros(K // 8, N, dtype=torch.int32)
    for p in range(K // 8):
        for i in range(8):
            qweight[p] |= q_expected[8 * p + i] << (4 * i)
    assert torch.equal(unpack_int4(qweight), q_expected)
    scales = torch.ones(K // G, N)
    zeros = torch.full((K // G, N), 8, dtype=torch.uint8)
    torch.testing.assert_close(dequantize_weight(qweight, scales, zeros, G), (q_expected - 8).float())


def test_roundtrip_error_is_small():
    torch.manual_seed(0)
    w = torch.randn(64, 256) * 0.02  # [N, K]
    qweight, scales, zeros = quantize_weight(w, 128)
    assert qweight.shape == (32, 64) and scales.shape == (2, 64) and zeros.shape == (2, 64)
    w_hat = dequantize_weight(qweight, scales, zeros, 128).t()
    # rounding error is at most half a step per weight
    step = scales.float().repeat_interleave(128, dim=0).t()
    assert ((w_hat - w).abs() <= step / 2 + 1e-6).all()


def test_quant_linear_ref_close_to_fp_linear():
    torch.manual_seed(0)
    lin = torch.nn.Linear(256, 64)
    lin.weight.data.normal_(0, 0.02)
    x = torch.randn(5, 256)
    qweight, scales, zeros = quantize_weight(lin.weight.data, 128)
    y = quant_linear_ref(x, qweight, scales, zeros, 128, lin.bias)
    rel = (y - lin(x)).norm() / lin(x).norm()
    assert rel < 0.1, rel  # 4-bit is lossy; this only checks we are in the right ballpark
