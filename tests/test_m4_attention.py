"""M4: faster attention backends must agree with the reference.

Without a GPU, Triton kernels run in its interpreter (TRITON_INTERPRET=1): slow but exact, so the
kernel's logic is tested here and only its speed needs the GPU.
"""

import pytest
import torch

from minserve.attention import attention_ref, attention_sdpa
from minserve.engine import LLMEngine
from minserve.naive import generate
from minserve.sampling import SamplingParams

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.mark.parametrize("tq", [1, 5])
def test_sdpa_matches_ref(tq):
    torch.manual_seed(0)
    S, H, Hkv, D = 9, 4, 2, 16
    q, k, v = torch.randn(tq, H, D), torch.randn(S, Hkv, D), torch.randn(S, Hkv, D)
    pos = torch.arange(S - tq, S)
    torch.testing.assert_close(attention_sdpa(q, k, v, pos), attention_ref(q, k, v, pos), atol=1e-5, rtol=1e-5)


def test_triton_kernel_matches_ref():
    """Two sequences with scattered, out-of-order blocks: one prefilling 3 tokens, one decoding."""
    from minserve.kernels.paged_attention import paged_attention

    torch.manual_seed(0)
    B, H, Hkv, D, num_blocks = 4, 4, 2, 16, 8
    k_cache = torch.randn(num_blocks * B, Hkv, D, device=DEVICE)
    v_cache = torch.randn(num_blocks * B, Hkv, D, device=DEVICE)
    tables = [[5, 1, 6], [2, 7]]  # seq 0 has 11 tokens, seq 1 has 6
    queries = [(0, 8), (0, 9), (0, 10), (1, 5)]  # (sequence, position): seq 0 prefill tail, seq 1 decode
    q = torch.randn(len(queries), H, D, device=DEVICE)

    bt = torch.tensor([[5, 1, 6], [2, 7, 0]], dtype=torch.int32, device=DEVICE)
    seq_idx = torch.tensor([s for s, _ in queries], dtype=torch.int32, device=DEVICE)
    q_pos = torch.tensor([p for _, p in queries], dtype=torch.int32, device=DEVICE)
    got = paged_attention(q, k_cache, v_cache, bt, seq_idx, q_pos, B, block_n=4)

    for i, (s, p) in enumerate(queries):
        ctx = torch.tensor([tables[s][j // B] * B + j % B for j in range(p + 1)], device=DEVICE)
        want = attention_ref(q[i : i + 1], k_cache[ctx], v_cache[ctx], torch.tensor([p], device=DEVICE))
        torch.testing.assert_close(got[i : i + 1], want, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("backend", ["sdpa", "triton"])
def test_engine_with_backend_matches_naive(models, backend):
    _, model = models
    prompts = [[1, 2, 3, 4, 5, 6, 7], [8, 9], [10, 11, 12, 13]]
    params = SamplingParams(max_tokens=8)
    expected = [generate(model, p, params) for p in prompts]
    engine = LLMEngine(model.to(DEVICE), num_blocks=32, block_size=4, attn_backend=backend)
    assert engine.generate(prompts, params) == expected
