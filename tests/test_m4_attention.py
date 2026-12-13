"""M4: faster attention backends must agree with the reference.

Without a GPU, Triton kernels run in its interpreter (TRITON_INTERPRET=1): slow but exact, so the
kernel's logic is tested here. With a GPU, the same tests compile the kernel for it, and the tests
marked gpu add real model shapes in fp16. One process can't do both: the interpreter is switched on
for the whole process before Triton is imported (see conftest.py).
"""

import copy
import os

import pytest
import torch

from conftest import CUDA, requires_cuda
from minserve.attention import attention_ref, attention_sdpa
from minserve.engine import LLMEngine
from minserve.naive import generate
from minserve.sampling import SamplingParams

KERNEL_DEVICE = "cuda" if CUDA else "cpu"  # where Triton runs in this process


@pytest.mark.parametrize("tq", [1, 5])
def test_sdpa_matches_ref(tq, device):
    torch.manual_seed(0)
    S, H, Hkv, D = 9, 4, 2, 16
    q, k, v = (torch.randn(n, h, D, device=device) for n, h in ((tq, H), (S, Hkv), (S, Hkv)))
    pos = torch.arange(S - tq, S, device=device)
    torch.testing.assert_close(attention_sdpa(q, k, v, pos), attention_ref(q, k, v, pos), atol=1e-5, rtol=1e-5)


def _check_kernel(H, Hkv, D, block_size, block_n, tables, queries, dtype, tol):
    """Run the kernel on scattered blocks and compare every query with attention_ref in fp32 on the
    gathered context. queries: list of (sequence, position)."""
    from minserve.kernels.paged_attention import paged_attention

    torch.manual_seed(0)
    dev = KERNEL_DEVICE
    num_blocks = max(b for t in tables for b in t) + 1
    k_cache = torch.randn(num_blocks * block_size, Hkv, D, device=dev).to(dtype)
    v_cache = torch.randn(num_blocks * block_size, Hkv, D, device=dev).to(dtype)
    q = torch.randn(len(queries), H, D, device=dev).to(dtype)
    width = max(len(t) for t in tables)
    bt = torch.tensor([t + [0] * (width - len(t)) for t in tables], dtype=torch.int32, device=dev)
    seq_idx = torch.tensor([s for s, _ in queries], dtype=torch.int32, device=dev)
    q_pos = torch.tensor([p for _, p in queries], dtype=torch.int32, device=dev)
    got = paged_attention(q, k_cache, v_cache, bt, seq_idx, q_pos, block_size, block_n=block_n)
    assert got.device.type == dev and got.dtype == dtype

    for i, (s, p) in enumerate(queries):
        ctx = torch.tensor([tables[s][j // block_size] * block_size + j % block_size for j in range(p + 1)], device=dev)
        want = attention_ref(q[i : i + 1].float(), k_cache[ctx].float(), v_cache[ctx].float(), torch.tensor([p], device=dev))
        torch.testing.assert_close(got[i : i + 1].float(), want, atol=tol, rtol=tol)


def test_triton_kernel_matches_ref():
    """Two sequences with scattered, out-of-order blocks: one prefilling 3 tokens, one decoding."""
    _check_kernel(H=4, Hkv=2, D=16, block_size=4, block_n=4,
                  tables=[[5, 1, 6], [2, 7]],  # seq 0 has 11 tokens, seq 1 has 6
                  queries=[(0, 8), (0, 9), (0, 10), (1, 5)], dtype=torch.float32, tol=1e-4)


@pytest.mark.gpu
@requires_cuda
def test_triton_kernel_gpu_real_shapes_fp16():
    """Qwen2.5-1.5B's attention shape (12 query heads, 2 kv heads, head_dim 128), 16-token blocks,
    fp16 as served. Contexts cross many blocks and end mid-block; one sequence decodes, one prefills
    its last 8 tokens, one is a single-token prompt. Too slow for the interpreter, so GPU only."""
    assert os.environ.get("TRITON_INTERPRET") != "1", "Triton is in interpreter mode: this would not test the GPU"
    g = torch.Generator().manual_seed(1)
    perm = torch.randperm(200, generator=g).tolist()  # physical blocks handed out in random order
    lens = [613, 300, 1]
    tables, i = [], 0
    for n in lens:
        nb = -(-n // 16)
        tables.append(perm[i : i + nb]); i += nb
    queries = [(0, 612)] + [(1, p) for p in range(292, 300)] + [(2, 0)]
    _check_kernel(H=12, Hkv=2, D=128, block_size=16, block_n=16, tables=tables, queries=queries,
                  dtype=torch.float16, tol=1e-2)


@pytest.mark.parametrize("backend", ["ref", "sdpa", "triton"])
def test_engine_with_backend_matches_naive(models, backend, device):
    if backend == "triton" and device != KERNEL_DEVICE:
        pytest.skip(f"Triton runs on {KERNEL_DEVICE} in this process (see module docstring)")
    _, model = models
    prompts = [[1, 2, 3, 4, 5, 6, 7], [8, 9], [10, 11, 12, 13]]
    params = SamplingParams(max_tokens=8)
    expected = [generate(model, p, params) for p in prompts]  # CPU reference
    engine = LLMEngine(copy.deepcopy(model).to(device), num_blocks=32, block_size=4, attn_backend=backend)
    assert engine.generate(prompts, params) == expected
