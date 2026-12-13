"""Tiny randomly initialized models. No downloads: tests run offline on a CPU in seconds.

Random weights are enough to check the math: if our forward matches HF's on random weights, it
matches on real ones too (same code path). fp32 so differences mean bugs, not rounding.
"""

import os
import shutil

# Triton kernels run in Triton's CPU interpreter when there is no NVIDIA GPU. The variable must be
# set before anything imports triton (torch and transformers may), hence here at the very top, which
# is also why the GPU check can't ask torch. /dev/dxg is the GPU device inside WSL2, where
# nvidia-smi lives in /usr/lib/wsl/lib and may not be on PATH.
HAS_NVIDIA = shutil.which("nvidia-smi") is not None or any(
    os.path.exists(p) for p in ("/dev/nvidia0", "/dev/dxg", "/usr/lib/wsl/lib/nvidia-smi"))
if not HAS_NVIDIA:
    os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest  # noqa: E402
import torch  # noqa: E402
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

from minserve.model import CausalLM

TINY = dict(
    vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=2,  # GQA, 2 query heads per kv head
    max_position_embeddings=512,
    # Default init (std 0.02) makes a tiny random model nearly ignore attention, so greedy output
    # would look right even with broken attention. Larger weights make every token depend on context.
    initializer_range=0.2,
)


def _build(kind: str, tie: bool):
    torch.manual_seed(0)
    if kind == "llama":
        hf = LlamaForCausalLM(LlamaConfig(**TINY, tie_word_embeddings=tie))
    else:
        hf = Qwen2ForCausalLM(Qwen2Config(**TINY, tie_word_embeddings=tie))
    hf = hf.float().eval()
    return hf, CausalLM.from_hf_model(hf)


CUDA = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA, reason="no CUDA GPU")


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=[pytest.mark.gpu, requires_cuda])])
def device(request):
    """Run a test once on the CPU and once on the GPU (skipped, and listed by -rs, without one)."""
    return request.param


@pytest.fixture(params=[("llama", False), ("qwen2", True)], ids=["llama", "qwen2-tied"])
def models(request):
    """(hf_model, our_model) pair with identical weights."""
    return _build(*request.param)
