"""First thing to run on a new GPU machine. Takes under a minute, downloads nothing.

    python gpu/check_gpu.py

Checks, in order, and stops at the first failure with the likely cause:
  1. PyTorch sees the GPU and was built for its architecture (RTX 50 series = sm_120, needs a
     PyTorch build with CUDA 12.8 or newer).
  2. Triton can compile and run a kernel on it (the 4-bit kernel and M4 attention depend on this).
  3. Our engine on the GPU gives the same greedy tokens as the CPU reference.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1]))


def step(msg):
    print(f"[check] {msg}", flush=True)


def main():
    step(f"torch {torch.__version__}, built for CUDA {torch.version.cuda}")
    if not torch.cuda.is_available():
        sys.exit("FAIL: torch.cuda.is_available() is False. On WSL2: is the Windows NVIDIA driver installed, "
                 "and was a CUDA build of PyTorch installed (not the CPU one)?")
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    arch = f"sm_{cap[0]}{cap[1]}"
    free, total = torch.cuda.mem_get_info()
    step(f"GPU {name}, {arch}, {free / 2**30:.1f} of {total / 2**30:.1f} GiB free")
    if arch not in torch.cuda.get_arch_list():
        sys.exit(f"FAIL: this PyTorch has kernels for {torch.cuda.get_arch_list()}, not {arch}. "
                 "Install a PyTorch build with CUDA 12.8 or newer.")

    try:
        import triton
        import triton.language as tl

        @triton.jit
        def add_one(x_ptr, n, BLOCK: tl.constexpr):
            offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n
            tl.store(x_ptr + offs, tl.load(x_ptr + offs, mask=mask) + 1, mask=mask)

        x = torch.zeros(1000, device="cuda")
        add_one[(4,)](x, 1000, BLOCK=256)
        assert torch.all(x == 1)
        step(f"triton {triton.__version__} compiled and ran a kernel")
    except Exception as e:  # noqa: BLE001
        sys.exit(f"FAIL: Triton could not run a kernel: {e!r}")

    from transformers import LlamaConfig, LlamaForCausalLM

    from minserve.engine import LLMEngine
    from minserve.model import CausalLM
    from minserve.naive import generate
    from minserve.sampling import SamplingParams

    torch.manual_seed(0)
    hf = LlamaForCausalLM(LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, initializer_range=0.2)).float().eval()
    cpu_model = CausalLM.from_hf_model(hf)
    gpu_model = CausalLM.from_hf_model(hf).cuda()
    prompts = [[1, 2, 3], [4, 5, 6, 7, 8], [9]]
    params = SamplingParams(max_tokens=16)
    expected = [generate(cpu_model, p, params) for p in prompts]
    got = LLMEngine(gpu_model, num_blocks=64, block_size=4).generate(prompts, params)
    if got != expected:
        sys.exit("FAIL: engine on GPU disagrees with the CPU reference")
    step("engine on GPU matches the CPU reference")
    print("OK")


if __name__ == "__main__":
    main()
