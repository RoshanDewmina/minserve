# Running on your own GPU (RTX 5070, 12 GB)

No rental needed. Everything here runs on your PC; nothing costs money.

## What the RTX 5070 means for this project

| fact | consequence |
|---|---|
| Blackwell consumer chip, `sm_120` | needs PyTorch built with CUDA 12.8 or newer (PyTorch 2.7+). The current PyPI wheel (torch 2.15, CUDA 13.2) includes sm_120. |
| 12 GB, shared with the Windows display | eval model is Qwen2.5-1.5B-Instruct (3.1 GB fp16). Qwen2.5-3B (6.2 GB) is a possible second point. 7B only fits with 4-bit weights, which is the kernel project's job. vLLM gets `--gpu-memory-utilization 0.75`, not 0.9. |
| FlashAttention had no sm_120 support in an early-2026 vLLM user report | M4 attention plan changes: PyTorch's SDPA first, then our own Triton paged-attention kernel (vLLM's `TRITON_ATTN` backend does the same on these cards). Better for learning anyway. |
| Consumer card, one GPU | numbers are valid as a relative comparison (ours vs vLLM on identical hardware), not as datacenter throughput. Say so in the README. |

Versions are as of 13 Dec 2026 and should be checked by `gpu/check_gpu.py` on the real machine,
not assumed.

## If your PC runs Windows: use WSL2

vLLM does not run natively on Windows. WSL2 gives a real Linux with the GPU passed through.
Steps from NVIDIA's CUDA on WSL guide:

1. Update the normal **Windows** NVIDIA driver (GeForce driver). This is the only GPU driver you
   install. Never install an NVIDIA driver inside WSL; the Windows one is mapped in.
2. In PowerShell: `wsl --install` (Ubuntu by default), reboot if asked, then `wsl --update`.
3. Open Ubuntu. `nvidia-smi` should list the RTX 5070. (In WSL, `nvidia-smi` can't show GPU
   utilization or process lists; that is a WSL limitation, not a problem.)
4. You do not need the CUDA toolkit for this project: PyTorch, Triton and vLLM wheels bring their
   own CUDA runtime. If you ever do install it, use the WSL-Ubuntu package or `cuda-toolkit-12-x`/`13-x`,
   never the `cuda` or `cuda-drivers` meta-packages (they try to install a Linux driver).
5. Keep the repo inside the Linux file system (`~/minserve`), not under `/mnt/c/...`: file access
   across the boundary is much slower.

## If your PC runs Linux

Install the current NVIDIA driver from your distro (570 or newer supports the RTX 50 series), check
`nvidia-smi`, then continue below.

## Then, in Ubuntu or Linux

```bash
git clone https://github.com/RoshanDewmina/minserve ~/minserve && cd ~/minserve
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # PyTorch from PyPI, CUDA build included
python gpu/check_gpu.py            # must print OK before anything else

python3 -m venv ~/.venv-vllm       # vLLM pins its own torch, so give it its own venv
~/.venv-vllm/bin/pip install vllm
```

Then, with our venv active: `VLLM=~/.venv-vllm/bin/vllm bash gpu/setup.sh` (roughly an hour;
results in `bench/results/`).

## Known risks to check on the first run

- vLLM's default attention backend may fail on sm_120. If it does, start it with
  `VLLM_ATTENTION_BACKEND=TRITON_ATTN` (reported working on an RTX 5060 Ti).
- `setup.sh` reads vLLM's "GPU KV cache size: N tokens" log line to size our cache equally. If vLLM
  changed that message, the script falls back to our own memory estimate; then pass `--num-blocks` by hand.
- WSL2 limits pinned host memory. If vLLM complains about it, lower `--max-num-seqs`.
- Make sure no game or GPU-heavy app is running: it changes free memory and timings.

## Who runs it

This cloud session can't reach your PC. Either run `gpu/setup.sh` yourself and push
`bench/results/`, or start Claude Code inside WSL on the PC so a session can drive it there.
