# GPU runs (not started: renting waits for your yes)

## What and why
CPU tests prove correctness. Speed needs a GPU, and only from M4 on is the comparison with vLLM
meaningful (before that, our pure-PyTorch attention dominates the result). Plan: one RTX 4090 24 GB.

## Cost
RunPod listed a 4090 at about US$0.89/h when checked on 13 Dec 2026 (recheck before renting).
Estimate for both projects (engine + kernel): 60-80 GPU hours, about US$25-70. Stop the pod
whenever you are not running something; billing runs while it is up.

## Steps
1. Create a pod: RTX 4090, a "PyTorch 2.x + CUDA 12" template, 50 GB disk.
2. `git clone <repo>` (repo not created yet) and `cd` into it.
3. `bash gpu/setup.sh` : installs, runs the tests, smoke-tests both engines, then the offline comparison.
4. Copy `bench/results/*.json` back (or commit them) and stop the pod.

## Things to verify on the first run (not yet checked)
- vLLM's current Python API for `LLM(...)`, `TokensPrompt` and `enforce_eager` (bench/offline.py uses them).
- vLLM and our package can share one torch install; if not, use two venvs.
- `vllm serve` flags used in setup.sh (`--no-enable-prefix-caching`, `--max-num-batched-tokens`) and that it accepts token-id prompts and `ignore_eos` on /v1/completions.
- Model download from Hugging Face works on the pod (no token needed for Qwen2.5).
