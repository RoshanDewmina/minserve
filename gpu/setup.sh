#!/usr/bin/env bash
# Run on a fresh RunPod (or similar) RTX 4090 box with a PyTorch CUDA image.
# Nothing here runs until you have rented the machine yourself.
set -euo pipefail

pip install -e ".[dev]"
pip install vllm            # pulls its own pinned torch; install it in a separate venv if versions clash

python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
pytest -q                   # the CPU tests should still pass on the GPU box

MODEL=${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}
mkdir -p bench/results
# 1. smoke test: small run of each engine
python bench/offline.py --engine minserve --model "$MODEL" --num-requests 16 --output-len 32
python bench/offline.py --engine vllm     --model "$MODEL" --num-requests 16 --output-len 32
# 2. offline throughput, same workload for both
python bench/offline.py --engine minserve --model "$MODEL" --out bench/results/offline_minserve.json
python bench/offline.py --engine vllm     --model "$MODEL" --out bench/results/offline_vllm.json
python bench/offline.py --engine vllm     --model "$MODEL" --enforce-eager --out bench/results/offline_vllm_eager.json
