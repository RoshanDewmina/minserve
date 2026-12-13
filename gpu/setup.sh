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

# 3. online sweep: same load generator against each server, one at a time on the same GPU
sweep () {  # $1 = label, $2 = port
  until curl -sf "localhost:$2/health" > /dev/null || curl -sf "localhost:$2/v1/models" > /dev/null; do sleep 5; done
  for rate in 1 2 4 8 16 inf; do
    python bench/load.py --url "http://localhost:$2" --model "$MODEL" --num-requests 500 \
      --request-rate "$rate" --input-len 512 --output-len 128 --out "bench/results/online_$1_r$rate.json"
  done
}
python -m minserve.server --model "$MODEL" --port 8000 & PID=$!
sweep minserve 8000; kill $PID; wait $PID || true
vllm serve "$MODEL" --port 8001 --dtype float16 --no-enable-prefix-caching \
  --max-num-seqs 128 --max-num-batched-tokens 4096 & PID=$!
sweep vllm 8001; kill $PID; wait $PID || true
