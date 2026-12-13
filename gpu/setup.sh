#!/usr/bin/env bash
# Benchmarks on one local GPU (planned: RTX 5070, 12 GB). Run from the repo root, inside WSL2 Ubuntu
# on Windows or directly on Linux. See gpu/SETUP.md first. Close games and other GPU apps before running.
set -euo pipefail

MODEL=${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}   # 3.1 GB of fp16 weights; leaves room for KV cache on 12 GB
GPU_UTIL=${GPU_UTIL:-0.75}                    # share of GPU memory vLLM may take; Windows keeps some for the display
N=${N:-300}                                   # requests per load point
VLLM=${VLLM:-vllm}                            # e.g. VLLM=~/.venv-vllm/bin/vllm if vLLM has its own venv
mkdir -p bench/results

python gpu/check_gpu.py                       # stops here if PyTorch, Triton or the engine can't use the GPU
pytest -q -rs                                 # on a GPU every test runs on CPU and GPU; -rs lists any skip
pytest -q -m gpu | tail -1 | grep -q " passed" || { echo "no GPU test passed"; exit 1; }
python bench/attention.py --out bench/results/attention.json   # ref vs sdpa vs triton, one layer

sweep () {  # $1 = label, $2 = port
  for rate in 1 2 4 8 16 inf; do
    python bench/load.py --url "http://localhost:$2" --model "$MODEL" --num-requests "$N" \
      --request-rate "$rate" --input-len 512 --output-len 128 --out "bench/results/online_$1_r$rate.json"
  done
}

# SKIP_VLLM=1 KV_TOKENS=200727 reruns only minserve, reusing an earlier vLLM sweep and its KV size.
if [ -z "${SKIP_VLLM:-}" ]; then
# 1. vLLM first: it reports how many KV-cache tokens fit. We give our engine the same number, so
#    the comparison is at equal KV memory, not "whoever grabbed more memory wins".
# vLLM applies the model's own sampling defaults (Qwen2.5-Instruct: repetition penalty 1.05) unless a
# request overrides them; load.py sends neutral values so both engines do plain greedy decoding.
"$VLLM" serve "$MODEL" --port 8001 --dtype float16 --no-enable-prefix-caching \
  --gpu-memory-utilization "$GPU_UTIL" --max-num-seqs 128 --max-num-batched-tokens 4096 \
  > bench/results/vllm_server.log 2>&1 & VPID=$!
until curl -sf localhost:8001/health > /dev/null; do
  kill -0 $VPID 2>/dev/null || { echo "vLLM exited, see bench/results/vllm_server.log"; exit 1; }; sleep 5
done
KV_TOKENS=$(grep -oP 'GPU KV cache size: \K[0-9,]+' bench/results/vllm_server.log | tr -d , | head -1 || true)
if [ -z "$KV_TOKENS" ]; then
  # vLLM 0.35 no longer logs a token count, only "Available KV cache memory: 5.36 GiB". Convert it
  # with the model's own sizes: 2 (K,V) x layers x kv heads x head_dim x 2 bytes (fp16) per token.
  KV_GIB=$(grep -oP 'Available KV cache memory: \K[0-9.]+' bench/results/vllm_server.log | head -1 || true)
  if [ -n "$KV_GIB" ]; then
    KV_TOKENS=$(python -c "
from transformers import AutoConfig
c = AutoConfig.from_pretrained('$MODEL')
d = c.hidden_size // c.num_attention_heads
print(int($KV_GIB * 2**30 // (2 * c.num_hidden_layers * c.num_key_value_heads * d * 2)))")
  fi
fi
echo "vLLM KV cache: ${KV_TOKENS:-unknown} tokens"

sweep vllm 8001
kill $VPID; wait $VPID || true

fi

# 2. our engine with the same KV capacity
BLOCKS_ARG=()
if [ -n "${KV_TOKENS:-}" ]; then BLOCKS_ARG=(--num-blocks $((KV_TOKENS / 16))); fi
python -m minserve.server --model "$MODEL" --port 8000 --attn-backend "${ATTN:-triton}" "${BLOCKS_ARG[@]}" > bench/results/minserve_server.log 2>&1 & MPID=$!
until curl -sf localhost:8000/health > /dev/null; do
  kill -0 $MPID 2>/dev/null || { echo "minserve exited, see bench/results/minserve_server.log"; exit 1; }; sleep 5
done
sweep minserve 8000
kill $MPID; wait $MPID || true
echo "Results in bench/results/"
