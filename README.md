# minserve

A small LLM serving engine written from scratch to learn how vLLM-style inference works: a paged KV
cache, continuous batching with preemption, and (planned) an OpenAI-compatible server, fast attention
and a 4-bit Triton matmul, measured against vLLM on one GPU.

Design, milestones and the "explain this" checklists: [DESIGN.md](DESIGN.md).
4-bit kernel contract: [KERNEL_INTERFACE.md](KERNEL_INTERFACE.md).

## Status

| milestone | state |
|---|---|
| M0 naive engine, matches HF generate | done, CPU-tested |
| M1 paged KV cache | done, CPU-tested |
| M2 continuous batching + preemption | done, CPU-tested |
| M3 OpenAI-compatible server + load generator | done, CPU-tested |
| M4 fast attention, CUDA graphs, 4-bit kernel | next, needs GPU |
| M5 evaluation vs vLLM | needs GPU |

## First measurement (2026-12-13): far behind vLLM, as expected at this stage

RTX 5070 12 GB, WSL2, Qwen2.5-1.5B-Instruct fp16, 512 input / 128 output tokens, 300 requests per
point, Poisson arrivals, both engines with about 5.2 to 5.4 GiB of KV cache. vLLM 0.35.0 with its
defaults (FlashAttention 2, CUDA graphs, torch.compile). minserve at commit acc2cc2, which only had
the reference attention path: per layer, a Python loop over sequences that gathers each context and
runs plain PyTorch attention.

| Request rate (req/s) | vLLM TTFT p50 | minserve TTFT p50 | vLLM TPOT p50 | minserve TPOT p50 |
|---|---|---|---|---|
| 1 | 37 ms | 79 ms | 6.3 ms | 40 ms |
| 2 | 39 ms | 511 ms | 6.6 ms | 395 ms |
| 4 | 41 ms | 20.0 s | 7.0 ms | 540 ms |
| unlimited | 5.5 s | 77.6 s | 34 ms | 606 ms |

Saturation throughput: vLLM 25.0 req/s (3,198 output tok/s), minserve 1.7 req/s (216 tok/s), about
15x lower. minserve saturates just under 2 req/s, so every point above that is queueing. With up to
64 sequences per step and 28 layers, the reference path makes about 1,800 small attention calls per
step, which fits the ~600 ms per token. The Triton paged-attention backend (now the default on GPU)
replaces that loop with one kernel launch per layer; it is the next thing to measure. Raw results:
`bench/results/2026-12-13_rtx5070_ref-backend/`.

## Run the tests (CPU, offline, a few seconds)

```bash
pip install -e ".[dev]"
pytest -q
```

The tests use tiny randomly initialized Llama and Qwen2 models, so nothing is downloaded. The key
test (`tests/test_m1_m2_engine.py`) runs a dozen requests through the batched, paged, preempting
engine and checks every output is identical to running that request alone.

On a machine with an NVIDIA GPU the same command also runs every engine and attention test on the
GPU, against the CPU reference, plus a Triton kernel test at Qwen2.5-1.5B's real shapes in fp16.
`pytest -m gpu` runs only those; `pytest -rs` lists what was skipped and why.

`tests/test_invariants.py` checks what output comparisons can't see: scheduler limits and victim
choice, sampling knobs, stop conditions and streaming text. `python tools/mutation_check.py` plants
29 known bugs one at a time and reports any the tests miss.

## Serve it

```bash
pip install -e ".[server]"
python -m minserve.server --model Qwen/Qwen2.5-1.5B-Instruct --port 8000
curl localhost:8000/v1/completions -d '{"prompt": "The capital of France is", "max_tokens": 16, "stream": true}'
python bench/load.py --url http://localhost:8000 --num-requests 200 --request-rate 4
```

The load generator works against `vllm serve` unchanged, which is how the two get compared.

## Use it as a library

```python
from minserve.model import CausalLM
from minserve.engine import LLMEngine
from minserve.sampling import SamplingParams

model = CausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", device="cuda")
engine = LLMEngine(model, num_blocks=LLMEngine.num_blocks_for_memory(model, 8 * 2**30))
outputs = engine.generate([[9707, 11, 1879], [3838, 374]], SamplingParams(max_tokens=32))
```
