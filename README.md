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
| M3 server + load generator | next |
| M4 fast attention, CUDA graphs, 4-bit kernel | needs GPU |
| M5 evaluation vs vLLM | needs GPU |

No performance numbers yet. They will go here, with the exact setup, once measured.

## Run the tests (CPU, offline, a few seconds)

```bash
pip install -e ".[dev]"
pytest -q
```

The tests use tiny randomly initialized Llama and Qwen2 models, so nothing is downloaded. The key
test (`tests/test_m1_m2_engine.py`) runs a dozen requests through the batched, paged, preempting
engine and checks every output is identical to running that request alone.

## Use it

```python
from minserve.model import CausalLM
from minserve.engine import LLMEngine
from minserve.sampling import SamplingParams

model = CausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", device="cuda")
engine = LLMEngine(model, num_blocks=LLMEngine.num_blocks_for_memory(model, 8 * 2**30))
outputs = engine.generate([[9707, 11, 1879], [3838, 374]], SamplingParams(max_tokens=32))
```
