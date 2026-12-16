# minserve

A small LLM serving engine written from scratch in Python/PyTorch/Triton: a paged KV cache,
continuous batching with recompute preemption, OpenAI-compatible SSE server, custom Triton paged
attention, batched GPU sampling, decode CUDA graphs, and W4A16 4-bit Triton quantization —
measured end-to-end against vLLM on an RTX 5070 (12 GB).

Design & checklists: [DESIGN.md](DESIGN.md) · 4-bit kernel contract: [KERNEL_INTERFACE.md](KERNEL_INTERFACE.md).

## Status

| milestone | state |
|---|---|
| M0 naive engine, matches HF `generate` | done (CPU + GPU tested) |
| M1 paged KV cache | done (CPU + GPU tested) |
| M2 continuous batching + recompute preemption | done (CPU + GPU tested; 4 preemptions verified under GPU stress) |
| M3 OpenAI-compatible SSE server + open-loop Poisson load generator | done (CPU + GPU tested) |
| M4 Triton paged attention, batched GPU sampling, decode CUDA graphs | done (RTX 5070 measured; 10.1x over M2 offline) |
| M5 W4A16 Triton integration + full evaluation vs vLLM 0.35.0 | done (Qwen2.5-1.5B FP16/W4A16 + Qwen2.5-7B W4A16 on 12 GB) |

Tests: **106 passed** (`pytest -q`, including 17 GPU tests covering Triton paged attention, CUDA graph decode parity, and W4A16 quantization) + **28/29** planted bugs caught by `tools/mutation_check.py`.

---

## RTX 5070 Benchmark Results (2026-12-15)

Hardware: NVIDIA GeForce RTX 5070 12 GB (`sm_120`, WSL2), PyTorch `2.15.0+cu132`, Triton `3.9.0`,
vLLM `0.35.0`. Model: `Qwen/Qwen2.5-1.5B-Instruct` fp16, fixed-seed prompts (512 input / 128 output),
neutral greedy sampling, untimed warm-up, prefix caching off, KV capacity matched to vLLM default (`188,416` tokens = `11,776` blocks; vLLM `--enforce-eager` logged `194,560` tokens because it skips CUDA graph pool reservations).
Raw JSONs and charts: `bench/results/2026-12-15_rtx5070/`.

### 1. Offline Ablation Ladder (256 requests, 512 in / 128 out)

| Stage | Wall (s) | Output tok/s | Speedup vs M2 | TPOT p50 | Graph / Eager steps |
|---|---:|---:|---:|---:|---:|
| M2 Reference gather loop (eager) | 144.88 | 226.2 | 1.0x | 547.6 ms | 0 / 274 |
| M4 PyTorch SDPA (eager) | 49.25 | 665.4 | 2.9x | 182.8 ms | 0 / 274 |
| M4 Triton paged attention (eager) | 19.65 | 1,667.8 | 7.4x | 69.2 ms | 0 / 274 |
| **M4 Triton + CUDA graphs (FP16)** | **14.37** | **2,280.3** | **10.1x** | **52.3 ms** | **236 / 38** |
| M5 W4A16 Triton + CUDA graphs | 16.74 | 1,957.7 | 8.7x | 56.8 ms | 236 / 38 |

Single-layer attention microbenchmark at `batch=128, context=128`: Triton `0.067 ms` vs SDPA `5.06 ms` (**75x**) vs ref `19.28 ms` (**287x**).

![Offline ablation](bench/results/2026-12-15_rtx5070/plots/ablation_bar.png)

### 2. Online Serving vs vLLM 0.35.0 (300 requests/point, Poisson arrivals, 0 failed)

| Rate (req/s) | vLLM default (TTFT / TPOT p50) | vLLM `--enforce-eager` | minserve FP16 + Graphs | minserve W4A16 + Graphs |
|---:|---:|---:|---:|---:|
| 1 | 35.3 ms / 6.10 ms | 38.9 ms / 11.63 ms | 48.5 ms / 8.98 ms | 56.8 ms / **6.43 ms** |
| 2 | 37.3 ms / 6.31 ms | 42.0 ms / 12.21 ms | 50.7 ms / 9.61 ms | 59.4 ms / **7.21 ms** |
| 4 | 39.0 ms / 6.72 ms | 41.5 ms / 11.52 ms | 52.6 ms / **10.79 ms** | 62.2 ms / **8.71 ms** |
| 8 | 41.0 ms / 7.55 ms | 44.7 ms / 12.42 ms | 59.9 ms / 15.46 ms | 73.3 ms / 14.47 ms |
| 16 | 51.3 ms / 10.73 ms | 69.2 ms / 16.72 ms | 569.1 ms / 64.61 ms | 1898.3 ms / 71.96 ms |
| **inf (sat.)** | **3,389 tok/s** (32.5 ms) | **3,013 tok/s** (35.9 ms) | **1,804 tok/s** (65.0 ms) | **1,719 tok/s** (68.6 ms) |

- At `1–4 req/s`, `minserve W4A16 + CUDA graphs` delivers **`6.43–8.71 ms` p50 TPOT**, beating `vLLM --enforce-eager` (`11.52–12.21 ms`) and tracking compiled `vLLM` (`6.10–6.72 ms`).
- At saturation (`inf`), `minserve` reaches **1,804 tok/s** (**53%** of full `torch.compile`+FlashAttention vLLM, **60%** of eager vLLM — up from **216 tok/s / 6.7%** on the M2 reference backend). The remaining gap comes from unchunked prefill (512 tokens/req) and vLLM's `torch.compile`/FlashAttention-2 kernels.

![Throughput vs rate](bench/results/2026-12-15_rtx5070/plots/throughput_vs_rate.png)

### 3. M5 W4A16 Quantization Inside `minserve` (Decode Throughput, VRAM & Quality)

Wired to [`w4a16-triton-kernel`](https://github.com/RoshanDewmina/w4a16-triton-kernel) using RTX 5070 autotuned configs (`group_size=128`) and layer-by-layer CPU-to-GPU quantization.

| Model | Mode | Weights VRAM | B=1 tok/s | B=4 tok/s | B=16 tok/s | B=32 tok/s | Peak VRAM (B=32) |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B-Instruct | FP16 | 2.88 GiB (2,945 MiB) | 148.2 | 520.0 | 2,068.6 | 3,782.5 | 3.32 GiB |
| Qwen2.5-1.5B-Instruct | **W4A16 Triton** | **1.08 GiB (2.66x)** | **226.3 (1.53x)** | **743.7 (1.43x)** | **2,814.6 (1.36x)** | **4,912.5 (1.30x)** | **1.52 GiB** |
| **Qwen2.5-7B-Instruct** | **W4A16 Triton** | **5.26 GiB** *(FP16 OOMs 12 GB)* | **74.2** | **243.4** | **922.1** | **1,534.0** | **6.16 GiB** |

*(Small sanity check on 2,081-token bundled prose — not a full WikiText-2 eval: FP16 PPL `46.68` vs naive RTN W4A16 PPL `54.19`, 78.2% next-token top-1 agreement; W4A16 slows down compute-bound 512-token prefill slightly while speeding up memory-bound decode by 1.30–1.53x.)*

![Quant decode](bench/results/2026-12-15_rtx5070/plots/quant_decode.png)

---

## Run Tests & Serve

```bash
pip install -e ".[dev,server]"
pytest -q                                        # CPU + GPU tests when CUDA is available
python tools/mutation_check.py                   # 28/29 planted bugs caught

# Serve FP16 with Triton paged attention + CUDA graphs
python -m minserve.server --model Qwen/Qwen2.5-1.5B-Instruct --port 8000 --attn-backend triton

# Serve W4A16 4-bit (runs Qwen2.5-7B on 12 GB GPUs)
python -m minserve.server --model Qwen/Qwen2.5-7B-Instruct --port 8000 --attn-backend triton \
  --quant w4a16 --quant-backend triton --w4a16-tuned /path/to/tuned.json
```
