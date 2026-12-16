# W4A16 Quantization Evaluation: `Qwen/Qwen2.5-7B-Instruct`

- Device: `cuda` (`NVIDIA GeForce RTX 5070`)
- Calibration corpus: `bundled-prose` (2081 tokens)
- Quant backend: `triton`, group size: `128`, attn backend: `triton`, enforce_eager: `False`

## Quality & Weights Memory

| Mode | Perplexity | Weights VRAM (MB) |
|---|---:|---:|
| w4a16 | 36.9959 | 5389.5 |

## Decode Throughput & Peak VRAM

| Batch | FP16 tok/s | W4A16 tok/s | Speedup | FP16 Peak VRAM (MB) | W4A16 Peak VRAM (MB) |
|---:|---:|---:|---:|---:|---:|
| 1 | N/A | 74.2 | N/A | N/A | 5443.3 |
| 4 | N/A | 243.4 | N/A | N/A | 5511.5 |
| 16 | N/A | 922.1 | N/A | N/A | 5853.8 |
| 32 | N/A | 1534.0 | N/A | N/A | 6310.3 |
