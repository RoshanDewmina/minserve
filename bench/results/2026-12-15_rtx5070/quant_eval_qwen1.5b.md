# W4A16 Quantization Evaluation: `Qwen/Qwen2.5-1.5B-Instruct`

- Device: `cuda` (`NVIDIA GeForce RTX 5070`)
- Calibration corpus: `bundled-prose` (2081 tokens)
- Quant backend: `triton`, group size: `128`, attn backend: `triton`, enforce_eager: `False`

## Quality & Weights Memory

| Mode | Perplexity | Weights VRAM (MB) |
|---|---:|---:|
| fp16 | 46.6757 | 2945.3 |
| w4a16 | 54.1939 | 1108.0 |

- Perplexity delta (W4A16 - FP16): `+7.5183` (`+16.11%`)
- Next-token top-1 agreement: `78.23%`
- Greedy generation token match: `30.47%` (mean first divergence step: `8.0`)

## Decode Throughput & Peak VRAM

| Batch | FP16 tok/s | W4A16 tok/s | Speedup | FP16 Peak VRAM (MB) | W4A16 Peak VRAM (MB) |
|---:|---:|---:|---:|---:|---:|
| 1 | 148.2 | 226.3 | 1.53x | 2993.1 | 1150.9 |
| 4 | 520.0 | 743.7 | 1.43x | 3030.8 | 1172.8 |
| 16 | 2068.6 | 2814.6 | 1.36x | 3177.6 | 1340.4 |
| 32 | 3782.5 | 4912.5 | 1.30x | 3398.0 | 1560.7 |
