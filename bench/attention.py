"""Attention backend micro-benchmark (GPU): time of one decode step's attention for one layer.

    python bench/attention.py --out bench/results/attention.json

Shape: Qwen2.5-1.5B attention (12 query heads, 2 KV heads, head_dim 128), block size 16.
Each row answers "what did that backend buy" at a given batch size and context length.
"""

import argparse
import json

import torch

from minserve.paged import PagedKVCache


def time_ms(fn, iters=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    H, Hkv, D, B = 12, 2, 128, 16
    rows = []
    for batch in (1, 8, 32, 128):
        for ctx in (128, 512, 2048):
            blocks_per_seq = -(-(ctx + 1) // B)
            row = {"batch": batch, "context": ctx}
            for backend in ("ref", "sdpa", "triton"):
                cache = PagedKVCache(1, batch * blocks_per_seq, B, Hkv, D, torch.float16, "cuda", backend)
                cache.k.normal_()
                cache.v.normal_()
                tables = [list(range(i * blocks_per_seq, (i + 1) * blocks_per_seq)) for i in range(batch)]
                meta = [(bt, ctx, ctx + 1) for bt in tables]  # every sequence decodes its token at position ctx
                pos = torch.full((batch,), ctx, device="cuda")
                q = torch.randn(batch, H, D, device="cuda", dtype=torch.float16)
                k = torch.randn(batch, Hkv, D, device="cuda", dtype=torch.float16)
                cache.begin_forward(meta, pos)
                row[f"{backend}_ms"] = time_ms(lambda: cache.attend(0, q, k, k))
            rows.append(row)
            print(row, flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
