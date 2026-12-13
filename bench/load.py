"""Load generator for any OpenAI-compatible /v1/completions server (ours or `vllm serve`).

Open loop: requests arrive as a Poisson process at --request-rate, whether or not earlier ones have
finished. That is how real traffic behaves. A closed-loop client (send the next request only when
one finishes) slows down when the server slows down, which hides queueing: latency looks fine
right up to the point where the server is overloaded. With open-loop arrivals, once the rate
passes the server's capacity the queue grows without bound and TTFT climbs. Finding that knee is
the point of the sweep.

    python bench/load.py --url http://localhost:8000 --model Qwen/Qwen2.5-1.5B-Instruct \
        --num-requests 500 --request-rate 4 --input-len 512 --output-len 128 --out results.json

Prompts are random token ids with a fixed seed, so both engines get the exact same work, and
`ignore_eos` makes every request generate exactly --output-len tokens.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parent))
from metrics import RequestRecord, summarize  # noqa: E402


def make_prompts(n: int, input_len: int, seed: int, low: int = 100, high: int = 20000) -> list[list[int]]:
    rng = random.Random(seed)
    return [[rng.randrange(low, high) for _ in range(input_len)] for _ in range(n)]


async def one_request(client: httpx.AsyncClient, url: str, payload: dict) -> RequestRecord:
    rec = RequestRecord(send_time=time.perf_counter())
    try:
        async with client.stream("POST", f"{url}/v1/completions", json=payload) as resp:
            if resp.status_code != 200:
                rec.ok, rec.error = False, f"HTTP {resp.status_code}: {(await resp.aread())[:200]!r}"
                return rec
            async for line in resp.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                data = json.loads(line[6:])
                choice = data["choices"][0]
                # One SSE chunk normally carries one token. Count tokens from token_ids when the
                # server sends them (ours does); otherwise count the chunk as one token.
                n = len(choice.get("token_ids") or [None])
                now = time.perf_counter()
                rec.chunk_times.extend([now] * n)
                rec.output_tokens += n
    except httpx.HTTPError as e:
        rec.ok, rec.error = False, repr(e)
    return rec


async def run(args) -> dict:
    prompts = make_prompts(args.num_requests, args.input_len, args.seed, high=args.token_high)
    rng = random.Random(args.seed + 1)
    limits = httpx.Limits(max_connections=args.max_concurrency or 10_000)
    sem = asyncio.Semaphore(args.max_concurrency) if args.max_concurrency else None

    async def guarded(client, payload):
        if sem is None:
            return await one_request(client, args.url, payload)
        async with sem:
            return await one_request(client, args.url, payload)

    def payload(prompt, max_tokens):
        # Greedy with every other sampling knob neutral, sent explicitly: a server may otherwise
        # apply defaults from the model's generation_config.json (Qwen2.5-Instruct asks for a
        # repetition penalty of 1.05, which minserve doesn't implement).
        return {"model": args.model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0,
                "top_p": 1.0, "repetition_penalty": 1.0, "ignore_eos": True, "stream": True}

    async with httpx.AsyncClient(timeout=httpx.Timeout(None), limits=limits) as client:
        if args.warmup:
            # Not timed: first requests pay one-off costs (Triton compiling kernels, CUDA allocator
            # growing, cuBLAS picking algorithms) that say nothing about steady-state serving.
            warm = make_prompts(args.warmup, args.input_len, args.seed + 999, high=args.token_high)
            await asyncio.gather(*(one_request(client, args.url, payload(p, 16)) for p in warm))
        tasks = []
        t0 = time.perf_counter()
        for p in prompts:
            tasks.append(asyncio.create_task(guarded(client, payload(p, args.output_len))))
            if args.request_rate != float("inf"):
                await asyncio.sleep(rng.expovariate(args.request_rate))  # Poisson process gaps
        records = await asyncio.gather(*tasks)
        wall = time.perf_counter() - t0
    res = summarize(records, wall, args.slo_ttft, args.slo_tpot)
    res["errors"] = sorted({r.error for r in records if not r.ok})[:5]
    res["config"] = vars(args)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", default="minserve")
    ap.add_argument("--num-requests", type=int, default=200)
    ap.add_argument("--request-rate", type=float, default=float("inf"), help="requests/s; inf sends all at once")
    ap.add_argument("--max-concurrency", type=int, default=0, help="0 = unlimited")
    ap.add_argument("--input-len", type=int, default=512)
    ap.add_argument("--output-len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=8, help="untimed requests sent first, all at once")
    ap.add_argument("--token-high", type=int, default=20000, help="prompt token ids are drawn below this (must be < vocab size)")
    ap.add_argument("--slo-ttft", type=float, default=1.0, help="seconds, for goodput")
    ap.add_argument("--slo-tpot", type=float, default=0.05, help="seconds, for goodput")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    res = asyncio.run(run(args))
    printable = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in res.items() if k != "config"}
    print(json.dumps(printable, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    main()
