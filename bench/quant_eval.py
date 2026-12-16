"""M5: W4A16 vs FP16 quality, decode throughput, and VRAM evaluation.

Measures:
  1. Perplexity on WikiText-2 (when `datasets` is available) or bundled/custom English text,
     plus next-token top-1 argmax agreement and greedy generation match (FP16 vs W4A16).
  2. Steady-state decode throughput (tok/s), step latency (ms), and peak GPU VRAM across
     batch sizes (default: 1, 4, 16, 32).
  3. Writes JSON + a Markdown summary table to bench/results/.

Memory-safe for 7B on a 12 GB GPU: W4A16 loads fp16 weights on CPU and quantizes decoder layers
layer-by-layer onto CUDA, so peak VRAM never exceeds the quantized model size (~5 GB for 7B).

Examples:
    # Qwen2.5-1.5B FP16 vs W4A16 on GPU:
    python bench/quant_eval.py --model Qwen/Qwen2.5-1.5B-Instruct \
        --w4a16-tuned ~/projects/w4a16-triton-kernel/results/NVIDIA_GeForce_RTX_5070_tuned.json

    # Qwen2.5-7B W4A16 on 12 GB GPU (skip FP16 on GPU, or pass --fp16-device cpu for quality):
    python bench/quant_eval.py --model Qwen/Qwen2.5-7B-Instruct --modes w4a16 \
        --w4a16-tuned ~/projects/w4a16-triton-kernel/results/NVIDIA_GeForce_RTX_5070_tuned.json

    # Fast CPU smoke test:
    CUDA_VISIBLE_DEVICES="" python bench/quant_eval.py --tiny --batch-sizes 1,4 --decode-steps 8
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from minserve.engine import LLMEngine
from minserve.model import CausalLM
from minserve.paged import PagedKVCache
from minserve.quant import load_quantized_model, quantize_model
from minserve.sampling import SamplingParams
from minserve.scheduler import SchedulerConfig

BUNDLED_CALIBRATION_TEXT = """
Modern large language model serving systems must balance two contrasting phases of execution.
During prefill, the prompt tokens are processed together in a single parallel forward pass.
Because matrix multiplications operate over hundreds or thousands of rows at once, prefill is
typically compute-bound and achieves high utilization of GPU tensor cores. During decode, each
active sequence generates only a single token per step. Reading billions of model parameters from
high-bandwidth memory for a small batch of activation vectors leaves arithmetic units mostly idle,
making decode strongly memory-bandwidth bound.

Paged attention addresses the memory management bottleneck of key-value caches. Traditional
serving engines allocated one contiguous buffer per request sized to the maximum possible sequence
length, wasting most reserved capacity on internal fragmentation and limiting concurrency. Dividing
the cache into small fixed-size blocks and mapping logical token positions to physical blocks
through a per-sequence block table eliminates nearly all fragmentation. Continuous iteration-level
batching builds on this mechanism by admitting new requests and releasing finished sequences on
every step rather than waiting for an entire static batch to complete.

Weight-only quantization reduces memory traffic during decode without altering activation precision.
In W4A16 asymmetric group-wise quantization, each group of 128 input channels shares a 16-bit floating
point scale and a 4-bit zero point, packing eight 4-bit integers into each 32-bit word along the
contraction dimension. Because weights shrink by roughly a factor of four, memory-bound decode
layers read far fewer bytes per generated token, and larger models such as seven-billion-parameter
transformers fit comfortably inside twelve gigabytes of consumer GPU memory alongside a sizable
paged KV cache.

CUDA graphs eliminate the remaining host-side launch overhead at small and medium decode batch
sizes. Without graphs, every layer dispatches separate kernels for normalization, projections,
rotary embeddings, cache scatter, paged attention, and gated feed-forward layers. Capturing the
entire decode forward pass at fixed padded batch sizes replays hundreds of kernels with a single
submission from the host, turning per-step Python dispatch into flat latency.

In numerical linear algebra, floating-point accumulation order affects rounding in the lowest bits.
Keeping softmax statistics, layer normalization variances, and matrix multiplication accumulators
in single-precision float32 prevents overflow and preserves output quality even when weights and
activations are stored in half precision. Careful benchmarking therefore evaluates both end-to-end
throughput and token-level fidelity, checking perplexity and greedy token agreement alongside
tokens per second and peak device memory consumption.
""" * 4

GREEDY_PROMPTS = [
    "Explain why paged KV caching increases serving throughput:",
    "In computer architecture, memory bandwidth differs from compute throughput because",
    "The difference between prefill and decode in transformer inference is",
    "Write a concise Python function that computes binary search:",
    "Quantizing neural network weights from 16 bits to 4 bits",
    "When a web server handles concurrent streaming requests,",
    "The capital of France is Paris, and the capital of Japan is",
    "Three key properties of a good benchmark suite are:",
]


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


def load_calibration_text(text_file: str | None) -> tuple[str, str]:
    if text_file:
        return Path(text_file).read_text(encoding="utf-8"), f"file:{text_file}"
    try:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n\n".join(row["text"] for row in ds if row["text"].strip())
        if len(text) > 1000:
            return text, "wikitext-2-raw-v1:test"
    except Exception:
        pass
    return BUNDLED_CALIBRATION_TEXT, "bundled-prose"


@torch.inference_mode()
def evaluate_perplexity(
    model: CausalLM,
    token_ids: list[int],
    seq_len: int = 256,
    block_size: int = 16,
) -> tuple[float, list[int]]:
    """Compute perplexity over strided chunks and return (perplexity, argmax_predictions)."""
    device = model.lm_head.weight.device
    dtype = model.lm_head.weight.dtype
    cfg = model.cfg
    num_blocks = -(-seq_len // block_size) + 2
    attn_backend = "sdpa" if device.type == "cuda" else "ref"
    cache = PagedKVCache(
        cfg.num_layers, num_blocks, block_size, cfg.num_kv_heads, cfg.head_dim,
        dtype, device=device, attn_backend=attn_backend,
    )

    total_nll = 0.0
    total_tokens = 0
    preds: list[int] = []

    for start in range(0, len(token_ids) - 1, seq_len):
        chunk = token_ids[start : start + seq_len]
        if len(chunk) < 2:
            break
        n = len(chunk)
        nb = -(-n // block_size)
        bt = list(range(nb))
        ids_t = torch.tensor(chunk, dtype=torch.long, device=device)
        pos_t = torch.arange(n, dtype=torch.long, device=device)

        cache.begin_forward([(bt, 0, n)], pos_t)
        hidden = model(ids_t, pos_t, cache)
        cache.end_forward()

        logits = model.compute_logits(hidden[:-1])  # [n-1, vocab] fp32
        targets = ids_t[1:]
        total_nll += float(F.cross_entropy(logits, targets, reduction="sum").item())
        total_tokens += n - 1
        preds.extend(logits.argmax(dim=-1).tolist())

    ppl = math.exp(total_nll / max(1, total_tokens))
    return ppl, preds


@torch.inference_mode()
def run_greedy_prompts(
    model: CausalLM,
    prompts: list[list[int]],
    max_tokens: int = 32,
    block_size: int = 16,
    attn_backend: str = "ref",
) -> list[list[int]]:
    max_len = max(len(p) for p in prompts) + max_tokens + block_size
    num_blocks = len(prompts) * (-(-max_len // block_size)) + 8
    engine = LLMEngine(
        model, num_blocks=num_blocks, block_size=block_size,
        scheduler_config=SchedulerConfig(max_num_seqs=len(prompts), max_num_batched_tokens=max(4096, len(prompts) * max_len)),
        attn_backend=attn_backend, enforce_eager=True,
    )
    params = SamplingParams(max_tokens=max_tokens, temperature=0.0, ignore_eos=True)
    return engine.generate(prompts, params)


def benchmark_decode_throughput(
    model: CausalLM,
    batch_sizes: list[int],
    prompt_len: int,
    decode_steps: int,
    block_size: int,
    attn_backend: str,
    enforce_eager: bool,
    warmup_decode_steps: int = 2,
) -> list[dict]:
    device = model.lm_head.weight.device
    vocab = model.cfg.vocab_size
    g = torch.Generator().manual_seed(0)
    results = []

    for bs in batch_sizes:
        total_tokens_per_seq = prompt_len + warmup_decode_steps + decode_steps + 2
        blocks_per_seq = -(-total_tokens_per_seq // block_size)
        num_blocks = bs * blocks_per_seq + 8
        prompts = [
            torch.randint(10, min(vocab, 20000), (prompt_len,), generator=g).tolist()
            for _ in range(bs)
        ]

        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        engine = LLMEngine(
            model,
            num_blocks=num_blocks,
            block_size=block_size,
            scheduler_config=SchedulerConfig(
                max_num_seqs=bs,
                max_num_batched_tokens=max(4096, bs * prompt_len),
            ),
            attn_backend=attn_backend,
            enforce_eager=enforce_eager,
            graph_batch_sizes=[bs],
        )
        engine.capture_graphs()

        # Total generated tokens: 1 (from prefill) + warmup_decode_steps + decode_steps.
        total_gen = 1 + warmup_decode_steps + decode_steps
        params = SamplingParams(max_tokens=total_gen, temperature=0.0, ignore_eos=True)
        for p in prompts:
            engine.add_request(p, params)

        # Finish prefill for all sequences in the batch.
        while True:
            engine.step()
            if all(len(seq.output_ids) >= 1 for seq in engine.seqs.values()):
                break

        # Untimed warmup decode steps (also ensures lazy graph capture or caches are hot).
        for _ in range(warmup_decode_steps):
            engine.step()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        graph_before = engine.num_graph_steps
        t0 = time.perf_counter()
        for _ in range(decode_steps):
            engine.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
        graph_used = engine.num_graph_steps - graph_before

        peak_vram_mb = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            if device.type == "cuda"
            else 0.0
        )
        results.append({
            "batch_size": bs,
            "prompt_len": prompt_len,
            "decode_steps": decode_steps,
            "decode_tok_s": (bs * decode_steps) / elapsed,
            "step_ms": 1000.0 * elapsed / decode_steps,
            "peak_vram_mb": peak_vram_mb,
            "cuda_graph_steps": graph_used,
        })

        del engine
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return results


def compare_greedy(fp16_gens: list[list[int]], q_gens: list[list[int]]) -> dict:
    total, matched = 0, 0
    first_diffs: list[int] = []
    for a, b in zip(fp16_gens, q_gens):
        n = min(len(a), len(b))
        total += n
        first_diff = n
        for idx in range(n):
            if a[idx] == b[idx]:
                matched += 1
            elif first_diff == n:
                first_diff = idx
        first_diffs.append(first_diff)
    return {
        "token_match_rate": matched / max(1, total),
        "exact_seq_matches": sum(a == b for a, b in zip(fp16_gens, q_gens)),
        "num_seqs": len(fp16_gens),
        "mean_first_divergence_step": sum(first_diffs) / max(1, len(first_diffs)),
    }


def format_markdown(report: dict) -> str:
    gpu_name = report.get("gpu_name", "cpu")
    lines = [
        f"# W4A16 Quantization Evaluation: `{report['model']}`",
        "",
        f"- Device: `{report['device']}` (`{gpu_name}`)",
        f"- Calibration corpus: `{report['calibration_source']}` ({report['calibration_tokens']} tokens)",
        f"- Quant backend: `{report['quant_backend']}`, group size: `{report['group_size']}`, "
        f"attn backend: `{report['attn_backend']}`, enforce_eager: `{report['enforce_eager']}`",
        "",
        "## Quality & Weights Memory",
        "",
        "| Mode | Perplexity | Weights VRAM (MB) |",
        "|---|---:|---:|",
    ]
    for mode in ("fp16", "w4a16"):
        if mode in report["modes"]:
            m = report["modes"][mode]
            ppl = f"{m['perplexity']:.4f}" if m.get("perplexity") is not None else "N/A"
            wmb = f"{m['weights_vram_mb']:.1f}" if m.get("weights_vram_mb") is not None else "N/A"
            lines.append(f"| {mode} | {ppl} | {wmb} |")

    comp = report.get("comparison")
    if comp:
        greedy = comp["greedy"]
        lines.extend([
            "",
            f"- Perplexity delta (W4A16 - FP16): `{comp['ppl_delta']:+.4f}` (`{comp['ppl_rel_pct']:+.2f}%`)",
            f"- Next-token top-1 agreement: `{comp['next_token_top1_match'] * 100:.2f}%`",
            f"- Greedy generation token match: `{greedy['token_match_rate'] * 100:.2f}%` "
            f"(mean first divergence step: `{greedy['mean_first_divergence_step']:.1f}`)",
        ])

    lines.extend([
        "",
        "## Decode Throughput & Peak VRAM",
        "",
        "| Batch | FP16 tok/s | W4A16 tok/s | Speedup | FP16 Peak VRAM (MB) | W4A16 Peak VRAM (MB) |",
        "|---:|---:|---:|---:|---:|---:|",
    ])
    fp16_by_bs = {r["batch_size"]: r for r in report["modes"].get("fp16", {}).get("decode", [])}
    w4_by_bs = {r["batch_size"]: r for r in report["modes"].get("w4a16", {}).get("decode", [])}
    for bs in report["batch_sizes"]:
        f = fp16_by_bs.get(bs)
        w = w4_by_bs.get(bs)
        f_tps = f"{f['decode_tok_s']:.1f}" if f else "N/A"
        w_tps = f"{w['decode_tok_s']:.1f}" if w else "N/A"
        spd = f"{w['decode_tok_s'] / f['decode_tok_s']:.2f}x" if (f and w and f["decode_tok_s"] > 0) else "N/A"
        f_mem = f"{f['peak_vram_mb']:.1f}" if f else "N/A"
        w_mem = f"{w['peak_vram_mb']:.1f}" if w else "N/A"
        lines.append(f"| {bs} | {f_tps} | {w_tps} | {spd} | {f_mem} | {w_mem} |")
    lines.append("")
    return "\n".join(lines)

def _build_tiny():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    hf = LlamaForCausalLM(LlamaConfig(
        vocab_size=512, hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        initializer_range=0.05,
    ))
    return hf.float().eval()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--tiny", action="store_true", help="CPU smoke test on a tiny random model")
    ap.add_argument("--modes", default="fp16,w4a16", help="comma-separated subset of fp16,w4a16")
    ap.add_argument("--device", default=None, help="default: cuda if available else cpu")
    ap.add_argument("--fp16-device", default=None, help="override device for fp16 (e.g. cpu for 7B quality check)")
    ap.add_argument("--quant-backend", choices=["triton", "ref"], default=None)
    ap.add_argument("--w4a16-tuned", default=None)
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--attn-backend", choices=["ref", "sdpa", "triton"], default=None)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--batch-sizes", default="1,4,16,32")
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--decode-steps", type=int, default=64)
    ap.add_argument("--greedy-max-tokens", type=int, default=32)
    ap.add_argument("--ppl-seq-len", type=int, default=256)
    ap.add_argument("--ppl-max-tokens", type=int, default=4096)
    ap.add_argument("--text-file", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--md-out", default=None)
    args = ap.parse_args(argv)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    device = args.device or ("cpu" if args.tiny else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.float16 if device == "cuda" else torch.float32
    attn_backend = args.attn_backend or ("triton" if device == "cuda" else "ref")
    quant_backend = args.quant_backend or ("triton" if device == "cuda" else "ref")

    if args.tiny:
        hf_tiny = _build_tiny()
        cal_tokens = torch.randint(0, 512, (min(args.ppl_max_tokens, 512),), generator=torch.Generator().manual_seed(7)).tolist()
        cal_source = "tiny-random"
        greedy_prompts = [
            torch.randint(0, 512, (12,), generator=torch.Generator().manual_seed(100 + i)).tolist()
            for i in range(4)
        ]
        model_label = "tiny-llama"
    else:
        from transformers import AutoTokenizer

        hf_tiny = None
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        cal_text, cal_source = load_calibration_text(args.text_file)
        cal_tokens = tokenizer.encode(cal_text)[: args.ppl_max_tokens]
        greedy_prompts = [tokenizer.encode(p) for p in GREEDY_PROMPTS]
        model_label = args.model

    report = {
        "model": model_label,
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" and torch.cuda.is_available() else "cpu",
        "calibration_source": cal_source,
        "calibration_tokens": len(cal_tokens),
        "quant_backend": quant_backend,
        "w4a16_tuned": args.w4a16_tuned,
        "group_size": args.group_size,
        "attn_backend": attn_backend,
        "enforce_eager": args.enforce_eager,
        "batch_sizes": batch_sizes,
        "modes": {},
    }

    preds_by_mode: dict[str, list[int]] = {}
    greedy_by_mode: dict[str, list[list[int]]] = {}

    for mode in modes:
        mode_dev = args.fp16_device or device if mode == "fp16" else device
        mode_dtype = torch.float16 if mode_dev == "cuda" else torch.float32
        mode_attn = attn_backend if mode_dev == device else ("triton" if mode_dev == "cuda" else "ref")

        if mode_dev == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(mode_dev)

        try:
            if args.tiny:
                model = CausalLM.from_hf_model(hf_tiny)
                if mode == "w4a16":
                    quantize_model(
                        model, group_size=args.group_size, backend=quant_backend,
                        device=mode_dev, tuned_table=args.w4a16_tuned,
                    )
                else:
                    model = model.to(mode_dev)
            elif mode == "w4a16":
                model = load_quantized_model(
                    args.model, dtype=mode_dtype, device=mode_dev,
                    group_size=args.group_size, backend=quant_backend, tuned_table=args.w4a16_tuned,
                )
            else:
                model = CausalLM.from_pretrained(args.model, dtype=mode_dtype, device=mode_dev)
        except torch.cuda.OutOfMemoryError as e:
            report["modes"][mode] = {"oom": True, "error": str(e)}
            gc.collect()
            torch.cuda.empty_cache()
            continue

        weights_vram_mb = (
            torch.cuda.memory_allocated(mode_dev) / (1024 ** 2)
            if mode_dev == "cuda"
            else 0.0
        )

        ppl, preds = evaluate_perplexity(model, cal_tokens, seq_len=args.ppl_seq_len)
        preds_by_mode[mode] = preds
        greedy_outs = run_greedy_prompts(
            model, greedy_prompts, max_tokens=args.greedy_max_tokens, attn_backend=mode_attn
        )
        greedy_by_mode[mode] = greedy_outs

        decode_rows = []
        if mode_dev == device:
            decode_rows = benchmark_decode_throughput(
                model, batch_sizes, args.prompt_len, args.decode_steps,
                block_size=16, attn_backend=mode_attn, enforce_eager=args.enforce_eager,
            )

        report["modes"][mode] = {
            "device": mode_dev,
            "weights_vram_mb": weights_vram_mb,
            "perplexity": ppl,
            "decode": decode_rows,
        }

        del model
        gc.collect()
        if mode_dev == "cuda":
            torch.cuda.empty_cache()

    if "fp16" in preds_by_mode and "w4a16" in preds_by_mode:
        fp16_p = report["modes"]["fp16"]["perplexity"]
        w4_p = report["modes"]["w4a16"]["perplexity"]
        a, b = preds_by_mode["fp16"], preds_by_mode["w4a16"]
        n = min(len(a), len(b))
        report["comparison"] = {
            "ppl_delta": w4_p - fp16_p,
            "ppl_rel_pct": 100.0 * (w4_p - fp16_p) / max(1e-9, fp16_p),
            "next_token_top1_match": sum(x == y for x, y in zip(a[:n], b[:n])) / max(1, n),
            "greedy": compare_greedy(greedy_by_mode["fp16"], greedy_by_mode["w4a16"]),
        }

    out_path = Path(args.out) if args.out else Path("bench/results") / f"quant_eval_{_slug(model_label)}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_path = Path(args.md_out) if args.md_out else out_path.with_suffix(".md")
    md_text = format_markdown(report)
    md_path.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"Wrote {out_path} and {md_path}")
    return report


if __name__ == "__main__":
    main()
