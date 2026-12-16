"""Offline throughput: submit N requests at once, run to completion, report tokens/s and latencies.

This is the simplest fair comparison (no HTTP, no arrival process). The online benchmark with a
request rate comes in M3. Same prompts and lengths for both engines:

    python bench/offline.py --engine minserve --model Qwen/Qwen2.5-1.5B-Instruct
    python bench/offline.py --engine vllm     --model Qwen/Qwen2.5-1.5B-Instruct
    python bench/offline.py --engine minserve --tiny     # CPU smoke test, random tiny model
"""

import argparse
import json
import statistics
import time

import torch


def make_requests(n, input_len, output_len, vocab, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(100, vocab - 100, (input_len,), generator=g).tolist() for _ in range(n)], output_len


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))]


def run_minserve(args):
    from minserve.engine import LLMEngine
    from minserve.model import CausalLM
    from minserve.sampling import SamplingParams
    from minserve.scheduler import SchedulerConfig

    if args.tiny:
        from transformers import LlamaConfig, LlamaForCausalLM
        torch.manual_seed(0)
        hf = LlamaForCausalLM(LlamaConfig(vocab_size=512, hidden_size=128, intermediate_size=256,
                                          num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2))
        model, device = CausalLM.from_hf_model(hf.float().eval()), "cpu"
        if args.quant == "w4a16":
            from minserve.quant import quantize_model
            q_backend = args.quant_backend or "ref"
            quantize_model(model, group_size=args.group_size, backend=q_backend, tuned_table=args.w4a16_tuned)
    else:
        device = "cuda"
        if args.quant == "w4a16":
            from minserve.quant import load_quantized_model
            q_backend = args.quant_backend or "triton"
            model = load_quantized_model(
                args.model, dtype=torch.float16, device=device, group_size=args.group_size,
                backend=q_backend, tuned_table=args.w4a16_tuned,
            )
        else:
            model = CausalLM.from_pretrained(args.model, dtype=torch.float16, device=device)
    prompts, out_len = make_requests(args.num_requests, args.input_len, args.output_len, model.cfg.vocab_size)

    if args.num_blocks:
        num_blocks = args.num_blocks
    elif device == "cuda":
        free, _ = torch.cuda.mem_get_info()
        num_blocks = LLMEngine.num_blocks_for_memory(model, int(free * args.kv_fraction), args.block_size)
    else:
        num_blocks = 4096
    engine = LLMEngine(model, num_blocks, args.block_size,
                       SchedulerConfig(args.max_num_seqs, args.max_num_batched_tokens),
                       attn_backend=args.attn_backend or ("triton" if device == "cuda" else "ref"),
                       enforce_eager=args.enforce_eager)
    engine.capture_graphs()
    params = SamplingParams(max_tokens=out_len, temperature=0.0, ignore_eos=True)
    t0 = time.perf_counter()
    ids = [engine.add_request(p, params) for p in prompts]
    while engine.has_unfinished():
        engine.step()
    if device == "cuda":
        torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    seqs = [engine.seqs[i] for i in ids]
    ttft = [s.first_token_time - s.arrival_time for s in seqs]
    tpot = [(s.token_times[-1] - s.first_token_time) / max(1, len(s.output_ids) - 1) for s in seqs]
    return dict(wall_s=wall, num_blocks=num_blocks,
                preemptions=sum(s.num_preemptions for s in seqs),
                max_batch=max(st.num_seqs for st in engine.stats),
                graph_steps=engine.num_graph_steps, eager_steps=engine.num_eager_steps,
                ttft_p50=pct(ttft, 50), ttft_p99=pct(ttft, 99), tpot_p50=pct(tpot, 50), tpot_p99=pct(tpot, 99),
                out_tokens=sum(len(s.output_ids) for s in seqs))


def run_vllm(args):
    from vllm import LLM, SamplingParams, TokensPrompt

    llm = LLM(args.model, dtype="float16", max_num_seqs=args.max_num_seqs,
              max_num_batched_tokens=args.max_num_batched_tokens, enable_prefix_caching=False,
              gpu_memory_utilization=args.vllm_gpu_util, enforce_eager=args.enforce_eager)
    vocab = llm.get_tokenizer().vocab_size
    prompts, out_len = make_requests(args.num_requests, args.input_len, args.output_len, vocab)
    params = SamplingParams(max_tokens=out_len, temperature=0.0, ignore_eos=True)
    t0 = time.perf_counter()
    outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], params)
    wall = time.perf_counter() - t0
    return dict(wall_s=wall, out_tokens=sum(len(o.outputs[0].token_ids) for o in outs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["minserve", "vllm"], default="minserve")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--num-requests", type=int, default=256)
    ap.add_argument("--input-len", type=int, default=512)
    ap.add_argument("--output-len", type=int, default=128)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--max-num-batched-tokens", type=int, default=4096)
    ap.add_argument("--attn-backend", choices=["ref", "sdpa", "triton"], default=None,
                    help="default: triton on a GPU, ref on CPU")
    ap.add_argument("--num-blocks", type=int, default=0, help="fix the KV cache size; 0 = from free memory")
    ap.add_argument("--kv-fraction", type=float, default=0.8, help="share of free GPU memory for KV blocks")
    ap.add_argument("--vllm-gpu-util", type=float, default=0.75, help="lower on a GPU that also drives a display")
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--quant", choices=["none", "w4a16"], default="none")
    ap.add_argument("--quant-backend", choices=["triton", "ref"], default=None)
    ap.add_argument("--w4a16-tuned", default=None)
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    res = run_minserve(args) if args.engine == "minserve" else run_vllm(args)
    res["output_tok_per_s"] = res["out_tokens"] / res["wall_s"]
    res["config"] = vars(args)
    print(json.dumps(res, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
