# minserve: design

A small LLM inference server, written from scratch in Python/PyTorch, with a paged KV cache and
continuous batching, measured against vLLM on one GPU. The goal is not to beat vLLM. The goal is to
build each piece vLLM is built from, measure what each piece buys, and be able to explain every line.

Status (2026-12-15): M0 through M5 complete and measured on an RTX 5070 (12 GB) — Triton paged attention, batched GPU sampling, decode CUDA graphs, W4A16 Triton integration (Qwen2.5-1.5B + 7B), and full online/offline benchmarks vs vLLM 0.35.0. 106 tests passing (17 GPU tests); `tools/mutation_check.py` catches 28/29 planted bugs (the 29th is equivalent). See `README.md` for full numbers.

## 1. Architecture

```mermaid
flowchart LR
    C[Client / load generator] -->|HTTP, OpenAI API| S[server.py  M3]
    S -->|add_request| E[LLMEngine.step  engine.py]
    E --> SCH[Scheduler  scheduler.py]
    SCH <--> BM[BlockManager  block_manager.py<br/>free list + block tables]
    E -->|flattened batch:<br/>ids, positions, block tables| M[CausalLM  model.py]
    M -->|attend layer, q, k, v| KV[PagedKVCache  paged.py<br/>k/v pool: layers x slots x Hkv x D]
    KV --> A[attention_ref  attention.py<br/>later: FlashAttention / Triton]
    M -->|q/k/v/o, MLP linears| Q[QuantLinear  quant.py<br/>later: Triton 4-bit kernel]
    E -->|last-token logits| SM[sample  sampling.py]
    SM -->|token events| S
```

One engine step, the loop everything else serves:

```
schedule()          -> which sequences run, and how many tokens each (1 for decode, many for prefill)
flatten             -> ids [T], positions [T], one (block_table, start, end) per sequence; no padding
model forward       -> every layer: write new K/V into the pool through the block table, attend over own context
sample              -> one token per sequence, from the hidden state of its last new token
update              -> append token, finish (free blocks) or keep running
```

A request's life:

```mermaid
stateDiagram-v2
    [*] --> WAITING: add_request
    WAITING --> RUNNING: admitted (budget, blocks, max_num_seqs allow)<br/>prefill whole prompt
    RUNNING --> RUNNING: decode, 1 token per step<br/>grabs a block every block_size tokens
    RUNNING --> WAITING: preempted (out of blocks)<br/>blocks freed, num_computed = 0
    RUNNING --> FINISHED: stop token or max_tokens<br/>blocks freed
    FINISHED --> [*]
```

### Module map

| file | milestone | lines | what it owns |
|---|---|---|---|
| `model.py` | M0 | 229 | Llama/Qwen2 decoder by hand; delegates attention to a cache object |
| `attention.py` | M0 | 38 | reference attention with GQA and a position-based causal mask |
| `kv_cache.py` | M0 | 55 | contiguous single-sequence cache |
| `sampling.py` | M0 | 38 | greedy, temperature, top-k, top-p |
| `naive.py` | M0 | 51 | one request at a time: prefill then decode loop |
| `sequence.py` | M1 | 62 | request state; `num_computed` is the key field |
| `block_manager.py` | M1 | 46 | free-block list, grow and release block tables |
| `paged.py` | M1 | 80 | block pool tensors, slot mapping, gather-based paged attention |
| `scheduler.py` | M2 | 120 | continuous batching, token budget, preemption by recompute |
| `engine.py` | M2 | 134 | step loop, flattened batch, per-step stats |
| `server.py` | M3 | 246 | FastAPI app, engine loop in a worker thread, SSE streaming, abort on disconnect |
| `bench/load.py`, `bench/metrics.py` | M3 | 189 | open-loop Poisson load generator, TTFT/TPOT/ITL/goodput |
| `kernels/paged_attention.py` | M4 | 93 | Triton paged attention: block-table reads, online softmax, GQA |
| `quant.py` | kernel | 96 | 4-bit reference format, `QuantLinear` |

Models supported: Llama-architecture models with plain RoPE (SmolLM2, TinyLlama) and Qwen2/Qwen2.5.
Llama 3.x needs its scaled RoPE first (fails loudly today).

## 2. Milestones

Each milestone ends with tests passing on a CPU and a short list of things you should be able to
explain without notes. If you can't explain an item, that file is the next thing to read.

### M0: naive engine (done)
One request, contiguous cache, matches Hugging Face `generate` token for token (fp32, tiny random models).

Explain this:
- [ ] Prefill vs decode: why prefill is compute-bound and decode is memory-bound (arithmetic intensity: at batch size 1 in fp16, decode does about 1 flop per byte of weight it loads; a GPU needs hundreds to stay busy).
- [ ] Why a KV cache is correct (causality: old K/V never change) and what it trades (compute for memory).
- [ ] KV cache size per token = 2 x layers x kv_heads x head_dim x bytes. Work it out for Qwen2.5-1.5B fp16 (28 KB/token).
- [ ] GQA: why 12 query heads share 2 KV heads, and what that does to cache size.
- [ ] RoPE: why K is stored already rotated, and why every token needs its true absolute position.
- [ ] Why `forward` returns hidden states and logits are computed only for last tokens.

### M1: paged KV cache (done)
Pool of fixed-size blocks; block table per sequence; scatter writes via slot mapping, gather reads.

Explain this:
- [ ] Internal vs external fragmentation, and why paging leaves at most one partly-filled block per sequence.
- [ ] Compute the slot for (block_table, position) by hand. (`test_block_table_slot_math`)
- [ ] Why block size is a trade-off: small blocks waste less memory, large blocks make the attention kernel's reads more efficient (vLLM default 16).
- [ ] How many sequences fit: free GPU memory / bytes per token / average sequence length.
- [ ] What our gather costs vs vLLM's PagedAttention kernel, which reads blocks in place.

### M2: continuous batching + scheduler (done)
Re-forms the batch every step; mixes prefill and decode in one forward; preempts by recompute.

Explain this:
- [ ] Static vs continuous batching: the idle-slot and head-of-line problems the Orca paper fixed.
- [ ] Why a flattened batch with no padding works (attention is per sequence; every other op is per token).
- [ ] The scheduling policy, and why it is strict FCFS (starvation) and admits nothing in a step that preempted (thrashing).
- [ ] `num_computed`: how one integer covers prefill, decode and recompute.
- [ ] Recompute vs swap preemption: what each costs.
- [ ] Why `max_num_batched_tokens` exists (step latency for everyone already decoding, activation memory).
- [ ] Why the tests compare batched outputs to one-at-a-time outputs, and why the test models use larger init.

### M3: OpenAI-compatible server + load generator (done)
- `server.py`: `POST /v1/completions` with `stream: true` (server-sent events). An asyncio loop runs `engine.step()` in a background task and pushes each token to its request's queue.
- `bench/load.py`: one client for both engines. Poisson arrivals at a set request rate (or a fixed concurrency), prompts from a fixed seed dataset, `ignore_eos` so every request produces exactly its `max_tokens`. Records per-request arrival, every token timestamp, end.
- Same client against `vllm serve` gives an apples-to-apples comparison.

Explain this:
- [ ] Why `engine.step()` runs in a worker thread and why only the engine-loop coroutine touches the engine (the inbox pattern in `AsyncEngine`).
- [ ] Server-sent events: what one chunk looks like, and why a request is aborted when the client disconnects.
- [ ] Why streaming text is decoded from the whole output each time instead of token by token (multi-token characters, U+FFFD).
- [ ] Open-loop vs closed-loop load, and why only open-loop shows the point where queueing makes TTFT explode.
- [ ] TTFT, TPOT, ITL, goodput: compute each by hand from a list of timestamps (`test_metrics_by_hand`).

### M4: make it fast enough to be worth measuring (GPU; attention backends written)
The CPU reference path would lose to vLLM by 100x for reasons unrelated to the ideas. Swap in, one at a time, measuring each:
1. Attention backend. The target GPU is an RTX 5070 (sm_120), where FlashAttention was reported unsupported in early 2026, so: first PyTorch SDPA per sequence over the gathered context (a quick win, works everywhere), then our own Triton paged-attention kernel that reads blocks in place (what vLLM's `TRITON_ATTN` backend does on these cards). Our `attention_ref` stays as the test oracle.
2. Batched sampling on the GPU (one kernel for the batch instead of a Python loop).
3. CUDA graphs for decode steps at fixed batch sizes (removes Python and launch overhead, which dominates small decode steps).
4. The 4-bit Triton kernel in place of the fp16 linears (see `KERNEL_INTERFACE.md`).

Explain this:
- [ ] Online softmax: why rescaling by exp(m_old - m_new) gives exactly the same result as softmax over the full row, and why it means no T x S score matrix in memory.
- [ ] How the kernel finds a context token's K: position -> block table -> slot -> pointer, inside the kernel instead of a gather copy.
- [ ] Why one program per (token, head) is fine for decode and wasteful for prefill (no K/V reuse across query tokens); what a tiled prefill kernel changes.
- [ ] GQA in a kernel: query head h reads kv head h // GROUP; nothing is copied.
- [ ] Kernel launch overhead, and why CUDA graphs need fixed shapes (hence padding the decode batch to a few fixed sizes).
- [ ] How to test a GPU kernel without a GPU (TRITON_INTERPRET=1) and what that can't tell you (speed, races).

### M5: evaluation vs vLLM (on your RTX 5070)
See section 4.

### Stretch (only if time)
Prefix caching (hash full blocks, share them with reference counts), chunked prefill (split long prompts across steps so decodes keep flowing), a Triton paged-decode attention kernel of our own.

## 3. Metrics

Definitions follow vLLM's benchmark script, so numbers are comparable.

| metric | definition | what moves it |
|---|---|---|
| TTFT | first token time - request arrival time | queueing, prefill cost, scheduling policy |
| TPOT | (last token time - first token time) / (output tokens - 1), per request | decode step time, batch size |
| ITL | every gap between consecutive tokens of a request | spikes when long prefills share a step (chunked prefill fixes this) |
| E2E latency | last token time - arrival | all of the above |
| Output throughput | total output tokens / wall time | batch size, memory, kernels |
| Request throughput | finished requests / wall time | |
| Goodput | requests/s that meet an SLO (e.g. TTFT < 1 s and TPOT < 50 ms) | the honest single number |
| KV memory | blocks used / total, per step; tokens actually stored / slots allocated | paging efficiency |
| Peak GPU memory | `torch.cuda.max_memory_allocated` | |

Report p50, p90 and p99 for latencies, never just the mean: tail latency is what users feel.

## 4. Evaluation plan vs vLLM

- Hardware: your own RTX 5070, 12 GB, on your PC (WSL2 on Windows or Linux). No rental. Setup: `gpu/SETUP.md`.
- Model: Qwen2.5-1.5B-Instruct in fp16 (3.1 GB, ungated, GQA). Optional second point: Qwen2.5-3B. 7B only with the 4-bit kernel.
- Workload: fixed-seed synthetic prompts (input 512, output 128 and input 1024, output 256), plus a ShareGPT-shaped length mix. `ignore_eos` on both engines.
- Sweep: request rate 1, 2, 4, 8, 16, inf (all at once) req/s; 500 requests per point; 2 repeats.
- Fairness: same dtype, same max_num_seqs and max_num_batched_tokens, same KV cache capacity in tokens (setup.sh reads vLLM's and passes it to ours with `--num-blocks`), prefix caching off in both. Report vLLM twice: default, and `--enforce-eager` (no CUDA graphs) to show how much of the gap is graphs vs everything else.
- Ablations of our own engine (this is the part that shows understanding): naive M0 vs M1 vs M2 vs each M4 step, same workload. Each row answers "what did that idea buy".
- Deliverables: `bench/results/*.json`, one plot per metric vs request rate, a results table in the README.

Honest expectation, to be replaced by measurements: with FlashAttention and CUDA graphs a small Python engine like nano-vllm reports throughput close to vLLM on simple offline workloads. Ours will likely be well behind before M4 and somewhere in the 40-90% range after it. Whatever the number is, the README states it plainly.

## 5. Kernel integration

The 4-bit kernel project owns `/mnt/project-files/triton-kernel/`. The contract is
`KERNEL_INTERFACE.md` here; the format's source of truth is `minserve/quant.py`. The engine turns it
on with `quantize_model(model, backend="triton")`. Expected result to verify, not assume: faster
decode (memory-bound, 4x fewer weight bytes), little gain or a loss in prefill (compute-bound).

## 6. Code rules

- Each file starts with a docstring saying what idea it implements and why.
- Comments explain why, not what.
- Every optimization keeps the slow reference path as its test oracle.
- Every milestone adds a test that compares against something simpler (HF, then M0, then the CPU path).

## 7. Open decisions

- GitHub repository: name, and public or private. Not created yet.
- GPU: your RTX 5070 locally; this cloud session can't reach it, so runs happen on your PC (yourself, or Claude Code in WSL).
