"""M3: an OpenAI-compatible HTTP server around LLMEngine.

    POST /v1/completions   {"prompt": str | list[int], "max_tokens", "temperature", "top_p", "top_k",
                            "stop_token_ids", "ignore_eos", "seed", "stream"}
    GET  /health

Same request format as `vllm serve`, so one load generator can drive both engines.

Concurrency model, the part worth understanding:
  - HTTP handlers run on the asyncio event loop. They must never block it, or every other
    request (including token streaming) freezes.
  - engine.step() is blocking GPU/CPU work. It runs in a worker thread (asyncio.to_thread), one
    step at a time, driven by a single background coroutine: the "engine loop".
  - The engine is not thread-safe, so handlers never touch it directly. They drop new requests in
    `self.pending` and abort ids in `self.to_abort`; the engine loop applies both *between* steps,
    on the event-loop thread, while no step is running.
  - Each request gets an asyncio.Queue. The engine loop pushes that request's tokens into it after
    every step; the handler awaits the queue and streams each token out as a server-sent event.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .engine import LLMEngine, StepEvent
from .sampling import SamplingParams

log = logging.getLogger("minserve.server")


@dataclass
class _Pending:
    prompt_ids: list[int]
    params: SamplingParams
    queue: asyncio.Queue
    ready: asyncio.Future  # resolves to the engine's seq_id once the request is added


class AsyncEngine:
    def __init__(self, engine: LLMEngine):
        self.engine = engine
        self.pending: list[_Pending] = []
        self.to_abort: list[int] = []
        self.queues: dict[int, asyncio.Queue] = {}
        self.wakeup = asyncio.Event()
        self.task: asyncio.Task | None = None

    def start(self) -> None:
        self.task = asyncio.create_task(self._loop())

    async def submit(self, prompt_ids: list[int], params: SamplingParams) -> tuple[int, asyncio.Queue]:
        item = _Pending(prompt_ids, params, asyncio.Queue(), asyncio.get_running_loop().create_future())
        self.pending.append(item)
        self.wakeup.set()
        seq_id = await item.ready  # raises if the engine rejected the request (too long, etc.)
        return seq_id, item.queue

    def abort(self, seq_id: int) -> None:
        self.to_abort.append(seq_id)
        self.wakeup.set()

    def _apply_inbox(self) -> None:
        for item in self.pending:
            try:
                seq_id = self.engine.add_request(item.prompt_ids, item.params)
            except ValueError as e:
                item.ready.set_exception(e)
                continue
            self.queues[seq_id] = item.queue
            item.ready.set_result(seq_id)
        self.pending.clear()
        for seq_id in self.to_abort:
            self.engine.abort(seq_id)
            self._close(seq_id)
        self.to_abort.clear()

    def _close(self, seq_id: int) -> None:
        self.queues.pop(seq_id, None)
        self.engine.seqs.pop(seq_id, None)  # a long-running server must not keep every request forever

    async def _loop(self) -> None:
        while True:
            self._apply_inbox()
            if not self.engine.has_unfinished():
                self.wakeup.clear()
                await self.wakeup.wait()  # idle: sleep until a request arrives, do not spin
                continue
            try:
                events: list[StepEvent] = await asyncio.to_thread(self.engine.step)
            except Exception as e:  # noqa: BLE001
                # A failed step must not take the server down with it: before this, the loop task
                # died and every request in flight, and every later one, waited forever. Fail the
                # requests that were in the batch, free their blocks, and keep serving.
                log.exception("engine step failed; failing %d in-flight requests", len(self.queues))
                for seq_id, q in list(self.queues.items()):
                    self.engine.abort(seq_id)
                    q.put_nowait(EngineError(repr(e)))
                    self._close(seq_id)
                continue
            for ev in events:
                q = self.queues.get(ev.seq_id)
                if q is not None:
                    q.put_nowait(ev)
                if ev.finished:
                    self._close(ev.seq_id)


@dataclass
class EngineError:
    """Put on a request's queue instead of a StepEvent when the engine failed mid-request."""

    message: str


class IncrementalDetokenizer:
    """Turns a growing list of token ids into text deltas for streaming.

    Decoding token by token is wrong: one character can span several tokens (emoji, CJK, and
    byte-level BPE in general), and a lone partial token decodes to U+FFFD. So decode the whole
    output each time, send only the new suffix, and hold back while the text ends in U+FFFD.
    (O(n^2) over a response; vLLM decodes a sliding window of recent tokens instead.)
    """

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.ids: list[int] = []
        self.sent = ""

    def add(self, token_id: int) -> str:
        if self.tok is None:
            return ""
        self.ids.append(token_id)
        text = self.tok.decode(self.ids, skip_special_tokens=True)
        if text.endswith("�") or not text.startswith(self.sent):
            return ""
        delta, self.sent = text[len(self.sent):], text
        return delta


def build_app(engine: LLMEngine, tokenizer=None, model_name: str = "minserve") -> FastAPI:
    state: dict[str, AsyncEngine] = {}

    @asynccontextmanager
    async def lifespan(app):
        # The engine loop must start inside the server's event loop, so it is created here.
        state["engine"] = AsyncEngine(engine)
        state["engine"].start()
        yield
        state["engine"].task.cancel()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/v1/completions")
    async def completions(request: Request):
        body = await request.json()
        try:
            prompt = body["prompt"]
            if isinstance(prompt, str):
                if tokenizer is None:
                    return JSONResponse({"error": "server has no tokenizer; send token ids"}, status_code=400)
                prompt_ids = tokenizer.encode(prompt)
            else:
                prompt_ids = [int(t) for t in prompt]
            params = SamplingParams(
                max_tokens=int(body.get("max_tokens", 16)),
                temperature=float(body.get("temperature", 1.0)),  # OpenAI's default is 1, not greedy
                top_p=float(body.get("top_p", 1.0)),
                top_k=int(body.get("top_k", 0) or 0),
                stop_token_ids=[int(t) for t in body.get("stop_token_ids", [])],
                ignore_eos=bool(body.get("ignore_eos", False)),
                seed=body.get("seed"),
            )
            seq_id, queue = await state["engine"].submit(prompt_ids, params)
        except (KeyError, TypeError, ValueError) as e:  # bad request: say so, touch nothing
            return JSONResponse({"error": f"invalid request: {e!r}"}, status_code=400)
        aeng = state["engine"]
        req_id, created = f"cmpl-{uuid.uuid4().hex}", int(time.time())
        detok = IncrementalDetokenizer(tokenizer)

        def chunk(text, token_ids, finish_reason, usage=None):
            out = {"id": req_id, "object": "text_completion", "created": created, "model": model_name,
                   "choices": [{"index": 0, "text": text, "token_ids": token_ids, "logprobs": None,
                                "finish_reason": finish_reason}]}
            if usage:
                out["usage"] = usage
            return out

        if body.get("stream", False):
            async def sse():
                n, ev = 0, None
                try:
                    while True:
                        ev = await queue.get()
                        if isinstance(ev, EngineError):
                            yield f"data: {json.dumps({'error': ev.message})}\n\n"
                            return
                        n += 1
                        yield f"data: {json.dumps(chunk(detok.add(ev.token), [ev.token], ev.finish_reason))}\n\n"
                        if ev.finished:
                            break
                    yield "data: [DONE]\n\n"
                finally:
                    if not isinstance(ev, EngineError) and (n == 0 or not ev.finished):  # client went away mid-stream: free the KV cache now
                        aeng.abort(seq_id)

            return StreamingResponse(sse(), media_type="text/event-stream")

        ids, text = [], []
        while True:
            ev = await queue.get()
            if isinstance(ev, EngineError):
                return JSONResponse({"error": ev.message}, status_code=500)
            ids.append(ev.token)
            text.append(detok.add(ev.token))
            if ev.finished:
                break
        usage = {"prompt_tokens": len(prompt_ids), "completion_tokens": len(ids),
                 "total_tokens": len(prompt_ids) + len(ids)}
        return chunk("".join(text), ids, ev.finish_reason, usage)

    return app


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--kv-fraction", type=float, default=0.8)
    ap.add_argument("--attn-backend", choices=["ref", "sdpa", "triton"], default=None,
                    help="default: triton on a GPU, ref on CPU")
    ap.add_argument("--num-blocks", type=int, default=0, help="fix the KV cache size (to match vLLM's); 0 = from free memory")
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--max-num-batched-tokens", type=int, default=4096)
    ap.add_argument("--enforce-eager", action="store_true",
                    help="disable CUDA graph capture/replay for decode steps")
    ap.add_argument("--quant", choices=["none", "w4a16"], default="none",
                    help="weight quantization mode")
    ap.add_argument("--quant-backend", choices=["triton", "ref"], default=None,
                    help="W4A16 matmul backend (default: triton on GPU, ref on CPU)")
    ap.add_argument("--w4a16-tuned", default=None,
                    help="path to tuned W4A16 config JSON (falls back to W4A16_TUNED env var)")
    ap.add_argument("--group-size", type=int, default=128, help="W4A16 quantization group size")
    return ap


def load_model_for_server(args, device: str, dtype):
    from .model import CausalLM
    from .quant import load_quantized_model

    if args.quant == "w4a16":
        q_backend = args.quant_backend or ("triton" if device == "cuda" else "ref")
        return load_quantized_model(
            args.model, dtype=dtype, device=device, group_size=args.group_size,
            backend=q_backend, tuned_table=args.w4a16_tuned,
        )
    return CausalLM.from_pretrained(args.model, dtype=dtype, device=device)


def main():
    import torch
    import uvicorn
    from transformers import AutoTokenizer

    from .scheduler import SchedulerConfig

    args = build_arg_parser().parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = load_model_for_server(args, device, dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if args.num_blocks:
        num_blocks = args.num_blocks
    elif device == "cuda":
        free, _ = torch.cuda.mem_get_info()
        num_blocks = LLMEngine.num_blocks_for_memory(model, int(free * args.kv_fraction), args.block_size)
    else:
        num_blocks = 2048
    attn_backend = args.attn_backend or ("triton" if device == "cuda" else "ref")
    engine = LLMEngine(model, num_blocks, args.block_size,
                       SchedulerConfig(args.max_num_seqs, args.max_num_batched_tokens),
                       eos_token_id=tokenizer.eos_token_id,
                       attn_backend=attn_backend,
                       enforce_eager=args.enforce_eager)
    engine.capture_graphs()
    print(
        f"KV cache: {num_blocks} blocks x {args.block_size} tokens = {num_blocks * args.block_size} token slots | "
        f"attn={attn_backend} quant={args.quant} cuda_graphs={engine.use_cuda_graph}"
    )
    uvicorn.run(build_app(engine, tokenizer, args.model), host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
