"""M3: the HTTP server and the load generator, end to end over real HTTP on localhost."""

import json
import socket
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn

from minserve.engine import LLMEngine
from minserve.naive import generate
from minserve.sampling import SamplingParams
from minserve.server import build_app

sys.path.insert(0, str(Path(__file__).parents[1] / "bench"))
import load  # noqa: E402
from metrics import RequestRecord, percentile, summarize  # noqa: E402


@pytest.fixture
def server(models):
    _, model = models
    engine = LLMEngine(model, num_blocks=128, block_size=4)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(build_app(engine), host="127.0.0.1", port=port, log_level="warning"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    while not srv.started:
        time.sleep(0.01)
    yield f"http://127.0.0.1:{port}", engine, model
    srv.should_exit = True
    t.join(timeout=5)


def _stream(url, prompt, max_tokens):
    ids = []
    with httpx.stream("POST", f"{url}/v1/completions", json={"prompt": prompt, "max_tokens": max_tokens,
                                                             "temperature": 0, "stream": True}, timeout=30) as r:
        for line in r.iter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                ids += json.loads(line[6:])["choices"][0]["token_ids"]
    return ids


def test_non_streaming_matches_naive(server):
    url, _, model = server
    r = httpx.post(f"{url}/v1/completions", json={"prompt": [1, 2, 3], "max_tokens": 10, "temperature": 0}, timeout=30)
    body = r.json()
    assert body["choices"][0]["token_ids"] == generate(model, [1, 2, 3], SamplingParams(max_tokens=10))
    assert body["usage"] == {"prompt_tokens": 3, "completion_tokens": 10, "total_tokens": 13}


def test_concurrent_streams_match_naive(server):
    """Several clients at once: the server batches them, and each still gets its own answer."""
    url, engine, model = server
    prompts = [[i, i + 1, i + 2, i + 3][: 1 + i % 4] for i in range(8)]
    results = [None] * len(prompts)

    def worker(i):
        results[i] = _stream(url, prompts[i], 12)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(prompts))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for p, got in zip(prompts, results):
        assert got == generate(model, p, SamplingParams(max_tokens=12))
    assert engine.block_manager.num_free == 128  # every block came back
    assert not engine.seqs  # finished requests are not kept around


def test_client_disconnect_frees_blocks(server):
    url, engine, _ = server
    with httpx.stream("POST", f"{url}/v1/completions", json={"prompt": [1, 2, 3], "max_tokens": 400,
                                                             "temperature": 0, "stream": True}, timeout=30) as r:
        lines = r.iter_lines()
        next(l for l in lines if l.startswith("data: "))  # read one token, then hang up
    deadline = time.time() + 5
    while engine.block_manager.num_free != 128 and time.time() < deadline:
        time.sleep(0.05)
    assert engine.block_manager.num_free == 128
    # freed because of the abort, not because it ran to max_tokens
    assert sum(s.num_decode_tokens for s in engine.stats) < 200


def test_load_generator_against_server(server):
    url, _, _ = server
    res = load.main(["--url", url, "--num-requests", "16", "--input-len", "8", "--output-len", "6",
                     "--request-rate", "200", "--token-high", "128"])
    assert res["num_failed"] == 0
    assert res["total_output_tokens"] == 16 * 6
    assert res["ttft_p50_ms"] > 0 and res["tpot_p50_ms"] > 0


def test_metrics_by_hand():
    # sent at 0, tokens at 1.0, 1.5, 2.0 -> TTFT 1.0, TPOT (2.0-1.0)/2 = 0.5, ITLs 0.5, 0.5
    r = RequestRecord(send_time=0.0, chunk_times=[1.0, 1.5, 2.0], output_tokens=3)
    assert (r.ttft, r.tpot, r.itls, r.e2e) == (1.0, 0.5, [0.5, 0.5], 2.0)
    s = summarize([r], wall_time=2.0, slo_ttft=1.0, slo_tpot=0.5)
    assert s["output_throughput_tok_s"] == 1.5 and s["goodput_req_s"] == 0.5
    assert percentile([1, 2, 3, 4], 50) == 2.5


@pytest.mark.parametrize("body", [
    {"prompt": [], "max_tokens": 4},                      # empty prompt: used to kill the engine loop
    {"prompt": [1, 2, 10_000], "max_tokens": 4},          # token id outside the vocabulary
    {"prompt": [1, 2], "max_tokens": 0},
    {"prompt": [1, 2], "max_tokens": 4, "top_p": 0},
    {"prompt": [1, 2], "max_tokens": 4, "temperature": -1},
    {"prompt": [1, 2], "max_tokens": "lots"},
    {"max_tokens": 4},                                    # no prompt at all
], ids=["empty", "bad-id", "max0", "top_p0", "temp-neg", "max-str", "no-prompt"])
def test_bad_request_is_rejected_and_server_keeps_serving(server, body):
    url, engine, model = server
    r = httpx.post(f"{url}/v1/completions", json={**body, "stream": True}, timeout=10)
    assert r.status_code == 400
    # the next, valid request is still served, correctly
    assert _stream(url, [1, 2, 3], 6) == generate(model, [1, 2, 3], SamplingParams(max_tokens=6))
    assert engine.block_manager.num_free == 128


def test_failed_step_fails_its_requests_but_not_the_server(server, monkeypatch):
    """If a step raises (a kernel bug, out of memory), the requests in that batch get an error and
    the server goes on serving new ones, with every KV block returned."""
    url, engine, model = server
    real_step = engine.step
    calls = {"n": 0}

    def flaky_step():
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated CUDA error")
        return real_step()

    monkeypatch.setattr(engine, "step", flaky_step)
    r = httpx.post(f"{url}/v1/completions", json={"prompt": [1, 2, 3], "max_tokens": 10, "temperature": 0}, timeout=10)
    assert r.status_code == 500 and "simulated" in r.json()["error"]
    assert engine.block_manager.num_free == 128
    assert _stream(url, [4, 5], 6) == generate(model, [4, 5], SamplingParams(max_tokens=6))
