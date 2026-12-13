"""Serving metrics from per-request timestamps. Definitions match vLLM's benchmark_serving.

Everything is computed from what the *client* saw, because that is what a user experiences: it
includes queueing, HTTP and streaming overhead, not just GPU time.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RequestRecord:
    send_time: float  # when the client sent the request (the "arrival" from the server's view)
    chunk_times: list[float] = field(default_factory=list)  # one per streamed token
    output_tokens: int = 0
    ok: bool = True
    error: str = ""

    @property
    def ttft(self) -> float:
        return self.chunk_times[0] - self.send_time

    @property
    def e2e(self) -> float:
        return self.chunk_times[-1] - self.send_time

    @property
    def tpot(self) -> float | None:
        """Average time per output token after the first. None for 1-token outputs."""
        if self.output_tokens < 2:
            return None
        return (self.chunk_times[-1] - self.chunk_times[0]) / (self.output_tokens - 1)

    @property
    def itls(self) -> list[float]:
        return [b - a for a, b in zip(self.chunk_times, self.chunk_times[1:])]


def percentile(xs: list[float], p: float) -> float:
    """Linear interpolation between closest ranks (same as numpy's default)."""
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize(records: list[RequestRecord], wall_time: float, slo_ttft: float | None = None, slo_tpot: float | None = None) -> dict:
    done = [r for r in records if r.ok and r.chunk_times]
    out_tokens = sum(r.output_tokens for r in done)
    res = {
        "num_requests": len(records),
        "num_failed": len(records) - len(done),
        "wall_time_s": wall_time,
        "request_throughput": len(done) / wall_time,
        "output_throughput_tok_s": out_tokens / wall_time,
        "total_output_tokens": out_tokens,
    }
    series = {
        "ttft": [r.ttft for r in done],
        "tpot": [t for r in done if (t := r.tpot) is not None],
        "itl": [x for r in done for x in r.itls],
        "e2e": [r.e2e for r in done],
    }
    for name, xs in series.items():
        for p in (50, 90, 99):
            res[f"{name}_p{p}_ms"] = 1000 * percentile(xs, p)
        res[f"{name}_mean_ms"] = 1000 * sum(xs) / len(xs) if xs else float("nan")
    if slo_ttft is not None and slo_tpot is not None:
        good = [r for r in done if r.ttft <= slo_ttft and (r.tpot is None or r.tpot <= slo_tpot)]
        res["goodput_req_s"] = len(good) / wall_time
    return res
