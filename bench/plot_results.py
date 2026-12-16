"""Generate clean PNG plots from bench/results/*.json.

Plots produced (in --out-dir):
  1. ttft_vs_rate.png        - TTFT p50 (solid) and p99 (dashed) vs Poisson request rate
  2. tpot_vs_rate.png        - TPOT p50 (solid) and p99 (dashed) vs Poisson request rate
  3. throughput_vs_rate.png  - Output throughput (tok/s) vs Poisson request rate
  4. ablation_bar.png        - M0->M4 (or custom labeled) ablation bar chart (tok/s)
  5. quant_decode.png        - (when --quant-eval JSON is given) FP16 vs W4A16 decode tok/s

Examples:
    python bench/plot_results.py --results-dir bench/results/2026-12-13_rtx5070_ref-backend \
        --out-dir bench/results/plots

    python bench/plot_results.py --results-dir bench/results \
        --ablation "M0 Naive=bench/results/offline_m0.json" \
                   "M2 Ref=bench/results/offline_ref.json" \
                   "M4 Triton=bench/results/offline_triton_eager.json" \
                   "M4 +Graphs=bench/results/offline_triton_graph.json" \
                   "M5 W4A16=bench/results/offline_w4a16.json" \
                   "vLLM=bench/results/offline_vllm.json" \
        --out-dir bench/results/plots
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ONLINE_RE = re.compile(r"^online_(.+)_r([0-9.]+|inf)\.json$")


def _rate_value(raw: str | float) -> float:
    if isinstance(raw, (int, float)):
        return float(raw)
    return float("inf") if str(raw).lower() == "inf" else float(raw)


def _rate_label(r: float) -> str:
    if math.isinf(r):
        return "inf"
    return str(int(r)) if r == int(r) else f"{r:g}"


def load_online_series(results_dir: Path) -> dict[str, dict[float, dict]]:
    """Scan a directory for `online_<label>_r<rate>.json` files."""
    series: dict[str, dict[float, dict]] = {}
    if not results_dir.is_dir():
        return series
    for path in sorted(results_dir.glob("online_*_r*.json")):
        m = ONLINE_RE.match(path.name)
        if not m:
            continue
        label, raw_rate = m.group(1), m.group(2)
        data = json.loads(path.read_text(encoding="utf-8"))
        rate = _rate_value(data.get("config", {}).get("request_rate", raw_rate))
        series.setdefault(label, {})[rate] = data
    return series


def _extract_throughput(data: dict) -> float:
    for key in ("output_throughput_tok_s", "output_tok_per_s", "decode_tok_s"):
        if key in data:
            return float(data[key])
    raise KeyError(f"no throughput key found in {sorted(data.keys())}")


def _sorted_rates(series: dict[str, dict[float, dict]]) -> list[float]:
    rates = sorted({r for pts in series.values() for r in pts})
    return rates


def _apply_rate_axis(ax, rates: list[float]):
    xs = list(range(len(rates)))
    ax.set_xticks(xs)
    ax.set_xticklabels([_rate_label(r) for r in rates])
    ax.set_xlabel("Request Rate (req/s)")
    ax.grid(True, linestyle=":", alpha=0.5)
    return {r: i for i, r in enumerate(rates)}


def plot_latency_vs_rate(
    series: dict[str, dict[float, dict]],
    metric: str,
    title: str,
    ylabel: str,
    out_path: Path,
) -> Path | None:
    if not series:
        return None
    rates = _sorted_rates(series)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    x_map = _apply_rate_axis(ax, rates)

    all_vals: list[float] = []
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for idx, (label, pts) in enumerate(sorted(series.items())):
        color = colors[idx % len(colors)]
        rs = [r for r in rates if r in pts]
        xs = [x_map[r] for r in rs]
        p50 = [pts[r][f"{metric}_p50_ms"] for r in rs]
        p99 = [pts[r][f"{metric}_p99_ms"] for r in rs]
        all_vals.extend(v for v in p50 + p99 if v > 0)
        ax.plot(xs, p50, marker="o", linestyle="-", linewidth=2, color=color, label=f"{label} p50")
        ax.plot(xs, p99, marker="^", linestyle="--", linewidth=1.6, alpha=0.85, color=color, label=f"{label} p99")

    if all_vals and max(all_vals) / max(min(all_vals), 1e-6) > 15:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_throughput_vs_rate(series: dict[str, dict[float, dict]], out_path: Path) -> Path | None:
    if not series:
        return None
    rates = _sorted_rates(series)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    x_map = _apply_rate_axis(ax, rates)

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for idx, (label, pts) in enumerate(sorted(series.items())):
        color = colors[idx % len(colors)]
        rs = [r for r in rates if r in pts]
        xs = [x_map[r] for r in rs]
        ys = [_extract_throughput(pts[r]) for r in rs]
        ax.plot(xs, ys, marker="o", linewidth=2.2, color=color, label=label)

    ax.set_ylabel("Output Throughput (tok/s)")
    ax.set_title("Output Throughput vs Request Rate")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_ablation_bar(bars: list[tuple[str, float]], out_path: Path, title: str = "M0 -> M4 Throughput Ablation") -> Path | None:
    if not bars:
        return None
    labels = [b[0] for b in bars]
    values = [b[1] for b in bars]

    fig, ax = plt.subplots(figsize=(max(6.5, 1.25 * len(bars)), 4.6))
    xs = list(range(len(bars)))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    bar_colors = [colors[i % len(colors)] for i in range(len(bars))]
    rects = ax.bar(xs, values, color=bar_colors, width=0.58, edgecolor="black", linewidth=0.6)

    for rect, val in zip(rects, values):
        ax.text(
            rect.get_x() + rect.get_width() / 2.0,
            val * 1.015 if val > 0 else 0.5,
            f"{val:.0f}",
            ha="center", va="bottom", fontsize=9, fontweight="bold",
        )

    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Output Throughput (tok/s)")
    ax.set_title(title)
    ax.set_ylim(bottom=0, top=max(values) * 1.15 if values else 1.0)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_quant_decode(quant_json: Path, out_path: Path) -> Path | None:
    data = json.loads(quant_json.read_text(encoding="utf-8"))
    modes = data.get("modes", {})
    batch_sizes = data.get("batch_sizes", [])
    present = [m for m in ("fp16", "w4a16") if m in modes and modes[m].get("decode")]
    if not present or not batch_sizes:
        return None

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    width = 0.35 if len(present) == 2 else 0.5
    xs = list(range(len(batch_sizes)))
    for m_idx, mode in enumerate(present):
        by_bs = {r["batch_size"]: r["decode_tok_s"] for r in modes[mode]["decode"]}
        ys = [by_bs.get(bs, 0.0) for bs in batch_sizes]
        offset = (m_idx - (len(present) - 1) / 2.0) * width
        rects = ax.bar([x + offset for x in xs], ys, width=width, label=mode.upper(), edgecolor="black", linewidth=0.6)
        for rect, val in zip(rects, ys):
            ax.text(rect.get_x() + rect.get_width() / 2.0, val * 1.015, f"{val:.0f}",
                    ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(xs)
    ax.set_xticklabels([f"B={bs}" for bs in batch_sizes])
    ax.set_ylabel("Decode Throughput (tok/s)")
    model_name = data.get("model", "model")
    ax.set_title(f"Decode Throughput: {model_name}")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main(argv=None) -> list[Path]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="bench/results", help="directory with online_*_r*.json files")
    ap.add_argument("--series", nargs="*", default=[], help="extra labeled dirs: label=path/to/dir")
    ap.add_argument("--ablation", nargs="*", default=[], help="labeled JSON files: label=path.json")
    ap.add_argument("--ablation-json", default=None, help="JSON list of {label, output_tok_per_s}")
    ap.add_argument("--quant-eval", default=None, help="path to bench/quant_eval.py JSON output")
    ap.add_argument("--out-dir", default=None, help="output directory for PNGs (default: <results-dir>/plots)")
    args = ap.parse_args(argv)

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir) if args.out_dir else results_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    series = load_online_series(results_dir)
    for spec in args.series:
        if "=" not in spec:
            raise ValueError(f"--series expects label=dir, got {spec!r}")
        label, path_str = spec.split("=", 1)
        loaded = load_online_series(Path(path_str))
        if len(loaded) == 1:
            series[label] = next(iter(loaded.values()))
        else:
            for sub_label, pts in loaded.items():
                series[f"{label}:{sub_label}"] = pts

    created: list[Path] = []
    for p in (
        plot_latency_vs_rate(series, "ttft", "TTFT (p50 & p99) vs Request Rate", "TTFT (ms)", out_dir / "ttft_vs_rate.png"),
        plot_latency_vs_rate(series, "tpot", "TPOT (p50 & p99) vs Request Rate", "TPOT (ms)", out_dir / "tpot_vs_rate.png"),
        plot_throughput_vs_rate(series, out_dir / "throughput_vs_rate.png"),
    ):
        if p is not None:
            created.append(p)

    ablation_bars: list[tuple[str, float]] = []
    if args.ablation_json:
        rows = json.loads(Path(args.ablation_json).read_text(encoding="utf-8"))
        ablation_bars = [(row["label"], _extract_throughput(row)) for row in rows]
    elif args.ablation:
        for spec in args.ablation:
            if "=" not in spec:
                raise ValueError(f"--ablation expects label=path.json, got {spec!r}")
            label, path_str = spec.split("=", 1)
            data = json.loads(Path(path_str).read_text(encoding="utf-8"))
            ablation_bars.append((label, _extract_throughput(data)))
    elif series:
        # Default ablation bar: peak throughput achieved by each engine/config in the sweep.
        for label, pts in sorted(series.items()):
            peak = max(_extract_throughput(d) for d in pts.values())
            ablation_bars.append((label, peak))

    if ablation_bars:
        p = plot_ablation_bar(ablation_bars, out_dir / "ablation_bar.png")
        if p is not None:
            created.append(p)

    quant_path = Path(args.quant_eval) if args.quant_eval else None
    if quant_path is None:
        found = sorted(results_dir.glob("quant_eval_*.json"))
        quant_path = found[0] if found else None
    if quant_path is not None and quant_path.is_file():
        p = plot_quant_decode(quant_path, out_dir / "quant_decode.png")
        if p is not None:
            created.append(p)

    for p in created:
        print(f"Wrote {p}")
    return created


if __name__ == "__main__":
    main()
