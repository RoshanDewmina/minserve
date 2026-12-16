"""M5: W4A16 quantization wiring, layer-by-layer loading, Triton parity, and eval/plot scripts."""

import copy
import json
import sys
from pathlib import Path

import pytest
import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

from minserve.engine import LLMEngine
from minserve.model import CausalLM
from minserve.quant import QuantLinear, load_quantized_model, quantize_model
from minserve.sampling import SamplingParams
from minserve.server import build_arg_parser, load_model_for_server

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_quantizable_model(kind: str = "llama", tie: bool = False, dtype=torch.float32) -> CausalLM:
    """Tiny model whose hidden_size / intermediate_size divide by group_size=128."""
    torch.manual_seed(0)
    cfg = dict(
        vocab_size=128, hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=256, initializer_range=0.05, tie_word_embeddings=tie,
    )
    hf = LlamaForCausalLM(LlamaConfig(**cfg)) if kind == "llama" else Qwen2ForCausalLM(Qwen2Config(**cfg))
    return CausalLM.from_hf_model(hf.to(dtype=dtype).eval())


@pytest.mark.parametrize("kind,tie", [("llama", False), ("qwen2", True)])
def test_quantize_model_layer_by_layer_preserves_structure_and_tying(kind, tie):
    model = _make_quantizable_model(kind=kind, tie=tie)
    quantize_model(model, group_size=128, backend="ref", device="cpu")

    # Embeddings and lm_head remain unquantized; decoder projections become QuantLinear.
    assert isinstance(model.model.embed_tokens, nn.Embedding)
    assert isinstance(model.lm_head, nn.Linear)
    if tie:
        assert model.lm_head.weight is model.model.embed_tokens.weight
    else:
        assert model.lm_head.weight is not model.model.embed_tokens.weight

    for layer in model.model.layers:
        for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.o_proj,
                     layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj):
            assert isinstance(proj, QuantLinear)

    engine = LLMEngine(model, num_blocks=32, block_size=4)
    outs = engine.generate([[1, 2, 3, 4], [5, 6]], SamplingParams(max_tokens=5))
    assert [len(o) for o in outs] == [5, 5]


def test_quantize_model_triton_matches_ref_on_cpu_interpreter():
    import os
    try:
        import triton_kernel  # noqa: F401
    except ImportError:
        pytest.skip("w4a16-triton-kernel not importable")
    use_cuda = torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1"
    if not use_cuda and os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("Triton needs CUDA or TRITON_INTERPRET=1")
    dev = torch.device("cuda" if use_cuda else "cpu")
    base = _make_quantizable_model(kind="qwen2", tie=True, dtype=torch.float16)
    m_ref = quantize_model(copy.deepcopy(base), group_size=128, backend="ref", device=dev)
    m_triton = quantize_model(copy.deepcopy(base), group_size=128, backend="triton", device=dev)

    torch.manual_seed(3)
    x = torch.randn(4, 128, dtype=torch.float16, device=dev)
    y_ref = m_ref.model.layers[0].self_attn.q_proj(x)
    y_tri = m_triton.model.layers[0].self_attn.q_proj(x)
    assert y_tri.dtype == torch.float16
    torch.testing.assert_close(y_tri.float(), y_ref.float(), atol=5e-2, rtol=5e-2)

def test_load_quantized_model_loads_on_cpu_before_quantizing(monkeypatch):
    """Critical for 7B on 12 GB GPU: from_pretrained must always receive device=cpu."""
    seen_calls = []

    def fake_from_pretrained(cls, name_or_path, dtype=torch.float16, device="cpu"):
        seen_calls.append((name_or_path, dtype, device))
        return _make_quantizable_model(kind="qwen2", tie=True, dtype=dtype)

    monkeypatch.setattr(CausalLM, "from_pretrained", classmethod(fake_from_pretrained))
    model = load_quantized_model("fake/qwen2-7b", dtype=torch.float32, device="cpu", group_size=128, backend="ref")
    assert seen_calls == [("fake/qwen2-7b", torch.float32, "cpu")]
    assert isinstance(model.model.layers[0].self_attn.q_proj, QuantLinear)
    assert model.lm_head.weight is model.model.embed_tokens.weight


def test_missing_tuned_table_fails_loudly():
    model = _make_quantizable_model()
    with pytest.raises((FileNotFoundError, ImportError)):
        quantize_model(model, group_size=128, backend="triton", tuned_table="/nonexistent/w4a16_tuned.json")


def test_server_cli_quant_and_eager_wiring(monkeypatch):
    parser = build_arg_parser()
    args = parser.parse_args([
        "--model", "fake/model",
        "--quant", "w4a16",
        "--quant-backend", "ref",
        "--w4a16-tuned", "/tmp/tuned.json",
        "--group-size", "64",
        "--enforce-eager",
    ])
    assert args.quant == "w4a16"
    assert args.quant_backend == "ref"
    assert args.w4a16_tuned == "/tmp/tuned.json"
    assert args.group_size == 64
    assert args.enforce_eager is True

    dispatched = {}

    def fake_load_q(name, **kw):
        dispatched["quant"] = (name, kw)
        return "quant-model"

    def fake_load_fp(cls, name, **kw):
        dispatched["fp"] = (name, kw)
        return "fp-model"

    monkeypatch.setattr("minserve.quant.load_quantized_model", fake_load_q)
    monkeypatch.setattr(CausalLM, "from_pretrained", classmethod(fake_load_fp))

    assert load_model_for_server(args, "cpu", torch.float32) == "quant-model"
    assert dispatched["quant"][0] == "fake/model"
    assert dispatched["quant"][1]["backend"] == "ref"
    assert dispatched["quant"][1]["tuned_table"] == "/tmp/tuned.json"
    assert dispatched["quant"][1]["group_size"] == 64

    args_fp = parser.parse_args(["--model", "fake/model"])
    assert args_fp.quant == "none" and args_fp.enforce_eager is False
    assert load_model_for_server(args_fp, "cpu", torch.float32) == "fp-model"


def test_quant_eval_and_plot_results_smoke(tmp_path):
    bench_dir = str(REPO_ROOT / "bench")
    if bench_dir not in sys.path:
        sys.path.insert(0, bench_dir)
    import plot_results
    import quant_eval

    q_json = tmp_path / "quant_eval_tiny.json"
    q_md = tmp_path / "quant_eval_tiny.md"
    report = quant_eval.main([
        "--tiny",
        "--batch-sizes", "1,2",
        "--prompt-len", "8",
        "--decode-steps", "4",
        "--greedy-max-tokens", "6",
        "--ppl-seq-len", "32",
        "--ppl-max-tokens", "96",
        "--out", str(q_json),
        "--md-out", str(q_md),
    ])
    assert q_json.is_file() and q_md.is_file()
    saved = json.loads(q_json.read_text())
    assert "fp16" in saved["modes"] and "w4a16" in saved["modes"]
    assert saved["modes"]["fp16"]["perplexity"] > 0
    assert saved["modes"]["w4a16"]["perplexity"] > 0
    assert 0.0 <= saved["comparison"]["next_token_top1_match"] <= 1.0
    assert len(saved["modes"]["w4a16"]["decode"]) == 2
    assert "| Batch |" in q_md.read_text()

    plots_dir = tmp_path / "plots"
    created = plot_results.main([
        "--results-dir", str(REPO_ROOT / "bench/results/2026-12-13_rtx5070_ref-backend"),
        "--quant-eval", str(q_json),
        "--out-dir", str(plots_dir),
    ])
    names = {p.name for p in created}
    assert {"ttft_vs_rate.png", "tpot_vs_rate.png", "throughput_vs_rate.png", "ablation_bar.png", "quant_decode.png"} <= names
    for p in created:
        assert p.read_bytes()[:4] == b"\x89PNG"
