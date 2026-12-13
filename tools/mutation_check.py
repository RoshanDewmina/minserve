"""Plant known bugs one at a time and check the test suite catches each (mutation testing).

    python tools/mutation_check.py              # all mutants, ~10 minutes on a laptop CPU
    python tools/mutation_check.py topk-off-by-one temp-multiply
    T=tests/test_invariants.py python tools/mutation_check.py ...   # run only one test file

Each mutant is (file, original text, buggy text, name). The file is restored after every run,
also on Ctrl-C. A mutant that SURVIVES is a bug the tests cannot see. Known survivor:
admit-while-preempting, which is equivalent: a preempted sequence goes to the front of the queue
and can never fit in the step that evicted it, so strict FCFS already blocks admission.
"""

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

M = [
 ("minserve/model.py", "positions.float()[:, None] * self.inv_freq(positions.device)[None, :]", "positions.float()[:, None] * self.inv_freq(positions.device)[None, :].half().float()", "rope-fp16-freq"),
 ("minserve/engine.py", 'if len(prompt_ids) == 0:\n            raise ValueError("prompt is empty")', "pass", "no-empty-check"),
 ("minserve/engine.py", 'if any(not 0 <= int(t) < vocab for t in prompt_ids):', "if False:", "no-vocab-check"),
 ("minserve/sampling.py", "if self.max_tokens < 1:", "if False:", "no-max-tokens-check"),
 ("minserve/server.py", "                    self.engine.abort(seq_id)\n                    q.put_nowait(EngineError", "                    q.put_nowait(EngineError", "step-fail-no-abort"),
 ("minserve/attention.py", "mask = k_positions[None, :] > q_positions[:, None]", "mask = k_positions[None, :] >= q_positions[:, None]", "ref-mask-off-by-one"),
 ("minserve/attention.py", "k = k.repeat_interleave(H // Hkv, dim=1)\n        v = v.repeat_interleave(H // Hkv, dim=1)", "k = k.repeat(1, H // Hkv, 1)\n        v = v.repeat(1, H // Hkv, 1)", "gqa-repeat"),
 ("minserve/attention.py", "mask = torch.arange(S, device=q.device)[None, :] <= q_positions[:, None]", "mask = torch.arange(S, device=q.device)[None, :] < q_positions[:, None] + 2", "sdpa-mask"),
 ("minserve/model.py", "x.pow(2).mean(-1, keepdim=True) + self.eps", "x.pow(2).mean(-1, keepdim=True)", "rmsnorm-no-eps"),
 ("minserve/scheduler.py", "over_budget = n > budget and bool(scheduled)", "over_budget = False", "ignore-token-budget"),
 ("minserve/scheduler.py", "if len(scheduled) >= self.cfg.max_num_seqs or over_budget", "if over_budget", "ignore-max-num-seqs"),
 ("minserve/scheduler.py", "victim = queue.pop()  # newest", "victim = queue.pop(0)  # newest", "preempt-oldest"),
 ("minserve/scheduler.py", "while self.waiting and not preempted:", "while self.waiting:", "admit-while-preempting"),
 ("minserve/scheduler.py", "break  # strict FCFS", "continue  # strict FCFS", "fcfs-skip"),
 ("minserve/scheduler.py", "            self.waiting.remove(seq)\n        self.bm.release(seq)", "            self.waiting.remove(seq)", "finish-no-release"),
 ("minserve/scheduler.py", "        seq.num_preemptions += 1\n        self.waiting.appendleft(seq)", "        seq.num_preemptions += 1\n        self.waiting.append(seq)", "preempt-to-back"),
 ("minserve/block_manager.py", "        seq.num_computed = 0", "        pass", "release-keeps-computed"),
 ("minserve/sampling.py", "logits = logits.masked_fill(logits < kth", "logits = logits.masked_fill(logits <= kth", "topk-off-by-one"),
 ("minserve/sampling.py", "drop = (cum - torch.softmax(sorted_logits, dim=-1)) >= params.top_p", "drop = cum >= params.top_p", "topp-drops-boundary"),
 ("minserve/sampling.py", "logits = logits / params.temperature", "logits = logits * params.temperature", "temp-multiply"),
 ("minserve/engine.py", "if len(seq.output_ids) >= p.max_tokens:", "if len(seq.output_ids) > p.max_tokens:", "max-tokens-plus-one"),
 ("minserve/engine.py", "if token in p.stop_token_ids or (token == self.eos_token_id and not p.ignore_eos):", "if (token == self.eos_token_id and not p.ignore_eos):", "ignore-stop-ids"),
 ("minserve/engine.py", "if token in p.stop_token_ids or (token == self.eos_token_id and not p.ignore_eos):", "if token in p.stop_token_ids or (token == self.eos_token_id):", "ignore-eos-flag"),
 ("bench/metrics.py", "/ (self.output_tokens - 1)", "/ self.output_tokens", "tpot-denominator"),
 ("bench/metrics.py", "hi = min(lo + 1, len(xs) - 1)", "hi = lo", "percentile-no-interp"),
 ("bench/metrics.py", "return self.chunk_times[0] - self.send_time", "return self.chunk_times[1] - self.send_time", "ttft-second-chunk"),
 ("minserve/server.py", 'if text.endswith("�") or not text.startswith(self.sent):', "if not text.startswith(self.sent):", "detok-no-holdback"),
 ("minserve/paged.py", "return blocks * self.block_size + pos % self.block_size", "return blocks * self.block_size + pos % (self.block_size - 1)", "slot-math"),
 ("minserve/sampling.py", "if generator is not None and generator.device != probs.device:\n        probs = probs.cpu()", "generator = None\n    if False:\n        pass", "seed-ignored"),
]


def main(only):
    survived = []
    for f, old, new, name in M:
        if only and name not in only:
            continue
        p = REPO / f
        src = p.read_text()
        if src.count(old) != 1:
            print(f"{name}: pattern found {src.count(old)} times, update the mutant")
            continue
        p.write_text(src.replace(old, new))
        cmd = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider"] + ([os.environ["T"]] if "T" in os.environ else [])
        try:
            ok = subprocess.run(cmd, cwd=REPO, capture_output=True, timeout=300).returncode == 0
        except subprocess.TimeoutExpired:
            ok = False  # a hang is a failure too (some scheduler bugs never finish)
        finally:
            p.write_text(src)
        print(f"{name}: {'SURVIVED' if ok else 'caught'}", flush=True)
        if ok:
            survived.append(name)
    print("survived:", survived)


if __name__ == "__main__":
    main(sys.argv[1:])
