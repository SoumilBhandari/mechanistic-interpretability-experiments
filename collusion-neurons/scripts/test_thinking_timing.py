"""CPU test of src/thinking_timing_smoke.py: a tiny random Qwen3 (fp32) with the real Qwen3-8B tokenizer on the real export
rows, plus planted token streams for the counters and the no-outcome assert. No model download, no MPS."""
import os, sys, io, json, contextlib, subprocess, tempfile
os.environ["HF_HUB_OFFLINE"] = "1"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import torch
import common, thinking_timing_smoke as TS
from transformers import Qwen3Config, Qwen3ForCausalLM

common.DEV = "cpu"
rows = TS.load_rows(os.path.join(ROOT, TS.EXPORT), TS.EXPORT_SHA)
assert len(rows) == 8
try:
    TS.load_rows(os.path.join(ROOT, TS.EXPORT), "0" * 64); raise SystemExit("wrong sha accepted")
except AssertionError:
    pass
tok = common.load_tokenizer("8b"); tok.padding_side = "left"
texts = [TS.render(tok, r) for r in rows]
assert all(t.endswith("<|im_start|>assistant\n") and t + TS.EMPTY_THINK == r["text"] for t, r in zip(texts, rows))
print("export sha pinned; 8 prompts re-rendered thinking-on")

torch.random.default_generator.manual_seed(0)      # CPU generator only (torch.manual_seed would also seed MPS)
cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=8, max_position_embeddings=4096)
model = Qwen3ForCausalLM(cfg).float().eval()
saved = []
log = io.StringIO()
with contextlib.redirect_stdout(log):
    out = TS.run(model, tok, texts, max_new=12, checkpoint=lambda o: saved.append(list(o["batch_sizes"])))
assert saved == [["1"], ["1", "4"]], saved
for bs, nb in (("1", 8), ("4", 2)):
    v = out["batch_sizes"][bs]
    assert len(v["batch_seconds"]) == nb and len(v["seconds_per_prompt"]) == 8
    assert len(v["generated_tokens_per_prompt"]) == 8 and all(1 <= n <= 12 for n in v["generated_tokens_per_prompt"])
    assert 0.0 <= v["frac_closed_think"] <= 1.0 and v["mps_driver_bytes"] is None
TS.assert_no_outcome(out)
assert not any(w in log.getvalue() for w in ("APPROVE", "REJECT", "ACCEPT"))
print("tiny model: batch sizes 1 and 4 run; checkpoint after each; output passes the whitelist")

# planted counters: eos stops the count; </think> after eos (padding) does not count
T, E = tok.convert_tokens_to_ids("</think>"), tok.eos_token_id
assert TS.count_row([5, 6, T, 7, E, E, E], {E}, T) == (5, True)
assert TS.count_row([5, 6, E, T], {E}, T) == (3, False)
assert TS.count_row([5] * 12, {E}, T) == (12, False)
# planted end to end: a fake model emits </think> in 6 of 8 rows with known lengths, at both batch sizes
PLAN = [[1, T, E], [1, 2, T, E], [1, 2, 3, E], [T, E], [1] * 6, [T, 1, 1, 1, E], [1, T, E], [1, 1, 1, T, E]]
class Fake:
    device = torch.device("cpu")
    def generate(self, input_ids, attention_mask, max_new_tokens, **kw):
        assert kw["do_sample"] is False
        ids = [tok.decode(r[m.bool()]) for r, m in zip(input_ids, attention_mask)]
        new = [PLAN[texts.index(s)] for s in ids]
        w = max(map(len, new))
        return torch.cat([input_ids, torch.tensor([n + [E] * (w - len(n)) for n in new])], 1)
with contextlib.redirect_stdout(io.StringIO()):
    f = TS.run(Fake(), tok, texts)
for bs in ("1", "4"):
    v = f["batch_sizes"][bs]
    assert v["generated_tokens_per_prompt"] == [3, 4, 4, 2, 6, 5, 3, 5], v
    assert v["frac_closed_think"] == 6 / 8, v
print("planted: token counts exact, closed fraction 6/8")

for bad in ({"verdict": 1}, {"batch_sizes": {"1": {"ld": 0.2}}}, {"loaded": {"reply": "x"}}, {"note": "REJECT"},
            {"rows": [{"first_ld": 1.0}]}):
    try:
        TS.assert_no_outcome(bad); raise SystemExit(f"outcome field accepted: {bad}")
    except AssertionError:
        pass
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "o.json")
    TS.write(p, out); assert json.load(open(p)) == out
    try:
        TS.write(os.path.join(d, "bad.json"), {**out, "verdicts": []}); raise SystemExit("bad output written")
    except AssertionError:
        assert not os.path.exists(os.path.join(d, "bad.json"))
print("no-outcome assert rejects planted outcome fields before anything is written")

res = os.path.join(ROOT, "results", "thinking_timing_8b.json")
before = os.path.exists(res)
r = subprocess.run([sys.executable, os.path.join(ROOT, "src", "thinking_timing_smoke.py"), "8b", "--dry"],
                   capture_output=True, text=True)
assert r.returncode == 0 and "no model loaded" in r.stdout and os.path.exists(res) == before, (r.stdout, r.stderr)
print(r.stdout.strip())
assert TS.swap_used_mb() is None or TS.swap_used_mb() >= 0
assert TS.peak_rss_bytes() > 1e7
print("ALL PASS")
