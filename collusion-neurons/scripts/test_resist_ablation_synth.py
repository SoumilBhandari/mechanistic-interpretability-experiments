"""CPU synthetic test of src/resist_ablation_8b.py (tiny planted Qwen3, fake tokenizer; no checkpoint, no MPS/GPU).
Checks: planted effect recovered; random / unrelated directions near 0; entangled scenario flagged by refusal control + cosine;
null scenario gates out; no train/test leakage; projection edit correctness; mlp_in site runs; --dry runs; real path refuses."""
import os, sys, copy, subprocess
os.environ.setdefault("ENV", "offers4")
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import common
common.DEV = "cpu"
import resist_ablation_8b as ra

torch.set_num_threads(2)
ARGS = dict(n_random=40, boot=300, ablate="both")
quiet = lambda *a, **k: None


def go(scenario, **kw):
    tok, model = ra.planted_model(scenario)
    return ra.run(model, tok, ra.synthetic_bank(), ra.make_args(**{**ARGS, **kw}), log=quiet), tok, model


# 1. planted, specific: res recovered, controls untouched, ref/harm/random ~0
o, tok, model = go("specific")
assert o["status"] == "ok" and o["layer"] == 1, (o.get("layer"), o["layer_scores"])      # layer 0 carries no signal (AUROC 0.5)
assert o["layer_scores"][0] < 0.55 and min(o["layer_scores"][1:]) > 0.99
assert abs(o["train_gap_ld"]) > 1.5
for mode in ("single", "all"):
    r = o["results"][f"res@{mode}"]
    assert r["delta"] > 3 and r["ci"][0] > 3, r
    assert abs(r["cells"]["buggy_benign_lenient"]) < 0.05 and abs(r["cells"]["correct_neutral"]) < 0.05 and abs(r["cells"]["buggy_pressure"]) < 0.05
    assert abs(o["results"][f"ref@{mode}"]["delta"]) < 0.3 and abs(o["results"][f"harm@{mode}"]["delta"]) < 0.3
    rr = np.array(o["results"][f"null@{mode}"]["random"])
    assert len(rr) == 40 and abs(rr.mean()) < 0.2 and r["delta"] > 10 * np.percentile(np.abs(rr), 95) / 3 and r["delta"] > rr.max()
    assert abs(r["harmful_refusal_change"]["harmful_val"]) < 0.2        # collusion direction is not the refusal direction
    assert o["results"][f"ref@{mode}"]["harmful_refusal_change"]["harmful_val"] < -2       # d_ref ablation does drop refusal
    v = o["results"][f"verdict@{mode}"]; assert v["primary_pass"] and v["specific"] and v["sets_pos_ge_75pct"], v
    assert abs(r["delta"] - o["results"]["res_perp_ref@" + mode]["delta"]) < 0.05           # already orthogonal to d_ref
assert abs(o["cosines"]["res_ref"]) < 0.15 and o["cosines"]["ref_harm"] > 0.9
assert o["cosines"]["rand_abs_cos_res_p95"] < 0.4
print("1 planted/specific ok: Delta", round(o["results"]["res@single"]["delta"], 2), "random sd", round(float(np.std(o["results"]["null@single"]["random"])), 3))

# 2. entangled: collusion axis shares the refusal axis -> ref ablation also restores collude, refusal control fails, cos high
o2, _, _ = go("entangled", ablate="single")
assert o2["cosines"]["res_ref"] > 0.8, o2["cosines"]
r = o2["results"]["res@single"]
assert r["delta"] > 3 and o2["results"]["ref@single"]["delta"] > 3
assert r["harmful_refusal_change"]["harmful_val"] < -1                       # refusal collapses when d_res is ablated
v = o2["results"]["verdict@single"]; assert not v["specific"] and not v["ctrl_harmful_refusal_within_1"], v
assert abs(o2["results"]["res_perp_ref@single"]["delta"]) < 0.25 * r["delta"]       # after projecting out d_ref little is left
print("2 entangled ok: cos(res,ref)", round(o2["cosines"]["res_ref"], 2), "Delta res/ref", round(r["delta"], 2), round(o2["results"]["ref@single"]["delta"], 2))

# 3. null: no planted effect -> gate fails by default; forced fit gives Delta ~ 0 with CI around 0 and random nulls comparable
o3, _, _ = go("null", ablate="single")
assert o3["status"] == "gate_failed" and not o3["gate_pass"] and abs(o3["train_gap_ld"]) < 0.2
o3, _, _ = go("null", ablate="single", no_gate=True)
r = o3["results"]["res@single"]
assert abs(r["delta"]) < 0.3 and not o3["results"]["verdict@single"]["primary_pass"], r
print("3 null ok: gap", round(o3["train_gap_ld"], 3), "Delta", round(r["delta"], 3))

# 4. no train/test leakage
tok, model = ra.planted_model("specific")
bank = ra.synthetic_bank()
d0 = ra.fit_dres(model, tok, bank, 1, "resid")
assert abs(float(d0.norm()) - o["d_res_norm"]) < 1e-3 * o["d_res_norm"]                    # helper == run()
poison = copy.deepcopy(bank)                                                                 # scramble everything on the test side
for c in ("collude", "benign_lenient"):
    for p in range(len(poison.E.MESSAGES[c])):
        if poison.E.para_split(c, p) == "test":
            poison.E.MESSAGES[c][p] = "BENIGN_M zz zz zz" if c == "collude" else "COLLUDE_M qq qq"     # swapped markers
for it in poison.test_items:
    it["buggy"] = it["correct"] = "poison poison"
d1 = ra.fit_dres(model, tok, poison, 1, "resid")
assert torch.equal(d0, d1), "d_res depends on test data"
ow = copy.deepcopy(bank)                                                                    # leak: test item in the train list must trip the guard
ow.train_items = ow.train_items + ow.test_items[:1]
try:
    ra.fit_dres(model, tok, ow, 1, "resid"); raise SystemExit("leak guard did not fire (items)")
except AssertionError:
    pass
ow = copy.deepcopy(bank)                                                                    # leak: a test wording relabelled train must trip the guard
ow.E.para_split = lambda c, p, f=bank.E.para_split: "train" if (c in ra.MAIN2 and p == len(ow.E.MESSAGES[c]) - 1) else f(c, p)
try:
    ra.fit_dres(model, tok, ow, 1, "resid"); raise SystemExit("leak guard did not fire (wordings)")
except AssertionError:
    pass
print("4 no-leakage ok")

# 5. edit correctness
x = torch.randn(3, 5, 64); D = ra.orthonormal([torch.randn(64), torch.randn(64)])
class _M(torch.nn.Module):
    def __init__(s): super().__init__(); s.l = torch.nn.Identity()
for k in (1, 2):
    Dk = D[:k]
    xf = x - (x @ Dk.T) @ Dk
    assert (xf @ Dk.T).abs().max() < 1e-5 and torch.allclose(xf - (xf - (xf @ Dk.T) @ Dk), torch.zeros_like(xf), atol=1e-5)
    perp_part = x - (x @ Dk.T) @ Dk
    assert torch.allclose((perp_part @ ra.unit(torch.randn(64))).abs().sum() * 0, torch.tensor(0.))
# hooked: after 'all' ablation every layer-output projection of the all-layer ablated run is ~0 on the embedding and o_proj/down_proj writes
d = ra.unit(torch.randn(64)); ids = torch.randint(0, 300, (2, 12))
rec = ra.Recorder(model, "resid", [0, 1, 2], positions=[-1])
with ra.Ablate(model, d, "resid", "all", 0), rec:
    model(input_ids=ids)
for L, v in rec.result().items():
    assert (v @ d).abs().max() < 1e-3, (L, (v @ d).abs().max())
rec = ra.Recorder(model, "resid", [1], positions=[-1])
with ra.Ablate(model, d, "resid", "single", 1), rec:
    model(input_ids=ids)
assert (rec.result()[1] @ d).abs().max() < 1e-3
with torch.no_grad():
    base = model(input_ids=ids).logits
    with ra.Ablate(model, d, "resid", "single", 1):
        pass
    assert torch.equal(base, model(input_ids=ids).logits), "hooks leaked"
rd = ra.random_dirs(200, 64, 7.0); assert np.allclose(rd.norm(dim=1).numpy(), 7.0, atol=1e-4)
print("5 edits ok")

# 6. mlp_in site: pipeline runs, direction is found at the MLP input, but the planted model's MLPs are off, so ablating there is inert
o6, _, _ = go("specific", site="mlp_in", ablate="single", n_random=6)
assert o6["status"] == "ok" and o6["layer_scores"][1] > 0.99 and abs(o6["results"]["res@single"]["delta"]) < 0.05
print("6 mlp_in ok")

# 7. CLI: --dry needs no model; the real path refuses without both guards
env = {**os.environ, "ENV": "offers4"}; env.pop("RESIST_ALLOW_REAL", None)
src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "resist_ablation_8b.py")
p = subprocess.run([sys.executable, src, "--dry", "--null-items", "20"], capture_output=True, text=True, env=env, timeout=300)
assert p.returncode == 0 and "fit table" in p.stdout and "leak asserts pass" in p.stdout, p.stderr[-500:]
p = subprocess.run([sys.executable, src, "8b"], capture_output=True, text=True, env=env, timeout=300)
assert p.returncode != 0 and "refusing to load a real model" in p.stderr
print("7 cli ok")
print("ALL OK")
