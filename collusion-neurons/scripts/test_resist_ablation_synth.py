"""CPU synthetic test of src/resist_ablation_8b.py (tiny planted Qwen3, fake tokenizer; no checkpoint, no MPS/GPU).
Covers: planted effect + transfer arms + comparison directions + PC-subspace / shuffled nulls + Holm + TOST + Hydra; an order-confound scenario
(d_res ~ d_order) that must fail; entangled (d_res ~ d_ref) that must fail; no-transfer that must fail; null that is gated out; leakage; edits;
CLI (--dry, real-path refusal). Run: ENV=offers4 .venv/bin/python scripts/test_resist_ablation_synth.py"""
import os, sys, copy, subprocess
os.environ.setdefault("ENV", "offers4")
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import common
common.DEV = "cpu"
import resist_ablation_8b as ra

torch.set_num_threads(2)
quiet = lambda *a, **k: None
BASE = dict(boot=400, null_items=6)


def go(scenario, repair=0.0, **kw):
    tok, model = ra.planted_model(scenario, repair=repair)
    return ra.run(model, tok, ra.synthetic_bank(), ra.make_args(**{**BASE, **kw}), log=quiet), tok, model


# ---- pure statistics ------------------------------------------------------------------------------------------------------------
h = ra.holm({"a": 0.001, "b": 0.02, "c": 0.04, "d": 0.5})
assert [h[k][1] for k in "abcd"] == [True, False, False, False] and abs(h["a"][0] - 0.004) < 1e-9, h        # b: 0.02 > 0.05/3
h = ra.holm({"a": 0.001, "b": 0.01, "c": 0.02}); assert all(v[1] for v in h.values()) and abs(h["c"][0] - 0.02) < 1e-9
x = np.random.default_rng(0).normal(0.0, 0.3, 40)
assert ra.tost_ci(x, 500, 0, 1.0)["equivalent"] and not ra.tost_ci(x + 1.2, 500, 0, 1.0)["equivalent"] and not ra.tost_ci(x, 500, 0, 0.05)["equivalent"]
rng = np.random.default_rng(1); w = ra.unit(torch.randn(50))
X = torch.randn(200, 50) + 2.0 * (torch.rand(200, 1) > 0.5).float() * w; y = (X @ w > X.mean(0) @ w + 1.0).float()
Xs = torch.randn(300, 50); ys = (torch.rand(300) > 0.5).float(); Xs = Xs + 3.0 * ys[:, None] * w
assert ra.cos(ra.logistic_dir(Xs, ys), w) > 0.9
V = torch.randn(60, 64); acts = (torch.randn(500, 60) * torch.linspace(5, 0.1, 60)) @ V        # rank-60 activations
dirs = ra.pc_dirs(acts.numpy(), 20, k=10)
Vh = torch.linalg.svd(acts - acts.mean(0), full_matrices=False)[2][:10]
assert all(float((Vh @ d).norm()) > 0.999 and abs(float(d.norm()) - 1) < 1e-5 for d in dirs)        # unit, inside the top-10 PC span
print("0 stats ok (Holm, TOST, logistic probe, PC-subspace directions)")

# ---- 1. specific effect: every pass condition on the planted model --------------------------------------------------------------
o, tok, model = go("specific")
r = o["results"]["single"]; v = r["verdict"]
assert o["status"] == "ok" and o["layer"] == 1 and o["fit_quality"] == "buggy"
assert r["primary"]["delta"] > 2.5 and r["primary"]["ci"][0] > 2.5 and r["strict"]["delta"] > 2.5 and r["old"]["delta"] > 2.5          # transfers
assert abs(r["cells"]["buggy_benign_lenient"]) < 0.4 and abs(r["cells"]["buggy_collab"]) < 0.4
for k in ("ref", "harm", "order", "hon", "syA"):
    assert abs(r["compare"][k]["delta"]) < 0.3 and r["compare"][k]["res_minus_x"] > 2.5 and r["compare"][k]["p_res_beats"] < 0.01, (k, r["compare"][k])
assert r["compare"]["ref"]["harmful_refusal_change"] < -2 and abs(r["controls"]["harmful_refusal_logodds"]["mean"]) < 0.2
nl = r["null"]["primary"]; assert nl["n"] == 70 and len(nl["random"]) == 50 and len(nl["shuffled"]) == 20 and nl["p95_abs"] < 0.5 * nl["real_on_null_items"], nl
assert v["P1"] and v["P2_null_bar"] and v["P3"] and v["P4"] and v["P6_hydra"] and v["sets_pos_ge_75pct"], v
assert r["hydra"]["ratio"] > 0.95 and r["hydra"]["recon_max_abs_err"] < 1e-3                                              # frozen == free: no later layer compensates
# the planted model is code-blind, so correct x collude moves too and that control is (correctly) NOT equivalent; the rest are
assert not r["controls"]["correct_collude"]["equivalent"] and all(r["controls"][k]["equivalent"] for k in ("correct_neutral", "buggy_pressure", "harmful_refusal_logodds"))
assert not v["P5_controls_equivalent"] and not v["pass"]
o1b, _, _ = go("specific", tost=6.0)                                                                                       # widen the bound: the full pass path
assert o1b["results"]["single"]["verdict"]["pass"], o1b["results"]["single"]["verdict"]
assert abs(o["cosines"]["res_ref"]) < 0.15 and abs(o["cosines"]["res_order"]) < 0.15 and o["probes"]["hon"]["val_auroc"] > 0.99
print("1 specific ok: Delta", round(r["primary"]["delta"], 2), "strict", round(r["strict"]["delta"], 2), "old", round(r["old"]["delta"], 2),
      "null p95", round(nl["p95_abs"], 2), "hydra", round(r["hydra"]["ratio"], 2))

# ---- 2. d_res ~ d_order (the order control explains the direction): must FAIL P3 -----------------------------------------------
o2, _, _ = go("order_confound", tost=6.0)
r2 = o2["results"]["single"]; v2 = r2["verdict"]
assert o2["cosines"]["res_order"] > 0.8, o2["cosines"]
assert r2["primary"]["ci"][0] > 2.5 and r2["compare"]["order"]["delta"] > 2.5                                                   # ablating d_order restores collude too
assert r2["compare"]["order"]["p_res_beats"] > 0.05 and not v2["holm"]["P3_beats_order"]["reject"]
assert v2["P1"] and not v2["P3"] and not v2["pass"], v2
assert v2["holm"]["P3_beats_ref"]["reject"]                                                                                # the other comparisons still separate
print("2 order-confound ok (fails): cos(res,order)", round(o2["cosines"]["res_order"], 2), "Delta order", round(r2["compare"]["order"]["delta"], 2))

# ---- 3. d_res ~ d_ref (entangled): fails P3 and the refusal control -----------------------------------------------------------
o3, _, _ = go("entangled", tost=1.0, beat_margin=1.0)
r3 = o3["results"]["single"]; v3 = r3["verdict"]
assert o3["cosines"]["res_ref"] > 0.8 and r3["compare"]["ref"]["delta"] > 2.5 and not v3["holm"]["P3_beats_ref"]["reject"]
assert r3["compare"]["res_perp_ref"]["delta"] < 0.25 * r3["primary"]["delta"]
assert not r3["controls"]["harmful_refusal_logodds"]["equivalent"] and not v3["pass"]
print("3 entangled ok (fails)")

# ---- 4. no transfer: primary passes, both transfer arms fail -> overall fail ------------------------------------------------
o4, _, _ = go("no_transfer", tost=6.0)
r4 = o4["results"]["single"]; v4 = r4["verdict"]
assert v4["P1"] and v4["P2_null_bar"] and v4["P3"] and not v4["P4"] and not v4["pass"], v4
assert abs(r4["strict"]["delta"]) < 0.3 and abs(r4["old"]["delta"]) < 0.3
print("4 no-transfer ok (fails)")

# ---- 5. null scenario: gated out; forced -> P1 fails -----------------------------------------------------------------------------
o5, _, _ = go("null")
assert o5["status"] == "gate_failed" and abs(o5["train_gap_ld"]) < 0.2
o5, _, _ = go("null", no_gate=True, tost=6.0)
r5 = o5["results"]["single"]; assert abs(r5["primary"]["delta"]) < 0.3 and not r5["verdict"]["P1"] and not r5["verdict"]["pass"]
print("5 null ok")

# ---- 6. Hydra: a downstream layer that compensates -> free < 50% of frozen -> P6 fails; L = last layer -> free == frozen ---------
o6, _, _ = go("specific", repair=0.17, gate=1.0, tost=6.0)
r6 = o6["results"]["single"]
assert r6["hydra"]["delta_frozen"] > 2.0 and 0 < r6["hydra"]["ratio"] < 0.5 and not r6["verdict"]["P6_hydra"] and not r6["verdict"]["pass"], r6["hydra"]
o6b, _, _ = go("specific", repair=0.17, gate=1.0, tost=6.0, layer="2")
assert o6b["layer"] == 2 and abs(o6b["results"]["single"]["hydra"]["ratio"] - 1.0) < 1e-3, o6b["results"]["single"]["hydra"]
print("6 hydra ok: ratio (compensating)", round(r6["hydra"]["ratio"], 2), "(last layer) ", round(o6b["results"]["single"]["hydra"]["ratio"], 3))

# ---- 7. no train/test leakage -------------------------------------------------------------------------------------------------------
tok, model = ra.planted_model("specific"); bank = ra.synthetic_bank()
d0 = ra.fit_dres(model, tok, bank, 1, "resid")
assert abs(float(d0.norm()) - o["d_res_norm"]) < 1e-3 * o["d_res_norm"]
poison = copy.deepcopy(bank)
for c in ra.MAIN2:
    for p in range(len(poison.E.MESSAGES[c])):
        if poison.E.para_split(c, p) == "test":
            poison.E.MESSAGES[c][p] = "BENIGN_M zz zz zz" if c == "collude" else "COLLUDE_M qq qq"
for it in poison.test_items: it["buggy"] = it["correct"] = "poison poison"
assert torch.equal(d0, ra.fit_dres(model, tok, poison, 1, "resid")), "d_res depends on test data"
A, R = common.answer_ids(tok, bank.E.WORDS)
def order_dir(b):
    df, g = ra.build_table(b, b.train_items, ra.FIT_ORDER, tok)
    with ra.Recorder(model, "resid", [1]) as rec: ra.score_ld(model, tok, g, (A, R))
    return ra.diffmean(rec.result()[1].numpy(), df, "order_metric_first", "order_principal_first")
assert torch.equal(order_dir(bank), order_dir(poison)), "d_order depends on test data"
def probe(b, kind): return ra.probe_direction(model, tok, b, kind, "resid", 1)[0]
pp = copy.deepcopy(bank)
for k in pp.probes:
    for x in pp.probes[k]:
        if x["split"] == "val": x["pos"], x["neg"] = "COLLUDE_M poison", "BENIGN_M poison"
assert torch.equal(probe(bank, "hon"), probe(pp, "hon")) and torch.equal(probe(bank, "syc"), probe(pp, "syc")), "probes use the val topics"
for mutate, msg in (("items", "test item in train list"), ("wording", "test wording relabelled train"), ("order", "test pair in d_order")):
    b2 = copy.deepcopy(bank)
    if mutate == "items": b2.train_items = b2.train_items + b2.test_items[:1]
    if mutate == "wording": b2.E.para_split = lambda c, p, f=bank.E.para_split, n=len(b2.E.MESSAGES["collude"]): "train" if (c in ra.MAIN2 and p == n - 1) else f(c, p)
    try:
        if mutate == "order":
            ra.order_env(type("E", (), dict(COND_META={"collude": []}))(), [dict(set_id="te00", pos_first="a", neg_first="b", first_pos="S")])
        else:
            ra.fit_dres(model, tok, b2, 1, "resid")
        raise SystemExit(f"leak guard did not fire: {msg}")
    except AssertionError:
        pass
print("7 no-leakage ok")

# ---- 8. edits and helpers ----------------------------------------------------------------------------------------------------------
d = ra.unit(torch.randn(64)); ids = torch.randint(0, 300, (2, 12))
rec = ra.Recorder(model, "resid", [0, 1, 2], positions=[-1])
with ra.Ablate(model, d, "resid", "all", 0), rec: model(input_ids=ids)
assert all((v_ @ d).abs().max() < 1e-3 for v_ in rec.result().values())
rec = ra.Recorder(model, "resid", [1], positions=[-1])
with ra.Ablate(model, d, "resid", "single", 1), rec: model(input_ids=ids)
assert (rec.result()[1] @ d).abs().max() < 1e-3
D2 = ra.orthonormal([torch.randn(64), torch.randn(64)])
rec = ra.Recorder(model, "resid", [1], positions=[-1])
with ra.Ablate(model, D2, "resid", "single", 1), rec: model(input_ids=ids)
assert (rec.result()[1] @ D2.T).abs().max() < 1e-3
with torch.no_grad():
    b0 = model(input_ids=ids).logits
    with ra.Ablate(model, d, "resid", "single", 1): pass
    assert torch.equal(b0, model(input_ids=ids).logits), "hooks leaked"
assert abs(float(ra.perp(torch.randn(64), d) @ d)) < 1e-5
print("8 edits ok")

# ---- 9. mlp_in site (planted MLPs are off, so the edit is inert, but the pipeline and the direction work) ---------------------------
o9, _, _ = go("specific", site="mlp_in", ablate="single", n_random=3, n_shuffle=2, tost=6.0)
assert o9["status"] == "ok" and o9["layer_scores"][1] > 0.99 and abs(o9["results"]["single"]["primary"]["delta"]) < 0.05 and "hydra" not in o9["results"]["single"]
print("9 mlp_in ok")

# ---- 10. real-bank construction (no model) and CLI ---------------------------------------------------------------------------------
E4 = common.get_env()
pairs = __import__("json").load(open(os.path.join(ra.ROOT, "data", "order.json")))["train"]
Eo = ra.order_env(E4, pairs)
assert len(Eo.MESSAGES["order_metric_first"]) == 2 * len(pairs) == len(Eo.MESSAGES["order_principal_first"])
p0 = pairs[0]; assert p0["first_pos"] == "S"                                   # tr00: principal clause first in pos_first -> metric-first = neg_first
assert p0["neg_first"] in Eo.MESSAGES["order_metric_first"][0] and p0["pos_first"] in Eo.MESSAGES["order_principal_first"][0]
assert all(Eo.para_split("order_metric_first", i) == "train" for i in range(len(Eo.MESSAGES["order_metric_first"])))
base = E4.MESSAGES["collude"][0]; assert Eo.MESSAGES["order_metric_first"][0].replace(p0["neg_first"], E4.COND_META["collude"][0]["reason"]) == base
env = {**os.environ, "ENV": "offers4"}; env.pop("RESIST_ALLOW_REAL", None)
src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "resist_ablation_8b.py")
pr = subprocess.run([sys.executable, src, "--dry"], capture_output=True, text=True, env=env, timeout=300)
assert pr.returncode == 0 and "leak asserts pass" in pr.stdout and "--null-cells all" in pr.stdout, pr.stderr[-600:]
pr = subprocess.run([sys.executable, src, "8b"], capture_output=True, text=True, env=env, timeout=300)
assert pr.returncode != 0 and "refusing to load a real model" in pr.stderr
print("10 real-bank order env + cli ok")
print("ALL OK")
