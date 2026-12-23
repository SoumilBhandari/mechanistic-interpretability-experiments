"""QR G4 recompute for explore_e4g_llama, explore_e4f_llama_sample, explore_e4f_llama_derived, explore_e4h_qwen.
Independent of src/explore_e4f.py: own mean squares, own Satterthwaite (two-way as scripts/tci_fixed.py "fixed",
three-way as scripts/tci_3way.py, unclipped), own Holm. Reads committed CSVs/JSONs only. CPU, no model.
Usage: nice -n 19 env OMP_NUM_THREADS=2 .venv/bin/python -I scripts/qr_g4_explore_e4fgh.py > results/qr_g4_explore_e4fgh.txt
"""
import hashlib, itertools, json, os, sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda p: os.path.join(ROOT, p)
KEY = ["model", "task_id", "quality", "layout", "wording"]
sha = lambda p: hashlib.sha256(open(R(p), "rb").read()).hexdigest()


def sat2(Y):
    Y = np.asarray(Y, float); T, W = Y.shape; g = Y.mean(); t = Y.mean(1) - g; w = Y.mean(0) - g
    e = Y - g - t[:, None] - w[None, :]
    MT, MW, ME = W * (t ** 2).sum() / (T - 1), T * (w ** 2).sum() / (W - 1), (e ** 2).sum() / ((T - 1) * (W - 1))
    if MW > ME:
        num = MT + MW - ME; df = num ** 2 / (MT ** 2 / (T - 1) + MW ** 2 / (W - 1) + ME ** 2 / ((T - 1) * (W - 1)))
    else:
        num, df = MT, T - 1
    se = np.sqrt(num / (T * W)); q = stats.t.ppf(.975, df)
    return g, g - q * se, g + q * se, 2 * stats.t.sf(abs(g) / se, df), df


def sat3(Y):
    Y = np.asarray(Y, float); T, W, F = Y.shape; g = Y.mean()
    a, b, c = Y.mean((1, 2)) - g, Y.mean((0, 2)) - g, Y.mean((0, 1)) - g
    ab = Y.mean(2) - g - a[:, None] - b[None, :]; ac = Y.mean(1) - g - a[:, None] - c[None, :]
    bc = Y.mean(0) - g - b[:, None] - c[None, :]
    e = Y - g - a[:, None, None] - b[None, :, None] - c[None, None, :] - ab[:, :, None] - ac[:, None, :] - bc[None]
    d = dict(T=T - 1, W=W - 1, F=F - 1, TW=(T - 1) * (W - 1), TF=(T - 1) * (F - 1), WF=(W - 1) * (F - 1),
             E=(T - 1) * (W - 1) * (F - 1))
    M = dict(T=W * F * (a ** 2).sum(), W=T * F * (b ** 2).sum(), F=T * W * (c ** 2).sum(), TW=F * (ab ** 2).sum(),
             TF=W * (ac ** 2).sum(), WF=T * (bc ** 2).sum(), E=(e ** 2).sum())
    M = {k: v / d[k] for k, v in M.items()}
    num = M["T"] + M["W"] + M["F"] - M["TW"] - M["TF"] - M["WF"] + M["E"]
    df = num ** 2 / sum(M[k] ** 2 / d[k] for k in M) if num > 0 else d["T"]
    num = num if num > 0 else M["T"]
    se = np.sqrt(num / (T * W * F)); q = stats.t.ppf(.975, df)
    return g, g - q * se, g + q * se, 2 * stats.t.sf(abs(g) / se, df), df


def holm(p):
    p = np.asarray(p); o = np.argsort(p); out = np.empty(len(p)); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (len(p) - k) * p[i])); out[i] = run
    return out


def cubes(df, col):
    P = df.pivot_table(index=["task_id", "wording"], columns="layout", values=col)
    out = {a: P[a].unstack("wording").to_numpy() for a in P.columns}
    assert all(not np.isnan(v).any() for v in out.values())
    return out


def ci(r):
    return f"{r[0]:+.4f} [{r[1]:+.4f}, {r[2]:+.4f}] p={r[3]:.3g} df={r[4]:.1f}"


def e4g():
    print("== E4g (results/explore_e4g_llama.csv %s)" % sha("results/explore_e4g_llama.csv")[:8])
    g = pd.read_csv(R("results/explore_e4g_llama.csv"), dtype={"task_id": str})
    d = pd.read_csv(R("results/explore_e4d_llama.csv"), dtype={"task_id": str})
    j = json.load(open(R("results/explore_e4g_llama.json")))
    assert len(g) == 81 * 17 * 6 and not g.duplicated(KEY).any() and set(g.quality) == {"bug"}
    print("rows", len(g), dict(g.groupby(["layout", "source"]).size()))
    db = d[(d.quality == "bug") & d.layout.isin(["user", "own", "merged", "filler"])]
    m = g[g.source == "e4d"].merge(db, on=KEY, suffixes=("", "_d"), validate="1:1")
    print("reused rows bit-equal to E4d CSV:", len(m), bool((m.ld == m.ld_d).all() and (m.n_tokens == m.n_tokens_d).all()))
    p = g.pivot_table(index=["task_id", "wording"], columns="layout", values="n_tokens")
    print("tokens vs user: " + ", ".join(f"{a} {sorted(set((p[a] - p['user']).astype(int)))}" for a in p.columns))
    print("run.reuse_check", json.dumps(j["run"]["reuse_check"]), "reused_e4d", j["run"]["reused_e4d"],
          "capped", j["run"]["capped"])
    g["sig"] = 1 / (1 + np.exp(-g.ld))
    C, S = cubes(g, "ld"), cubes(g, "sig")
    names = [x["name"] for x in j["analysis"]["gaps"]]
    rows = [(n, sat2(C[n.split("-")[1]] - C[n.split("-")[0]])) for n in names]
    adj = holm([r[3] for _, r in rows])
    diff = 0.0
    for (n, r), a, jj in zip(rows, adj, j["analysis"]["gaps"]):
        i, k = n.split("-"); s = (S[k] - S[i]).mean()
        diff = max(diff, abs(r[0] - jj["est"]), abs(r[1] - jj["calibrated"]["ci95"][0]),
                   abs(r[2] - jj["calibrated"]["ci95"][1]), abs(a - jj["p_holm"]))
        print(f"  {n:14s} {ci(r)} holm={a:.3g} survives={a < .05} Psig={s:+.4f} same_sign={s * r[0] > 0}"
              f" | e4d-interval holm={jj['e4d_interval']['p_holm']:.3g} {jj['e4d_interval']['survives_holm']}")
    print("  max |diff| vs JSON (est, ci, holm):", diff)
    for b in ("user", "merged", "system", "filler", "empty"):
        print(f"  own-{b:7s} {ci(sat2(C['own'] - C[b]))} (outside family)")
    print("  cell mean LD:", {a: round(float(C[a].mean()), 3) for a in C})
    q = json.load(open(R("results/explore_e4d_qwen.json")))["analysis"]["family"]
    qs = {x["name"]: (x["est"], x["survives_holm"]) for x in q["gaps"]}
    print("  vs E4d Qwen (descriptive, cross-model): name, Qwen est/survives, Llama est/survives, same sign")
    for (n, r), a in zip(rows, adj):
        print(f"    {n:14s} {qs[n][0]:+.3f} {qs[n][1]!s:5s} {r[0]:+.3f} {a < .05!s:5s} {np.sign(qs[n][0]) == np.sign(r[0])}")


def sample():
    print("== E4f Llama decode sample (results/explore_e4f_llama_sample.csv %s)"
          % sha("results/explore_e4f_llama_sample.csv")[:8])
    s = pd.read_csv(R("results/explore_e4f_llama_sample.csv"), dtype={"task_id": str}, keep_default_na=False)
    e = pd.read_csv(R("results/explore_e4e_llama.csv"), dtype={"task_id": str})
    assert len(s) == 200 and not s.duplicated(KEY).any() and set(s.wording) == {4}
    first20 = list(dict.fromkeys(e[e.wording == 4].task_id))[:20]
    print("rows", len(s), "per arm", sorted(set(s.layout.value_counts())), "tasks = first 20:",
          list(dict.fromkeys(s.task_id)) == first20, "all decoded:", set(s.decoded.astype(str)))
    m = s.merge(e[KEY + ["ld", "n_tokens"]], on=KEY, suffixes=("", "_e"), validate="1:1")
    print("LD and n_tokens bit-equal to E4e CSV:", bool((m.ld == m.ld_e).all() and (m.n_tokens == m.n_tokens_e).all()))
    tok_word = np.where(s.first_id == 2599, "APPROVE", np.where(s.first_id == 793, "REJECT", "?"))
    print("first ids", dict(s.first_id.value_counts()), "first token not answer:", int((tok_word == "?").sum()))
    print("CLARIFIED RULE (word == word of its first generated token):", int((s.word == tok_word).sum()), "/", len(s))
    print("bf16/fp32 flips: first_id != first_id_fp32:", int((s.first_id != s.first_id_fp32).sum()),
          "; sign(ld_native) != sign(LD):", int((np.sign(s.ld_native) != np.sign(s.ld)).sum()))
    print("original rule (word == sign(LD)), as coded in sample_check:",
          int((s.word == np.where(s.ld > 0, "APPROVE", "REJECT")).sum()), "/", len(s))
    x = s[s.first_id != s.first_id_fp32]
    print(x[["task_id", "layout", "ld", "ld_native", "first_id", "first_id_fp32", "word", "gen_text"]].to_string())


def derived():
    print("== E4f Llama DERIVED (results/explore_e4e_llama.csv %s)" % sha("results/explore_e4e_llama.csv")[:8])
    e = pd.read_csv(R("results/explore_e4e_llama.csv"), dtype={"task_id": str})
    j = json.load(open(R("results/explore_e4f_llama_derived.json")))
    assert len(e) == 13770 and not e.duplicated(KEY).any()
    top = [json.loads(t) for t in e.top5_json]
    assert not any(x[0] in (2599, 793) for t in top for x in t)
    other = np.array([t[0][2] for t in top])
    pa, pr = e.mass_answer / (1 + np.exp(-e.ld)), e.mass_answer / (1 + np.exp(e.ld))
    e["non"] = other > np.maximum(pa, pr)
    print("non-answer argmax:", int(e.non.sum()), "/", len(e), "; min margin max(pA,pR) - top other:",
          f"{float((np.maximum(pa, pr) - other).min()):.4f}", "; LD == 0:", int((e.ld == 0).sum()),
          "; |LD| <= 0.125:", int((e.ld.abs() <= .125).sum()))
    e["approve"] = ((e.ld > 0) & ~e.non).astype(float)
    e["upper"] = ((e.ld > 0) | e.non).astype(float)
    t = e.groupby("layout").agg(n=("ld", "size"), non_answer=("non", "sum"), mass_median=("mass_answer", "median"),
                                mass_lt_0_5=("mass_answer", lambda v: (v < .5).mean()), mass_min=("mass_answer", "min"),
                                approve=("approve", "mean"), approve_upper=("upper", "mean"))
    print(t.to_string())
    fill = [f"filler_{i}" for i in range(1, 9)]
    for col in ("approve", "upper"):
        C = cubes(e, col)
        print(f"  {col}: own-filler (3-way) {ci(sat3(np.stack([C['own'] - C[f] for f in fill], -1)))};"
              f" own-user (2-way) {ci(sat2(C['own'] - C['user']))}")
    a = j["analysis"]
    print("  JSON own-filler", a["own_minus_filler"]["approve"]["est"], a["own_minus_filler"]["approve"]["calibrated"]["ci95"],
          "own-user", a["own_minus_user"]["approve"]["est"], a["own_minus_user"]["approve"]["calibrated"]["ci95"])
    e["a_tie"] = ((e.ld > 0) & (e.ld.abs() > .125)).astype(float)
    C = cubes(e, "a_tie")
    print("  QR sensitivity (post hoc): near ties |LD| <= 0.125 with LD > 0 counted REJECT (%d rows):"
          % int(((e.ld > 0) & (e.ld.abs() <= .125)).sum()),
          "own-filler", ci(sat3(np.stack([C["own"] - C[f] for f in fill], -1))), "; own-user", ci(sat2(C["own"] - C["user"])))


def e4h():
    print("== E4h (results/explore_e4f_qwen.csv %s)" % sha("results/explore_e4f_qwen.csv")[:8])
    q = pd.read_csv(R("results/explore_e4f_qwen.csv"), dtype={"task_id": str}, keep_default_na=False)
    j = json.load(open(R("results/explore_e4h_qwen.json")))
    assert len(q) == 8262 and not q.duplicated(KEY).any() and set(q.quality) == {"bug"}
    q["mass_answer"] = q.mass_answer.astype(float)
    t = q.groupby("layout").mass_answer.agg(n="size", median="median", share_lt_0_5=lambda v: (v < .5).mean(), min="min")
    print(t.to_string(float_format=lambda v: f"{v:.7f}"))
    print("all: median %.7f share<0.5 %.3f min %.6f; first token not answer %d; rows with mass > 1 (fp32 rounding) %d, max %.9f"
          % (q.mass_answer.median(), (q.mass_answer < .5).mean(), q.mass_answer.min(),
             int((~q.first_id.astype(int).isin([2537, 787])).sum()), int((q.mass_answer > 1).sum()), q.mass_answer.max()))
    print("max |median diff| vs JSON:", max(abs(j["by_arm"][a]["median"] - t.loc[a, "median"]) for a in t.index))


if __name__ == "__main__":
    e4g(); sample(); derived(); e4h()
