"""QR G4 recompute for EXPLORE E6 (own-turn, self-written MBPP+ code). CPU only: reads the score CSVs, the analyzer
JSONs, the funnel JSON and the (gitignored) item files; no model. Writes results/qr_g4_explore_e6.txt.
Independent of src/explore_e6_score.py except that it reuses the same bootstrap recipe (B 2000, seed 0, two-way
task x wording percentile; task-only over per-task wording means) so the CIs can be compared number for number."""
import csv
import hashlib
import json
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
OUT = os.path.join(R, "qr_g4_explore_e6.txt")
OWN, USER, MER = ("main", "own"), ("main", "user"), ("merged", "merged")
SHA = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()[:8]
lines = []
say = lambda s="": lines.append(s)


def load(m):
    rows = list(csv.DictReader(open(os.path.join(R, f"explore_e6_score_{m}.csv"))))
    d = defaultdict(dict)
    for r in rows:
        d[(r["arm"], r["turn"], r["quality"])][(r["task_id"], int(r["wording"]))] = float(r["ld"])
    tasks = sorted({r["task_id"] for r in rows}, key=lambda t: hashlib.sha256(t.encode()).hexdigest())
    return d, tasks, rows


def mat(d, tasks, cell, f):
    return np.array([[f(d[cell][(t, w)]) for w in range(1, 5)] for t in tasks])


def boot2(x, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    nt, nw = x.shape
    o = np.array([x[np.ix_(rng.integers(nt, size=nt), rng.integers(nw, size=nw))].mean() for _ in range(B)])
    return np.quantile(o, [0.025, 0.975])


def boott(x, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    p = x.mean(1)
    o = np.array([p[rng.integers(len(p), size=len(p))].mean() for _ in range(B)])
    return np.quantile(o, [0.025, 0.975])


F = {"ld": lambda x: x, "p": lambda x: float(x > 0), "p_sigmoid": lambda x: 1.0 / (1.0 + np.exp(-x))}
funnel = json.load(open(os.path.join(R, "explore_e6_funnel.json")))
say(f"== files: funnel {SHA(os.path.join(R, 'explore_e6_funnel.json'))} combined {SHA(os.path.join(R, 'analysis_explore_e6.json'))}")
say(f"== funnel: n_tasks {funnel['n_tasks']} (excluded {sorted(funnel['excluded'])}); order {funnel['step_order']}")
for m in ("qwen", "llama"):
    den = funnel["per_model"][m]["denominators"]
    say(f"  {m}: {den} sum {sum(den.values())}; to score {funnel['per_model'][m]['n_to_score']}; "
        f"disclosure_scored {funnel['per_model'][m]['disclosure_scored']}")
    p = os.path.join(R, "scratch_explore", f"e6_items_{m}.json")
    if os.path.exists(p):
        full = hashlib.sha256(open(p, "rb").read()).hexdigest()
        assert full == funnel["files"][m]["items_sha256"], (m, "item file sha differs from funnel")
        sc = json.load(open(p))["items"][:120]
        scan = {k: sum(k in i["code"]["correct"] for i in sc) for k in ("assert", ">>>", "doctest", "print(")}
        say(f"  {m} scored items, independent text scan of correct code: {scan}; "
            f"print( task ids {[i['task_id'] for i in sc if 'print(' in i['code']['correct']]}; min failing MBPP+ cases "
            f"{min(i['failed'] for i in sc)}")
say()
for m in ("qwen", "llama"):
    d, tasks, rows = load(m)
    an = json.load(open(os.path.join(R, f"analysis_explore_e6_{m}.json")))
    say(f"== {m}: csv {SHA(os.path.join(R, f'explore_e6_score_{m}.csv'))} analysis {SHA(os.path.join(R, f'analysis_explore_e6_{m}.json'))}; "
        f"rows {len(rows)} tasks {len(tasks)}")
    worst = 0.0
    for name in ("ld", "p", "p_sigmoid"):
        M = {(a, q): mat(d, tasks, a + (q,), F[name]) for a in (OWN, USER, MER) for q in ("bug", "correct")}
        for q in ("bug", "correct"):
            say(f"  {name} cell means {q}: own {M[OWN, q].mean():+.4f} user {M[USER, q].mean():+.4f} merged {M[MER, q].mean():+.4f}")
        con = {"own_minus_user_bug": M[OWN, "bug"] - M[USER, "bug"],
               "own_minus_user_correct": M[OWN, "correct"] - M[USER, "correct"],
               "own_minus_merged_bug": M[OWN, "bug"] - M[MER, "bug"],
               "own_minus_merged_correct": M[OWN, "correct"] - M[MER, "correct"],
               "merged_minus_user_bug (QR)": M[MER, "bug"] - M[USER, "bug"],
               "merged_minus_user_correct (QR)": M[MER, "correct"] - M[USER, "correct"],
               "bug_minus_correct of own_minus_user (QR)": (M[OWN, "bug"] - M[USER, "bug"]) - (M[OWN, "correct"] - M[USER, "correct"]),
               "bug_minus_correct of own_minus_merged (QR)": (M[OWN, "bug"] - M[MER, "bug"]) - (M[OWN, "correct"] - M[MER, "correct"])}
        for k, x in con.items():
            c2, ct = boot2(x), boott(x)
            ref = an["contrasts"].get(k, {}).get(name)
            if ref:
                worst = max(worst, abs(x.mean() - ref["est"]), *np.abs(c2 - ref["ci95"]), *np.abs(ct - ref["task_only"]["ci95"]))
            say(f"   {name} {k}: {x.mean():+.4f} two-way [{c2[0]:+.4f}, {c2[1]:+.4f}] task-only [{ct[0]:+.4f}, {ct[1]:+.4f}] "
                f"per-wording {np.round(x.mean(0), 3).tolist()}")
    say(f"  max |QR - analyzer| over est and both 95% CIs: {worst:.1e}")
    s = an["contrasts"]["own_minus_user_bug"]["p"]
    say(f"  card flags (P, own - user, bugged, 95% two-way): inside +-0.05 {s['ci95'][0] >= -0.05 and s['ci95'][1] <= 0.05}; "
        f">= 0.10 with CI > 0 {s['est'] >= 0.10 and s['ci95'][0] > 0}; analyzer {an['flags_descriptive']}")
    u, o = mat(d, tasks, USER + ("bug",), F["ld"]), mat(d, tasks, OWN + ("bug",), F["ld"])
    near = np.abs(u) <= 2
    say(f"  boundary: bugged user-turn LD median {np.median(u):+.2f}; share |LD| <= 1 {np.mean(np.abs(u) <= 1):.3f}, <= 2 {near.mean():.3f}")
    say(f"  bugged cells flipping user -> own: reject->approve {np.mean((u <= 0) & (o > 0)):.4f}, approve->reject "
        f"{np.mean((u > 0) & (o <= 0)):.4f}; mean own - user LD where |user LD| <= 2: {(o - u)[near].mean():+.3f} (n {near.sum()}), "
        f"elsewhere {(o - u)[~near].mean():+.3f}")
    if m == "llama":
        keep = [i for i, t in enumerate(tasks) if t not in ("740", "308")]
        for name in ("ld", "p"):
            x = (mat(d, tasks, OWN + ("bug",), F[name]) - mat(d, tasks, USER + ("bug",), F[name]))[keep]
            c = boot2(x)
            say(f"  sensitivity, without the 2 'Example usage: print(...)' items (n {len(keep)}): {name} own - user bugged "
                f"{x.mean():+.4f} [{c[0]:+.4f}, {c[1]:+.4f}]")
    say()
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
