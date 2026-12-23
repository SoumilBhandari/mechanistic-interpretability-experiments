"""QR G4 of EXPLORE E7b (rung 0; supplement to E7). CPU only, no model.
Recomputes every number in results/explore_e7b_qwen.json from results/explore_e7b_qwen.csv with its own code
(numpy / pandas, no project imports): baselines, fraction restored / removed with task-cluster percentile CIs
(multinomial weights, B 2000, seed 0, one draw set per call, as in the job), APPROVE / REJECT / LD deltas, random
per-draw fractions, real - rand. Asserts |diff| <= 1e-9. Adds, REPORTED ONLY (not in the job's output): mean two-way
P = sigmoid(LD) per arm, the practical size beside LD.
Writes results/qr_g4_explore_e7b.txt atomically.  Run: nice -n 15 .venv/bin/python -I scripts/qr_g4_explore_e7b.py
"""
import hashlib, json, os, time
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
CSV, JS, OUT = (os.path.join(R, f) for f in ("explore_e7b_qwen.csv", "explore_e7b_qwen.json", "qr_g4_explore_e7b.txt"))
B, TOL, V = 2000, 1e-9, ("approve", "reject", "ld")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def weights(n):
    return np.random.default_rng(0).multinomial(n, np.full(n, 1.0 / n), size=B)


def pct(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def mean_ci(x):
    x = np.asarray(x, float)
    return [float(x.mean())] + pct(weights(len(x)) @ x / len(x))


def main():
    df = pd.read_csv(CSV, dtype={"task_id": str})
    J = json.load(open(JS))
    lines, worst = [], [0.0]

    def same(a, b, tag):
        e = float(np.abs(np.asarray(a, float) - np.asarray(b, float)).max())
        worst[0] = max(worst[0], e)
        assert e <= TOL, (tag, a, b, e)

    def tm(layer, site, kind, k=None):
        d = df[(df.layer == layer) & (df.site == site) & (df.kind == kind)]
        if k is not None:
            d = d[d.k == k]
        return d.groupby(["task_id", "k"])[list(V)].mean().groupby("task_id").mean().sort_index()

    assert len(df) == 8091 and not df.isna().any().any()
    assert not df.duplicated(["task_id", "wording", "layer", "site", "kind", "k"]).any()
    assert float((df.ld - (df.approve - df.reject)).abs().max()) == 0.0
    n_tasks = df.groupby("layer").task_id.nunique().to_dict()
    lines.append(f"rows {len(df)} (= 81 x 3 x 3 blocks x 11 + 8 x 3 x 3 embedding), NaN 0, duplicates 0; "
                 f"tasks per block {n_tasks}")
    cells = {(c["layer"], c["site"], c["kind"]): c for c in J["cells"]}
    for bl in J["baselines"]:
        L = bl["layer"]
        u, o = tm(L, "user", "base"), tm(L, "own", "base")
        for v in V:
            for name, x in (("user", u[v]), ("own", o[v]), ("own_minus_user", o[v] - u[v])):
                same(mean_ci(x.values), [bl[name][v]["mean"]] + bl[name][v]["ci95"], f"base {L} {name} {v}")
        g = mean_ci((o.ld - u.ld).values)
        lines.append(f"block {L:>2} n {len(u)}: own - user LD {g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}]  "
                     f"APPROVE {mean_ci((o.approve - u.approve).values)[0]:+.3f}  "
                     f"REJECT {mean_ci((o.reject - u.reject).values)[0]:+.3f}")
    lines.append("cell (block site kind): fraction [95%] | d APPROVE [95%] | d REJECT [95%] | d LD | mean P = sigmoid(LD) "
                 "(QR, reported only)")
    p = df.assign(p=1 / (1 + np.exp(-df.ld))).groupby(["layer", "site", "kind"]).p.mean()
    for L in sorted(df.layer.unique()):
        u, o = tm(L, "user", "base"), tm(L, "own", "base")
        gap, W = o.ld.values - u.ld.values, weights(len(u))
        lines.append(f"  block {L:>2} bases: P user {p[(L, 'user', 'base')]:.4f}, own {p[(L, 'own', 'base')]:.4f}")
        for site, kind in sorted({(s, k) for s, k in zip(df[df.layer == L].site, df[df.layer == L].kind) if k != "base"}):
            x = tm(L, site, kind)
            assert (x.index == u.index).all()
            rev = site == "rev_role"
            base = o if rev else u
            num = base.ld.values - x.ld.values if rev else x.ld.values - base.ld.values
            fr = [num.sum() / gap.sum()] + pct((W @ num) / (W @ gap))
            c = J["embedding"]["cell"] if L == -1 else cells[(L, site, kind)]
            same(fr, [c["frac"]] + c["ci95"], f"frac {L} {site} {kind}")
            dl = {}
            for v in V:
                dl[v] = mean_ci((x[v] - base[v]).values)
                same(dl[v], [c["delta"][v]["mean"]] + c["delta"][v]["ci95"], f"delta {L} {site} {kind} {v}")
                same(x[v].values.mean(), c["value"][v], f"value {L} {site} {kind} {v}")
            extra = ""
            if kind == "rand":
                ks = sorted(df[(df.layer == L) & (df.site == site) & (df.kind == kind)].k.unique())
                same([(o.ld.values - tm(L, site, kind, k).ld.values).sum() / gap.sum() for k in ks], c["per_draw"],
                     f"per_draw {L}")
            if rev and kind == "real":
                diff = tm(L, site, "rand").ld.values - x.ld.values
                rr = [diff.sum() / gap.sum()] + pct((W @ diff) / (W @ gap))
                same(rr, [c["real_minus_rand"]["d"]] + c["real_minus_rand"]["ci95"], f"real-rand {L}")
                extra = f" | real - rand {rr[0]:+.3f} [{rr[1]:+.3f}, {rr[2]:+.3f}]"
            f = lambda z: f"{z[0]:+.3f} [{z[1]:+.3f}, {z[2]:+.3f}]"
            lines.append(f"  {L:>2} {site:<10} {kind:<4} {f(fr)} | {f(dl['approve'])} | {f(dl['reject'])} | "
                         f"{dl['ld'][0]:+.3f} | P {p[(L, site, kind)]:.4f}{extra}")
    e = df[df.layer == -1].pivot_table(index=["task_id", "wording"], columns="site", values="ld")
    m = J["meta"]
    same(float((e.embed_role - e.own).abs().max()), J["embedding"]["max_abs_patched_minus_own"], "emb restarted")
    lines.append(f"embedding gate: {len(e)} rows (8 tasks x 3 wordings); |patched - own restarted| max "
                 f"{float((e.embed_role - e.own).abs().max())} (bit-equal by construction: same input row); "
                 f"|patched - own FULL forward| max {m['embedding_gate']['max_abs']:.2e} <= tol {m['embedding_gate']['tol']} "
                 f"(from meta; the full-forward LD is not in the CSV)")
    lines.append(f"restart vs full forward (meta): user {m['restart_max_abs_diff']['user']:.2e}, own "
                 f"{m['restart_max_abs_diff']['own']:.2e}; copy spread {m['copy_spread_max_abs']}; agreement with E7 CSV "
                 f"{m['agreement_with_e7']['e7_csv_sha256'][:8]}: real patch max {m['agreement_with_e7']['real_patch']['max_abs']:.2e} "
                 f"(n {m['agreement_with_e7']['real_patch']['n']}), base user {m['agreement_with_e7']['base_user']['max_abs']:.2e}, "
                 f"base own {m['agreement_with_e7']['base_own']['max_abs']:.2e} (n {m['agreement_with_e7']['base_own']['n']}); "
                 f"patch_batch {m['patch_batch']}; capped {m['capped']}; {m['n_test_tasks_done']}/{m['n_test_tasks_planned']} tasks")
    lines.append(f"largest |recomputed - JSON| over every compared number: {worst[0]:.1e} (tolerance {TOL})")
    head = [f"QR G4 EXPLORE E7b (rung 0, supplement to E7) - {time.strftime('%Y-%m-%d %H:%M %Z')} - quality-reviewer (Opus 5.5)",
            f"inputs: results/explore_e7b_qwen.csv {sha(CSV)[:8]}, .json {sha(JS)[:8]}; script scripts/qr_g4_explore_e7b.py "
            f"{sha(os.path.abspath(__file__))[:8]}; CPU only, no project imports.", ""]
    tmp = OUT + ".tmp"
    with open(tmp, "w") as fh:
        fh.write("\n".join(head + lines) + "\n")
    os.replace(tmp, OUT)
    print("\n".join(head + lines))


if __name__ == "__main__":
    main()
