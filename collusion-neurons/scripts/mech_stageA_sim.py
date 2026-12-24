"""Ratio-CI coverage at stage B's T on stage A's fp32 components (DESIGN_MECH_RUNGUP.md §7). CPU only; no model.

  nice -n 15 .venv/bin/python -B scripts/mech_stageA_sim.py --dir results/cloud/mech_stageA

`scripts/explore_e7e_sim.py --own`, which §7 names, cannot do this: it reads E7e's bf16 CSV, simulates T = 81 only and
overwrites E7e's committed outputs. This wrapper imports that module unchanged (its pilots_own, components and
coverage), points it at stage A's rows and pairs, and simulates T = 118 and 90 at W = 17 with its two generators
(normal, semi). A quantity is claim-grade only if every one of the four coverages is >= 0.94.
Rows: explore_mech_stageA_<model>.csv, else the finished part files (the Llama exit-6 case leaves no Qwen CSV).
Writes <dir>/mech_stageA_ratio_ci_sim_<model>.{json,txt}. Prints coverages only.
"""
import argparse, contextlib, glob, json, os, sys, tempfile

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np
import pandas as pd
import explore_e7e_sim as SIM

T_B = (118, 90)                     # stage B's task counts (§7)
W_B = 17
BAR = 0.94
NAME = "explore_mech_stageA"


def load(d, model):
    """-> (rows, pairs, source) or None if fewer than 2 wordings are finished."""
    parts = sorted(glob.glob(os.path.join(d, "parts", model, "w??.csv")))
    parts = [p for p in parts if os.path.exists(p[:-3] + "json")]
    if len(parts) < 2:
        return None
    pairs = []
    for p in parts:
        with open(p[:-3] + "json") as f:
            pairs.append(tuple((s, int(l)) for s, l in json.load(f)["pairs"]))
    assert len(set(pairs)) == 1, ("parts disagree on the sites", set(pairs))
    csv = os.path.join(d, f"{NAME}_{model}.csv")
    read = lambda p: pd.read_csv(p, dtype={"task_id": str})
    rows = read(csv) if os.path.exists(csv) else pd.concat([read(p) for p in parts], ignore_index=True)
    return rows, pairs[0], os.path.basename(csv) if os.path.exists(csv) else f"{len(parts)} part files"


@contextlib.contextmanager
def patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


def cells(rows, pairs):
    """E7e's own pilots_own on these rows and pairs -> ({cell: (num, den)}, W)."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "rows.csv")
        rows[rows.layer >= 0].to_csv(path, index=False)
        T = rows.task_id.nunique()
        with patched(SIM.S, "PAIRS", pairs), patched(SIM, "T", T):
            return SIM.pilots_own(path)


def json_components(d, model):
    """components_num_den of the analysis JSON (final, else partial), keyed like SIM's cells; {} if none."""
    for stem in (f"{NAME}_{model}", f"{NAME}_{model}_partial"):
        p = os.path.join(d, stem + ".json")
        if os.path.exists(p):
            with open(p) as f:
                res = json.load(f)
            return {f"{c['site']}@{c['layer']}|{c['direction']}|{k}": v
                    for c in res["cells"] for k, v in c["components_num_den"].items()}
    return {}


def run(d, model, nsim=SIM.NSIM, t_b=T_B):
    got = load(d, model)
    if got is None:
        return None
    rows, pairs, source = got
    data, w_a = cells(rows, pairs)
    saved, diff, res = json_components(d, model), 0.0, {}
    for i, (name, (num, den)) in enumerate(sorted(data.items())):
        c = SIM.components(num, den)
        if saved:
            diff = max([diff] + [float(np.abs(np.asarray(saved[name][k]) - c[k]).max())
                                 for k in ("mean", "task", "wording", "resid")])
        cov = {}
        for T in t_b:
            with patched(SIM, "T", T):
                for gen in ("normal", "semi"):
                    cov[f"T{T}|{gen}"] = SIM.coverage(c, W_B, gen, 1.0, nsim=nsim, seed=1000 * i + T)
        low = min(v["coverage"] for v in cov.values())
        res[name] = dict(min_coverage=low, claim_grade=bool(low >= BAR), cov=cov)
    out = dict(model=model, source=source, stage_a_W=w_a, W=W_B, T=list(t_b), nsim=nsim, bar=BAR,
               components_max_abs_diff_vs_analysis_json=diff if saved else None, cells=res)
    keys = [f"T{T}|{g}" for T in t_b for g in ("normal", "semi")]
    lines = [f"Ratio-CI coverage (nominal 0.95) on stage A's fp32 components, {model}; W = {W_B}, {nsim} sims per entry. "
             f"Rows: {source} (stage A W = {w_a}).",
             f"{'cell':34s}" + "".join(f"{k:>12s}" for k in keys) + "  claim-grade"]
    for name, r in res.items():
        lines.append(f"{name:34s}" + "".join(f"{r['cov'][k]['coverage']:12.3f}" for k in keys) +
                     f"  {'yes' if r['claim_grade'] else 'NO'}")
    lines.append(f"claim-grade {sum(r['claim_grade'] for r in res.values())}/{len(res)}; "
                 f"components vs analysis JSON max abs diff {out['components_max_abs_diff_vs_analysis_json']}")
    stem = os.path.join(d, f"mech_stageA_ratio_ci_sim_{model}")
    SIM.atomic(stem + ".json", json.dumps(out, indent=1) + "\n")
    SIM.atomic(stem + ".txt", "\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--nsim", type=int, default=SIM.NSIM, help="below 20000 only for a smoke test")
    a = ap.parse_args(argv)
    done = [m for m in ("qwen", "llama") if run(a.dir, m, nsim=a.nsim) is not None]
    for m in ("qwen", "llama"):
        if m not in done:
            print(f"{m}: fewer than 2 finished wordings, no simulation")
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
