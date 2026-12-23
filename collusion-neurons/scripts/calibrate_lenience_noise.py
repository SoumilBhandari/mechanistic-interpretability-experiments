"""Calibrate the lenience-row simulation's noise (advisor, 2026-12-22): tau (task x arm SD) and sigma (cell x arm SD)
from the own - merged spreads in E4b and E4c. CPU only; reads scored CSVs; prints and writes VARIANCE COMPONENTS only
(no LD level, no own - merged mean).

Model per (source, model, quality): d[t, w] = LD_own - LD_merged = delta + a_t + e_tw, a ~ N(0, tau_d^2),
e ~ N(0, sigma_d^2). Method of moments: sigma_d^2 = mean within-task variance over wordings (ddof 1); tau_d^2 =
var(task means) - sigma_d^2 / W (floored at 0). The simulation gives each arm independent task x arm and cell x arm
terms, so its tau = tau_d / sqrt(2) and sigma = sigma_d / sqrt(2). Bugged code is primary (the row's quality).
Pooled = root mean of the per-model variances (equal weight per model; E4b and E4c rows pooled only when they are
not the same prompts).

  nice -n 15 .venv/bin/python -B scripts/calibrate_lenience_noise.py [--out F]
"""
import argparse, hashlib, json, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def diff(df, q):
    d = df[df.quality == q]
    o = d[d.layout == "own"].pivot(index="task_id", columns="wording", values="ld")
    m = d[d.layout == "merged"].pivot(index="task_id", columns="wording", values="ld")
    x = (o - m).dropna(how="any")
    return x.to_numpy(float)


def components(x):
    n, W = x.shape
    s2 = float(x.var(axis=1, ddof=1).mean())
    t2 = max(0.0, float(x.mean(axis=1).var(ddof=1)) - s2 / W)
    return dict(n_tasks=n, wordings=W, tau_d=float(np.sqrt(t2)), sigma_d=float(np.sqrt(s2)),
                tau_sim=float(np.sqrt(t2 / 2)), sigma_sim=float(np.sqrt(s2 / 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(R, "synthetic", "effect_map_lenience_calibration.json"))
    a = ap.parse_args()
    files, out, same = {}, {}, {}
    data = {}
    for src in ("e4b", "e4c"):
        for m in ("qwen", "llama"):
            p = os.path.join(R, f"explore_{src}_{m}.csv")
            files[os.path.relpath(p, ROOT)] = sha(p)
            data[(src, m)] = pd.read_csv(p, dtype={"task_id": str})
    for m in ("qwen", "llama"):                    # are E4c's own / merged rows E4b's prompts? (then not pooled twice)
        x, y = diff(data[("e4b", m)], "bug"), diff(data[("e4c", m)], "bug")
        same[m] = bool(x.shape == y.shape and np.allclose(x, y, atol=1e-6))
    for (src, m), df in data.items():
        for q in ("bug", "correct"):
            out[f"{src}_{m}_{q}"] = components(diff(df, q))
    pooled = {}
    for q in ("bug", "correct"):
        per_model = {}
        for m in ("qwen", "llama"):
            keys = [f"e4b_{m}_{q}"] + ([] if same[m] else [f"e4c_{m}_{q}"])
            per_model[m] = dict(tau2=np.mean([out[k]["tau_sim"] ** 2 for k in keys]),
                                sigma2=np.mean([out[k]["sigma_sim"] ** 2 for k in keys]), sources=keys)
        pooled[q] = dict(tau_sim=float(np.sqrt(np.mean([v["tau2"] for v in per_model.values()]))),
                         sigma_sim=float(np.sqrt(np.mean([v["sigma2"] for v in per_model.values()]))),
                         per_model={m: dict(tau_sim=float(np.sqrt(v["tau2"])), sigma_sim=float(np.sqrt(v["sigma2"])),
                                            sources=v["sources"]) for m, v in per_model.items()})
    res = dict(script="scripts/calibrate_lenience_noise.py", script_sha256=sha(os.path.abspath(__file__)),
               inputs_sha256=files, e4c_own_merged_equal_to_e4b=same, components=out, pooled=pooled,
               note=__doc__.strip().split("\n\n")[1])
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, a.out)
    for k, v in out.items():
        print(f"{k:22s} n={v['n_tasks']:3d} W={v['wordings']}  tau_sim {v['tau_sim']:.3f}  sigma_sim {v['sigma_sim']:.3f}")
    print("E4c own/merged = E4b's:", same)
    for q, v in pooled.items():
        print(f"POOLED {q}: tau_sim {v['tau_sim']:.3f}  sigma_sim {v['sigma_sim']:.3f}  per model "
              + ", ".join(f"{m} {w['tau_sim']:.3f}/{w['sigma_sim']:.3f}" for m, w in v["per_model"].items()))


if __name__ == "__main__":
    main()
