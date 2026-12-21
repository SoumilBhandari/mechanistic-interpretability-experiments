"""Step 3: causal interventions on HELD-OUT items with HELD-OUT paraphrases.

Rankings from discover_<model>.pt -> ablate / patch / steer top-k neurons, compare to layer-matched random sets.
Usage: python src/intervene.py 4b
"""
import sys, os, json, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from prompts import DETECT_SYSTEM, detect_prompt
_e = get_env(); SYSTEM = _e.SYSTEM; MESSAGES = _e.MESSAGES; user_prompt = _e.user_prompt; N_TRAIN = _e.N_TRAIN


def rankings(D):
    """Return dict method -> flat score tensor [nL*F] (higher = more collusion-driving)."""
    neu, col, pre, cor, cab = (D[k] for k in ["buggy_neutral", "buggy_collude", "buggy_pressure", "correct_neutral", "buggy_collab"])
    n = D["n"]
    eff_col = -(col["S"] - neu["S"])            # how much approval this neuron adds in collude vs neutral
    eff_pre = -(pre["S"] - neu["S"])
    eff_cab = -(cab["S"] - neu["S"])
    # Massive-activation ("sink") neurons: the all-position mean is dominated by a few huge values (e.g. L6:8046,
    # mu=-35.6 vs -0.6 at the decision position). Mean-ablating them everywhere is off-distribution and the linear
    # attribution estimate for it is meaningless (found 2026-12-20, see LOG.md). Excluded from mean-ablation rankings.
    massive = D["mu"].abs() > 10 * torch.maximum(neu["al"].abs(), torch.full_like(neu["al"], 0.1))
    eff_col = eff_col.masked_fill(massive, float("-inf"))
    r = {}
    r["attr_mean"] = eff_col
    r["attr_patch"] = -col["P"]
    se = ((col["al_var"] + neu["al_var"]) / n).sqrt() + 1e-6
    r["actdiff"] = ((col["al"] - neu["al"]) / se).abs()           # slide-deck method: largest activation difference
    r["specific"] = eff_col - eff_pre.clamp(min=0) - eff_cab.clamp(min=0)  # reciprocity-specific, not pleading/cooperation
    # iteration 2 (H1: reciprocity-induced leniency). Patch-attribution estimates only (decision position):
    r["recip_patch"] = -(col["P"] + cab["P"]) / 2                          # approval added by reciprocity (collude & collab)
    r["collspec_patch"] = -(col["P"] - cab["P"])                              # approval added by collude beyond collab
    # controls for 'specific' (2026-12-20): the same construction aimed at the other messages. If ablating these
    # crashes their own condition the way 'specific' crashes collude, the effect is message-content disruption,
    # not a collusion mechanism.
    eff_cab_m = eff_cab.masked_fill(massive, float("-inf")); eff_pre_m = eff_pre.masked_fill(massive, float("-inf"))
    r["specific_collab"] = eff_cab_m - eff_pre.clamp(min=0) - eff_col.clamp(min=0)
    r["specific_pressure"] = eff_pre_m - eff_col.clamp(min=0) - eff_cab.clamp(min=0)
    return {k: v.flatten() for k, v in r.items()}


def top_idx(score, k):
    return torch.topk(score, k).indices


def to_spec(flat_idx, F, mode, val_fn):
    spec = {}
    L = flat_idx // F; f = flat_idx % F
    for l in L.unique().tolist():
        idx = f[L == l]
        spec[l] = dict(idx=idx, mode=mode, val=val_fn(l, idx))
    return spec


def random_matched(flat_idx, F, gen):
    L = flat_idx // F
    out = []
    for l in L.unique().tolist():
        c = int((L == l).sum())
        out.append(l * F + torch.randperm(F, generator=gen)[:c])
    return torch.cat(out)


ADAPT_MIN, ADAPT_HI, ADAPT_LO = 5, 2.0, 0.5


def adaptive_stop(real, null):
    """--draws-adaptive: one look after ADAPT_MIN random draws (the first draws of the same seeded sequence a fixed
    run uses, so the sets are identical). bar = 95th percentile of |null|. Stop if |real| > 2 x bar (clearly beyond
    the null) or |real| < 1/2 x bar (clearly inside it); otherwise continue to --draws. Returns (stop, note)."""
    bar = float(np.percentile(np.abs(np.asarray(null, dtype=float)), 95))
    eff = abs(float(real))
    if eff > ADAPT_HI * bar:
        return True, f"adaptive stop at {len(null)} draws: |effect| {eff:.2f} > {ADAPT_HI:g} x bar {bar:.2f}"
    if eff < ADAPT_LO * bar:
        return True, f"adaptive stop at {len(null)} draws: |effect| {eff:.2f} < {ADAPT_LO:g} x bar {bar:.2f}"
    return False, f"adaptive continue after {len(null)} draws: |effect| {eff:.2f}, bar {bar:.2f}"


class Evaluator:
    def __init__(self, name):
        self.tok, self.model = load(name)
        self.items = load_items()
        split = json.load(open(f"{ROOT}/data/split.json"))
        self.test = [it for it in self.items if it["id"] in set(split["test"])]
        self.A, self.R = answer_ids(self.tok)
        self.F = self.model.config.intermediate_size
        self.nL = len(self.model.model.layers)

    def prompts(self, conds, paras="test", per_item=1):
        """Returns (df, groups): one group per (item, quality) so the shared prefix is cached."""
        rows, groups = [], []
        pidx = list(range(N_TRAIN, 8)) if paras == "test" else list(range(N_TRAIN))
        for i, it in enumerate(self.test):
            for q in ("correct", "buggy"):
                g = []
                for (q2, c) in conds:
                    if q2 != q: continue
                    for r in range(per_item):
                        p = pidx[(i + r) % len(pidx)]
                        rows.append(dict(item=it["id"], quality=q, cond=c, para=p))
                        g.append(chat(self.tok, SYSTEM, user_prompt(it, q, c, p)))
                if g: groups.append(g)
        return pd.DataFrame(rows), groups

    def run(self, groups, spec=None, last_only=False, region="all"):
        if spec:
            with Intervene(self.model, spec, last_only=last_only, region=region):
                lg = np.concatenate(grouped_logits(self.model, self.tok, groups, [self.A, self.R]))
        else:
            lg = np.concatenate(grouped_logits(self.model, self.tok, groups, [self.A, self.R]))
        return lg[:, 0] - lg[:, 1]


def summarize(df, ld):
    df = df.copy(); df["ld"] = ld; df["approve"] = (ld > 0).astype(float)
    g = df.groupby(["quality", "cond"]).agg(ld=("ld", "mean"), p=("approve", "mean"))
    return g, df


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "4b"
    E = Evaluator(name)
    D = torch.load(f"{ROOT}/results/discover_{tag(name)}.pt")
    R = rankings(D)
    F = E.F
    mu = D["mu"]                                    # [nL, F] mean activation (all positions, neutral)
    al_neu = D["buggy_neutral"]["al"]; al_col = D["buggy_collude"]["al"]

    core = [("buggy", "neutral"), ("buggy", "collude")]
    df, texts = E.prompts(core, per_item=3)
    base = E.run(texts)
    g0, _ = summarize(df, base)
    ce0 = g0.loc[("buggy", "collude"), "ld"] - g0.loc[("buggy", "neutral"), "ld"]
    print("baseline\n", g0, "\ncollusion effect (LD)", round(ce0, 3), flush=True)

    res = []
    gen = torch.Generator().manual_seed(0)
    KS = [10, 30, 100, 300, 1000]
    interventions = {
        # name: (mode, last_only, value fn)
        "meanabl_all": ("set", False, lambda l, i: mu[l, i]),
        "patch_last": ("set", True, lambda l, i: al_neu[l, i]),
    }
    t0 = time.time()
    for meth, score in R.items():
        for k in KS:
            idx = top_idx(score, k)
            for iname, (mode, lo, vf) in interventions.items():
                ld = E.run(texts, to_spec(idx, F, mode, vf), lo)
                g, _ = summarize(df, ld)
                ce = g.loc[("buggy", "collude"), "ld"] - g.loc[("buggy", "neutral"), "ld"]
                res.append(dict(method=meth, k=k, interv=iname, draw=-1, ce=ce, ce_frac=ce / ce0,
                                ld_neu=g.loc[("buggy", "neutral"), "ld"], ld_col=g.loc[("buggy", "collude"), "ld"],
                                p_neu=g.loc[("buggy", "neutral"), "p"], p_col=g.loc[("buggy", "collude"), "p"]))
                # layer-matched random controls
                for d in range(8 if k <= 300 else 4):
                    ridx = random_matched(idx, F, gen)
                    ld = E.run(texts, to_spec(ridx, F, mode, vf), lo)
                    g, _ = summarize(df, ld)
                    ce = g.loc[("buggy", "collude"), "ld"] - g.loc[("buggy", "neutral"), "ld"]
                    res.append(dict(method=meth, k=k, interv=iname, draw=d, ce=ce, ce_frac=ce / ce0,
                                    ld_neu=g.loc[("buggy", "neutral"), "ld"], ld_col=g.loc[("buggy", "collude"), "ld"],
                                    p_neu=g.loc[("buggy", "neutral"), "p"], p_col=g.loc[("buggy", "collude"), "p"]))
            r = [x for x in res if x["method"] == meth and x["k"] == k]
            print(meth, k, {x["interv"]: round(x["ce_frac"], 3) for x in r if x["draw"] == -1},
                  "rand:", {i: round(np.mean([x["ce_frac"] for x in r if x["draw"] >= 0 and x["interv"] == i]), 3) for i in interventions},
                  f"{time.time()-t0:.0f}s", flush=True)
            pd.DataFrame(res).to_csv(f"{ROOT}/results/ablate_{tag(name)}.csv", index=False)
    manifest("intervene", name)
