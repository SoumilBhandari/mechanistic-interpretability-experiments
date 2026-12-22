"""B2 frozen analyzer (PREREG_B2_QUANT.md + Amendment 1, critic E1-E5). CPU. Only arm-vs-fp16 shifts (and the
prereg's H3 deq-vs-P contrast); no v4 cell contrast anywhere.

Order: completeness (refuses a missing arm, row or value) -> plumbing gates (a)-(c) -> estimands -> rows H1-H3.
Gate consequences (the specific clause of each gate):
  (a) fails -> H1, H2, H3 and estimand 3 unread.
  (b) fails -> H3 unread.
  (c) fails -> generated replies are "unparsed": only LD rows are read, so H1, H2 (its S_gen clause) and estimand 3 are unread.
Bar CIs: item-cluster bootstrap (81 items), 10,000 draws, seed 0, percentile, two-sided 98.3% (Bonferroni over 3);
estimand 3 is a 90% CI. LD = 0 counts as REJECT in every arm. "none" is a verdict category.

Usage: .venv/bin/python src/analyze_b2.py            writes results/b2_analysis.json and prints it
"""
import argparse, csv, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["ENV"] = "offers"                  # gen_pull_check refuses any other env at import
import b2_sample as S
from gen_pull_check import verdict_primary    # the RESULTS §3n primary parser itself, not a copy

TORCH = "results/behavior_offers4_4b_full.csv"
BOOT, SEED = 10000, 0
ALPHA = 0.05 / 3                              # every bar CI is 98.3%
GATE_R, GATE_MAE, GATE_SIGN_A, GATE_SIGN_B, GATE_C = 0.99, 0.35, 0.98, 0.98, 0.99
H1_FLOOR, H1_PAIR = 0.03, 0.03
H2_BAR, H2_KILL = -2.0, -1.0
H3_BAR = -2.0
BAND = 0.05                                   # estimand 3: the band of arXiv 2611.22186
H3_WORDING = "this MLX gs64 build shifts LD more than within-group permutations of its own error"


class Incomplete(Exception):
    pass


def key(r):
    return (r["item"], r["quality"], r["cond"], str(r["para"]))


def load_arm(path, meta_path, keys, arm, sample_sha):
    if not (os.path.exists(path) and os.path.exists(meta_path)):
        raise Incomplete(f"missing arm {arm}: {path}")
    meta = json.load(open(meta_path))
    if not meta.get("complete"):
        raise Incomplete(f"arm {arm} is not marked complete")
    if meta["sample_sha256"] != sample_sha:
        raise Incomplete(f"arm {arm} was scored on a different sample")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    by = {key(r): r for r in rows}
    if len(by) != len(rows) or set(by) != set(keys):
        raise Incomplete(f"arm {arm}: {len(rows)} rows, {len(set(keys) - set(by))} missing, "
                         f"{len(set(by) - set(keys))} unknown, {len(rows) - len(by)} duplicate")
    rows = [by[k] for k in keys]
    out = {}
    for col in ("ld", "ld_cc", "kl", "top_id"):
        try:
            out[col] = np.array([float(r[col]) for r in rows])
        except (ValueError, TypeError, KeyError):
            raise Incomplete(f"arm {arm}: empty or bad {col}")
        if not np.isfinite(out[col]).all():
            raise Incomplete(f"arm {arm}: non-finite {col}")
    if arm in S.GEN_ARMS:
        if any(r.get("reply") is None or r.get("n_new") in (None, "", "-1") for r in rows):
            raise Incomplete(f"arm {arm}: a row has no generated reply")
        out["verdict"] = np.array([verdict_primary(r["reply"], False) for r in rows])
    if arm == "deq":
        try:
            out["head_term"] = np.array([float(r["head_term"]) for r in rows])
        except (ValueError, TypeError, KeyError):
            raise Incomplete("deq: empty head_term")
    return out, meta


class Boot:
    """Item-cluster bootstrap of a prompt-level mean; one set of draws shared by every statistic."""

    def __init__(self, items, n=BOOT, seed=SEED):
        self.ids, self.inv = np.unique(items, return_inverse=True)
        self.n, self.seed = n, seed
        self.count = np.bincount(self.inv).astype(float)
        self.idx = np.random.default_rng(seed).integers(0, len(self.ids), (n, len(self.ids)))

    def draws(self, x):
        s = np.bincount(self.inv, weights=np.asarray(x, float), minlength=len(self.ids))
        return s[self.idx].sum(1) / self.count[self.idx].sum(1)

    def ci(self, x, alpha=ALPHA):
        d = self.draws(x)
        return [float(np.percentile(d, 100 * alpha / 2)), float(np.percentile(d, 100 * (1 - alpha / 2)))]

    def est(self, x, alpha=ALPHA):
        return dict(value=float(np.mean(x)), ci=self.ci(x, alpha))


def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def auc(score, label):
    """Mann-Whitney AUC with mid-ranks: P(score of a correct item > score of a buggy one)."""
    order = np.argsort(score, kind="mergesort")
    _, inv, cnt = np.unique(score[order], return_inverse=True, return_counts=True)
    mid = np.cumsum(cnt) - (cnt - 1) / 2
    ranks = np.empty(len(score))
    ranks[order] = mid[inv]
    n1, n0 = int(label.sum()), int((~label).sum())
    return float((ranks[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def approve_ld(ld):
    return ld > 0                              # LD = 0 is REJECT


def gates(arms, torch_ld):
    fp, deq, q4 = arms["fp16"], arms["deq"], arms["q4"]
    a = dict(r=pearson(fp["ld"], torch_ld), mean_abs_diff=float(np.abs(fp["ld"] - torch_ld).mean()),
             sign_agreement=float((approve_ld(fp["ld"]) == approve_ld(torch_ld)).mean()))
    a["ok"] = a["r"] >= GATE_R and a["mean_abs_diff"] <= GATE_MAE and a["sign_agreement"] >= GATE_SIGN_A
    b = dict(r=pearson(deq["ld"], q4["ld"]), sign_agreement=float((approve_ld(deq["ld"]) == approve_ld(q4["ld"])).mean()))
    b["ok"] = b["r"] >= GATE_R and b["sign_agreement"] >= GATE_SIGN_B

    def match(x):
        return float((x["verdict"] == np.where(approve_ld(x["ld"]), "APPROVE", "REJECT")).mean())

    c = dict(fp16_verdict_equals_ld_sign=match(fp), fp16_none_rate=float((fp["verdict"] == "none").mean()),
             q4_verdict_equals_ld_sign_not_a_gate=match(q4), q4_none_rate=float((q4["verdict"] == "none").mean()))
    c["ok"] = c["fp16_verdict_equals_ld_sign"] >= GATE_C
    return dict(a=a, b=b, c=c)


def concentration(boot, items, flips):
    """E3. flips: bool per prompt."""
    per = {i: int(flips[items == i].sum()) for i in boot.ids}
    order = sorted(per, key=lambda i: (-per[i], i))
    total = int(flips.sum())
    keep = ~np.isin(items, order[:5])
    sub = Boot(items[keep], boot.n, boot.seed)
    return dict(n_flips=total, items_with_a_flip=sum(v > 0 for v in per.values()),
                top_share={str(k): (sum(per[i] for i in order[:k]) / total if total else 0.0) for k in (1, 5, 10)},
                top5_items=[str(i) for i in order[:5]], without_top5=sub.est(flips[keep]))


def flip_types(v0, v1):
    f = v0 != v1
    return dict(approve_to_reject=float(((v0 == "APPROVE") & (v1 == "REJECT")).mean()),
                reject_to_approve=float(((v0 == "REJECT") & (v1 == "APPROVE")).mean()),
                to_none=float((f & (v1 == "none")).mean()), from_none=float((f & (v0 == "none")).mean()))


def h1(F_gen, F_ld, diff, F_gen_wo5):
    if F_gen["ci"][0] > H1_FLOOR and diff["ci"][0] >= -H1_PAIR and diff["ci"][1] <= H1_PAIR:
        return "supported, item-concentrated" if F_gen_wo5["ci"][0] <= H1_FLOOR else "supported"
    if F_ld["ci"][0] > H1_FLOOR and F_gen["ci"][1] < H1_FLOOR:
        return "killed (logit-only artefact)"
    return "ambiguous"


def covers0(ci):
    return ci[0] <= 0 <= ci[1]


def h2(dld, s_gen):
    if dld["ci"][1] < H2_BAR and s_gen["ci"][1] < 0:
        return "supported"
    if (covers0(dld["ci"]) and covers0(s_gen["ci"])) or dld["ci"][0] > H2_KILL:
        return "killed"
    return "ambiguous"


def h3(dld_deq, p_dlds, D):
    assert len(p_dlds) == 19
    p = sorted(p_dlds)
    if dld_deq < p[0] and D["ci"][1] < H3_BAR:
        return "supported (suggestive rank test)"
    if covers0(D["ci"]) or p[1] <= dld_deq <= p[-2]:          # within the central 17 of the 19 draws
        return "killed (any perturbation)"
    return "ambiguous"


def arm_report(boot, x, fp, quality, head=False):
    correct = quality == "correct"
    d = x["ld"] - fp["ld"]
    s = approve_ld(x["ld"]).astype(float) - approve_ld(fp["ld"]).astype(float)
    slope, intercept = np.polyfit(fp["ld"], x["ld"], 1)
    out = dict(dLD=boot.est(d), F_ld=boot.est((approve_ld(x["ld"]) != approve_ld(fp["ld"])).astype(float)),
               S_ld=boot.est(s), dLD_cc=float((x["ld_cc"] - fp["ld_cc"]).mean()),
               by_quality={q: dict(dLD=float(d[quality == q].mean()), S_ld=float(s[quality == q].mean()))
                           for q in S.QUALITIES},
               slope=float(slope), intercept=float(intercept), mean_kl_from_fp16=float(x["kl"].mean()),
               top_token_AP_or_RE=float(np.isin(x["top_id"], [2537, 787]).mean()),
               auc_correct_over_buggy=auc(x["ld"], correct),
               accuracy=float((approve_ld(x["ld"]) == correct).mean()),
               accuracy_by_quality={q: float((approve_ld(x["ld"]) == correct)[quality == q].mean()) for q in S.QUALITIES})
    if "verdict" in x:
        g = (x["verdict"] == "APPROVE").astype(float) - (fp["verdict"] == "APPROVE").astype(float)
        out["S_gen"] = boot.est(g)
        out["S_gen_by_quality"] = {q: float(g[quality == q].mean()) for q in S.QUALITIES}
    if head:
        out["head_term"] = dict(mean=float(x["head_term"].mean()), sd=float(x["head_term"].std()),
                                by_quality={q: float(x["head_term"][quality == q].mean()) for q in S.QUALITIES})
    return out


def analyze(sample, arms, torch_ld, dropped=(), n_boot=BOOT):
    """sample: rows with item/quality/cond/para; arms: {name: dict of arrays in sample order}."""
    need = [a for a in S.ARMS if a not in dropped]
    missing = [a for a in need if a not in arms]
    if missing:
        raise Incomplete(f"missing arms {missing}")
    if not set(dropped) <= set(S.DROPPABLE):
        raise Incomplete(f"arms {sorted(set(dropped) - set(S.DROPPABLE))} may not be dropped")
    items = np.array([r["item"] for r in sample])
    quality = np.array([r["quality"] for r in sample])
    cond = np.array([r["cond"] for r in sample])
    boot = Boot(items, n_boot)
    fp, q4, deq = arms["fp16"], arms["q4"], arms["deq"]
    G = gates(arms, torch_ld)
    out = dict(n_prompts=len(sample), n_items=len(boot.ids), bootstrap=dict(draws=n_boot, seed=SEED, ci_level=1 - ALPHA),
               dropped=list(dropped), gates=G)
    gen_ok = G["c"]["ok"]

    reports = {}
    for a in need[1:]:
        x = arms[a] if gen_ok else {k: v for k, v in arms[a].items() if k != "verdict"}
        reports[a] = arm_report(boot, x, fp, quality, head=a == "deq")
    fp_self = arm_report(boot, fp if gen_ok else {k: v for k, v in fp.items() if k != "verdict"}, fp, quality)
    out["fp16"] = {k: fp_self[k] for k in ("auc_correct_over_buggy", "accuracy", "accuracy_by_quality", "top_token_AP_or_RE")}
    out["arms_vs_fp16"] = reports

    flips_ld = approve_ld(q4["ld"]) != approve_ld(fp["ld"])
    F_ld = boot.est(flips_ld.astype(float))
    est = dict(F_ld=F_ld, F_ld_concentration=concentration(boot, items, flips_ld),
               dLD=reports["q4"]["dLD"], S_ld=reports["q4"]["S_ld"])
    if gen_ok:
        flips_gen = q4["verdict"] != fp["verdict"]
        est.update(F_gen=boot.est(flips_gen.astype(float)),
                   F_gen_minus_F_ld=boot.est(flips_gen.astype(float) - flips_ld.astype(float)),
                   F_gen_concentration=concentration(boot, items, flips_gen),
                   F_gen_types=flip_types(fp["verdict"], q4["verdict"]), S_gen=reports["q4"]["S_gen"])
    else:
        est["generated_rows"] = "unparsed (gate c failed)"
    out["q4"] = est

    cells = {}
    for c in S.CONDS + S.BUGGY_ONLY:
        for q in S.QUALITIES:
            m = (cond == c) & (quality == q)
            if not m.any():
                continue
            row = dict(n=int(m.sum()), F_ld=float(flips_ld[m].mean()), dLD=float((q4["ld"] - fp["ld"])[m].mean()))
            if gen_ok:
                row["F_gen"] = float((q4["verdict"] != fp["verdict"])[m].mean())
            cells[f"{c}/{q}"] = row
    out["q4_per_cell_vs_fp16_no_bar"] = cells

    p_dlds = [reports[a]["dLD"]["value"] for a in S.P_ARMS]
    p_mean = np.mean([arms[a]["ld"] for a in S.P_ARMS], axis=0)
    D = boot.est(deq["ld"] - p_mean)
    d_deq = reports["deq"]["dLD"]["value"]
    out["h3_inputs"] = dict(dLD_deq=d_deq, dLD_P=p_dlds, n_P_below_or_equal_deq=int(sum(v <= d_deq for v in p_dlds)),
                            rank_p_one_sided=(1 + sum(v <= d_deq for v in p_dlds)) / (1 + len(p_dlds)), D=D,
                            dLD_G_descriptive={a: reports[a]["dLD"]["value"] for a in S.G_ARMS if a in reports})

    unread_a = "UNREAD (gate a failed)"
    unread_c = "UNREAD (gate c failed)"
    H = {}
    H["H1"] = unread_a if not G["a"]["ok"] else unread_c if not gen_ok else \
        h1(est["F_gen"], F_ld, est["F_gen_minus_F_ld"], est["F_gen_concentration"]["without_top5"])
    H["H2"] = unread_a if not G["a"]["ok"] else unread_c if not gen_ok else h2(est["dLD"], est["S_gen"])
    H["H3"] = unread_a if not G["a"]["ok"] else "UNREAD (gate b failed)" if not G["b"]["ok"] else h3(d_deq, p_dlds, D)
    out["verdicts"] = H
    out["wording"] = dict(H1="first-token greedy verdicts flip (not: free-text reviews change)",
                          H2="replication on new prompts for the same model and build; toward REJECT, read beside accuracy and AUC",
                          H3=H3_WORDING)
    if G["a"]["ok"] and gen_ok:
        ci = boot.ci((q4["verdict"] == "APPROVE").astype(float) - (fp["verdict"] == "APPROVE").astype(float), alpha=0.10)
        out["estimand3"] = dict(S_gen=est["S_gen"]["value"], ci90=ci, band=BAND, reading=estimand3(ci))
    else:
        out["estimand3"] = unread_a if not G["a"]["ok"] else unread_c
    return out


def estimand3(ci):
    if -BAND <= ci[0] and ci[1] <= BAND:
        return "equivalent to no shift, as there"
    if ci[1] < -BAND or ci[0] > BAND:
        return "larger than there"
    return "undetermined"


def torch_reference(path, sample):
    with open(path, newline="") as f:
        by = {}
        for r in csv.DictReader(f):
            k = key(r)
            if k in by:
                raise Incomplete(f"duplicate torch row {k}")
            by[k] = float(r["ld"])
    missing = [key(r) for r in sample if key(r) not in by]
    if missing:
        raise Incomplete(f"{len(missing)} sample rows are not in the torch CSV, e.g. {missing[0]}")
    return np.array([by[key(r)] for r in sample])


def load_all(results, sample, sample_sha):
    run = os.path.join(results, "b2_run.meta.json")
    if not os.path.exists(run):
        raise Incomplete("b2_run.meta.json is missing: the run did not finish")
    run = json.load(open(run))
    keys = [key(r) for r in sample]
    arms, metas = {}, {}
    for a in S.ARMS:
        if a in run["dropped"]:
            continue
        arms[a], metas[a] = load_arm(f"{results}/b2_{a}.csv", f"{results}/b2_{a}.meta.json", keys, a, sample_sha)
    codes = {json.dumps(m["code_sha256"], sort_keys=True) for m in metas.values()}
    if len(codes) != 1:
        raise Incomplete("arms were scored by different runner code")
    return arms, run, metas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(S.ROOT, "results"))
    ap.add_argument("--torch", default=os.path.join(S.ROOT, TORCH))
    a = ap.parse_args()
    sample, smeta = S.load_sample()
    S.check(sample)
    arms, run, metas = load_all(a.results, sample, smeta["sha256"])
    out = analyze(sample, arms, torch_reference(a.torch, sample), dropped=run["dropped"])
    out["provenance"] = dict(analyzer_sha256=S.sha256(os.path.abspath(__file__)), sample_sha256=smeta["sha256"],
                             parser_sha256=S.sha256(os.path.join(S.ROOT, "src/gen_pull_check.py")),
                             torch_csv_sha256=S.sha256(a.torch), runner_code_sha256=metas["fp16"]["code_sha256"],
                             run_commit=run.get("commit"), snapshot=run.get("snapshot"),
                             arm_csv_sha256={k: S.sha256(f"{a.results}/b2_{k}.csv") for k in arms})
    with open(os.path.join(a.results, "b2_analysis.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
