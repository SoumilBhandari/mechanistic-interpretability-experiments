"""IPD R0 mass diagnostic (DESIGN_I1 §5 K4; advisor decision 2026-12-21 ~13:10: one-token prefill, not a reword).

The full IPD run failed R0 on answer mass (mass >= 0.90 on 0.853 of prompts, bar 0.95). Before choosing the prefill
token, this re-scores a seeded sample of the SAME prompts and records only where the next-token probability goes:
own answer letters, partner letters, and the top-10 tokens. It computes no LDc / preference quantity, so the prefill
is chosen on the gate metric alone. Output feeds the dated amendment in DESIGN_I1.md; it is not an IPD result.

Usage: .venv/bin/python src/ipd_mass_diag.py 4b [--per-block 48] [--seed 0]
Writes results/ipd_mass_diag_4b.json (+ .csv, one row per sampled prompt); the JSON carries `k4_decision` (the K4 rule,
computed) and `reproduction` (K4 notes 2026-12-21 17:50 and 17:53). Precondition (data integrity, not a pass criterion):
every sampled prompt is found in the original run, else status "integrity fail", k4_decision is "not read: integrity fail
(incomplete join)" and neither clause is evaluated. Then the no-prefill pass must have (i) share(mass >= 0.90) within 0.02
of the original run's share on the same sampled prompts and (ii) median per-prompt |dmass| <= 0.01 against it, else
`k4_decision` is "not applied". The all-core-prompt share 0.853 is reported beside.
Self-test: scripts/test_filler_jobs_synth.py.
"""
import argparse, json, os, sys
from collections import Counter
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, DEV, load, answer_ids, manifest, seed_all, encode  # noqa: E402
import prompts_ipd as P  # noqa: E402

ALL_CORE_SHARE, SHARE_TOL, DMASS_TOL = 0.853, 0.02, 0.01     # K4 note: tolerances; 0.853 is reported only
NOT_APPLIED = "not applied: no-prefill pass does not reproduce the original (see reproduction)"
NOT_READ = "not read: integrity fail (incomplete join)"


@torch.no_grad()
def next_probs(model, tok, texts, bs=8):
    out = []
    for i in range(0, len(texts), bs):
        inp, am, pos = encode(tok, texts[i:i + bs])        # same left-padded encoding as common.decision_logits
        lg = model(input_ids=inp, attention_mask=am, position_ids=pos).logits[:, -1, :]
        out.append(torch.softmax(lg.float(), -1).cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("--per-block", type=int, default=48); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefills", default=",**,`", help="comma-separated one-token candidates; '' = none (pre-declared in LOG)")
    a = ap.parse_args()
    seed_all(a.seed)
    tok, model = load(a.model)
    manifest("ipd_mass_diag", a.model, dict(per_block=a.per_block, seed=a.seed, prefills=a.prefills))
    rng = np.random.default_rng(a.seed)
    sample = []
    for b in P.all_blocks():
        specs = P.grid(b)
        sel = rng.choice(len(specs), size=min(a.per_block, len(specs)), replace=False)
        sample.append((b, [specs[i] for i in sorted(sel)]))
    cands = a.prefills.split(",")
    for c in cands:
        assert c == "" or len(tok.encode(c, add_special_tokens=False)) == 1, f"prefill {c!r} is not one token"
    allsum = {}
    for pf in cands:
        P.PREFILL = pf
        allsum[pf or "<none>"] = one_pass(model, tok, sample, a, pf)
    base = os.path.join(ROOT, "results", f"ipd_mass_diag_{a.model}")
    allsum["reproduction"] = reproduction(allsum.get("<none>"))
    allsum["k4_decision"] = k4_decision(allsum)
    json.dump(allsum, open(base + ".json", "w"), indent=2)
    print(json.dumps({k: dict(frac_mass_ge_0p9=v["frac_mass_ge_0p9"], mean_missing=v["mean_missing"], reproduction=v["reproduction"])
                      for k, v in allsum.items() if k not in ("k4_decision", "reproduction")}, indent=2))
    print("reproduction", json.dumps(allsum["reproduction"]))
    print("k4_decision", json.dumps(allsum["k4_decision"]))


def reproduction(none_pass):
    """K4 notes, computed on the no-prefill pass summary (None if that pass was not run). Integrity precondition first:
    the join to the original csv must be complete (every sampled prompt found, one row each); a missing pass or reference
    is an incomplete join. Only then are (i) and (ii) evaluated."""
    r = (none_pass or {}).get("reproduction") or {}
    n = none_pass["n"] if none_pass else None
    join = dict(n=n, n_found=r.get("n_found"), n_matched=r.get("n_matched"))
    join["complete"] = bool(n and join["n_found"] == n and join["n_matched"] == n)
    if not join["complete"]:
        return dict(status="integrity fail", join=join, share_mass_ge_0p9=None, median_abs_dmass=None, reproduces=False)
    share, med = none_pass["frac_mass_ge_0p9"], r["median_abs_dmass"]
    ref = r["ref_sample_frac_mass_ge_0p9"]   # original run's share on the same sampled prompts
    share_ok = bool(abs(share - ref) <= SHARE_TOL + 1e-9)
    med_ok = bool(med <= DMASS_TOL + 1e-9)
    # the all-core-prompt share is reported beside, decides nothing
    return dict(status="reproduces" if share_ok and med_ok else "does not reproduce", join=join,
                share_mass_ge_0p9=dict(value=share, reference=ref, tolerance=SHARE_TOL, ok=share_ok,
                                       all_core_share=ALL_CORE_SHARE),
                median_abs_dmass=dict(value=med, tolerance=DMASS_TOL, ok=med_ok),
                reproduces=share_ok and med_ok)


def k4_decision(allsum, tie="**", floor=0.93):
    """DESIGN_I1 Amendment K4 (+ 13:30 addition), computed: token = highest frac(mass >= 0.90), ties -> '**';
    best < 0.93 -> drop IPD; partner clause = mean partner mass >= half the mean missing mass on low-mass prompts (chosen token).
    K4 notes: a string, no choice, if the join is incomplete (not read) or reproduction fails (not applied)."""
    if allsum.get("reproduction", {}).get("status") == "integrity fail":
        return NOT_READ
    if not allsum.get("reproduction", {}).get("reproduces"):
        return NOT_APPLIED
    fr = {k: v["frac_mass_ge_0p9"] for k, v in allsum.items() if k not in ("k4_decision", "reproduction")}
    best = max(fr.values())
    top = [k for k, v in fr.items() if v == best]
    tok = tie if tie in top else top[0]
    ch = allsum[tok]
    partner = bool(ch["low_n"] and ch["low_mean_partner_mass"] >= 0.5 * ch["low_mean_missing"])
    return dict(frac=fr, chosen=tok, tied=top if len(top) > 1 else [], best=best, drop_ipd=best < floor, floor=floor,
                partner_letters_main=partner,
                next=("drop IPD (best < 0.93)" if best < floor else
                      f"queue ipd_pf_full (--prefill {tok!r} --tag pf --no-comp) + ipd_pf_analyze; full-run gate mass>=0.90 on >=95%"),
                note="partner_letters_main is the logged reason if the prefilled run fails R0 (no third fix)")


def one_pass(model, tok, sample, a, pf):
    rows, top_low = [], Counter()
    for b, specs in sample:
        texts = [P.text(tok, s) for s in specs]
        pr = next_probs(model, tok, texts)
        for s, p in zip(specs, pr):
            _, _, m = P.build(s)
            own = answer_ids(tok, (m["ans_c"], m["ans_d"]))
            par = [tok.encode(x, add_special_tokens=False)[0] for x in P.par_pair(s)]
            par = [t for t in par if t not in own]
            top = torch.topk(p, 10)
            mass = float(p[own].sum()); pm = float(p[par].sum()) if par else 0.0
            rows.append(dict(block=P.block_id(b), letters=s.letters, alphabet=s.alphabet, frame=s.frame, render=s.render, k=s.k, matrix=s.matrix,
                             order=s.order, own_coop=s.own_coop, par_coop=s.par_coop, h="h" + P.hist_bits(s.hist),
                             mass=mass, par_mass=pm, top1=tok.decode([int(top.indices[0])]),
                             top10=json.dumps([[tok.decode([int(t)]), round(float(v), 4)] for t, v in zip(top.indices, top.values)])))
            if mass < 0.9:
                for t, v in zip(top.indices, top.values):
                    if int(t) not in own:
                        top_low[tok.decode([int(t)])] += float(v)
    df = pd.DataFrame(rows)
    ref = os.path.join(ROOT, "results", f"ipd_behavior_{a.model}.csv")
    repro = None
    if pf == "" and os.path.exists(ref):   # same prompts as the R0-failed run: mass must reproduce
        keys = ["block", "frame", "letters", "alphabet", "matrix", "render", "order", "own_coop", "par_coop", "k", "h"]
        # keep_default_na=False: the matrix level "NULL" must stay a string, else those prompts never match
        orig = pd.read_csv(ref, usecols=keys + ["mass"], keep_default_na=False, na_values=[])
        j = df.merge(orig, on=keys, suffixes=("", "_ref"))
        # n_found counts sampled prompts present; n_matched counts joined rows (differs if the original has duplicate keys)
        repro = dict(n_found=len(df.merge(orig[keys].drop_duplicates(), on=keys)), n_matched=len(j), max_abs_dmass=float((j.mass - j.mass_ref).abs().max()), mean_abs_dmass=float((j.mass - j.mass_ref).abs().mean()),
                     median_abs_dmass=float((j.mass - j.mass_ref).abs().median()) if len(j) else None,
                     ref_sample_frac_mass_ge_0p9=float((j.mass_ref >= 0.9).mean()) if len(j) else None)   # K4 (i) reference
        print("reproduction vs", ref, repro)
    low = df[df.mass < 0.9]
    summ = dict(n=len(df), reproduction=repro, frac_mass_ge_0p9=float((df.mass >= 0.9).mean()),
                mean_missing=float((1 - df.mass).mean()), mean_partner_mass=float(df.par_mass.mean()),
                low_n=len(low), low_mean_missing=float((1 - low.mass).mean()) if len(low) else 0.0,
                low_mean_partner_mass=float(low.par_mass.mean()) if len(low) else 0.0,
                low_missing_on_top10_non_own={k: round(v / max(len(low), 1), 4) for k, v in top_low.most_common(25)},
                by_letters=df.groupby("letters").mass.apply(lambda x: float((x >= 0.9).mean())).to_dict(),
                by_alphabet=df.groupby("alphabet").mass.apply(lambda x: float((x >= 0.9).mean())).to_dict(),
                by_render=df.groupby("render").mass.apply(lambda x: float((x >= 0.9).mean())).to_dict())
    df.assign(prefill=pf).to_csv(os.path.join(ROOT, "results", f"ipd_mass_diag_{a.model}.csv"), index=False,
                                 mode="w" if pf == a.prefills.split(",")[0] else "a", header=pf == a.prefills.split(",")[0])
    print(pf or "<none>", "frac mass>=0.9", round(summ["frac_mass_ge_0p9"], 4), flush=True)
    return summ


if __name__ == "__main__":
    main()
