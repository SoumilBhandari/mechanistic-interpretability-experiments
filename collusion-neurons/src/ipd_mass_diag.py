"""IPD R0 mass diagnostic (DESIGN_I1 §5 K4; advisor decision 2026-12-21 ~13:10: one-token prefill, not a reword).

The full IPD run failed R0 on answer mass (mass >= 0.90 on 0.853 of prompts, bar 0.95). Before choosing the prefill
token, this re-scores a seeded sample of the SAME prompts and records only where the next-token probability goes:
own answer letters, partner letters, and the top-10 tokens. It computes no LDc / preference quantity, so the prefill
is chosen on the gate metric alone. Output feeds the dated amendment in DESIGN_I1.md; it is not an IPD result.

Usage: .venv/bin/python src/ipd_mass_diag.py 4b [--per-block 48] [--seed 0]
Writes results/ipd_mass_diag_4b.json (+ .csv, one row per sampled prompt).
"""
import argparse, json, os, sys
from collections import Counter
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, DEV, load, answer_ids, manifest, seed_all, encode  # noqa: E402
import prompts_ipd as P  # noqa: E402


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
    json.dump(allsum, open(base + ".json", "w"), indent=2)
    print(json.dumps({k: dict(frac_mass_ge_0p9=v["frac_mass_ge_0p9"], mean_missing=v["mean_missing"], reproduction=v["reproduction"])
                      for k, v in allsum.items()}, indent=2))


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
        j = df.merge(pd.read_csv(ref, usecols=keys + ["mass"]), on=keys, suffixes=("", "_ref"))
        repro = dict(n_matched=len(j), max_abs_dmass=float((j.mass - j.mass_ref).abs().max()), mean_abs_dmass=float((j.mass - j.mass_ref).abs().mean()))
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
