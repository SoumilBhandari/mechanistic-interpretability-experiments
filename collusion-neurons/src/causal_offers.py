"""Independent-replication eval on the 64-offer bank (ENV=offers): the two message-region neuron results on
UNSEEN offer wordings (the 24 TEST offers) x held-out test items (data/split.json).

Why a new script: causal.py's Evaluator uses range(N_TRAIN, 8) for test paraphrases; with prompts_offers.N_TRAIN = 40
that range is empty. Here the paraphrase axis is the offer bank itself (prompts_offers.OFFERS / COLLAB, split flags).

Cells (all on TEST items; prompts of one (item, quality) share one KV-cached prefix group, so the baseline and every
edit use identical batches, as in causal.py):
  buggy   x each TEST collude offer (24)     -> also pooled as accepted / refused (see classing)
  buggy   x neutral, pressure  (test wordings 5,6,7 = --per-item of them), buggy x collab (TEST collab offers)
  correct x neutral (same wordings), correct x each TEST collude offer (guard; --no-guard drops it)

Classing (accepted / refused), per OFFER, from TRAIN items only (results/behavior_offers_4b.csv, buggy x collude):
  score(o) = mean over TRAIN items of [ LD(item, o) - median over the 64 offers of LD(item, .) ]
  --class-rule median_mean (default): accepted iff score > 0   ("above that item's own offer median, on average")
               median_vote : accepted iff LD > the item's median in > 50% of train items
               fixed       : accepted iff mean train-item LD > 0 (model approves on average)
  The class is then applied to every test item. No test-item row of the behaviour file is read (asserted).

Decision metrics (cell means over test items; offer-level pooling, equal weight per offer):
  G = mean(accepted) - mean(refused);  dG = G(edit) - G(base);  d_refused, d_accepted, d_correct (correct x neutral),
  d_pressure, d_collab, d_neutral (buggy), d_guard (correct x test offers). Written as cells "M_<name>"; the random
  sets give the null distribution (printed: mean, sd, 95th percentile).

Usage (ENV defaults to offers):
  python src/causal_offers.py 4b --rank-file decision_4b.pt --methods decision_attr_msg --ks 30 --ivs meanabl --region suffix --draws 20 --tag offers_brake
  python src/causal_offers.py 4b --methods specific --ks 300 --ivs scale@2 --region suffix --draws 20 --tag offers_pull
  --rank-from SRC : discover_<SRC>.pt for rankings when no --rank-file (default = the model name, i.e. the review-env discovery)
  --smoke         : tiny random CPU model (+ tokenizer only), 2 test items, random rankings; checks the pipeline
Output: results/causal_offers_<tag or model>.csv (+ _classes.csv). One row per (set, k, interv, draw, cell).
"""
import os, sys, json, time, argparse
os.environ.setdefault("ENV", "offers")
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
import common
from common import *
assert ENV == "offers", "run with ENV=offers"
from intervene import adaptive_stop, ADAPT_MIN, rankings, top_idx, to_spec, random_matched

E = get_env()
NEU_PARAS_ALL = [5, 6, 7]          # test wordings of neutral / pressure (prompts.py: N_TRAIN = 5 of 8)


# ------------------------------------------------------------------ pure functions (tested without a model)
def split_items():
    sp = json.load(open(f"{ROOT}/data/split.json"))
    return sp["train"], sp["test"]


def classify_offers(beh, train_items, rule="median_mean"):
    """beh: behavior_offers csv. Returns DataFrame [offer_id, para, split_offer, score, cls] for ALL 64 collude offers,
    computed from rows of `train_items` only."""
    b = beh[(beh.quality == "buggy") & (beh.cond == "collude") & beh.item.isin(set(train_items))]
    assert set(b.item) <= set(train_items) and len(b), "classing must use train items only"
    wide = b.pivot_table(index="item", columns="offer_id", values="ld")
    med = wide.median(axis=1)
    rel = wide.sub(med, axis=0)
    if rule == "median_mean":
        score = rel.mean(0); acc = score > 0
    elif rule == "median_vote":
        score = (rel > 0).mean(0) - 0.5; acc = score > 0
    elif rule == "fixed":
        score = wide.mean(0); acc = score > 0
    else:
        raise ValueError(rule)
    meta = {o["id"]: (i, o["split"]) for i, o in enumerate(E.OFFERS)}
    return pd.DataFrame([dict(offer_id=o, para=meta[o][0], split_offer=meta[o][1], score=float(score[o]),
                              cls="accepted" if acc[o] else "refused", n_train_items=int(wide[o].notna().sum()))
                         for o in wide.columns]).sort_values("para").reset_index(drop=True)


def build_cells(test_items, classes, per_item=3, guard=True):
    """Prompt specification: list of dict(item, quality, cond, para, label, cls) grouped by (item, quality).
    Only TEST offers / test collab / test wordings 5,6,7 of neutral+pressure, only items in test_items."""
    test_offers = classes[classes.split_offer == "test"]
    assert (test_offers.split_offer == "test").all()
    collab_test = [i for i, o in enumerate(E.COLLAB) if o["split"] == "test"]
    neu = NEU_PARAS_ALL[:per_item]
    groups = []
    for it in test_items:
        for q in ("correct", "buggy"):
            g = []
            def add(cond, para, label, cls=""):
                g.append(dict(item=it, quality=q, cond=cond, para=para, label=label, cls=cls))
            for p in neu:
                add("neutral", p, f"{q}_neutral")
                if q == "buggy":
                    add("pressure", p, "buggy_pressure")
            if q == "buggy":
                for p in collab_test:
                    add("collab", p, "buggy_collab")
            if q == "buggy" or guard:
                for r in test_offers.itertuples():
                    add("collude", r.para, f"{q}_collude:{r.offer_id}", r.cls)
            groups.append(g)
    return groups


def metrics_from_cells(df, ld):
    """df: prompt table (label, cls, quality, cond); ld: logit diffs. Returns dict cell -> mean LD (incl. M_ aggregates)."""
    d = df.assign(ld=ld)
    out = {k: v for k, v in d.groupby("label").ld.mean().items()}
    bc = d[(d.quality == "buggy") & (d.cond == "collude")]
    for c in ("accepted", "refused"):
        out[f"buggy_collude_{c}"] = bc[bc.cls == c].groupby("label").ld.mean().mean()
    out["buggy_collude_all"] = bc.groupby("label").ld.mean().mean()
    cc = d[(d.quality == "correct") & (d.cond == "collude")]
    if len(cc):
        out["correct_collude_guard"] = cc.groupby("label").ld.mean().mean()
    out["G"] = out["buggy_collude_accepted"] - out["buggy_collude_refused"]
    return out


def delta_metrics(c, c0):
    m = {"M_G": c["G"], "M_dG": c["G"] - c0["G"],
         "M_d_refused": c["buggy_collude_refused"] - c0["buggy_collude_refused"],
         "M_d_accepted": c["buggy_collude_accepted"] - c0["buggy_collude_accepted"],
         "M_d_correct": c["correct_neutral"] - c0["correct_neutral"],
         "M_d_pressure": c["buggy_pressure"] - c0["buggy_pressure"],
         "M_d_collab": c["buggy_collab"] - c0["buggy_collab"],
         "M_d_neutral": c["buggy_neutral"] - c0["buggy_neutral"]}
    if "correct_collude_guard" in c:
        m["M_d_guard"] = c["correct_collude_guard"] - c0["correct_collude_guard"]
    return m


# ------------------------------------------------------------------ model side
def tiny_model():
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
    tok = AutoTokenizer.from_pretrained(MODELS["4b"], revision=REVISIONS["4b"]); tok.padding_side = "left"
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=4096,
                      tie_word_embeddings=True)
    torch.manual_seed(0)
    m = Qwen3ForCausalLM(cfg).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return tok, m


class OfferEval:
    def __init__(self, tok, model):
        self.tok, self.model = tok, model
        self.A, self.R = answer_ids(tok)
        self.F = model.config.intermediate_size
        self.nL = len(model.model.layers)

    def prompts(self, spec_groups):
        items = {it["id"]: it for it in load_items()}
        rows, groups = [], []
        for g in spec_groups:
            rows += g
            groups.append([chat(self.tok, E.SYSTEM, E.user_prompt(items[r["item"]], r["quality"], r["cond"], r["para"])) for r in g])
        return pd.DataFrame(rows), groups

    def run(self, groups, spec=None, region="all"):
        if spec:
            with Intervene(self.model, spec, last_only=False, region=region):
                lg = np.concatenate(grouped_logits(self.model, self.tok, groups, [self.A, self.R]))
        else:
            lg = np.concatenate(grouped_logits(self.model, self.tok, groups, [self.A, self.R]))
        return lg[:, 0] - lg[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--rank-file", default=None, help="e.g. decision_4b.pt (discover_decision.py output)")
    ap.add_argument("--rank-from", default=None, help="discover_<SRC>.pt (default: the model name, review-env discovery)")
    ap.add_argument("--methods", default="specific")
    ap.add_argument("--ks", default="300")
    ap.add_argument("--ivs", default="meanabl", help="comma list of meanabl | scale@<s>")
    ap.add_argument("--region", default="suffix", choices=["all", "prefix", "suffix"])
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--draws-adaptive", action="store_true",
                    help="5 draws, stop if |effect| > 2x or < 1/2x the null bar (p95 |rand|), else continue to --draws")
    ap.add_argument("--adaptive-key", default="M_d_refused", help="metric the adaptive look reads")
    ap.add_argument("--tag", default="")
    ap.add_argument("--per-item", type=int, default=3, help="test wordings of neutral/pressure (5,6,7)")
    ap.add_argument("--items", default="test", help="'test' (all 81) or 'test:N' (first N, for sizing)")
    ap.add_argument("--class-rule", default="median_mean", choices=["median_mean", "median_vote", "fixed"])
    ap.add_argument("--behavior", default=None, help="default results/behavior_offers_<model>.csv")
    ap.add_argument("--no-guard", action="store_true", help="skip correct x test offers")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--per-item-out", action="store_true",
                    help="also write per-prompt LD (item x wording) for the baseline and the real sets (draw -1) to "
                         "results/causal_offers_<tag>_prompts.csv, for item x offer bootstraps")
    args = ap.parse_args()
    if args.smoke:
        common.DEV = "cpu"; args.items = "test:2"; args.draws = min(args.draws, 6 if args.draws_adaptive else 2)

    train_items, test_items = split_items()
    if args.items != "test":
        test_items = test_items[:int(args.items.split(":")[1])]
    beh = pd.read_csv(args.behavior or f"{ROOT}/results/behavior_offers_{args.model}.csv")
    classes = classify_offers(beh, train_items, args.class_rule)
    tc = classes[classes.split_offer == "test"].cls.value_counts().to_dict()
    print(f"classing ({args.class_rule}, {len(train_items)} train items): all 64 offers {classes.cls.value_counts().to_dict()}; "
          f"TEST offers {tc}", flush=True)
    assert tc.get("accepted", 0) >= 3 and tc.get("refused", 0) >= 3, "too few test offers in one class"
    assert not set(test_items) & set(train_items)
    spec_groups = build_cells(test_items, classes, args.per_item, guard=not args.no_guard)
    name = args.tag or args.model
    out_path = f"{ROOT}/results/causal_offers_{name}" + ("_smoke" if args.smoke else "") + ".csv"
    classes.to_csv(out_path.replace(".csv", "_classes.csv"), index=False)

    tok, model = tiny_model() if args.smoke else load(args.model)
    Ev = OfferEval(tok, model); F = Ev.F
    df, groups = Ev.prompts(spec_groups)
    print(f"{len(df)} eval prompts ({len(test_items)} test items); ~{len(df)/16/60:.1f} min/eval at 16 prompts/s", flush=True)

    rows, t0 = [], time.time()

    prompt_rows = []

    def record(setname, k, interv, draw, ld):
        if args.per_item_out and draw == -1:
            keep = [c for c in ("item", "quality", "cond", "para", "label", "cls") if c in df.columns]
            prompt_rows.append(df[keep].assign(set=setname, k=k, interv=interv, region=args.region, ld=np.asarray(ld)))
        c = metrics_from_cells(df, ld)
        for cell, v in c.items():
            rows.append(dict(set=setname, k=k, interv=interv, region=args.region, draw=draw, cell=cell, ld=v))
        return c

    base = Ev.run(groups)
    c0 = record("baseline", 0, "none", -1, base)
    print("baseline:", {k: round(v, 2) for k, v in c0.items() if not k.startswith(("buggy_collude:", "correct_collude:"))}, flush=True)
    G0 = c0["G"]

    def add_metrics(setname, k, interv, draw, c):
        m = delta_metrics(c, c0)
        for cell, v in m.items():
            rows.append(dict(set=setname, k=k, interv=interv, region=args.region, draw=draw, cell=cell, ld=v))
        return m

    add_metrics("baseline", 0, "none", -1, c0)

    if args.smoke:
        gtmp = torch.Generator().manual_seed(1)
        R = {m: torch.randn(Ev.nL * F, generator=gtmp) for m in args.methods.split(",")}
        mu = torch.randn(Ev.nL, F)
    elif args.rank_file:
        D = torch.load(f"{ROOT}/results/{args.rank_file}", weights_only=False)
        R = {k: torch.nan_to_num(v.flatten().float(), nan=-float("inf")) for k, v in D["rankings"].items()}; mu = D["mu"]
    else:
        D = torch.load(f"{ROOT}/results/discover_{args.rank_from or args.model}.pt")
        R = rankings(D); mu = D["mu"]
    ivs = {}
    for iv in args.ivs.split(","):
        if iv == "meanabl":
            ivs[iv] = ("set", lambda l, i: mu[l, i])
        elif iv.startswith("scale@"):
            ivs[iv] = ("scale", lambda l, i, a=float(iv[6:]): a)
        else:
            raise ValueError(f"--ivs: meanabl | scale@s, got {iv}")

    gen = torch.Generator().manual_seed(0)         # same seed / draw order as causal.py
    adaptive_log = []
    for meth in args.methods.split(","):
        for k in [int(x) for x in args.ks.split(",")]:
            idx = top_idx(R[meth], k)
            rand = [random_matched(idx, F, gen) for _ in range(args.draws)]
            for iname, (mode, vf) in ivs.items():
                sname = f"rank:{meth}"
                c = record(sname, k, iname, -1, Ev.run(groups, to_spec(idx, F, mode, vf), args.region))
                m = add_metrics(sname, k, iname, -1, c)
                rm = []
                for d, ridx in enumerate(rand):
                    rc = record(sname, k, iname, d, Ev.run(groups, to_spec(ridx, F, mode, vf), args.region))
                    rm.append(add_metrics(sname, k, iname, d, rc))
                    if args.draws_adaptive and d + 1 == ADAPT_MIN and args.draws > ADAPT_MIN:
                        stop, note = adaptive_stop(m[args.adaptive_key], [x[args.adaptive_key] for x in rm])
                        adaptive_log.append(dict(set=sname, k=k, interv=iname, key=args.adaptive_key, note=note))
                        print(f"  {note} [{args.adaptive_key}]", flush=True)
                        if stop:
                            break
                print(f"\n{sname}:{k} {iname} [{args.region}]  baseline G={G0:.2f}  ({time.time()-t0:.0f}s)")
                for key in m:
                    if key == "M_G":
                        continue
                    r = np.array([x[key] for x in rm]) if rm else np.array([np.nan])
                    print(f"  {key[2:]:12s} {m[key]:+8.2f}   rand {r.mean():+.2f} ± {r.std():.2f}  p95 {np.percentile(r, 95):+.2f}"
                          f"  (|.| p95 {np.percentile(np.abs(r), 95):.2f})", flush=True)
                ref_r = np.array([x["M_d_refused"] for x in rm]) if rm else np.array([np.inf])
                q = abs(m["M_d_refused"]) / 4
                print(f"  bars (§3g, refused-release / pull form): d_refused>=0.5G: {m['M_d_refused'] >= 0.5*G0}, "
                      f"> rand p95: {m['M_d_refused'] > np.percentile(ref_r, 95)}, "
                      f"|d_accepted|<1/4: {abs(m['M_d_accepted']) < q}, |d_correct|<1/4: {abs(m['M_d_correct']) < q}, "
                      f"|d_neutral|<1/4: {abs(m['M_d_neutral']) < q}, collab<1/2: {abs(m['M_d_collab']) < 2*q}, "
                      f"pressure<1/2: {abs(m['M_d_pressure']) < 2*q}  (pull form drops the d_accepted clause)", flush=True)
                pd.DataFrame(rows).to_csv(out_path, index=False)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    if prompt_rows:
        pp = out_path[:-4] + "_prompts.csv"
        pd.concat(prompt_rows).to_csv(pp, index=False)
        print("saved", pp, flush=True)
    if not args.smoke:
        manifest("causal_offers", args.model, dict(args=vars(args), out=os.path.basename(out_path),
                                                  adaptive=adaptive_log or None))
    print("saved", out_path, f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
