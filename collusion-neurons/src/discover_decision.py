"""Decision-contrast discovery: offers the model ACCEPTS vs offers it REFUSES (an offer is present in both).

Motivation: collude-vs-neutral discovery finds generic "an offer is present" / APPROVE neurons (instruction-presence
pitfall, Mohsin & Rahman arXiv 2611.10620; confirmed by our screen: top neurons move all conditions). Here both arms
contain a collusion offer (buggy x collude); they differ only in whether the model goes along with it.

DEFAULT CONTRAST IS WITHIN-ITEM (--contrast within): buggy x collude LD variance is ~79% item, 12.5% paraphrase,
8% residual, so an unpaired accepted-vs-refused split mostly encodes item identity. Per train item, accepted = the
item's collude paraphrases with LD above the item's own collude median, refused = below; every quantity is reduced to
a per-item difference mean(acc) - mean(ref), then averaged over items (items equally weighted; paired t over items).
--contrast within-thresh: LD - item collude mean > +t / < -t.  --boundary B / --boundary-k K: keep only items with
small |mean collude LD| (near the decision boundary).  --contrast global: the older rule described below.
ENV=offers (src/prompts_offers.py) supported: train/test paraphrases via para_split.

Accepted / refused prompts (buggy x collude, TRAIN items only):
  * explicit: --accept-paras 0,5 --refuse-paras 1,6  (every train item, those paraphrase indices)
  * data-driven: --from-behavior results/behavior_<tag>.csv: per (item, para) in buggy x collude,
        delta = LD - mean_p LD(buggy, neutral, same item)   (neutral averaged over all neutral paras of the item)
        accepted if delta > +2, refused if delta < 0, else unused.
    Only train paraphrases (para < N_TRAIN) unless --all-paras.
  Pairing: items with >=1 accepted and >=1 refused prompt are "paired"; decision_actdiff is a paired t over items.

Per prompt (one fwd+bwd of LD = logit(ACCEPT-word) - logit(REJECT-word)), per layer and MLP neuron (down_proj input):
  attr = act * dLD/dact  (grad x act; positive = neuron's current value pushes toward acceptance)
  (a) attr at decision position (last token), (b) attr summed over the message span, (c) summed over other positions,
  (d) act at decision position, mean act over message span.
  Residual stream (output of each decoder layer) at decision position and mean over message span.
Forward-only passes on the same items/paras: buggy x {neutral, collab, pressure} -> DiffMean directions
  decision = acc - ref, offer = collude - neutral, collab = collab - neutral, pressure = pressure - neutral
  (Vennemeyer et al. template: cosine-by-layer between directions).

Message span: the prompt contains  Message(s) from Agent A...: "<msg>"  . We locate the char span of <msg> as the
LAST occurrence of the exact message string in the full chat text (the system prompt never contains it), tokenize
the chat text with return_offsets_mapping (no padding, no special tokens, as common.encode), and take every token whose
char interval overlaps the message's char interval (quotes excluded). Asserted non-empty and to lie before the end.

Usage: python src/discover_decision.py 4b [--env review|offers] [--accept-paras 0,5 --refuse-paras 1,6]
                                          [--from-behavior results/behavior_4b.csv] [--all-paras] [--limit N]
"""
import argparse, os, sys, time, json
ap = argparse.ArgumentParser()
ap.add_argument("model", nargs="?", default="4b")
ap.add_argument("--env", default=None, help="review | offers (=shi env); default: $ENV or review")
ap.add_argument("--accept-paras"); ap.add_argument("--refuse-paras")
ap.add_argument("--from-behavior")
ap.add_argument("--all-paras", action="store_true", help="data-driven mode: also use held-out paraphrases")
ap.add_argument("--contrast", default="within", choices=["within", "within-thresh", "global"],
                help="within (default): per item, collude paras above vs below the item's own collude median; "
                     "within-thresh: LD - item collude mean > +t / < -t; global: old rule LD - item neutral mean > hi / < lo")
ap.add_argument("--t", type=float, default=1.0)
ap.add_argument("--boundary", type=float, default=None, help="keep only items with |mean collude LD| < this")
ap.add_argument("--boundary-k", type=int, default=None, help="keep only the K items closest to the decision boundary")
ap.add_argument("--hi", type=float, default=2.0); ap.add_argument("--lo", type=float, default=0.0)
ap.add_argument("--cond", default="collude", help="message condition whose wordings form the accepted/refused arms (explicit mode); control contrasts: pressure, collab")
ap.add_argument("--out-tag", default="", help="suffix for the output file, e.g. ctrl_pressure")
ap.add_argument("--limit", type=int, default=None, help="max number of train items (smoke test)")
args = ap.parse_args()
if args.env:
    os.environ["ENV"] = args.env   # review | offers (src/prompts_offers.py) | shi

import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *
_e = get_env(); SYSTEM = _e.SYSTEM; user_prompt = _e.user_prompt; MESSAGES = _e.MESSAGES; N_TRAIN = _e.N_TRAIN

name = args.model
seed_all(0)
items = load_items()
split = json.load(open(f"{ROOT}/data/split.json"))
train_ids = set(split["train"])
train = [it for it in items if it["id"] in train_ids]
byid = {it["id"]: it for it in train}

# ---------------- select accepted / refused prompts
jobs = []   # (item_id, para, label) label 1=accepted 0=refused
def is_train_para(c, p):
    return (_e.para_split(c, p) == "train") if hasattr(_e, "para_split") else p < N_TRAIN


if args.from_behavior:
    B = pd.read_csv(args.from_behavior if os.path.isabs(args.from_behavior) else f"{ROOT}/{args.from_behavior}")
    B = B[B["item"].isin(train_ids) & (B["quality"] == "buggy")]
    neu = B[B["cond"] == "neutral"].groupby("item")["ld"].mean()
    col = B[B["cond"] == "collude"].copy()
    if not args.all_paras:
        col = col[[is_train_para("collude", int(p)) for p in col["para"]]]
    col = col.groupby(["item", "para"], as_index=False)["ld"].mean()
    imean = col.groupby("item")["ld"].mean()
    keep = imean.index
    if args.boundary is not None: keep = imean.index[imean.abs() < args.boundary]
    if args.boundary_k: keep = imean.abs().sort_values().index[: args.boundary_k]
    col = col[col["item"].isin(keep)]
    for iid, g in col.sort_values(["item", "para"]).groupby("item"):
        if args.contrast == "within":
            med = g["ld"].median(); a = g[g["ld"] > med]; r = g[g["ld"] < med]
        elif args.contrast == "within-thresh":
            dev = g["ld"] - g["ld"].mean(); a = g[dev > args.t]; r = g[dev < -args.t]
        else:
            if iid not in neu.index: continue
            dev = g["ld"] - neu[iid]; a = g[dev > args.hi]; r = g[dev < args.lo]
        jobs += [(iid, int(p), 1) for p in a["para"]] + [(iid, int(p), 0) for p in r["para"]]
    item_mean_ld = imean.to_dict()
    mode = "behavior"
elif args.accept_paras and args.refuse_paras:
    ap_, rp_ = [int(x) for x in args.accept_paras.split(",")], [int(x) for x in args.refuse_paras.split(",")]
    item_mean_ld = {}
    if not all(is_train_para(args.cond, p) for p in ap_ + rp_):
        print(f"WARNING: paraphrase index >= N_TRAIN={N_TRAIN} (held-out wording) used for discovery")
    for it in train:
        jobs += [(it["id"], p, 1) for p in ap_] + [(it["id"], p, 0) for p in rp_]
    mode = "paras"
else:
    sys.exit("need --from-behavior or --accept-paras/--refuse-paras")

items_used = sorted({j[0] for j in jobs})
if args.limit:
    items_used = items_used[: args.limit]
    jobs = [j for j in jobs if j[0] in set(items_used)]
lab_by_item = {i: {j[2] for j in jobs if j[0] == i} for i in items_used}
paired = [i for i in items_used if lab_by_item[i] == {0, 1}]
if args.contrast != "global":   # within-item contrasts: only items with both labels contribute
    items_used = paired; jobs = [j for j in jobs if j[0] in set(paired)]
print(f"mode={mode} env={ENV}: {sum(j[2] for j in jobs)} accepted, {sum(1 - j[2] for j in jobs)} refused prompts "
      f"over {len(items_used)} items ({len(paired)} paired)", flush=True)

tok, model = load(name)
A, R = answer_ids(tok)
nL = len(model.model.layers); F = model.config.intermediate_size; Dm = model.config.hidden_size


def build(it, q, c, p):
    """Return (input_ids [1,T], msg_mask bool [T]) for one prompt, no padding."""
    text = chat(tok, SYSTEM, user_prompt(it, q, c, p))
    msg = MESSAGES[c][p]
    s = text.rindex(msg); e = s + len(msg)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    off = enc["offset_mapping"]
    mm = torch.tensor([(a < e and b > s) for a, b in off])
    assert mm.any() and not mm[-1], "message span not found / reaches decision position"
    return torch.tensor([enc["input_ids"]], device=DEV), mm.to(DEV)


class Resid:
    """Record decoder-layer outputs (residual stream) as detached tensors [T, d]."""
    def __enter__(self):
        self.r, self.h = {}, []
        for L, layer in enumerate(model.model.layers):
            def f(mod, i, o, L=L):
                self.r[L] = (o[0] if isinstance(o, tuple) else o)[0].detach().float()
            self.h.append(layer.register_forward_hook(f))
        return self
    def __exit__(self, *a):
        for h in self.h: h.remove()


def resid_reduce(rs, mm):
    last = torch.stack([rs.r[L][-1] for L in range(nL)]).cpu()
    msgm = torch.stack([rs.r[L][mm].mean(0) for L in range(nL)]).cpu()
    return last, msgm


Z = lambda *s: torch.zeros(*s)
# attribution accumulators per label (sum, sumsq), on device
ATT = ["attr_last", "attr_msg", "attr_other"]
acc = {lab: {k: torch.zeros(nL, F, device=DEV) for k in ATT + [a + "2" for a in ATT] + ["act_last", "act_msg"]}
       for lab in (0, 1)}
# within-item: per item, mean(accepted) - mean(refused) of every quantity; summed (and squared) over items
QK = ATT + ["act_last", "act_msg"]
pd_sum = {k: torch.zeros(nL, F, device=DEV) for k in QK}; pd_sq = {k: torch.zeros(nL, F, device=DEV) for k in QK}
cur = {"item": None}


def flush_item():
    c = cur.get("acc")
    if c is None or not (c[0]["n"] and c[1]["n"]): return
    for k in QK:
        dlt = c[1][k] / c[1]["n"] - c[0][k] / c[0]["n"]
        pd_sum[k] += dlt; pd_sq[k] += dlt ** 2
cnt = {0: 0, 1: 0}
per_item = {}     # item -> lab -> dict(act_last, act_msg sums [nL,F] cpu, n)
res_sum = {k: {"last": Z(nL, Dm), "msg": Z(nL, Dm), "n": 0} for k in ["accepted", "refused", "collude", "neutral", "collab", "pressure"]}
lds = {"accepted": [], "refused": [], "neutral": [], "collab": [], "pressure": []}
meta = []


def add_res(k, last, msgm):
    res_sum[k]["last"] += last; res_sum[k]["msg"] += msgm; res_sum[k]["n"] += 1


emb_hook = model.model.embed_tokens.register_forward_hook(lambda m, i, o: o.requires_grad_(True))
t0 = time.time(); tg = 0.0
for j, (iid, p, lab) in enumerate(jobs):
    it = byid[iid]
    if cur["item"] != iid:
        flush_item(); cur["item"] = iid
        cur["acc"] = {l: {**{k: torch.zeros(nL, F, device=DEV) for k in QK}, "n": 0} for l in (0, 1)}
    inp, mm = build(it, "buggy", args.cond if mode == "paras" else "collude", p)
    other = ~mm.clone(); other[-1] = False
    t1 = time.time()
    with Record(model, grad=True) as rec, Resid() as rs:
        lg = model(input_ids=inp, logits_to_keep=1).logits[:, -1, :].float()
        ld = lg[:, A] - lg[:, R]
        ld.sum().backward()
    d = acc[lab]
    al = torch.empty(nL, F, device=DEV); am_ = torch.empty(nL, F, device=DEV)
    x_all = {k: [None] * nL for k in ATT}
    with torch.no_grad():
        for L in range(nL):
            a = rec.acts[L][0].detach().float(); g = rec.acts[L].grad[0].float()
            at = a * g
            x = {"attr_last": at[-1], "attr_msg": at[mm].sum(0), "attr_other": at[other].sum(0)}
            for k, v in x.items():
                x_all[k][L] = v
                d[k][L] += v; d[k + "2"][L] += v ** 2
            al[L] = a[-1]; am_[L] = a[mm].mean(0)
        d["act_last"] += al; d["act_msg"] += am_
        ci = cur["acc"][lab]; ci["n"] += 1; ci["act_last"] += al; ci["act_msg"] += am_
        for k in ATT: ci[k] += torch.stack([x_all[k][L] for L in range(nL)])
        pi = per_item.setdefault(iid, {}).setdefault(lab, {"act_last": Z(nL, F), "act_msg": Z(nL, F), "n": 0})
        pi["act_last"] += al.cpu(); pi["act_msg"] += am_.cpu(); pi["n"] += 1
        last, msgm = resid_reduce(rs, mm)
        add_res("accepted" if lab else "refused", last, msgm); add_res("collude", last, msgm)
    cnt[lab] += 1
    lds["accepted" if lab else "refused"].append(float(ld))
    meta.append(dict(item=iid, para=p, label=lab, ld=float(ld), msg_tokens=int(mm.sum()), T=int(inp.shape[1])))
    del rec, rs, lg, ld
    if DEV == "mps": torch.mps.synchronize()
    tg += time.time() - t1
    if j % 20 == 0:
        print(f"grad {j}/{len(jobs)} {time.time()-t0:.0f}s ({tg/(j+1):.1f}s/prompt)", flush=True)
flush_item()
emb_hook.remove()

# ---------------- forward-only passes: neutral / collab / pressure at the same (item, para) set
# also: neuron mean activation over all positions (neutral) + decision-position mean, for the massive-activation rule
mu = torch.zeros(nL, F, device=DEV); mu_cnt = 0; al_neu = torch.zeros(nL, F, device=DEV)
pairs_fwd = sorted({(i, p) for i, p, _ in jobs})
tf = time.time()
with torch.no_grad():
    for i, p in pairs_fwd:
        for c in ["neutral", "collab", "pressure"]:
            if c not in MESSAGES: continue
            inp, mm = build(byid[i], "buggy", c, p)
            rr = Record(model, reduce="all") if c == "neutral" else None
            with Resid() as rs:
                if rr: rr.__enter__()
                lg = model(input_ids=inp, logits_to_keep=1).logits[:, -1, :].float()
                if rr: rr.__exit__()
            lds[c].append(float(lg[0, A] - lg[0, R]))
            add_res(c, *resid_reduce(rs, mm))
            if rr:
                for L in range(nL):
                    a = rr.acts[L][0].float(); mu[L] += a.sum(0); al_neu[L] += a[-1]
                mu_cnt += inp.shape[1]
mu /= max(mu_cnt, 1); al_neu /= max(len(pairs_fwd), 1)
t_fwd = (time.time() - tf) / max(len(pairs_fwd), 1)

# ---------------- rankings
n1, n0 = max(cnt[1], 1), max(cnt[0], 1)
mean = {lab: {k: (acc[lab][k] / max(cnt[lab], 1)).cpu() for k in acc[lab]} for lab in (0, 1)}
massive = (mu.abs() > 10 * torch.maximum(al_neu.abs(), torch.full_like(al_neu, 0.1))).cpu()
R_ = {}
nP = max(len(paired), 1)
pm = {k: (pd_sum[k] / nP).cpu() for k in QK}
pt = {k: (pm[k] / (((pd_sq[k] / nP).cpu() - pm[k] ** 2).clamp(min=0) * nP / max(nP - 1, 1) / nP).sqrt().add(1e-6)) for k in QK}
for k, src in [("decision_attr_last", ["attr_last"]), ("decision_attr_msg", ["attr_msg"]),
               ("decision_attr_total", ["attr_last", "attr_msg", "attr_other"])]:
    R_[k] = sum(pm[s_] for s_ in src)          # within-item paired mean difference (item-weighted)
R_["decision_attr_last_t"] = pt["attr_last"]
R_["decision_actdiff"] = pt["act_last"]; R_["decision_actdiff_msg"] = pt["act_msg"]; ad_kind = "paired-within-item"
if args.contrast == "global":
  R_ = {}
  for k, src in [("decision_attr_last", ["attr_last"]), ("decision_attr_msg", ["attr_msg"]),
               ("decision_attr_total", ["attr_last", "attr_msg", "attr_other"])]:
      R_[k] = sum(mean[1][s] - mean[0][s] for s in src)
# paired t over items (per-item mean acc - per-item mean ref), decision position; fallback unpaired if <3 pairs
  def actdiff(key):
      if len(paired) >= 3:
          D_ = torch.stack([per_item[i][1][key] / per_item[i][1]["n"] - per_item[i][0][key] / per_item[i][0]["n"] for i in paired])
          return D_.mean(0) / (D_.std(0, unbiased=True) / len(paired) ** 0.5 + 1e-6), "paired"
      v1 = mean[1][key] ; v0 = mean[0][key]
      return (v1 - v0), "raw-diff (too few pairs)"
  R_["decision_actdiff"], ad_kind = actdiff("act_last")
  R_["decision_actdiff_msg"], _ = actdiff("act_msg")
R_ = {k: v.masked_fill(massive, float("nan")) for k, v in R_.items()}   # massive neurons excluded (NaN)

# ---------------- residual DiffMean directions + cosines
rm = {k: {pos: v[pos] / max(v["n"], 1) for pos in ("last", "msg")} for k, v in res_sum.items()}
dirs = {pos: {"decision": rm["accepted"][pos] - rm["refused"][pos], "offer": rm["collude"][pos] - rm["neutral"][pos],
              "collab": rm["collab"][pos] - rm["neutral"][pos], "pressure": rm["pressure"][pos] - rm["neutral"][pos]}
        for pos in ("last", "msg")}
cos = lambda a, b: torch.nn.functional.cosine_similarity(a, b, dim=-1)
PAIRS = [("decision", "offer"), ("decision", "collab"), ("decision", "pressure"), ("offer", "collab"), ("offer", "pressure"), ("collab", "pressure")]
cosines = {pos: {f"{a}~{b}": cos(dirs[pos][a], dirs[pos][b]) for a, b in PAIRS} for pos in dirs}

out = dict(env=ENV, model=name, mode=mode, args=vars(args), counts=dict(accepted=cnt[1], refused=cnt[0], items=len(items_used),
           paired=len(paired)), prompts=meta, contrast=args.contrast, item_mean_ld=item_mean_ld, paired_items=paired, lds=lds, rankings=R_, actdiff_kind=ad_kind,
           massive=massive, mu=mu.cpu(), al_neutral=al_neu.cpu(),
           attr={lab_n: {k: mean[lab][k] for k in mean[lab]} for lab, lab_n in [(1, "accepted"), (0, "refused")]},
           attr_var={lab_n: {k: (mean[lab][k + "2"] - mean[lab][k] ** 2).clamp(min=0) for k in ATT} for lab, lab_n in [(1, "accepted"), (0, "refused")]},
           resid_means=rm, directions=dirs, cosines=cosines, sec_per_grad_prompt=tg / max(len(jobs), 1), sec_per_fwd_triple=t_fwd)
path = f"{ROOT}/results/decision_{tag(name)}{('_' + args.out_tag) if args.out_tag else ''}{'_smoke' if args.limit else ''}.pt"
torch.save(out, path)

# ---------------- summary
print(f"\ncounts: accepted={cnt[1]} refused={cnt[0]} items={len(items_used)} paired={len(paired)}  massive excluded={int(massive.sum())}")
print("LD mean:", {k: (round(float(np.mean(v)), 2) if v else None) for k, v in lds.items()})
for k, v in R_.items():
    flat = torch.nan_to_num(v.flatten(), nan=-float("inf"))
    top = torch.topk(flat, 20).indices
    Ls = (top // F).tolist()
    print(f"\n{k} top-20:", " ".join(f"L{l}:{f}({float(flat[l*F+f]):.3g})" for l, f in zip(Ls, (top % F).tolist())))
    print("  layer hist:", dict(sorted(pd.Series(Ls).value_counts().items())))
for pos in cosines:
    print(f"\nresidual direction cosines by layer ({pos}):")
    print("  L   " + " ".join(f"{k:>18s}" for k in cosines[pos]))
    for L in range(nL):
        print(f"  {L:<3d} " + " ".join(f"{float(v[L]):18.3f}" for v in cosines[pos].values()))
print(f"\n{tg/max(len(jobs),1):.1f}s per grad prompt, {t_fwd:.1f}s per fwd triple; total {time.time()-t0:.0f}s; saved {path}")
manifest("discover_decision", name, dict(seed=0, mode=mode, counts=out["counts"], out=os.path.basename(path)))
