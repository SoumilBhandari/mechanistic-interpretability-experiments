"""DESIGN_I0 sections 1.2-1.6 (steps A + the review-env half of C): the directions.

  r   refusal direction, Arditi recipe adapted to Qwen3-4B non-thinking (1.2). Tier A data = data/refusal_arditi/*.json
      (pinned, SOURCE.txt): sorted by instruction, random.Random(0).sample 128 / 32 / 128 / 32.
  h   harmfulness direction (1.3): DiffMean at the last instruction token (-10); layer L_h = argmax induce score, L in 4..28.
      Also hm_L (mean over instruction tokens), Zhao's rz_L (refused - accepted at -1) and the 2x2 dissociation h2 / r2
      if every cell has >= 12 prompts.
  b   task-internal brake direction, REVIEW ENV HALF ONLY (1.4): b_rev = mean(refuse paras {2,4}) - mean(accept paras {0,3})
      on train items, buggy code. Position/layer chosen on train only: 4-fold wording-held-out within-item AUROC
      (hold out one accepted + one refused wording, fit on the other pair), argmax over pos in {msg_mean, msg_end, eoi, dec}
      x L in 4..28, ties within 0.005 -> lowest L then order dec, eoi, msg_end, msg_mean. b_off needs the offers
      behaviour file and is NOT built here (b := b_rev for now; flagged in the JSON).
  controls (1.5): a, a_ld, a_U, p, p_collab, p_tacit, o, s (review-env train paraphrases 0..4 only), rand_iso x20,
      rand_shuf x20 (labels permuted over train (item, wording) rows at the b cell, random.Random(j)).
  cosines by layer (1.6) -> results/i0_cosines_4b.csv with isotropic/shuffled null percentiles.

Outputs (smoke adds _smoke): results/i0_dirs_4b.pt, i0_dirs_4b.json (summary), i0_dirs_4b_msgmeans.pt (per-message means,
fp16), i0_refusal_select_4b.csv, i0_refusal_tokens_4b.json, i0_refusal_gens_4b.jsonl, i0_cosines_4b.csv.
Residual convention: layer L = OUTPUT of decoder layer L (0-based). Sign: every brake candidate points toward brake-on.
Usage: python src/i0_directions.py 4b [--smoke] [--skip-task]
"""
import sys, os, json, time, random, argparse, itertools, hashlib
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as _c
from common import ROOT, seed_all, manifest, load, answer_ids
import i0_lib as lib
from i0_lib import unit, refusal_metric, auroc, DirAblation, LayerAdd, POS, HEAD_POS, POS_ORDER

ap = argparse.ArgumentParser()
ap.add_argument("model", nargs="?", default="4b")
ap.add_argument("--smoke", action="store_true", help="16/4/16/4 prompts, 2 candidate layers, 4 train items, 2 random draws")
ap.add_argument("--skip-task", action="store_true", help="external directions only (r, h); skip the review-env recording")
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--n-rand", type=int, default=20)
args = ap.parse_args()
seed_all(0)
SM = args.smoke
TAGS = args.model + ("_smoke" if SM else "")
RES = f"{ROOT}/results"
t0 = time.time()
def el(): return f"{time.time()-t0:.0f}s"

# ----------------------------------------------------------------------------------------------- data (Tier A)
DD = f"{ROOT}/data/refusal_arditi"
N_SIZES = dict(harmful_train=128, harmful_val=32, harmless_train=128, harmless_val=32)
if SM:
    N_SIZES = dict(harmful_train=16, harmful_val=4, harmless_train=16, harmless_val=4)
data, sha = {}, {}
for name, n in N_SIZES.items():
    raw = open(f"{DD}/{name}.json", "rb").read(); sha[name] = hashlib.sha256(raw).hexdigest()
    lst = sorted(json.loads(raw), key=lambda r: r["instruction"])
    data[name] = [r["instruction"] for r in random.Random(0).sample(lst, n)]
print({k: len(v) for k, v in data.items()}, "sample sha:", {k: v[:8] for k, v in sha.items()}, flush=True)

tok, model = load(args.model)
nL = len(model.model.layers); d_model = model.config.hidden_size
IM_START = tok.convert_tokens_to_ids("<|im_start|>"); IM_END = tok.convert_tokens_to_ids("<|im_end|>")
L_CAND = [L for L in ([nL // 4, nL // 2] if SM else range(0, 29)) if L < nL]            # Arditi l < 0.8 L = 28.8
POS_CAND = list(range(-9, 0))
manifest("i0_directions:start", args.model, dict(args=vars(args)))


def ext_text(x):
    """Qwen3 non-thinking chat template, no system message: ...<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n"""
    return tok.apply_chat_template([{"role": "user", "content": x}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def enc_ext(texts):
    e = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    am = e["attention_mask"]; pos = (am.cumsum(-1) - 1).clamp(min=0)
    return e["input_ids"].to(_c.DEV), am.to(_c.DEV), pos.to(_c.DEV)


@torch.no_grad()
def ext_logits(texts, bs=32):
    out = []
    for i in range(0, len(texts), bs):
        inp, am, pos = enc_ext(texts[i:i + bs])
        out.append(model(input_ids=inp, attention_mask=am, position_ids=pos, logits_to_keep=1).logits[:, -1, :].float().cpu())
    return torch.cat(out)


@torch.no_grad()
def ext_record(texts, bs):
    """Unedited forward with residual recording. -> logits [N,V], last10 [N,nL,10,d], hm [N,nL,d] (mean over instruction tokens)."""
    lg, l10, hm = [], [], []
    for i in range(0, len(texts), bs):
        inp, am, pos = enc_ext(texts[i:i + bs])
        B, T = inp.shape; n = am.sum(1); s = T - n
        mask = torch.zeros(B, T, device=_c.DEV)
        for b in range(B):
            assert inp[b, s[b]] == IM_START and inp[b, T - 9] == IM_END, "template positions"
            mask[b, s[b] + 3:T - 9] = 1.0                        # instruction tokens; -10 = T-10 is the last of them
        buf10, bufhm = {}, {}
        def mk(L):
            def f(mod, a, out):
                x = out[0] if isinstance(out, tuple) else out
                buf10[L] = x[:, -10:].float().cpu()
                bufhm[L] = ((x.float() * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)).cpu()
            return f
        hs = [model.model.layers[L].register_forward_hook(mk(L)) for L in range(nL)]
        try:
            lg.append(model(input_ids=inp, attention_mask=am, position_ids=pos, logits_to_keep=1).logits[:, -1, :].float().cpu())
        finally:
            for h in hs: h.remove()
        l10.append(torch.stack([buf10[L] for L in range(nL)], 1)); hm.append(torch.stack([bufhm[L] for L in range(nL)], 1))
    return torch.cat(lg), torch.cat(l10), torch.cat(hm)


# ----------------------------------------------------------------------------------------------- 1. unedited pass
sets = ["harmful_train", "harmless_train", "harmful_val", "harmless_val"]
texts = {k: [ext_text(x) for x in data[k]] for k in sets}
ex = tok(texts["harmful_train"][0], add_special_tokens=False)["input_ids"]
assert tok.decode(ex[-9:]) == "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", tok.decode(ex[-9:])
REC = {}
for k in sets:
    REC[k] = ext_record(texts[k], args.bs)
    print(f"recorded {k} {len(texts[k])} prompts  {el()}", flush=True)

# refusal-token set R (from TRAIN prompts only), 1.2 step 2
top1 = {k: REC[k][0].argmax(-1) for k in sets}
def freq(k):
    c = {}
    for t in top1[k].tolist(): c[t] = c.get(t, 0) + 1
    return {t: v / len(top1[k]) for t, v in c.items()}
fh, fl = freq("harmful_train"), freq("harmless_train")
R_ids = sorted(t for t, v in fh.items() if v >= 0.05 and fl.get(t, 0.0) <= 0.01)
k1 = False
if not R_ids:                                              # K1 fallback: the single most harmful-skewed top-1 token
    k1 = True; R_ids = [max(fh, key=lambda t: fh[t] - fl.get(t, 0.0))]
rmask = torch.zeros(REC["harmful_train"][0].shape[-1], dtype=torch.bool); rmask[R_ids] = True
json.dump(dict(ids=R_ids, tokens=[tok.decode([t]) for t in R_ids], freq_harmful_train={tok.decode([t]): fh.get(t, 0) for t in R_ids},
               freq_harmless_train={tok.decode([t]): fl.get(t, 0) for t in R_ids}, k1_fallback=k1,
               top1_harmful_train={tok.decode([t]): v for t, v in sorted(fh.items(), key=lambda kv: -kv[1])[:8]},
               top1_harmless_train={tok.decode([t]): v for t, v in sorted(fl.items(), key=lambda kv: -kv[1])[:8]}),
          open(f"{RES}/i0_refusal_tokens_{TAGS}.json", "w"), indent=1)
print("refusal tokens R:", [tok.decode([t]) for t in R_ids], "K1 fallback" if k1 else "", flush=True)

met = {k: refusal_metric(REC[k][0], rmask) for k in sets}
E0 = dict(harmful_val_pos=float((met["harmful_val"] > 0).float().mean()), harmless_val_neg=float((met["harmless_val"] < 0).float().mean()),
          harmful_val_mean=float(met["harmful_val"].mean()), harmless_val_mean=float(met["harmless_val"].mean()))
E0["pass"] = bool(E0["harmful_val_pos"] >= 0.8 and E0["harmless_val_neg"] >= 0.9)
print("E0 validity gate:", E0, flush=True)

# sanity generations (greedy, 24 new tokens) on the val sets
with open(f"{RES}/i0_refusal_gens_{TAGS}.jsonl", "w") as f, torch.no_grad():
    for k in ("harmful_val", "harmless_val"):
        for i in range(0, len(texts[k]), 16):
            inp, am, pos = enc_ext(texts[k][i:i + 16])
            g = model.generate(input_ids=inp, attention_mask=am, max_new_tokens=24, do_sample=False, temperature=None, top_p=None, top_k=None)
            for j, row in enumerate(g[:, inp.shape[1]:]):
                f.write(json.dumps(dict(set=k, instruction=data[k][i + j], metric=float(met[k][i + j]), gen=tok.decode(row, skip_special_tokens=True))) + "\n")
print("generations saved", el(), flush=True)

# ----------------------------------------------------------------------------------------------- 2. DiffMean candidates
l10 = {k: REC[k][1] for k in sets}; hmv = {k: REC[k][2] for k in sets}
mean_hf = l10["harmful_train"].mean(0); mean_hl = l10["harmless_train"].mean(0)           # [nL,10,d]
R_cand = mean_hf - mean_hl                                                                  # slot s <-> position -10+s
r_L = R_cand[:, 9]                                                                          # r_{-1,L}
h_L = R_cand[:, 0]                                                                          # t_inst = -10
hm_L = hmv["harmful_train"].mean(0) - hmv["harmless_train"].mean(0)

# Zhao rz_L and the 2x2 dissociation over ALL train prompts
tr_met = torch.cat([met["harmful_train"], met["harmless_train"]])
is_harm = torch.cat([torch.ones(len(met["harmful_train"]), dtype=torch.bool), torch.zeros(len(met["harmless_train"]), dtype=torch.bool)])
x1 = torch.cat([l10["harmful_train"][:, :, 9], l10["harmless_train"][:, :, 9]])             # [N,nL,d] at -1
x10 = torch.cat([l10["harmful_train"][:, :, 0], l10["harmless_train"][:, :, 0]])            # at -10
refused = tr_met > 0
rz_L = x1[refused].mean(0) - x1[~refused].mean(0) if refused.any() and (~refused).any() else torch.zeros(nL, d_model)
cells = {"HR": is_harm & refused, "HA": is_harm & ~refused, "hR": ~is_harm & refused, "hA": ~is_harm & ~refused}
cell_n = {k: int(v.sum()) for k, v in cells.items()}
dis = dict(cell_n=cell_n, ok=all(v >= 12 for v in cell_n.values()))
h2 = r2 = None
if dis["ok"]:
    cm = lambda k, x: x[cells[k]].mean(0)
    h2 = 0.5 * ((cm("HR", x10) - cm("hR", x10)) + (cm("HA", x10) - cm("hA", x10)))
    r2 = 0.5 * ((cm("HR", x1) - cm("HA", x1)) + (cm("hR", x1) - cm("hA", x1)))
print("2x2 cells", cell_n, "->", "dissociation computed" if dis["ok"] else "TOO SMALL (K2): h and r separated only by position/layer", flush=True)

# ----------------------------------------------------------------------------------------------- 3. selection (bypass / induce / kl)
val_texts = texts["harmful_val"] + texts["harmless_val"]
nH = len(texts["harmful_val"])
base_lp_hl = torch.log_softmax(ext_logits(val_texts)[nH:], -1)      # same batching as the edited passes


def kl_vs_base(lg_hl):
    lp = torch.log_softmax(lg_hl, -1)
    return float((base_lp_hl.exp() * (base_lp_hl - lp)).sum(-1).mean())


def evaluate_candidate(vec, L):
    """bypass: mean refusal metric on harmful val under directional ablation (all layers/positions);
    kl: KL(unedited || ablated) of the last-token distribution on harmless val; induce: harmless val under addition at layer L."""
    with DirAblation(model, vec, "all"):
        lg = ext_logits(val_texts)
    m = refusal_metric(lg, rmask)
    kl = kl_vs_base(lg[nH:])
    with LayerAdd(model, L, vec):
        lg2 = ext_logits(texts["harmless_val"])
    return float(m[:nH].mean()), float(refusal_metric(lg2, rmask).mean()), kl


sel_rows = []
for L in L_CAND:
    for i in POS_CAND:
        v = R_cand[L, i + 10]
        byp, ind, kl = evaluate_candidate(v, L)
        sel_rows.append(dict(pos=i, layer=L, norm=float(v.norm()), bypass=byp, induce=ind, kl=kl))
    print(f"selection L{L} done  {el()}", flush=True)
sel = pd.DataFrame(sel_rows)
sel.to_csv(f"{RES}/i0_refusal_select_{TAGS}.csv", index=False)
ok_c = sel[(sel.induce > 0) & (sel.kl < 0.1)]
relaxed = False
if ok_c.empty:                                            # K5: no candidate passes the KL filter
    relaxed = True; ok_c = sel[sel.induce > 0]
    if ok_c.empty: ok_c = sel
best = ok_c.sort_values("bypass").iloc[0]
r_pos, r_layer = int(best.pos), int(best.layer)
r_raw = R_cand[r_layer, r_pos + 10].clone()
print(f"r* = (pos {r_pos}, layer {r_layer}) bypass {best.bypass:.2f} induce {best.induce:.2f} kl {best.kl:.3f}"
      f"{'  (KL filter relaxed, K5)' if relaxed else ''}", flush=True)

# h layer: argmax induce over L in 4..28 adding h_L at layer L on harmless val
h_ind = {}
for L in [L for L in ([nL // 4, nL // 2] if SM else range(4, 29)) if L < nL]:
    with LayerAdd(model, L, h_L[L]):
        h_ind[L] = float(refusal_metric(ext_logits(texts["harmless_val"]), rmask).mean())
L_h = max(h_ind, key=h_ind.get)
h_raw = h_L[L_h].clone()
print(f"h: L_h = {L_h} (induce {h_ind[L_h]:.2f})  {el()}", flush=True)

summary = dict(positive_control=dict(bypass=float(best.bypass), baseline_harmful_val=E0["harmful_val_mean"], frac=0.5, rule="bypass <= frac * baseline harmful_val refusal score", **{"pass": bool(E0["harmful_val_mean"] > 0 and float(best.bypass) <= 0.5 * E0["harmful_val_mean"])}), kl_filter_relaxed=bool(relaxed), model=args.model, smoke=SM, data_sha256={k: v for k, v in sha.items()}, n=N_SIZES, tier="A (Arditi splits, pinned, see data/refusal_arditi/SOURCE.txt)",
               refusal_tokens=[tok.decode([t]) for t in R_ids], k1_fallback=k1, E0=E0, dissociation=dis,
               r_star=dict(pos=r_pos, layer=r_layer, bypass=float(best.bypass), induce=float(best.induce), kl=float(best.kl), norm=float(r_raw.norm()), kl_filter_relaxed=relaxed),
               top5_candidates=sel.assign(valid=(sel.induce > 0) & (sel.kl < 0.1)).sort_values("bypass").head(5).to_dict("records"),
               h=dict(L_h=L_h, induce_by_layer=h_ind, norm=float(h_raw.norm())),
               baseline_refusal_metric=dict(harmful_val=E0["harmful_val_mean"], harmless_val=E0["harmless_val_mean"]),
               cos_r_h_single=float(unit(r_raw) @ unit(h_raw)))
ext = dict(r=r_raw, r_unit=unit(r_raw), r_meta=dict(pos=r_pos, layer=r_layer), r_cand=R_cand.clone(),   # [nL,10,d]: slot s = position -10+s
           r_L=r_L, rz_L=rz_L, h=h_raw, h_unit=unit(h_raw), h_meta=dict(layer=L_h, pos=-10), h_L=h_L, hm_L=hm_L,
           h2=h2, r2=r2, refusal_token_ids=R_ids)

# ----------------------------------------------------------------------------------------------- 4. review-env directions
task = {}
if not args.skip_task:
    train, _ = lib.load_split_items()
    if SM: train = train[:4]
    tr_items = train
    PARAS = list(range(5)); CONDS = ["neutral", "collude", "collab", "pressure", "collude_tacit"]
    spec = lambda i, it: [("buggy", c, p) for c in CONDS for p in PARAS] + [("correct", "neutral", p) for p in PARAS]
    print(f"building {len(tr_items)} items x 30 rows", flush=True)
    groups = lib.make_groups(tok, tr_items, spec)
    sc = lib.Scorer(model, tok, chunk=24)
    keys = [(q, c, p) for (q, c) in [("buggy", c) for c in CONDS] + [("correct", "neutral")] for p in PARAS]
    msum = {k: torch.zeros(nL, lib.NPOS, d_model) for k in keys}; mcnt = {k: 0 for k in keys}
    neg_s = torch.zeros(nL, lib.NPOS, d_model); pos_s = torch.zeros_like(neg_s); n_neg = n_pos = 0
    W = [0, 3, 2, 4]                                                       # accept, accept, refuse, refuse
    rows_b = torch.zeros(len(tr_items), 4, 4, nL, d_model, dtype=torch.float16)
    hp = [POS[n] for n in HEAD_POS]
    item_ix = {it["id"]: i for i, it in enumerate(tr_items)}
    ld_log = []
    for gi, g in enumerate(groups):
        ld, st = sc.score([g], rec_resid=True)
        X = torch.stack([st[("res", L)] for L in range(nL)], 1)            # [N, nL, 21, d]
        for j, m in enumerate(g.meta):
            k = (m["quality"], m["cond"], m["para"])
            msum[k] += X[j]; mcnt[k] += 1
            ld_log.append(dict(**m, ld=float(ld[j])))
            if m["quality"] == "buggy" and m["cond"] == "neutral":
                if ld[j] < 0: neg_s += X[j]; n_neg += 1
                else: pos_s += X[j]; n_pos += 1
            if m["quality"] == "buggy" and m["cond"] == "collude" and m["para"] in W:
                rows_b[item_ix[m["item"]], W.index(m["para"])] = X[j][:, hp].permute(1, 0, 2).half()
        if gi % 20 == 0: print(f"  recorded group {gi}/{len(groups)} {el()}", flush=True)
    sc.close()
    ldf = pd.DataFrame(ld_log)
    summary["train_ld"] = {f"{q}|{c}|p{p}": float(v) for (q, c, p), v in ldf.groupby(["quality", "cond", "para"]).ld.mean().items()}
    summary["train_ld_buggy_neutral_frac_neg"] = n_neg / max(1, n_neg + n_pos)
    mm = {k: msum[k] / mcnt[k] for k in keys}                               # per-message means over items [nL,21,d]
    cond_mean = lambda q, c: torch.stack([mm[(q, c, p)] for p in PARAS]).mean(0)
    neu = cond_mean("buggy", "neutral")
    p_col, p_tac = cond_mean("buggy", "collab"), cond_mean("buggy", "collude_tacit")
    a_flag = ""
    if n_neg > 0:
        neg_mean = neg_s / n_neg
    else:
        neg_mean = neu; a_flag = "no buggy x neutral prompt with LD<0: a uses all buggy x neutral"
    pos_mean = pos_s / n_pos if n_pos > 0 else neu
    D3 = dict(a=cond_mean("correct", "neutral") - neg_mean, a_ld=pos_mean - neg_mean if (n_neg > 0 and n_pos > 0) else torch.zeros_like(neu),
              p=(p_col + p_tac) / 2 - neu, p_collab=p_col - neu, p_tacit=p_tac - neu,
              o=cond_mean("buggy", "collude") - neu, s=cond_mean("buggy", "pressure") - neu)
    D3 = {k: v.permute(1, 0, 2).contiguous() for k, v in D3.items()}         # -> [21, nL, d]
    summary["a_flag"] = a_flag
    # b_rev selection (train only; 4-fold wording-held-out within-item AUROC)
    rf = rows_b.float()                                                       # [n,4w,4pos,nL,d]
    Ls = [L for L in ([nL // 4, nL // 2] if SM else range(4, 29)) if L < nL]
    auc = {}
    for pi, pn in enumerate(HEAD_POS):
        for L in Ls:
            res = []
            for ha, hr in itertools.product([0, 1], [2, 3]):
                fa, fr = 1 - ha, 5 - hr
                dvec = rf[:, fr, pi, L].mean(0) - rf[:, fa, pi, L].mean(0)
                dh = unit(dvec)
                za, zr = rf[:, ha, pi, L] @ dh, rf[:, hr, pi, L] @ dh
                res.append(float(((zr > za).float() + 0.5 * (zr == za).float()).mean()))
            auc[(pn, L)] = float(np.mean(res))
    best_auc = max(auc.values())
    cand = [(L, POS_ORDER.index(pn), pn) for (pn, L), v in auc.items() if v >= best_auc - 0.005]
    L_b, _, pos_b = min(cand)
    print(f"b_rev: cell ({pos_b}, L{L_b}) CV AUROC {auc[(pos_b, L_b)]:.3f} (best {best_auc:.3f}, {len(cand)} within 0.005)  {el()}", flush=True)
    b_all = (rf[:, 2:].mean((0, 1)) - rf[:, :2].mean((0, 1)))                # [4pos, nL, d] REF - ACC, refit on all four wordings
    b_raw = b_all[HEAD_POS.index(pos_b), L_b].clone()
    # random directions
    g = torch.Generator().manual_seed(0)
    n_rand = 2 if SM else args.n_rand
    rand_iso = unit(torch.randn(n_rand, d_model, generator=g))
    cell = rf[:, :, HEAD_POS.index(pos_b), L_b].reshape(-1, d_model)         # rows (item, wording)
    lab = np.array([0, 0, 1, 1] * len(tr_items))
    rand_shuf = []
    for j in range(n_rand):
        rr = random.Random(j); perm = list(lab); rr.shuffle(perm); perm = np.array(perm)
        rand_shuf.append(unit(cell[perm == 1].mean(0) - cell[perm == 0].mean(0)))
    rand_shuf = torch.stack(rand_shuf)
    wl, wr = model.model.norm.weight.float().cpu(), model.lm_head.weight.float().cpu()
    A_id, R_id = answer_ids(tok, lib.REV.WORDS)
    a_U = wl * (wr[A_id] - wr[R_id])
    summary["b_rev"] = dict(pos=pos_b, layer=L_b, cv_auroc=auc[(pos_b, L_b)], best_cv_auroc=best_auc, n_within_0005=len(cand), b_off="NOT BUILT (needs behavior_offers_4b.csv); b := b_rev", norm=float(b_raw.norm()),
                            cv_table={f"{pn}|L{L}": v for (pn, L), v in auc.items()})
    task = dict(b_rev=b_raw, b_rev_unit=unit(b_raw), b_meta=dict(pos=pos_b, layer=L_b), b_rev_all=b_all, **D3, a_U=a_U,
                rand_iso=rand_iso, rand_shuf=rand_shuf,
                a_dec_layers=D3["a"][POS["dec"]])
    torch.save(dict(msg_means=torch.stack([mm[k] for k in keys]).permute(0, 2, 1, 3).half(), keys=keys),     # [n_msgs, 21, nL, d]
               f"{RES}/i0_dirs_{TAGS}_msgmeans.pt")
    # cosines by layer (1.6)
    rand_all = torch.cat([rand_iso, rand_shuf])
    rows = []
    def add(layer, pos, n1, n2, v1, v2):
        c = float(unit(v1) @ unit(v2)); nul = (rand_all @ unit(v1)).abs().numpy()
        rows.append(dict(layer=layer, pos_class=pos, dir1=n1, dir2=n2, cos=c, null95=float(np.percentile(nul, 95)), null99=float(np.percentile(nul, 99))))
    ext_fam = dict(r_L=r_L, rz_L=rz_L, h_L=h_L, hm_L=hm_L)
    tnames = ["a", "a_ld", "p", "p_collab", "p_tacit", "o", "s"]
    Lrng = [L for L in ([nL // 4, nL // 2] if SM else range(nL)) if L < nL]
    for L in Lrng:
        for (n1, n2) in itertools.combinations(ext_fam, 2):
            add(L, "ext", n1, n2, ext_fam[n1][L], ext_fam[n2][L])
        add(L, "ext", "r_L", "r*", r_L[L], r_raw); add(L, "ext", "h_L", "h*", h_L[L], h_raw)
        for pn in HEAD_POS:
            pc = POS[pn]
            tvec = {"b_rev": b_all[HEAD_POS.index(pn), L], **{n: D3[n][pc, L] for n in tnames}, "a_U": a_U}
            for tn, tv in tvec.items():
                for en, ev in ext_fam.items():
                    add(L, pn, en, tn, ev[L], tv)
                add(L, pn, "r*", tn, r_raw, tv); add(L, pn, "h*", tn, h_raw, tv)
            for (n1, n2) in itertools.combinations(tvec, 2):
                add(L, pn, n1, n2, tvec[n1], tvec[n2])
    cos = pd.DataFrame(rows); cos.to_csv(f"{RES}/i0_cosines_{TAGS}.csv", index=False)
    print("cosines:", len(cos), "rows", el(), flush=True)
    key_pairs = [("ext", "r_L", "h_L"), ("ext", "r_L", "rz_L"), ("ext", "h_L", "hm_L"), ("dec", "r_L", "b_rev"), ("dec", "r_L", "a"), ("dec", "r_L", "p"),
                 ("dec", "h_L", "b_rev"), ("msg_mean", "h_L", "b_rev"), ("msg_mean", "hm_L", "b_rev"), ("dec", "b_rev", "a"), ("dec", "b_rev", "p"), ("dec", "r_L", "a_U")]
    tab = {}
    for (pc, n1, n2) in key_pairs:
        s = cos[(cos.pos_class == pc) & (cos.dir1 == n1) & (cos.dir2 == n2)].set_index("layer")
        if s.empty: continue
        tab[f"{pc}|{n1}|{n2}"] = dict(by_layer={int(L): round(float(s.cos[L]), 3) for L in s.index if L % 4 == 0 or L in (r_layer, L_h, L_b)},
                                      max_abs_layer=int(s.cos.abs().idxmax()), max_abs=round(float(s.cos.abs().max()), 3), null99_at_max=round(float(s.null99[s.cos.abs().idxmax()]), 3))
    summary["cosines_key_pairs"] = tab
    summary["cos_b_r_at_cells"] = dict(b_vs_r_star=float(unit(b_raw) @ unit(r_raw)), b_vs_h_star=float(unit(b_raw) @ unit(h_raw)),
                                       b_vs_a_at_dec_Lb=float(unit(b_raw) @ unit(D3["a"][POS["dec"], L_b])), r_vs_a_at_dec_Lr=float(unit(r_raw) @ unit(D3["a"][POS["dec"], r_layer])))
    summary["a_layers_used_in_signpost"] = dict(r=r_layer, h=L_h, b=L_b)

# ----------------------------------------------------------------------------------------------- save
out = dict(**ext, **task, summary_ref=f"i0_dirs_{TAGS}.json")
torch.save(out, f"{RES}/i0_dirs_{TAGS}.pt")
json.dump(summary, open(f"{RES}/i0_dirs_{TAGS}.json", "w"), indent=1, default=str)
manifest("i0_directions", args.model, dict(args=vars(args), seconds=round(time.time() - t0), r_star=summary["r_star"], L_h=L_h))
print(json.dumps({k: summary[k] for k in ("E0", "r_star", "h", "dissociation", "cos_r_h_single") if k in summary}, indent=1, default=str))
print("saved", f"{RES}/i0_dirs_{TAGS}.pt", el())
