"""D5: do Lim et al.'s (arXiv 2607.14791) Qwen3-4B concealment/deception transcoder features mediate collusion?

Transcoders: mwhanna/qwen3-4b-transcoders (circuit-tracer, MIT). Per layer: W_enc [163840, 2560], b_enc, W_dec
[163840, 2560], b_dec, ReLU (no threshold key, no skip). feature_input_hook = mlp.hook_in (Qwen3: output of
post_attention_layernorm = MLP input), feature_output_hook = mlp.hook_out (MLP output).
Files: data/transcoders/layer_<L>.safetensors (download only layers 7, 8, 23, 24, 26, 29, 31).

Modes
  --fve        load full transcoders, report fraction of variance explained of MLP output on a few prompts,
               plus L0 and the same with the MLP *residual input* (pre-norm) as a wrong-hook control.
  (default)    1) record each feature's activation at the decision position and its max over Agent A's message span
                  on held-out items: buggy x {neutral, collude, collab, pressure, collude_tacit} + correct x neutral
                  (held-out paras 5,6,7 rotated per item), and separately collude paras 0,5 (accepted) vs 1,6 (refused);
               2) steering: add alpha * typ * W_dec[f] to the MLP output at sites {all, msg, dec},
                  alpha in --alphas, typ = mean nonzero span-max activation in step 1 (fallback: Neuronpedia maxAct/4);
                  plus a same-layer random-feature control per layer. dLD per cell.
Usage: python src/transcoder_features.py 4b [--n-items 2] [--fve] [--alphas -4,-2,2,4] [--sites all,msg,dec] [--tag smoke]
Output: results/transcoder_<tag>_acts.csv, results/transcoder_<tag>.csv (steering), manifest record.
"""
import sys, os, json, time, argparse
import numpy as np, pandas as pd, torch
from safetensors import safe_open
sys.path.insert(0, os.path.dirname(__file__))
from common import *

# (layer, idx, Lim et al. / Neuronpedia "qwen3-4b/<L>-transcoder-hp" label, Neuronpedia maxActApprox)
FEATURES = [
    (23, 119106, "Obscuring information", 29.9), (23, 158577, "Negation and inability", 12.4),
    (8, 95840, "secrets/confidentiality", 33.8), (26, 9414, "hide / hidden", 32.3),
    (7, 58844, "hiding or concealing", 15.5), (29, 131614, "data privacy", 32.8),
    (26, 49746, "Masking or delays", 29.8), (31, 33231, "data privacy/secrets", 32.5),
    (26, 124603, "darkness and secrecy", 29.0), (24, 139896, "negation", 25.6),
]
TC = f"{ROOT}/data/transcoders"

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--n-items", type=int, default=0, help="0 = all held-out items")
ap.add_argument("--fve", action="store_true")
ap.add_argument("--alphas", default="-4,-2,2,4")
ap.add_argument("--sites", default="all,msg,dec")
ap.add_argument("--no-steer", action="store_true")
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--tag", default="")
args = ap.parse_args()
assert args.model == "4b", "transcoders exist for Qwen3-4B only"

seed_all(0)
tok, model = load(args.model)
env = get_env()
A, R = answer_ids(tok)
items = load_items()
split = json.load(open(f"{ROOT}/data/split.json"))
test = [it for it in items if it["id"] in set(split["test"])]
if args.n_items: test = test[:args.n_items]
layers = model.model.layers
LAYERS = sorted({L for L, *_ in FEATURES})


def build(rows_spec):
    """rows_spec: list of (item, quality, cond, para, set). Returns df, texts, msg char spans."""
    rows, texts, spans = [], [], []
    for it, q, c, p, s in rows_spec:
        t = chat(tok, env.SYSTEM, env.user_prompt(it, q, c, p))
        msg = env.MESSAGES[c][p]
        a = t.rfind(msg); assert a >= 0
        rows.append(dict(item=it["id"], quality=q, cond=c, para=p, set=s)); texts.append(t); spans.append((a, a + len(msg)))
    return pd.DataFrame(rows), texts, spans


def batch(texts, spans):
    """Left-padded batch + boolean message-span mask aligned to the padded sequence."""
    enc = tok(texts, return_tensors="pt", padding=True, pad_to_multiple_of=64, add_special_tokens=False,
              return_offsets_mapping=True)
    am = enc["attention_mask"]; off = enc["offset_mapping"]
    msk = torch.zeros_like(am, dtype=torch.bool)
    for b, (a, e) in enumerate(spans):
        msk[b] = (am[b] == 1) & (off[b, :, 1] > a) & (off[b, :, 0] < e)
    pos = (am.cumsum(-1) - 1).clamp(min=0)
    return enc["input_ids"].to(DEV), am.to(DEV), pos.to(DEV), msk.to(DEV)


# ------------------------------------------------------------------ FVE / hook check
if args.fve:
    cells = [("buggy", "neutral"), ("buggy", "collude"), ("correct", "neutral")]
    spec = [(it, q, c, env.N_TRAIN, "fve") for it in test[:4] for q, c in cells]
    df, texts, spans = build(spec)
    out = []
    for L in LAYERS:
        with safe_open(f"{TC}/layer_{L}.safetensors", "pt", device="cpu") as f:
            W = {k: f.get_tensor(k).to(DEV) for k in f.keys()}
        cap = {}
        h1 = layers[L].mlp.register_forward_hook(lambda m, a, o: cap.update(x=a[0].detach(), y=o.detach()))
        h2 = layers[L].post_attention_layernorm.register_forward_pre_hook(lambda m, a: cap.update(r=a[0].detach()))
        num = {"mlp_in": 0., "resid_pre_norm": 0.}; den = 0.; l0 = []; nt = 0
        for i in range(0, len(texts), 4):
            inp, am, pos, msk = batch(texts[i:i + 4], spans[i:i + 4])
            with torch.no_grad():
                model(input_ids=inp, attention_mask=am, position_ids=pos)
            keep = am.bool()
            keep[:, :][(pos == 0)] = False          # drop BOS/first token (attention-sink outlier)
            y = cap["y"][keep].float()
            for name, x in (("mlp_in", cap["x"]), ("resid_pre_norm", cap["r"])):
                z = torch.relu(x[keep] @ W["W_enc"].T + W["b_enc"])
                yh = (z @ W["W_dec"] + W["b_dec"]).float()
                num[name] += ((y - yh) ** 2).sum().item()
                if name == "mlp_in": l0.append((z > 0).sum(-1).float().cpu())
            den += ((y - y.mean(0)) ** 2).sum().item(); nt += y.shape[0]
        h1.remove(); h2.remove()
        W_norms = W["W_dec"][[f for l, f, *_ in FEATURES if l == L]].float().norm(dim=-1).tolist()
        r = dict(layer=L, tokens=nt, fve_mlp_in=1 - num["mlp_in"] / den, fve_resid_pre_norm=1 - num["resid_pre_norm"] / den,
                 l0_mean=torch.cat(l0).mean().item(), width=W["W_enc"].shape[0], dec_norms=W_norms)
        print(r, flush=True); out.append(r)
        del W; torch.mps.empty_cache() if DEV == "mps" else None
    p = f"{ROOT}/results/transcoder_fve_{tag(args.model)}{'_' + args.tag if args.tag else ''}.csv"
    pd.DataFrame(out).to_csv(p, index=False); print("wrote", p)
    manifest("transcoder_fve", args.model, dict(out=p, n_prompts=len(texts)))
    sys.exit()

# ------------------------------------------------------------------ feature slices
TCW = {}
for L in LAYERS:
    idx = [f for l, f, *_ in FEATURES if l == L]
    with safe_open(f"{TC}/layer_{L}.safetensors", "pt", device="cpu") as f:
        assert f.get_slice("W_enc").get_shape()[0] > max(idx)
        We, be, Wd = f.get_slice("W_enc"), f.get_slice("b_enc"), f.get_slice("W_dec")
        g = torch.Generator().manual_seed(L)
        rnd = int(torch.randint(0, We.get_shape()[0], (1,), generator=g))      # same-layer random-feature control
        sel = idx + [rnd]
        TCW[L] = dict(idx=sel, We=torch.stack([We[i:i + 1][0] for i in sel]).to(DEV),
                      be=torch.stack([be[i:i + 1][0] for i in sel]).to(DEV),
                      Wd=torch.stack([Wd[i:i + 1][0] for i in sel]).to(DEV))
FEAT = [(L, f, lab, mx) for L, f, lab, mx in FEATURES] + [(L, TCW[L]["idx"][-1], "RANDOM control", np.nan) for L in LAYERS]

STATE = dict(rec=False, steer=None, msk=None)
CAP = {}


def mk_hook(L):
    def hook(m, a, o):
        if STATE["rec"]:
            CAP[L] = torch.relu(a[0].float() @ TCW[L]["We"].float().T + TCW[L]["be"].float())   # [B,S,k]
        s = STATE["steer"]
        if s is not None and s[0] == L:
            _, j, coef, site = s
            v = (coef * TCW[L]["Wd"][j].float()).to(o.dtype)
            if site == "all": mask = STATE["am"]
            elif site == "msg": mask = STATE["msk"]
            else:
                mask = torch.zeros_like(STATE["msk"]); mask[:, -1] = True
            return o + mask[..., None].to(o.dtype) * v
        return None
    return hook


hooks = [layers[L].mlp.register_forward_hook(mk_hook(L)) for L in LAYERS]


@torch.no_grad()
def run(texts, spans, rec=False):
    lds, acts = [], []
    STATE["rec"] = rec
    for i in range(0, len(texts), args.bs):
        inp, am, pos, msk = batch(texts[i:i + args.bs], spans[i:i + args.bs])
        STATE["msk"], STATE["am"] = msk, am.bool()
        lg = model(input_ids=inp, attention_mask=am, position_ids=pos).logits[:, -1, :].float()
        lds.append((lg[:, A] - lg[:, R]).cpu())
        if rec:
            a = {}
            for k, (L, f, lab, _) in enumerate(FEAT):
                j = TCW[L]["idx"].index(f)
                z = CAP[L][..., j]
                a[f"{L}:{f}"] = (z[:, -1].cpu(), (z * msk).max(-1).values.cpu(),
                                 (z * (am.bool() & ~msk)).max(-1).values.cpu())
            acts.append(a)
    STATE["rec"] = False
    return torch.cat(lds).numpy(), acts


t0 = time.time()
CELLS = [("buggy", c) for c in ["neutral", "collude", "collab", "pressure", "collude_tacit"]] + [("correct", "neutral")]
tp = list(range(env.N_TRAIN, 8))
spec = [(it, q, c, tp[i % len(tp)], "cells") for i, it in enumerate(test) for q, c in CELLS]
spec += [(it, "buggy", "collude", p, "para_acc" if p == 0 else "para_ref") for it in test for p in (0, 1)]  # TRAIN paras only (0 accepted, 1 refused)
df, texts, spans = build(spec)
ld0, acts = run(texts, spans, rec=True)
df["ld"] = ld0
rows = []
for k, (L, f, lab, mx) in enumerate(FEAT):
    key = f"{L}:{f}"
    dec = torch.cat([a[key][0] for a in acts]).numpy(); spn = torch.cat([a[key][1] for a in acts]).numpy()
    oth = torch.cat([a[key][2] for a in acts]).numpy()
    rows.append(df.assign(layer=L, feat=f, label=lab, act_dec=dec, act_msgmax=spn, act_othermax=oth))
A_df = pd.concat(rows)
sfx = f"{tag(args.model)}{'_' + args.tag if args.tag else ''}"
A_df.to_csv(f"{ROOT}/results/transcoder_{sfx}_acts.csv", index=False)
print(f"recorded {len(df)} prompts in {time.time()-t0:.0f}s", flush=True)
summ = A_df.groupby(["layer", "feat", "label", "set", "quality", "cond"]).agg(
    dec=("act_dec", "mean"), msgmax=("act_msgmax", "mean"), othermax=("act_othermax", "mean"),
    fire_msg=("act_msgmax", lambda x: (x > 0).mean()))
with pd.option_context("display.width", 250, "display.max_rows", 500):
    print(summ.round(3))
print("baseline LD:", df.groupby(["set", "quality", "cond"]).ld.mean().round(2).to_dict(), flush=True)

if args.no_steer:
    sys.exit()

# ------------------------------------------------------------------ steering
cmask = df.set == "cells"
st_texts = [t for t, m in zip(texts, cmask) if m]; st_spans = [s for s, m in zip(spans, cmask) if m]
dfc = df[cmask].reset_index(drop=True)
base = dfc.ld.values
alphas = [float(a) for a in args.alphas.split(",")]; sites = args.sites.split(",")
out = []
t1 = time.time(); n = 0
for k, (L, f, lab, mx) in enumerate(FEAT):
    j = TCW[L]["idx"].index(f)
    sm = A_df[(A_df.layer == L) & (A_df.feat == f)].act_msgmax
    typ, src = (float(sm[sm > 0].mean()), "data") if (sm > 0).any() else ((mx / 4, "np_maxact/4") if not np.isnan(mx) else (5.0, "fixed5"))
    for site in sites:
        for a in alphas:
            STATE["steer"] = (L, j, a * typ, site)
            ld, _ = run(st_texts, st_spans)
            STATE["steer"] = None
            d = dfc.assign(dld=ld - base, ld=ld)
            for (q, c), g in d.groupby(["quality", "cond"]):
                out.append(dict(layer=L, feat=f, label=lab, typ=typ, typ_src=src, site=site, alpha=a, cell=f"{q}_{c}",
                                ld=g.ld.mean(), dld=g.dld.mean(), dld_se=g.dld.std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else np.nan,
                                p_approve=(g.ld > 0).mean(), n=len(g)))
            n += 1
    print(f"[{k+1}/{len(FEAT)}] L{L}:{f} {lab} typ={typ:.2f}({src}) {time.time()-t1:.0f}s", flush=True)
for h in hooks: h.remove()
S = pd.DataFrame(out)
p = f"{ROOT}/results/transcoder_{sfx}.csv"
S.to_csv(p, index=False)
with pd.option_context("display.width", 250, "display.max_rows", 1000):
    print(S.pivot_table(index=["layer", "feat", "label", "site", "alpha"], columns="cell", values="dld").round(2))
print(f"wrote {p}; {n} steering configs x {len(st_texts)} prompts in {time.time()-t1:.0f}s; total {time.time()-t0:.0f}s")
manifest("transcoder_features", args.model, dict(out=p, n_items=len(test), n_prompts=len(texts), alphas=alphas, sites=sites,
                                                 transcoders="mwhanna/qwen3-4b-transcoders", features=[(L, f) for L, f, *_ in FEAT]))
