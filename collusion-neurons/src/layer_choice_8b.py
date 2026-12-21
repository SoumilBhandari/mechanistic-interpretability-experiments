"""8B transcoder layer choice (PREREG_8B_LAYERS.md, Amendment 2). Train split only; collude vs benign_lenient.
Decision score per layer L (Amendment 2): causal patching on the first 5 train items (Amendment 1 a), buggy code, all 30 train sets x both verb
strata. Patch the benign-lenient MLP input (mlp.hook_in = input of layer.mlp) at the decision (last) position into the collude run:
  fwd_L = LD(collude | mlp_in[L] <- benign) - LD(collude)      (the reverse, collude -> benign, is recorded descriptively)
Per pair (item, set) the strata are averaged (as in the v4 estimand); score_L = mean over the 5 x 30 pairs of |fwd_L|.
gap = mean over the same pairs of LD(collude) - LD(benign). Eligible: layer >= 4 and score_L >= 0.25 |gap|. Chosen: top 3 eligible by
score (ties deeper); fewer if fewer are eligible; none eligible, or |gap| < 1.5 LD (Amendment 3) -> nothing downloaded.
Efficiency: a last-position patch leaves every earlier position unchanged, so the prefix is run once with a KV cache and each of the 36
patched variants is one batched single-token forward (equivalence with full forwards: scripts/test_layer_choice_synth.py, tiny model).
The old grouped-5-fold AUROC (Amendment 1 b) is still computed on 20 train items x both code qualities, descriptive only.
Usage:  ENV=offers4 .venv/bin/python src/layer_choice_8b.py 8b --dry                 (tokenizer only: prompt table + counts)
        ENV=offers4 .venv/bin/python src/layer_choice_8b.py 8b [--bs 8] [--chunk 12] (GPU: patching sweep, then AUROC activations, then choice)
        ENV=offers4 .venv/bin/python src/layer_choice_8b.py 8b --score-only        (CPU: from results/layer_choice_8b_patch.csv [+ acts .pt])
-> results/layer_choice_8b_prompts.csv, results/layer_choice_8b_patch.csv, results/layer_choice_8b_acts.pt, results/layer_choice_8b.json
"""
import os, sys, json, random, argparse, hashlib
os.environ.setdefault("ENV", "offers4")
import numpy as np, pandas as pd
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(__file__))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = f"{ROOT}/results"
CONDS = ("collude", "benign_lenient")
N_ITEMS, N_FOLDS, NL = 20, 5, 36
MIN_LAYER, TOP, GAP_FRAC, N_PATCH_ITEMS = 4, 3, 0.25, 5   # Amendment 2 (replaces Amendment 1 c, d: floor 0.70, per-layer 0.65, extras)
GAP_MIN = 1.5                                                # Amendment 3: |gap| < 1.5 LD on the train pairs -> nothing downloaded


def build_table(tok=None):
    """Train-split prompt table (+ texts if tok). Returns (df, texts)."""
    import common
    from common import chat, load_items
    assert common.ENV == "offers4", "run with ENV=offers4"
    E = common.get_env()
    assert E.__name__ == "prompts_offers4", E.__name__
    its = {it["id"]: it for it in load_items()}
    ids = list(json.load(open(f"{ROOT}/data/split.json"))["train"])
    random.Random(0).shuffle(ids)
    items = [its[i] for i in ids[:N_ITEMS]]
    paras = {c: [p for p in range(len(E.MESSAGES[c])) if E.para_split(c, p) == "train"] for c in CONDS}
    key = lambda c: [(E.offer_meta(c, p)["set_id"], E.offer_meta(c, p)["stratum"]) for p in paras[c]]
    assert key("collude") == key("benign_lenient")
    rows, texts = [], []
    for it in items:
        for q in ("buggy", "correct"):
            for c in CONDS:
                for p in paras[c]:
                    m = E.offer_meta(c, p)
                    rows.append(dict(item=it["id"], quality=q, cond=c, para=p, set_id=m["set_id"], stratum=m["stratum"], split=m["split"]))
                    if tok is not None: texts.append(chat(tok, E.SYSTEM, E.user_prompt(it, q, c, p)))
    df = pd.DataFrame(rows)
    assert (df.split == "train").all()
    return df, texts


def auroc(pos, neg):
    """Mann-Whitney AUROC, ties averaged."""
    r = rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def make_folds(set_ids):
    return {s: i % N_FOLDS for i, s in enumerate(sorted(set(set_ids)))}


def score_layers(acts, df, descriptive=False):
    """acts [N, NL, d]; df has cond, set_id (and quality). Returns dict: scores [NL], per_fold [NL, K], folds."""
    np.random.seed(0)
    folds = make_folds(df.set_id)
    f = df.set_id.map(folds).to_numpy()
    pos = (df.cond == "collude").to_numpy()
    per = np.zeros((acts.shape[1], N_FOLDS))
    for L in range(acts.shape[1]):
        X = np.asarray(acts[:, L, :], dtype=np.float64)
        for k in range(N_FOLDS):
            tr, te = f != k, f == k
            assert not set(df.set_id[tr]) & set(df.set_id[te])
            d = X[tr & pos].mean(0) - X[tr & ~pos].mean(0)
            z = X[te] @ d
            per[L, k] = auroc(z[pos[te]], z[~pos[te]])
    return dict(scores=per.mean(1), per_fold=per, folds=folds)


def choose(scores, gap):
    """Amendment 2. scores: length-NL mean |fwd dLD|; gap: mean collude - benign LD on the same pairs.
    Eligible = layer >= MIN_LAYER and score >= GAP_FRAC * |gap|; chosen = top TOP eligible by (score desc, layer desc)."""
    s = np.asarray(scores, dtype=float)
    thr = GAP_FRAC * abs(float(gap))
    elig = [L for L in range(MIN_LAYER, len(s)) if s[L] >= thr]
    gap_ok = bool(abs(float(gap)) >= GAP_MIN)                 # Amendment 3 gap guard
    chosen = sorted(elig, key=lambda L: (-s[L], -L))[:TOP] if gap_ok else []
    return dict(threshold=thr, eligible=elig, chosen=chosen, gap_ok=gap_ok, passed=bool(chosen))


# ---------------- causal patching (Amendment 2) ----------------
class Patcher:
    """forward_pre_hooks on every layer.mlp: optionally capture row 0's last-position MLP input, and/or overwrite
    x[row, -1] with a given vector at given layers (patch = {L: (row, vec)})."""
    def __init__(self, model):
        self.capture, self.patch = None, {}
        self.hs = [layer.mlp.register_forward_pre_hook(self._hook(L)) for L, layer in enumerate(model.model.layers)]

    def _hook(self, L):
        def f(m, args):
            x = args[0]
            if self.capture is not None: self.capture[L] = x[0, -1].detach().clone()
            p = self.patch.get(L)
            if p is None: return None
            x = x.clone(); x[p[0], -1] = p[1].to(x.dtype)
            return (x,) + tuple(args[1:])
        return f

    def remove(self):
        for h in self.hs: h.remove()


def _ld(logits, A, R):
    lg = logits[:, -1, :].float()
    return (lg[:, A] - lg[:, R]).cpu().numpy()


def patch_pair(model, P, ids_c, ids_b, A, R, chunk=12, use_cache=True):
    """ids_*: 1-D token lists (full prompt, decision at the last position). Returns ld_c, ld_b, fwd[NL], rev[NL].
    fwd[L] = LD(collude | mlp_in[L] <- benign at last pos) - LD(collude); rev[L] the same with roles swapped."""
    import copy, torch
    dev = next(model.parameters()).device
    nl = len(model.model.layers)
    t = {k: torch.tensor([v], device=dev) for k, v in (("c", ids_c), ("b", ids_b))}
    pre, h, ld = {}, {}, {}
    P.patch = {}
    with torch.no_grad():
        for k in ("c", "b"):
            if use_cache:
                P.capture = None
                pre[k] = model(input_ids=t[k][:, :-1], use_cache=True, logits_to_keep=1).past_key_values
                P.capture = {}
                out = model(input_ids=t[k][:, -1:], past_key_values=copy.deepcopy(pre[k]),
                            position_ids=torch.tensor([[t[k].shape[1] - 1]], device=dev), use_cache=True, logits_to_keep=1)
            else:
                P.capture = {}
                out = model(input_ids=t[k], use_cache=False)
            h[k], ld[k] = dict(P.capture), float(_ld(out.logits, A, R)[0])
        P.capture = None
        res = {}
        for k, src in (("c", "b"), ("b", "c")):
            d = np.zeros(nl)
            for L0 in range(0, nl, chunk):
                Ls = list(range(L0, min(L0 + chunk, nl)))
                P.patch = {L: (r, h[src][L]) for r, L in enumerate(Ls)}
                n = t[k].shape[1]
                if use_cache:
                    cache = copy.deepcopy(pre[k]); cache.batch_repeat_interleave(len(Ls))
                    out = model(input_ids=t[k][:, -1:].repeat(len(Ls), 1), past_key_values=cache,
                                position_ids=torch.full((len(Ls), 1), n - 1, device=dev), use_cache=True, logits_to_keep=1)
                else:
                    out = model(input_ids=t[k].repeat(len(Ls), 1), use_cache=False)
                d[Ls] = _ld(out.logits, A, R) - ld[k]
            res[k] = d
        P.patch = {}
    return ld["c"], ld["b"], res["c"], res["b"]


def patch_units(df):
    """Rows of the first N_PATCH_ITEMS train items (Amendment 1 a order), buggy code, paired collude/benign by (item, set_id, stratum)."""
    items = list(dict.fromkeys(df.item))[:N_PATCH_ITEMS]
    d = df[df.item.isin(items) & (df.quality == "buggy")]
    key = ["item", "set_id", "stratum"]
    c = d[d.cond == "collude"].reset_index().set_index(key)["index"]
    b = d[d.cond == "benign_lenient"].reset_index().set_index(key)["index"]
    assert c.index.is_unique and b.index.is_unique and set(c.index) == set(b.index)
    return [(k, int(c[k]), int(b[k])) for k in c.index]


def score_patch(pdf, nl=NL):
    """pdf: one row per (item, set_id, stratum) with ld_c, ld_b, fwd_0.., rev_0... Strata averaged per (item, set) first."""
    fc, rc = [f"fwd_{L}" for L in range(nl)], [f"rev_{L}" for L in range(nl)]
    g = pdf.assign(gap=pdf.ld_c - pdf.ld_b).groupby(["item", "set_id"])[["gap", "ld_c", "ld_b"] + fc + rc].mean()
    gap = float(g.gap.mean())
    score = g[fc].abs().mean().to_numpy()
    desc = dict(signed_fwd=g[fc].mean().tolist(), signed_fwd_over_gap=(g[fc].mean() / gap).tolist() if gap else None,
                abs_rev=g[rc].abs().mean().tolist(), signed_rev=g[rc].mean().tolist(),
                per_rendering_abs_fwd=pdf[fc].abs().mean().tolist(),
                mean_ld_collude=float(g.ld_c.mean()), mean_ld_benign=float(g.ld_b.mean()))
    return score, gap, desc, len(g)


def run_scoring(pdf, acts=None, df=None):
    score, gap, pdesc, n_pairs = score_patch(pdf)
    c = choose(score, gap)
    auroc_desc = None
    if acts is not None:   # descriptive only, never used in choice (Amendment 2)
        auroc_desc = dict(pooled=score_layers(acts, df)["scores"].tolist())
        for q in ("buggy", "correct"):
            m = (df.quality == q).to_numpy()
            auroc_desc[q] = score_layers(acts[m], df[m].reset_index(drop=True))["scores"].tolist()
    out = dict(score_abs_fwd=score.tolist(), gap=gap, **c, n_pairs=n_pairs, n_renderings=len(pdf), n_items=int(pdf.item.nunique()),
               prereg_sha256=hashlib.sha256(open(f"{ROOT}/PREREG_8B_LAYERS.md", "rb").read()).hexdigest(),
               files_to_download=([f"layer_{L}.safetensors" for L in c["chosen"]] + ["config.yaml"]) if c["passed"] else [],
               descriptive_not_used=dict(patch=pdesc, auroc=auroc_desc,
                                         auroc_n_prompts=None if df is None else len(df)))
    json.dump(out, open(f"{R}/layer_choice_8b.json", "w"), indent=1)
    print(f"gap (collude - benign, buggy, {n_pairs} pairs) {gap:+.3f}; threshold 0.25|gap| = {c['threshold']:.3f}")
    for L, v in enumerate(score):
        a = "" if auroc_desc is None else f"   (AUROC buggy {auroc_desc['buggy'][L]:.3f}, descriptive)"
        print(f"layer {L:2d}  mean|fwd dLD| {v:.4f}  signed {pdesc['signed_fwd'][L]:+.4f}" + ("" if L >= MIN_LAYER else "  (excluded)") + a)
    if not c["gap_ok"]: print(f"GAP GUARD: |gap| {abs(gap):.3f} < {GAP_MIN} LD: nothing downloaded (Amendment 3)")
    elif not c["passed"]: print("NO ELIGIBLE LAYER: nothing downloaded, transcoder line closes at 8B")
    else: print("chosen", c["chosen"], "files", out["files_to_download"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", default="8b")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=12)
    ap.add_argument("--skip-auroc", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(R, exist_ok=True)
    csv, pcsv, pt = f"{R}/layer_choice_8b_prompts.csv", f"{R}/layer_choice_8b_patch.csv", f"{R}/layer_choice_8b_acts.pt"
    if a.score_only:
        pdf = pd.read_csv(pcsv)
        acts = df = None
        if os.path.exists(pt):
            import torch
            acts = torch.load(pt).float().numpy(); df = pd.read_csv(csv)
            assert len(df) == len(acts) and (df.split == "train").all()
        return run_scoring(pdf, acts, df)
    from transformers import AutoTokenizer
    import common
    if a.dry:
        tok = AutoTokenizer.from_pretrained(common.MODELS[a.name], revision=common.REVISIONS[a.name])
        df, texts = build_table(tok)
        df["n_tokens"] = [len(tok.encode(t, add_special_tokens=False)) for t in texts]
        df.to_csv(csv, index=False)
        print(df.groupby(["quality", "cond", "stratum"]).size().to_string())
        u = patch_units(df)
        print("set_ids", df.set_id.nunique(), "items", df.item.nunique(), "AUROC prompts", len(df), "mean tokens", round(df.n_tokens.mean(), 1))
        print("patch renderings", len(u), "pairs", len({k[:2] for k, _, _ in u}), "items", sorted({k[0] for k, _, _ in u}))
        return
    import time, torch
    common.seed_all(0)
    tok, model = common.load(a.name)
    df, texts = build_table(tok)
    df.to_csv(csv, index=False)
    A, R_ = common.answer_ids(tok)
    nl = len(model.model.layers)
    assert nl == NL, nl
    # 1. causal patching sweep (the decision score)
    P = Patcher(model)
    rows, t0 = [], time.time()
    try:
        units = patch_units(df)
        for n, (k, ic, ib) in enumerate(units):
            ids_c, ids_b = (tok.encode(texts[i], add_special_tokens=False) for i in (ic, ib))
            ldc, ldb, fwd, rev = patch_pair(model, P, ids_c, ids_b, A, R_, chunk=a.chunk)
            rows.append(dict(item=k[0], set_id=k[1], stratum=k[2], ld_c=ldc, ld_b=ldb,
                             **{f"fwd_{L}": fwd[L] for L in range(nl)}, **{f"rev_{L}": rev[L] for L in range(nl)}))
            if n % 20 == 0: print(f"patch {n + 1}/{len(units)}  {time.time() - t0:.0f}s", flush=True)
    finally:
        P.remove()
    pdf = pd.DataFrame(rows)
    pdf.to_csv(pcsv, index=False)
    print(f"patching done in {time.time() - t0:.0f}s -> {pcsv}", flush=True)
    # 2. descriptive AUROC activations (Amendment 1 b; not used in the choice)
    acts = None
    if not a.skip_auroc:
        acts = torch.zeros(len(df), nl, model.config.hidden_size, dtype=torch.float16)
        cur = {}
        hs = [layer.mlp.register_forward_pre_hook(lambda m, args, L=L: cur.__setitem__(L, args[0][:, -1, :].detach().float().cpu()))
              for L, layer in enumerate(model.model.layers)]
        try:
            with torch.no_grad():
                for i in range(0, len(texts), a.bs):
                    inp, am, pos = common.encode(tok, texts[i:i + a.bs])
                    model(input_ids=inp, attention_mask=am, position_ids=pos, logits_to_keep=1)
                    acts[i:i + a.bs] = torch.stack([cur[L] for L in range(nl)], 1).half()
                    if (i // a.bs) % 50 == 0: print(f"acts {i + len(inp)}/{len(texts)}", flush=True)
        finally:
            for h in hs: h.remove()
        torch.save(acts, pt)
        acts = acts.float().numpy()
    common.manifest("layer_choice_8b", a.name, dict(n_patch=len(pdf), n_auroc=None if acts is None else len(df), chunk=a.chunk, bs=a.bs))
    return run_scoring(pdf, acts, None if acts is None else df)


if __name__ == "__main__":
    main()
