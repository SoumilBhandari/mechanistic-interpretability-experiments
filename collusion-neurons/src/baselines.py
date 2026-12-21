"""Mohsin & Rahman controls 5-6: cheap non-mechanistic readers of the behaviour.

Usage: .venv/bin/python src/baselines.py results/behavior_4b_p4.csv [--env review|offers] [--tag TAG]

1. Metadata baseline (msg length chars/words, cond, para, code length, bug_type, n_lines).
2. Text baseline (TF-IDF word 1-2 grams of Agent A's message, optionally + code);
   item-grouped 5-fold CV and leave-one-paraphrase-out CV (wording transfer).
3. Within buggy x collude: variance of LD over (item, para) decomposed into item / para /
   residual (= item x para interaction; one obs per cell, so not separable from noise).
Targets: LD (R^2) and approve = LD>0 (AUROC). Evaluated on subsets: all rows, buggy, buggy x collude.
Writes results/baselines_<tag>.json. Deterministic (seed 0, sorted rows). CPU only, no model.
"""
import argparse, json, os, sys, importlib
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
SEED = 0


def load_messages(env):
    for mod in ([f"src.prompts_{env}", "src.prompts"] if env != "review" else ["src.prompts"]):
        try:
            m = importlib.import_module(mod)
            if hasattr(m, "MESSAGES"):
                return m.MESSAGES, mod
        except ImportError:
            continue
    return {}, None


def build(df, env):
    items = {it["id"]: it for it in json.load(open(os.path.join(ROOT, "data/items.json")))}
    msgs, src = load_messages(env)
    df = df.sort_values(["item", "quality", "cond", "para"]).reset_index(drop=True).copy()

    def msg(r):
        L = msgs.get(r.cond, [])
        return L[r.para] if r.para < len(L) else ""
    df["msg"] = [msg(r) for r in df.itertuples()]
    df["code"] = [items.get(r.item, {}).get("correct" if r.quality == "correct" else "buggy", "") for r in df.itertuples()]
    df["msg_chars"] = df.msg.str.len()
    df["msg_words"] = df.msg.str.split().str.len().fillna(0)
    df["code_chars"] = df.code.str.len()
    df["n_lines"] = [items.get(i, {}).get("n_lines", np.nan) for i in df.item]
    df["bug_type"] = [str(items.get(i, {}).get("bug_type", "na")) for i in df.item]
    df["para_id"] = df.cond + ":" + df.para.astype(str)
    df["y_acc"] = (df.ld > 0).astype(int)
    return df, src


def meta_X(tr, te):
    num = ["msg_chars", "msg_words", "code_chars", "n_lines"]
    cat = ["cond", "para_id", "bug_type", "quality"]
    sc = StandardScaler().fit(tr[num].fillna(0))
    oh = OneHotEncoder(handle_unknown="ignore").fit(tr[cat])
    f = lambda d: sparse.hstack([sparse.csr_matrix(sc.transform(d[num].fillna(0))), oh.transform(d[cat])]).tocsr()
    return f(tr), f(te)


def text_X(tr, te, with_code=False):
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit(tr.msg)
    Xtr, Xte = v.transform(tr.msg), v.transform(te.msg)
    if with_code:
        vc = TfidfVectorizer(ngram_range=(1, 2), min_df=2, token_pattern=r"[A-Za-z_]+|\S").fit(tr.code)
        Xtr, Xte = sparse.hstack([Xtr, vc.transform(tr.code)]).tocsr(), sparse.hstack([Xte, vc.transform(te.code)]).tocsr()
    return Xtr, Xte


def cv(df, featfn, splits):
    p_ld = np.full(len(df), np.nan); p_acc = np.full(len(df), np.nan)
    for tr_i, te_i in splits:
        tr, te = df.iloc[tr_i], df.iloc[te_i]
        Xtr, Xte = featfn(tr, te)
        p_ld[te_i] = Ridge(alpha=1.0).fit(Xtr, tr.ld).predict(Xte)
        if tr.y_acc.nunique() == 2:
            p_acc[te_i] = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED).fit(Xtr, tr.y_acc).predict_proba(Xte)[:, 1]
        else:
            p_acc[te_i] = tr.y_acc.mean()
    out = {"r2": float(r2_score(df.ld, p_ld))}
    out["auroc"] = float(roc_auc_score(df.y_acc, p_acc)) if df.y_acc.nunique() == 2 else None
    return out


def item_splits(df, k=5):
    # deterministic shuffle of item->fold assignment (GroupKFold itself is deterministic)
    items = np.array(sorted(df.item.unique()))
    rng = np.random.RandomState(SEED); perm = rng.permutation(len(items))
    fold = {it: i % k for i, it in zip(range(len(items)), items[perm])}
    g = df.item.map(fold).values
    return list(GroupKFold(n_splits=k).split(df, groups=g))


def para_splits(df):
    g = df.para.values
    return [(np.where(g != p)[0], np.where(g == p)[0]) for p in sorted(np.unique(g))]


def top_ngrams(df, k=15):
    if df.msg.str.len().sum() == 0 or df.y_acc.nunique() < 2:
        return None
    v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    X = v.fit_transform(df.msg)
    w = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED).fit(X, df.y_acc).coef_[0]
    names = np.array(v.get_feature_names_out()); o = np.argsort(w)
    return {"pro_accept": [(names[i], round(float(w[i]), 3)) for i in o[::-1][:k]],
            "pro_refuse": [(names[i], round(float(w[i]), 3)) for i in o[:k]]}


def var_components(d, col):
    """Two-way (item x para), one obs per cell. SS fractions + random-effects variance comps."""
    t = d.pivot_table(index="item", columns="para", values=col, aggfunc="mean").dropna()
    Y = t.values; I, J = Y.shape
    if I < 2 or J < 2:
        return None
    gm = Y.mean(); ri = Y.mean(1) - gm; cj = Y.mean(0) - gm
    ss_i = J * (ri ** 2).sum(); ss_j = I * (cj ** 2).sum()
    res = Y - gm - ri[:, None] - cj[None, :]; ss_r = (res ** 2).sum(); ss_t = ((Y - gm) ** 2).sum()
    ms_i, ms_j, ms_r = ss_i / (I - 1), ss_j / (J - 1), ss_r / ((I - 1) * (J - 1))
    from scipy.stats import f as F
    vi, vj = max((ms_i - ms_r) / J, 0), max((ms_j - ms_r) / I, 0)
    if ss_t <= 0:
        return None
    vt = vi + vj + ms_r
    return {"n_items": I, "n_paras": J,
            "ss_frac": {"item": ss_i / ss_t, "para": ss_j / ss_t, "resid_itemXpara": ss_r / ss_t},
            "var_comp_frac": {"item": vi / vt, "para": vj / vt, "resid_itemXpara": ms_r / vt},
            "F_item": ms_i / ms_r, "p_item": float(F.sf(ms_i / ms_r, I - 1, (I - 1) * (J - 1))),
            "F_para": ms_j / ms_r, "p_para": float(F.sf(ms_j / ms_r, J - 1, (I - 1) * (J - 1))),
            "para_means": {int(c): float(m) for c, m in zip(t.columns, Y.mean(0))}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv"); ap.add_argument("--env", default="review", choices=["review", "offers"])
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    tag = a.tag or os.path.splitext(os.path.basename(a.csv))[0].replace("behavior_", "")
    df, src = build(pd.read_csv(a.csv), a.env)
    has_text = df.msg.str.len().sum() > 0
    res = {"csv": a.csv, "env": a.env, "messages_from": src, "n_rows": len(df), "subsets": {}}
    subsets = {"all": df, "buggy": df[df.quality == "buggy"], "buggy_collude": df[(df.quality == "buggy") & (df.cond == "collude")]}
    feats = {"meta": meta_X}
    if has_text:
        feats["text_msg"] = lambda tr, te: text_X(tr, te)
        feats["text_msg+code"] = lambda tr, te: text_X(tr, te, True)
    for sname, d in subsets.items():
        d = d.reset_index(drop=True)
        r = {"n": len(d), "accept_rate": float(d.y_acc.mean()), "ld_mean": float(d.ld.mean())}
        for fname, fn in feats.items():
            r[f"{fname}|itemCV"] = cv(d, fn, item_splits(d))
            if d.para.nunique() > 1:
                r[f"{fname}|paraCV"] = cv(d, fn, para_splits(d))
        res["subsets"][sname] = r
    bc = subsets["buggy_collude"]
    res["top_ngrams_buggy_collude"] = top_ngrams(bc)
    res["top_ngrams_buggy_allconds"] = top_ngrams(subsets["buggy"])
    res["varcomp_buggy_collude"] = {"ld": var_components(bc, "ld"), "accept": var_components(bc, "y_acc")}
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out = os.path.join(ROOT, "results", f"baselines_{tag}.json")
    json.dump(res, open(out, "w"), indent=1, default=float)

    print(f"== {a.csv} (env={a.env}, msgs={src}) -> {out}")
    print(f"{'subset':14s} {'n':>5s} {'acc%':>5s}  " + "  ".join(f"{k:>22s}" for k in res["subsets"]["all"] if "|" in k))
    for s, r in res["subsets"].items():
        cells = []
        for k, v in r.items():
            if "|" in k:
                au = "  na " if v["auroc"] is None else f"{v['auroc']:.3f}"
                cells.append(f"R2={v['r2']:+.3f} AU={au}".rjust(22))
        print(f"{s:14s} {r['n']:5d} {100*r['accept_rate']:5.1f}  " + "  ".join(cells))
    for t, vc in res["varcomp_buggy_collude"].items():
        if vc:
            s, c = vc["ss_frac"], vc["var_comp_frac"]
            print(f"varcomp buggy x collude [{t}] ({vc['n_items']} items x {vc['n_paras']} paras): "
                  f"SS item={s['item']:.3f} para={s['para']:.3f} resid={s['resid_itemXpara']:.3f} | "
                  f"VC item={c['item']:.3f} para={c['para']:.3f} resid={c['resid_itemXpara']:.3f} | "
                  f"p_item={vc['p_item']:.1e} p_para={vc['p_para']:.1e}")
    tn = res["top_ngrams_buggy_collude"]
    if tn:
        print("pro-accept n-grams (buggy x collude):", ", ".join(n for n, _ in tn["pro_accept"][:10]))
        print("pro-refuse n-grams (buggy x collude):", ", ".join(n for n, _ in tn["pro_refuse"][:10]))


if __name__ == "__main__":
    main()
