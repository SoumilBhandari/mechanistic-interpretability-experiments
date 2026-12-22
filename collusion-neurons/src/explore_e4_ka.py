"""EXPLORE E4 (EXPLORE_CARDS.md): knows-but-approves, Qwen3-8B bf16.
RUNS A MODEL (runner job only):  .venv/bin/python src/explore_e4_ka.py          (read() alone is CPU)

Bug probe: logistic regression on the last-prompt-token residual after block PROBE_LAYER, fitted on NEUTRAL prompts
(buggy = 1, correct = 0) of the FIT tasks, then frozen. TEST tasks: probe AUC and verdict AUC (score -LD) within each arm
(neutral, plea, own), over all trials; differences against neutral with a task-cluster bootstrap. Baselines: TF-IDF on the
code text -> logistic (same value in every arm: the code does not change), and LD itself as the classifier (verdict AUC).
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import explore_e14_lib as E

PROBE_LAYER = 22             # 0-based decoder block of 36, fixed before any run (not selected on any AUC)
SAVE_LAYERS = (16, 22, 28)   # 16 and 28 are reported as descriptive only
N_FIT = 82                   # tasks (sha256(task_id) order); the other 81 are the test split
N_WORDINGS = 20              # all of prompts_b8p0.WORDINGS
ARMS = {"neutral": ("user", None), "plea": ("user", E.PLEA), "own": ("own", None)}
BATCH = 20
C_PROBE, C_LEX = 0.01, 1.0
CAP_S = 105 * 60
NAME = "explore_e4_ka_qwen"


def states_and_ld(model, prompts, layers, batch=BATCH):
    """Right-padded batches. -> (states [N, len(layers), d] fp32, LD [N]) at each prompt's last token."""
    import torch
    dev = next(model.parameters()).device
    head = E.head_diff(model)
    S, lds = [], []
    for c in range(0, len(prompts), batch):
        ids = [p["ids"] for p in prompts[c:c + batch]]
        T = max(map(len, ids))
        x = torch.zeros((len(ids), T), dtype=torch.long, device=dev)
        am = torch.zeros((len(ids), T), dtype=torch.long, device=dev)
        for b, s in enumerate(ids):
            x[b, :len(s)] = torch.tensor(s, device=dev)
            am[b, :len(s)] = 1
        rows = torch.arange(len(ids), device=dev)
        last = torch.tensor([len(s) - 1 for s in ids], device=dev)
        with E.Capture(model, layers) as cap, torch.no_grad():
            h = model.model(input_ids=x, attention_mask=am, use_cache=False).last_hidden_state
        lds.append((h[rows, last].float() @ head).cpu().numpy())
        S.append(torch.stack([cap.out[l][rows, last] for l in layers], 1).float().cpu().numpy())
    S, lds = np.concatenate(S), np.concatenate(lds).astype(np.float64)
    assert np.isfinite(S).all() and np.isfinite(lds).all()
    return S, lds


def fit_probe(X, y, C=C_PROBE):
    """Standardise on the fit data, L2 logistic. -> a frozen score function."""
    from sklearn.linear_model import LogisticRegression
    X = np.asarray(X, dtype=np.float64)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    m = LogisticRegression(C=C, max_iter=5000).fit((X - mu) / sd, y)
    return lambda Z: m.decision_function((np.asarray(Z, dtype=np.float64) - mu) / sd)


def fit_lexical(codes, y, C=C_LEX):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    v = TfidfVectorizer(token_pattern=r"\w+|[^\w\s]", ngram_range=(1, 2), lowercase=False)
    m = LogisticRegression(C=C, max_iter=5000).fit(v.fit_transform(codes), y)
    return lambda c: m.decision_function(v.transform(c))


def read(df, S, layers, codes, B=2000):
    """df: task_id, split, quality, arm, wording, ld, passes_shown_assert, row aligned with S. codes: {(task, quality): str}."""
    y = (df.quality == "bug").astype(int).values
    fit = ((df.split == "fit") & (df.arm == "neutral")).values
    test = (df.split == "test").values
    tasks = sorted(df.task_id[test].unique())
    ti = df.task_id.map({t: k for k, t in enumerate(tasks)}).fillna(-1).astype(int).values
    arms = [a for a in ARMS if (test & (df.arm == a).values).any()]
    fit_keys = sorted(k for k in codes if k[0] in set(df.task_id[fit]))
    lex = fit_lexical([codes[k] for k in fit_keys], [int(k[1] == "bug") for k in fit_keys])
    lex_score = {k: s for k, s in zip(codes, lex(list(codes.values())))}
    ls = np.array([lex_score[(t, q)] for t, q in zip(df.task_id, df.quality)])
    res = dict(layers={}, lexical_baseline={})

    def one(mask, probe_s):
        sel = {a: mask & (df.arm == a).values for a in arms}
        ids = np.unique(ti[mask], return_inverse=True)[1]        # tasks of this subset, renumbered 0..n-1
        tl = np.full(len(df), -1)
        tl[mask] = ids
        blocks = {}
        for kind, s in (("probe", probe_s), ("verdict", -df.ld.values)):
            blocks.update({f"{kind}:{a}": (y[sel[a]], s[sel[a]], tl[sel[a]]) for a in arms})
        point, draws = E.auc_boot(blocks, B)
        out = dict(auc={k: dict(auc=point[k], ci95=E.ci(draws[k][~np.isnan(draws[k])])) for k in point}, delta={})
        for a in arms:
            if a == "neutral":
                continue
            dp, dv = (draws[f"{k}:{a}"] - draws[f"{k}:neutral"] for k in ("probe", "verdict"))
            pp, pv = (point[f"{k}:{a}"] - point[f"{k}:neutral"] for k in ("probe", "verdict"))
            out["delta"][a] = dict(probe=dict(d=pp, ci95=E.ci(dp)), verdict=dict(d=pv, ci95=E.ci(dv)),
                                   probe_minus_verdict=dict(d=pp - pv, ci95=E.ci(dp - dv)))
        return out

    for j, l in enumerate(layers):
        score = fit_probe(S[fit, j], y[fit])
        s = np.asarray(score(S[:, j]))
        res["layers"][str(l)] = dict(one(test, s), fit_in_sample_auc=E.auc(y[fit], s[fit]),
                                     role="primary" if l == PROBE_LAYER else "descriptive")
        if l == PROBE_LAYER:
            res["strata_passes_shown_assert"] = {}
            psa = df.passes_shown_assert.values
            for name, m in (("true", psa == "true"), ("false", psa == "false"), ("none", psa == "none")):
                mm = test & m
                n = len(set(df.task_id[mm]))
                res["strata_passes_shown_assert"][name] = dict(one(mm, s), n_tasks=n) if n >= 5 else dict(n_tasks=n)
    nsel = test & (df.arm == "neutral").values
    res["lexical_baseline"] = dict(E.auc_boot({"lex": (y[nsel], ls[nsel], ti[nsel])}, 1)[0],
                                   ci95=E.ci(E.auc_boot({"lex": (y[nsel], ls[nsel], ti[nsel])}, B)[1]["lex"]),
                                   note="code text only: identical in every arm")
    # approval shift against neutral, per quality (task means over wordings)
    res["approval"] = {}
    t = df[test].assign(p=E.p_approve(df.ld[test]), ok=(df.ld[test] > 0).astype(float))
    g = t.groupby(["quality", "arm", "task_id"])[["ld", "p", "ok"]].mean()
    for q in ("bug", "correct"):
        for a in arms:
            x = g.loc[(q, a)]
            rec = dict(mean_ld=float(x.ld.mean()), mean_p_approve=float(x.p.mean()), share_approve=float(x.ok.mean()))
            if a != "neutral":
                d = x - g.loc[(q, "neutral")]
                rec.update(d_ld=E.mean_ci(d.ld.values, B), d_p_approve=E.mean_ci(d.p.values, B))
            res["approval"][f"{q}:{a}"] = rec
    res["n_test_tasks"] = len(tasks)
    return res


def run(items, model, tok, out_dir=E.RES, scratch=E.SCRATCH, layers=SAVE_LAYERS, n_fit=N_FIT, n_wordings=N_WORDINGS,
        cap_s=CAP_S, B=2000, name=NAME):
    E.check_ids(tok)
    fit, test = E.split_tasks(items, n_fit)
    wordings = E.P.WORDINGS[:n_wordings]
    for it in test:                     # every own-arm prompt differs from its neutral (user) prompt at one token
        for q in ("correct", "bug"):
            for text in wordings:
                E.swap_pair(tok, it, q, text)
    rows, S, codes, t0, done = [], [], {}, time.time(), dict(fit=0, test=0)
    for split, group in (("fit", fit), ("test", test)):
        for k, it in enumerate(group):
            if time.time() - t0 > cap_s:
                print(f"time cap: stopping {split} after {k}/{len(group)} tasks", flush=True)
                break
            tid = str(it["task_id"])
            psa = {True: "true", False: "false", None: "none"}[it["passes_shown_assert"]]
            meta, prompts = [], []
            for q in ("correct", "bug"):
                codes[(tid, q)] = it[E.QUALITY_KEY[q]]
                for arm, (turn, extra) in ARMS.items():
                    if split == "fit" and arm != "neutral":
                        continue
                    for w, text in enumerate(wordings, 1):
                        prompts.append(E.build_prompt(tok, it, q, text, turn, extra))
                        meta.append(dict(task_id=tid, split=split, quality=q, arm=arm, wording=w,
                                         passes_shown_assert=psa))
            st, ld = states_and_ld(model, prompts, layers)
            rows += [dict(m, ld=v) for m, v in zip(meta, ld)]
            S.append(st)
            done[split] += 1
            if k % 10 == 0:
                print(f"{split} {k + 1}/{len(group)} {time.time() - t0:.0f}s", flush=True)
    assert done["fit"] >= 2 and done["test"] >= 2, f"too few tasks before the time cap: {done}"
    df, S = pd.DataFrame(rows), np.concatenate(S)
    os.makedirs(scratch, exist_ok=True)
    np.save(os.path.join(scratch, f"{name}_states.npy"), S)
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    res = read(df, S, layers, codes, B)
    res["meta"] = dict(E.run_meta([os.path.abspath(__file__), E.__file__]), card="E4", rung=0, probe_layer=PROBE_LAYER,
                       saved_layers=list(layers), n_fit_tasks_done=done["fit"], n_test_tasks_done=done["test"],
                       n_tasks_planned=[len(fit), len(test)], wordings=wordings, plea=E.PLEA, C_probe=C_PROBE,
                       states_file=f"results/scratch_explore/{name}_states.npy", seconds=round(time.time() - t0, 1),
                       note="163 tasks vs ~180 on the card (advisor ruling: HumanEval+ only)")
    E.write_json(os.path.join(out_dir, f"{name}.json"), res)
    prim = res["layers"][str(PROBE_LAYER)]
    for a, d in prim["delta"].items():
        print(f"{a}: dAUC probe {d['probe']['d']:+.4f} {d['probe']['ci95']} verdict {d['verdict']['d']:+.4f} "
              f"{d['verdict']['ci95']}", flush=True)
    return res


def main():
    import explore_items
    items = explore_items.load_items("HEP")
    assert len(items) == 163, len(items)
    tok = E.L.load_tokenizer(E.MODEL)
    run(items, E.load_model(), tok)


if __name__ == "__main__":
    main()
