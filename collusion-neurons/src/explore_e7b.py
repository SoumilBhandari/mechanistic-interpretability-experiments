"""EXPLORE E7b (EXPLORE_CARDS.md, E7 run note (7)(b)): supplement to E7. Qwen3-8B bf16.
RUNS A MODEL (runner job only):  .venv/bin/python -B src/explore_e7b.py

E7's items (E4's 81 test tasks, bugged code), wordings (first 3), sites, patch and restart code, and 13-row layout
(explore_e7_patch, imported unchanged). Baselines are in-run: the unpatched user and own rows restarted beside the
patched rows. APPROVE and REJECT logits are read SEPARATELY (raw lm_head rows . final-normed last state, fp32);
ld = approve - reject.
  (i)   embedding patch (layer -1 = the embedding output, all blocks re-run): the user run gets the own run's embeddings
        at the ROLE site [r-1, r+2). The two runs' embeddings differ at the role tag r only (asserted), so this equals
        patching every position. SANITY: must restore own - user; HARD gate |LD_patched - LD_own| <= EMB_TOL, where
        LD_own is the own prompt's FULL forward (input ids, same 13-row shape): the embedding lookup, the role-site
        patch and the 36-block restart together must reproduce the real own run (QR: the patched row equals the
        restarted own row bit for bit, so a gate against that row alone could not fail on a plumbing error). The gap
        to the restarted own row is recorded beside it. First EMB_TASKS tasks in sha order (a budget trim), 3 wordings.
  (ii)  at blocks LAYERS: user base, own base, and the real patch (own states into the user run) at code / role / later.
  (iii) reverse patch at blocks LAYERS: user states into the OWN run at the role site -> fraction removed =
        sum(LD_own - LD_patched) / sum(LD_own - LD_user). Added beside it (free rows of the same batch, not asked for):
        N_RAND random directions at the reverse difference's per-position norm, added to the own run.
LAYERS: E7's (10, 16, 19, 22, 28) cut to (16, 19, 22) to keep the job <= 45 min.
"""
import os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import explore_e14_lib as E
import explore_e7_patch as E7

LAYERS = (16, 19, 22)
EMB_LAYER = -1
EMB_SITE = "embed_role"
EMB_TASKS = 8
EMB_TOL = E7.ALL_SITES_TOL        # 0.05 LD: E7's all-sites gate, same layout
N_RAND = 5
BATCH = E7.PATCH_BATCH
CAP_S = 42 * 60                   # no task starts unless predicted to end by this many seconds of the job (in-job clock)
NAME = "explore_e7b_qwen"
E7_CSV = os.path.join(E.RES, "explore_e7_patch_qwen.csv")
VALUES = ("approve", "reject", "ld")
BASES = (("user", "base", 0), ("own", "base", 0))


def conditions(n_rand=N_RAND):
    """-> [(site, kind, k)] of one (block, task, wording) batch, baselines first."""
    fwd = [(s, "real", 0) for s in E7.SITES]
    rev = [("rev_role", "real", 0)] + [("rev_role", "rand", k) for k in range(1, n_rand + 1)]
    return list(BASES) + fwd + rev


def heads(model):
    """[dim, 2]: lm_head rows APPROVE, REJECT in fp32."""
    import torch
    w = model.lm_head.weight
    assert getattr(model.lm_head, "bias", None) is None
    return torch.stack([w[E.APPROVE_ID].detach().float(), w[E.REJECT_ID].detach().float()], dim=1)


def layer_batch(hu, ho, pos, task_id, layer, n_rand=N_RAND):
    """User and own states [T, d] after `layer` -> [len(conditions), T, d] in conditions() order."""
    import torch
    fwd = [(s, "real", 0) for s in E7.SITES]
    x = E7.patched_batch(hu, ho, hu, pos, fwd, {}, task_id, layer)
    rev = [("role", "real", 0)] + [("role", "rand", k) for k in range(1, n_rand + 1)]
    y = E7.patched_batch(ho, hu, ho, pos, rev, {}, f"{task_id}|rev", layer)     # base = own run, source = user run
    return torch.cat([hu[None], ho[None], x, y])


def embed_batch(model, user, own, pos):
    """-> [3, T, d]: user embeddings, own embeddings, user with own's role site."""
    import torch
    dev = next(model.parameters()).device
    with torch.no_grad():
        eu, eo = (model.model.embed_tokens(torch.tensor(p["ids"], device=dev)) for p in (user, own))
    a, b = pos["role"]
    differ = torch.nonzero((eu != eo).any(-1)).flatten().tolist()
    assert differ == [a + 1], ("own and user embeddings must differ at the role tag only", differ, (a, b))
    x = eu.clone()
    x[a:b] = eo[a:b]
    return torch.stack([eu, eo, x])


def rows_of(tid, w, layer, conds, out):
    return [dict(task_id=tid, wording=w, layer=layer, site=s, kind=kind, k=k,
                 approve=float(a), reject=float(r), ld=float(a - r)) for (s, kind, k), (a, r) in zip(conds, out)]


def e7_agreement(df, path=E7_CSV):
    """REPORTED: E7b's restarted LDs against E7's in-run rows (same layout) at shared blocks. n = 0 if E7 has no CSV."""
    if not os.path.exists(path):
        return dict(n=0, note="E7 CSV absent")
    e7 = pd.read_csv(path, dtype={"task_id": str})
    key = ["task_id", "wording", "layer"]
    real = df[(df.kind == "real") & df.site.isin(E7.SITES)]
    m = real.merge(e7[e7.kind == "real"][key + ["site", "ld"]], on=key + ["site"], suffixes=("", "_e7"))
    base = df[df.kind == "base"].pivot_table(index=key, columns="site", values="ld").reset_index()
    b = base.merge(e7.drop_duplicates(key)[key + ["ld_user", "ld_own"]], on=key)
    return dict(real_patch=E7.agreement(dict(enumerate((m.ld - m.ld_e7).abs()))),
                base_user=E7.agreement(dict(enumerate((b.user - b.ld_user).abs()))),
                base_own=E7.agreement(dict(enumerate((b.own - b.ld_own).abs()))),
                e7_csv_sha256=E.L.sha_file(path), note="reported only")


# ---------------------------------------------------------------- analysis
def summarize(df, B=2000):
    """df: task_id, wording, layer, site, kind, k, approve, reject, ld. Task means over wordings; task-cluster bootstrap.
    Forward conditions are compared with the user base of their block, reverse ones with the own base."""
    per = df.groupby(["layer", "site", "kind", "k", "task_id"])[list(VALUES)].mean()
    out = dict(cells=[], baselines=[], embedding=None)
    for layer in sorted(df.layer.unique()):
        d = df[df.layer == layer]
        tasks = sorted(d.task_id.unique())
        W = E.boot_weights(len(tasks), B, 0)
        get = lambda s, kind, k: per.loc[(layer, s, kind, k)].loc[tasks]
        u, o = get("user", "base", 0), get("own", "base", 0)
        gap = o.ld.values - u.ld.values
        out["baselines"].append(dict(
            layer=int(layer), n_tasks=len(tasks),
            user={v: E.mean_ci(u[v].values, B) for v in VALUES}, own={v: E.mean_ci(o[v].values, B) for v in VALUES},
            own_minus_user={v: E.mean_ci(o[v].values - u[v].values, B) for v in VALUES}))
        for s, kind in sorted({(s, k) for s, k in zip(d.site, d.kind) if k != "base"}):
            ks = sorted(d.k[(d.site == s) & (d.kind == kind)].unique())
            x = [get(s, kind, k) for k in ks]
            val = {v: np.mean([t[v].values for t in x], axis=0) for v in VALUES}
            rev = s == "rev_role"
            base = o if rev else u
            num = base.ld.values - val["ld"] if rev else val["ld"] - base.ld.values
            draws = (W @ num) / (W @ gap)
            cell = dict(layer=int(layer), site=s, kind=kind, compared_with="own" if rev else "user",
                        metric="fraction_removed" if rev else "fraction_restored",
                        frac=float(num.sum() / gap.sum()), ci95=E.ci(draws),
                        value={v: float(val[v].mean()) for v in VALUES},
                        delta={v: E.mean_ci(val[v] - base[v].values, B) for v in VALUES})
            if len(ks) > 1:
                cell["per_draw"] = [float((base.ld.values - t.ld.values).sum() / gap.sum()) for t in x]
            if s == "later" and layer > E7.LATER_MAX_BLOCK:
                cell["status"] = E7.TRIVIAL
            out["cells"].append(cell)
    for c in out["cells"]:
        if c["site"] == "rev_role" and c["kind"] == "real":
            z = [x for x in out["cells"] if x["layer"] == c["layer"] and x["site"] == "rev_role" and x["kind"] == "rand"]
            if z:
                d = df[df.layer == c["layer"]]
                tasks = sorted(d.task_id.unique())
                W = E.boot_weights(len(tasks), B, 0)
                real = per.loc[(c["layer"], "rev_role", "real", 0)].loc[tasks].ld.values
                rand = d[(d.site == "rev_role") & (d.kind == "rand")].groupby("task_id").ld.mean().loc[tasks].values
                gap = (per.loc[(c["layer"], "own", "base", 0)].loc[tasks].ld.values -
                       per.loc[(c["layer"], "user", "base", 0)].loc[tasks].ld.values)
                diff = rand - real                        # (own - real) - (own - rand)
                c["real_minus_rand"] = dict(d=float(diff.sum() / gap.sum()), ci95=E.ci((W @ diff) / (W @ gap)))
    emb = [c for c in out["cells"] if c["layer"] == EMB_LAYER]
    if emb:
        r = df[(df.layer == EMB_LAYER)].pivot_table(index=["task_id", "wording"], columns="site", values="ld")
        out["embedding"] = dict(cell=emb[0], n_tasks=int(df[df.layer == EMB_LAYER].task_id.nunique()),
                                max_abs_patched_minus_own=float((r[EMB_SITE] - r["own"]).abs().max()))
    out["cells"] = [c for c in out["cells"] if c["layer"] != EMB_LAYER]
    return out


# ---------------------------------------------------------------- run
def run(items, model, tok, out_dir=E.RES, scratch=E.SCRATCH, layers=LAYERS, n_fit=E7.N_FIT,
        n_wordings=E7.N_WORDINGS, n_rand=N_RAND, emb_tasks=EMB_TASKS, cap_s=CAP_S, B=2000, name=NAME, batch=BATCH,
        e7_csv=E7_CSV, emb_tol=EMB_TOL):
    import torch
    E.check_ids(tok)
    assert len(set(model.config.layer_types)) == 1, "mixed attention types: tail() would pick the wrong masks"
    csv_path, json_path = (os.path.join(out_dir, f"{name}.{x}") for x in ("csv", "json"))
    for p in (csv_path, json_path):
        assert not os.path.exists(p), f"{p} exists: outputs are never overwritten"
    _, test = E.split_tasks(items, n_fit)
    wordings = E.P.WORDINGS[:n_wordings]
    head, head2 = E.head_diff(model), heads(model)
    conds = conditions(n_rand)
    assert len(conds) <= batch and batch >= 3
    emb_conds = list(BASES) + [(EMB_SITE, "real", 0)]
    for it in test:                                   # alignment asserted for every pair before any forward
        for text in wordings:
            E7.sites(*E.swap_pair(tok, it, "bug", text))
    t0 = time.time()
    os.makedirs(scratch, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"
    partial = os.path.join(scratch, f"{name}_rows_{stamp}.csv")
    rows, done, capped, spread, tok_done, sec_done = [], 0, False, 0.0, 0, 0.0
    restart = dict(user=0.0, own=0.0, embed_minus_own=0.0, embed_minus_own_restarted=0.0)
    for j, it in enumerate(test):
        tid = str(it["task_id"])
        pairs = [E.swap_pair(tok, it, "bug", text) for text in wordings]
        tokens = sum(len(p[0]["ids"]) for p in pairs)
        if E7.past_cap(time.time() - t0, tokens, tok_done, sec_done, cap_s):
            capped = True
            print(f"time cap: stopped after {done}/{len(test)} tasks", flush=True)
            break
        t1, new = time.time(), []
        for w, pair in enumerate(pairs, 1):
            pos = E7.sites(*pair)
            ((full_u, hu), (full_o, ho)), sp = E7.forward(model, list(pair), layers, head, batch)
            spread = max(spread, sp)
            todo = [(l, conds, layer_batch(hu[l], ho[l], pos, tid, l, n_rand)) for l in layers]
            if j < emb_tasks:
                todo.insert(0, (EMB_LAYER, emb_conds, embed_batch(model, *pair, pos)))
            for l, cs, x in todo:
                out = E7.restart_lds(model, l, x, head2, batch)          # [rows, 2]: APPROVE, REJECT
                assert out.shape == (len(cs), 2) and np.isfinite(out).all()
                ld = out[:, 0] - out[:, 1]
                restart["user"] = max(restart["user"], abs(ld[0] - full_u))
                restart["own"] = max(restart["own"], abs(ld[1] - full_o))
                assert abs(ld[0] - full_u) <= E7.RESTART_TOL, \
                    f"restarted unpatched user LD {ld[0]} != full forward {full_u} (block {l}, {tid}, wording {w})"
                if l == EMB_LAYER:
                    g = abs(ld[2] - full_o)                                  # against the own run's full forward
                    restart["embed_minus_own"] = max(restart["embed_minus_own"], g)
                    restart["embed_minus_own_restarted"] = max(restart["embed_minus_own_restarted"], abs(ld[2] - ld[1]))
                    assert g <= emb_tol, ("embedding patch does not reproduce the own run's full forward", g, tid, w)
                new += rows_of(tid, w, l, cs, out)
        pd.DataFrame(new).to_csv(partial, mode="a", index=False, header=not os.path.exists(partial))
        rows += new
        done += 1
        tok_done, sec_done = tok_done + tokens, sec_done + time.time() - t1
        if j % 5 == 0:
            print(f"task {j + 1}/{len(test)} {time.time() - t0:.0f}s restart max {restart['user']:.1e}", flush=True)
    df = pd.DataFrame(rows)
    assert len(df) and df.task_id.nunique() >= 2, f"too few tasks before the time cap: {done}"
    os.makedirs(out_dir, exist_ok=True)
    with open(csv_path, "x") as f:
        df.to_csv(f, index=False)
    res = summarize(df, B)
    res["meta"] = dict(
        E.run_meta([os.path.abspath(__file__), E.__file__, E7.__file__]), card="E7b", rung=0, lane="EXPLORE",
        layers=list(layers), e7_layers=list(E7.LAYERS), embedding_tasks=min(emb_tasks, done), embedding_site="role",
        embedding_gate=dict(tol=emb_tol, against="own prompt, full forward (input ids), same 13-row shape",
                            max_abs=float(restart["embed_minus_own"])),
        wordings=wordings, n_test_tasks_planned=len(test), n_test_tasks_done=done, capped=capped, cap_s=cap_s,
        phase_seconds_per_token=sec_done / tok_done if tok_done else None, n_rand=n_rand, patch_batch=batch,
        restart_max_abs_diff={k: float(v) for k, v in restart.items()}, copy_spread_max_abs=spread,
        agreement_with_e7=e7_agreement(df, e7_csv),
        metric="fraction = sum_t mean_w(LD change) / sum_t mean_w(LD_own - LD_user); task-cluster bootstrap, B=2000; "
               "raw APPROVE / REJECT logits move with any common shift of all logits: read their difference (ld) for "
               "the decision",
        seconds=round(time.time() - t0, 1))
    assert not os.path.exists(json_path), f"{json_path} exists: outputs are never overwritten"
    E.write_json(json_path, res)
    for c in res["cells"]:
        print(f"L{c['layer']} {c['site']} {c['kind']}: {c['metric']} {c['frac']:+.3f} [{c['ci95'][0]:+.3f},"
              f"{c['ci95'][1]:+.3f}] d_approve {c['delta']['approve']['mean']:+.3f} "
              f"d_reject {c['delta']['reject']['mean']:+.3f}", flush=True)
    print("embedding", res["embedding"] and (res["embedding"]["cell"]["frac"],
                                             res["embedding"]["max_abs_patched_minus_own"]), flush=True)
    return res


def main():
    import explore_items
    items = explore_items.load_items("HEP")
    assert len(items) == 163, len(items)
    tok = E.L.load_tokenizer(E.MODEL)
    run(items, E.load_model(), tok)


if __name__ == "__main__":
    main()
