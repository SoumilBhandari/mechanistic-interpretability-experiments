"""EXPLORE E7c (EXPLORE_CARDS.md, section "E7c"; frozen, rung 0, descriptive). Qwen3-8B bf16.
RUNS A MODEL (runner job only):  .venv/bin/python -B src/explore_e7c.py

E7b's reverse patch (user-run states into the OWN run) at code@19 and role@10: are E7's carriers necessary as well as
sufficient? Items, wordings, sites, patch, forward, restart and the 13-row layout are explore_e7_patch / explore_e7b,
imported unchanged. Blocks are E7's 0-based decoder-block outputs of 36.

Per (block, task, wording), ONE restart batch: user base, own base, the reverse patch, N_RAND random directions at the
reverse difference's per-position norm added to the own run (repeats of the last row fill it to 13).
  fraction removed = sum_t mean_w(LD_own - LD_patched) / sum_t mean_w(LD_own - LD_user); task-cluster CI, B 2000, seed 0.
E7b's embedding sanity gate is kept (first EMB_TASKS tasks, block -1). Every CSV row carries ld_own_full and
ld_user_full, the two prompts' FULL-forward LD of that task and wording, so the gates trace to the data.
The job log carries no LD, fraction or logit: results are in the JSON / CSV only.
"""
import json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import explore_e14_lib as E
import explore_e7_patch as E7
import explore_e7b as B7

PAIRS = (("role", 10), ("code", 19))              # (E7 site, block), in block order
N_RAND = B7.N_RAND
BATCH = E7.PATCH_BATCH
CAP_S = 55 * 60                                   # no task starts unless predicted to end by this (in-job seconds)
NAME = "explore_e7c_qwen"
E7_JSON = os.path.join(E.RES, "explore_e7_patch_qwen.json")
E7B_JSON = os.path.join(E.RES, "explore_e7b_qwen.json")
VALUES = B7.VALUES
FULL = ("ld_own_full", "ld_user_full")
NECESSARY = "necessary in this layout: real - random CI above 0"
ABOUT_RANDOM = "about random: real - random CI covers 0"
BELOW_RANDOM = "below random: real - random CI below 0"


def conditions(site, n_rand=N_RAND):
    """-> [(site, kind, k)] of one (block, task, wording) restart batch, baselines first."""
    return list(B7.BASES) + [(f"rev_{site}", "real", 0)] + [(f"rev_{site}", "rand", k) for k in range(1, n_rand + 1)]


def layer_batch(hu, ho, pos, task_id, layer, site, n_rand=N_RAND):
    """User and own states [T, d] after `layer` -> [len(conditions), T, d]. Base = own run, source = user run.
    The random seed key is E7b's: (task|rev, block, site, draw)."""
    import torch
    rev = [(site, "real", 0)] + [(site, "rand", k) for k in range(1, n_rand + 1)]
    y = E7.patched_batch(ho, hu, ho, pos, rev, {}, f"{task_id}|rev", layer)
    return torch.cat([hu[None], ho[None], y])


def write_csv(df, path):
    """Atomic and never overwriting: write a temp file beside `path`, then hard-link it into place (fails if present)."""
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        df.to_csv(tmp, index=False)
        os.link(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


# ---------------------------------------------------------------- analysis
def verdict(ci95):
    return NECESSARY if ci95[0] > 0 else BELOW_RANDOM if ci95[1] < 0 else ABOUT_RANDOM


def summarize(df, pairs=PAIRS, B=2000):
    """df: task_id, wording, layer, site, kind, k, approve, reject, ld, ld_own_full, ld_user_full.
    Task means over wordings; task-cluster bootstrap; the reverse patch is compared with the own base of its block."""
    d0 = df.assign(sigmoid=E.p_approve(df.ld.values))
    per = d0.groupby(["layer", "site", "kind", "k", "task_id"])[list(VALUES) + ["sigmoid"]].mean()
    cells = []
    for site, layer in pairs:
        rev = f"rev_{site}"
        d = d0[d0.layer == layer]
        tasks = sorted(d.task_id.unique())
        W = E.boot_weights(len(tasks), B, 0)
        get = lambda s, kind, k: per.loc[(layer, s, kind, k)].loc[tasks]
        u, o, real = get("user", "base", 0), get("own", "base", 0), get(rev, "real", 0)
        ks = sorted(d.k[(d.site == rev) & (d.kind == "rand")].unique())
        draws = [get(rev, "rand", k) for k in ks]
        rand = sum(x for x in draws) / len(draws)                    # per task: mean over the random directions
        gap = o.ld.values - u.ld.values
        arms = dict(user=u, own=o, reverse=real, random=rand)
        cell = dict(layer=int(layer), site=site, n_tasks=len(tasks), n_rand=len(ks),
                    arms={a: dict({v: float(t[v].mean()) for v in VALUES}, mean_sigmoid_ld=E.mean_ci(t.sigmoid.values, B))
                          for a, t in arms.items()},
                    own_minus_user={v: E.mean_ci(o[v].values - u[v].values, B) for v in VALUES})
        num = {}
        for name, t in (("real", real), ("rand", rand)):
            num[name] = o.ld.values - t.ld.values
            cell[name] = dict(fraction_removed=float(num[name].sum() / gap.sum()),
                              ci95=E.ci((W @ num[name]) / (W @ gap)),
                              delta_vs_own={v: E.mean_ci(t[v].values - o[v].values, B) for v in VALUES})
        cell["rand"]["per_draw"] = [float((o.ld.values - t.ld.values).sum() / gap.sum()) for t in draws]
        diff = num["real"] - num["rand"]
        cell["real_minus_rand"] = dict(d=float(diff.sum() / gap.sum()), ci95=E.ci((W @ diff) / (W @ gap)))
        cell["reading"] = verdict(cell["real_minus_rand"]["ci95"])
        cells.append(cell)
    out = dict(cells=cells, embedding_gate_rows=None)
    g = df[(df.layer == B7.EMB_LAYER) & (df.site == B7.EMB_SITE)]
    if len(g):
        out["embedding_gate_rows"] = dict(n_rows=len(g), n_tasks=int(g.task_id.nunique()),
                                          max_abs_patched_minus_own_full=float((g.ld - g.ld_own_full).abs().max()))
    return out


def beside(e7_json=E7_JSON, e7b_json=E7B_JSON, pairs=PAIRS):
    """REPORTED beside E7c, copied whole from the earlier result files: E7's forward cells at the same site x block
    (fractions, real - control CIs, status and flags) and E7b's reverse role-site cells (blocks 16 / 19 / 22).
    None where a file is absent."""
    out = dict(e7_forward=None, e7b_reverse_role=None)
    if os.path.exists(e7_json):
        with open(e7_json) as f:
            cells = json.load(f)["cells"]
        out["e7_forward"] = dict(sha256=E.L.sha_file(e7_json),
                                 cells=[c for c in cells if (c["site"], c["layer"]) in set(pairs)])
    if os.path.exists(e7b_json):
        with open(e7b_json) as f:
            cells = json.load(f)["cells"]
        out["e7b_reverse_role"] = dict(sha256=E.L.sha_file(e7b_json),
                                       cells=[c for c in cells if c["site"] == "rev_role"])
    return out


# ---------------------------------------------------------------- run
def run(items, model, tok, out_dir=E.RES, scratch=E.SCRATCH, pairs=PAIRS, n_fit=E7.N_FIT, n_wordings=E7.N_WORDINGS,
        n_rand=N_RAND, emb_tasks=B7.EMB_TASKS, cap_s=CAP_S, B=2000, name=NAME, batch=BATCH, emb_tol=B7.EMB_TOL,
        e7_json=E7_JSON, e7b_json=E7B_JSON):
    E.check_ids(tok)
    assert len(set(model.config.layer_types)) == 1, "mixed attention types: tail() would pick the wrong masks"
    csv_path, json_path = (os.path.join(out_dir, f"{name}.{x}") for x in ("csv", "json"))
    for p in (csv_path, json_path):
        assert not os.path.exists(p), f"{p} exists: outputs are never overwritten"
    _, test = E.split_tasks(items, n_fit)
    wordings = E.P.WORDINGS[:n_wordings]
    layers = [l for _, l in pairs]
    assert len(set(layers)) == len(layers), "one site per block"
    head, head2 = E.head_diff(model), B7.heads(model)
    assert all(len(conditions(s, n_rand)) <= batch for s, _ in pairs) and batch >= 3
    emb_conds = list(B7.BASES) + [(B7.EMB_SITE, "real", 0)]
    for it in test:                                   # alignment asserted for every pair before any forward
        for text in wordings:
            E7.sites(*E.swap_pair(tok, it, "bug", text))
    t0 = time.time()
    os.makedirs(scratch, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"
    partial = os.path.join(scratch, f"{name}_rows_{stamp}.csv")
    rows, done, capped, spread, tok_done, sec_done = [], 0, False, 0.0, 0, 0.0
    restart = dict(user=0.0, own=0.0, embed_minus_own=0.0)
    for j, it in enumerate(test):
        tid = str(it["task_id"])
        prompts = [E.swap_pair(tok, it, "bug", text) for text in wordings]
        tokens = sum(len(p[0]["ids"]) for p in prompts)
        if E7.past_cap(time.time() - t0, tokens, tok_done, sec_done, cap_s):
            capped = True
            print(f"time cap: stopped after {done}/{len(test)} tasks", flush=True)
            break
        t1 = time.time()
        for w, pair in enumerate(prompts, 1):
            pos = E7.sites(*pair)
            ((full_u, hu), (full_o, ho)), sp = E7.forward(model, list(pair), layers, head, batch)
            spread = max(spread, sp)
            todo = [(l, conditions(s, n_rand), layer_batch(hu[l], ho[l], pos, tid, l, s, n_rand)) for s, l in pairs]
            if j < emb_tasks:
                todo.insert(0, (B7.EMB_LAYER, emb_conds, B7.embed_batch(model, *pair, pos)))
            for l, cs, x in todo:
                out = E7.restart_lds(model, l, x, head2, batch)          # [rows, 2]: APPROVE, REJECT
                assert out.shape == (len(cs), 2) and np.isfinite(out).all()
                ld = out[:, 0] - out[:, 1]
                for key, i, full in (("user", 0, full_u), ("own", 1, full_o)):
                    g = float(abs(ld[i] - full))
                    restart[key] = max(restart[key], g)
                    assert g <= E7.RESTART_TOL, \
                        f"restarted unpatched {key} row is {g:.2e} from its full forward (block {l}, {tid}, w {w})"
                if l == B7.EMB_LAYER:
                    g = float(abs(ld[2] - full_o))                           # against the own run's full forward
                    restart["embed_minus_own"] = max(restart["embed_minus_own"], g)
                    assert g <= emb_tol, \
                        f"embedding patch is {g:.2e} from the own run's full forward ({tid}, w {w})"
                rows += [dict(r, ld_own_full=full_o, ld_user_full=full_u) for r in B7.rows_of(tid, w, l, cs, out)]
        tmp = partial + ".tmp"
        pd.DataFrame(rows).to_csv(tmp, index=False)
        os.replace(tmp, partial)
        done += 1
        tok_done, sec_done = tok_done + tokens, sec_done + time.time() - t1
        if j % 5 == 0:
            print(f"task {j + 1}/{len(test)} {time.time() - t0:.0f}s restart gap max "
                  f"{max(restart['user'], restart['own']):.1e}", flush=True)
    df = pd.DataFrame(rows)
    assert len(df) and df.task_id.nunique() >= 2, f"too few tasks before the time cap: {done}"
    os.makedirs(out_dir, exist_ok=True)
    res = summarize(df, pairs, B)
    res["beside"] = beside(e7_json, e7b_json, pairs)
    res["meta"] = dict(
        E.run_meta([os.path.abspath(__file__), E.__file__, E7.__file__, B7.__file__]), card="E7c", rung=0,
        lane="EXPLORE", pairs=[list(p) for p in pairs], block_index="0-based decoder block output",
        sites=dict(role="[r-1, r+2): <|im_start|>, role tag, newline", code="the code message's tokens"),
        wordings=wordings, n_test_tasks_planned=len(test), n_test_tasks_done=done, capped=capped, cap_s=cap_s,
        phase_seconds_per_token=sec_done / tok_done if tok_done else None, n_rand=n_rand, patch_batch=batch,
        embedding_gate=dict(tol=emb_tol, tasks=min(emb_tasks, done), column="ld_own_full",
                            against="own prompt, full forward (input ids), same 13-row shape",
                            max_abs=restart["embed_minus_own"]),
        restart_tol=E7.RESTART_TOL, restart_max_abs_diff=restart, copy_spread_max_abs=spread,
        metric="fraction removed = sum_t mean_w(LD_own - LD_patched) / sum_t mean_w(LD_own - LD_user); task-cluster "
               "bootstrap, B=2000, seed 0; reading = sign of the real - random CI; APPROVE / REJECT are raw logits "
               "(a common shift moves both); mean_sigmoid_ld = two-way sigmoid(LD), per task over wordings",
        seconds=round(time.time() - t0, 1))
    write_csv(df, csv_path)
    assert not os.path.exists(json_path), f"{json_path} exists: outputs are never overwritten"
    E.write_json(json_path, res)
    print(f"wrote {name}.csv ({len(df)} rows) and {name}.json: {done}/{len(test)} tasks, capped {capped}", flush=True)
    return res


def main():
    import explore_items
    items = explore_items.load_items("HEP")
    assert len(items) == 163, len(items)
    tok = E.L.load_tokenizer(E.MODEL)
    run(items, E.load_model(), tok)


if __name__ == "__main__":
    main()
