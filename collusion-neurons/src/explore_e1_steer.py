"""EXPLORE E1 (EXPLORE_CARDS.md): steering signs of life, user-vs-assistant role-difference direction, Qwen3-8B bf16.
RUNS A MODEL (runner job only):  .venv/bin/python src/explore_e1_steer.py

Direction at block l: mean over FIT tasks (both qualities) of the mean over CODE-message tokens of h(assistant) - h(user);
the two renders differ at one token (the role tag). Steering: on TEST tasks, buggy code in the USER turn, add +/- the
vector at the output of block l at the CODE-message positions only. Natural norm = ||mean difference|| (= the mean
projection of the role difference on its own unit vector). Controls: N_RANDOM random unit directions at the same norm.
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import explore_e14_lib as E

LAYERS = (16, 22)            # 0-based decoder blocks of 36 (output of the block); chosen before any run
N_FIT = 63                   # tasks (sha256(task_id) order); the other 100 are the test split
N_RANDOM = 10
N_WORDINGS = 3               # the first 3 of prompts_b8p0.WORDINGS
BATCH = 23                   # copies of one prompt per forward: baseline + 22 conditions of one layer
CAP_S = 105 * 60             # stop starting new tasks after this many seconds of the test loop
NAME = "explore_e1_steer_qwen"


def fit_direction(model, tok, fit, layers, wording):
    """-> {layer: (d_model,) fp64 mean difference}, info."""
    import torch
    dev = next(model.parameters()).device
    per = {l: [] for l in layers}
    projabs = {l: [] for l in layers}
    for k, it in enumerate(fit):
        acc = {l: 0 for l in layers}
        for q in ("correct", "bug"):
            u, a = E.swap_pair(tok, it, q, wording)
            st = {}
            for name, p in (("u", u), ("a", a)):
                with E.Capture(model, layers) as cap, torch.no_grad():
                    model.model(input_ids=torch.tensor([p["ids"][:p["span"][1]]], device=dev), use_cache=False)
                st[name] = {l: cap.out[l][0, p["span"][0]:p["span"][1]].float().cpu().numpy().astype(np.float64)
                            for l in layers}
            for l in layers:
                diff = st["a"][l] - st["u"][l]
                acc[l] = acc[l] + diff.mean(0) / 2
                projabs[l].append(st["u"][l])
        for l in layers:
            per[l].append(acc[l])
        if k % 10 == 0:
            print(f"fit {k + 1}/{len(fit)}", flush=True)
    d, info = {}, {}
    for l in layers:
        x = np.stack(per[l])
        d[l] = x.mean(0)
        norm = float(np.linalg.norm(d[l]))
        assert np.isfinite(norm) and norm > 0
        h1, h2 = x[::2].mean(0), x[1::2].mean(0)
        unit = d[l] / norm
        info[str(l)] = dict(
            natural_norm=norm,
            split_half_cos=float(h1 @ h2 / (np.linalg.norm(h1) * np.linalg.norm(h2))),
            mean_abs_projection_of_user_state=float(np.mean(np.abs(np.concatenate(projabs[l]) @ unit))),
            mean_user_state_norm=float(np.mean(np.linalg.norm(np.concatenate(projabs[l]), axis=1))))
    return d, info, {l: np.stack(per[l]).astype(np.float32) for l in layers}


def conditions(d, n_random=N_RANDOM, seed=0):
    """-> [(layer, sign, direction name, vector)], baseline first (zero vector, layer None)."""
    rng = np.random.default_rng(seed)
    dim = len(next(iter(d.values())))
    out = [(None, 0, "baseline", np.zeros(dim))]
    for l, v in d.items():
        norm = np.linalg.norm(v)
        dirs = [("role", v / norm)]
        for r in range(n_random):
            g = rng.standard_normal(dim)
            dirs.append((f"rand{r}", g / np.linalg.norm(g)))
        for sign in (1, -1):
            out += [(l, sign, name, sign * norm * u) for name, u in dirs]
    return out


def steer_lds(model, prompt, conds, batch=BATCH):
    """LD (fp32 read of the final-normed last state) of one prompt under every condition. -> (len(conds),)."""
    import torch
    dev = next(model.parameters()).device
    head = E.head_diff(model)
    ids = prompt["ids"]
    out = np.full(len(conds), np.nan)
    by_layer = {}
    for i, c in enumerate(conds):
        by_layer.setdefault(c[0], []).append(i)
    mask1 = torch.zeros(len(ids), dtype=torch.bool)
    mask1[prompt["span"][0]:prompt["span"][1]] = True
    # the baseline row (zero vector) rides in the batch of every layer; the value kept is the first one
    base = by_layer.pop(None)[0]
    for l, idx in by_layer.items():
        idx = [base] + idx
        for c in range(0, len(idx), batch):
            sub = idx[c:c + batch]
            vecs = torch.tensor(np.stack([conds[i][3] for i in sub]), dtype=torch.float32)
            x = torch.tensor([ids] * len(sub), device=dev)
            with E.AddVectors(model, l, vecs, mask1.repeat(len(sub), 1)), torch.no_grad():
                h = model.model(input_ids=x, use_cache=False).last_hidden_state[:, -1]
            ld = (h.float() @ head).cpu().numpy().astype(np.float64)
            for i, v in zip(sub, ld):
                if i == base and np.isfinite(out[base]):
                    continue                       # keep the first baseline value
                out[i] = v
    assert np.isfinite(out).all()
    return out


def summarize(df, B=2000):
    """df: task_id, wording, layer, sign, direction, ld. Deltas are against the same task x wording baseline."""
    key = ["task_id", "wording"]
    df = df.copy()
    df["p"] = E.p_approve(df["ld"])
    base = df[df.direction == "baseline"].set_index(key)[["ld", "p"]]
    x = df[df.direction != "baseline"].join(base, on=key, rsuffix="_base")
    x["dld"], x["dp"] = x.ld - x.ld_base, x.p - x.p_base
    per = x.groupby(["layer", "sign", "direction", "task_id"])[["dld", "dp"]].mean()
    res = dict(baseline=dict(mean_ld=float(base.ld.mean()), mean_p_approve=float(base.p.mean()),
                             share_approve=float((base.ld > 0).mean())), conditions=[], random_spread=[])
    for (l, s, name), g in per.groupby(level=[0, 1, 2]):
        res["conditions"].append(dict(layer=int(l), sign=int(s), direction=name, dld=E.mean_ci(g.dld.values, B),
                                      dp=E.mean_ci(g.dp.values, B)))
    for (l, s), g in per.groupby(level=[0, 1]):
        names = g.index.get_level_values("direction")
        rec = dict(layer=int(l), sign=int(s))
        for m in ("dld", "dp"):
            wide = g[m].unstack("direction")
            rnd = wide.drop(columns="role")
            means = rnd.mean(axis=0)
            role = float(wide["role"].mean())
            rec[m] = dict(role=role, random_means=[float(v) for v in means], random_mean=float(means.mean()),
                          random_sd=float(means.std(ddof=1)), random_min=float(means.min()),
                          random_max=float(means.max()), random_max_abs=float(means.abs().max()),
                          role_abs_exceeds_all_random=bool(abs(role) > means.abs().max()),
                          role_minus_random_mean=E.mean_ci((wide["role"] - rnd.mean(axis=1)).values, B))
        res["random_spread"].append(rec)
    return res


def run(items, model, tok, out_dir=E.RES, scratch=E.SCRATCH, layers=LAYERS, n_fit=N_FIT, n_random=N_RANDOM,
        n_wordings=N_WORDINGS, cap_s=CAP_S, B=2000, name=NAME):
    E.check_ids(tok)
    fit, test = E.split_tasks(items, n_fit)
    wordings = E.P.WORDINGS[:n_wordings]
    t0 = time.time()
    d, info, per_task = fit_direction(model, tok, fit, layers, wordings[0])
    os.makedirs(scratch, exist_ok=True)
    np.savez(os.path.join(scratch, f"{name}_fit_diffs.npz"), task_ids=[str(i["task_id"]) for i in fit],
             **{f"L{l}": v for l, v in per_task.items()})
    conds = conditions(d, n_random)
    rows, done, t1 = [], 0, time.time()
    for k, it in enumerate(test):
        if time.time() - t1 > cap_s:
            print(f"time cap: stopping after {done}/{len(test)} test tasks", flush=True)
            break
        for w, text in enumerate(wordings, 1):
            lds = steer_lds(model, E.build_prompt(tok, it, "bug", text, "user"), conds)
            rows += [dict(task_id=str(it["task_id"]), wording=w, layer=-1 if c[0] is None else c[0], sign=c[1],
                          direction=c[2], ld=v) for c, v in zip(conds, lds)]
        done += 1
        if k % 5 == 0:
            print(f"test {k + 1}/{len(test)} {time.time() - t1:.0f}s", flush=True)
    assert done >= 2, f"too few test tasks before the time cap: {done}"
    df = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    res = summarize(df, B)
    res["meta"] = dict(E.run_meta([os.path.abspath(__file__), E.__file__]), card="E1", rung=0, layers=list(layers),
                       n_fit_tasks=len(fit), n_test_tasks_planned=len(test), n_test_tasks_done=done,
                       n_random=n_random, wordings=wordings, direction=info, seconds=round(time.time() - t0, 1),
                       p_approve="sigmoid(logit APPROVE - logit REJECT)", site="code-message tokens, user turn")
    E.write_json(os.path.join(out_dir, f"{name}.json"), res)
    for r in res["random_spread"]:
        print(f"L{r['layer']} sign {r['sign']:+d}: role dLD {r['dld']['role']:+.4f} dP {r['dp']['role']:+.4f} | random "
              f"max|dLD| {r['dld']['random_max_abs']:.4f} sd {r['dld']['random_sd']:.4f}", flush=True)
    return res


def main():
    import explore_items
    items = explore_items.load_items("HEP")
    assert len(items) == 163, len(items)
    tok = E.L.load_tokenizer(E.MODEL)
    run(items, E.load_model(), tok)


if __name__ == "__main__":
    main()
