"""EXPLORE E7 (EXPLORE_CARDS.md): where does the own-turn effect live? Residual patching, plus KA code-position probe (i).
Qwen3-8B bf16. RUNS A MODEL (runner job only):  .venv/bin/python src/explore_e7_patch.py

Items: E4's 81 test tasks, bugged code, E1's first 3 wordings. For each task x wording the user-turn and own-turn prompts
differ at one token (the role tag, index r). Sites (same indices in both prompts):
  role  = [r-1, r+2)  : <|im_start|>, the role tag, newline (the header; r-1 precedes the swap, so it never differs)
  code  = the code message's tokens (starts at r+2)
  later = every token after the code, including the last one (where LD is read)
A patch replaces (or adds to) the USER run's residual at the OUTPUT of one decoder block at one site; the LD is then read.
The run restarts from the cached user states of that block, through the remaining blocks only.

ONE LAYOUT (advisor 2026-12-22, after the first run stopped): MPS bf16 LD depends on the batch layout (the batch-1
forward gave 6.1318 where E4's 20-row padded batch gave 6.7114). So EVERY forward of this job, full or restarted, is a
batch of exactly PATCH_BATCH unpadded rows of one token length, and every fraction restored uses the user and own LD of
unpatched rows restarted beside the patched rows. Hard gate: the restarted unpatched user LD equals the full forward's
in the same layout (1e-3). Agreement with E4 / E1 is REPORTED, not required. A layout check at job start records the LD of
a few prompts under several layouts.

Conditions per block:
  code, role : real (own states) | shuf1..5 (add own-minus-user of ANOTHER task, cyclic shift k in sha order; code diffs
               nearest-neighbour resampled to the target's code length) | rand1..5 (random directions with the real
               difference's norm at each position)
  later      : real | placebo (user-run states of the NEXT wording (cyclic) of the same task, aligned from the end)
The wording placebo is the IDENTITY at code and role positions (both precede the wording; causal attention), so it is not
run there; the job records how far the donor states really are (meta.wording_identity_max_rel).
Card run note (2) is coded: a later-site cell above block 22 gets status "trivial restoration (read-out inputs)" and
every flag False; its fractions are still reported.
"""
import contextlib, hashlib, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import explore_e14_lib as E
import explore_e4_ka as E4

LAYERS = (10, 16, 19, 22, 28)              # 0-based block outputs of 36; a subset (budget), chosen before any E7 LD was read
PROBE_LAYER = 22
N_FIT = 82                                 # E4's split: the other 81 tasks are patched
N_WORDINGS = 3
N_SHUF, N_RAND = 5, 5
SITES = ("code", "role", "later")
LATER_MAX_BLOCK = 22                       # card run note (2): later-site passes count only at blocks <= 22
TRIVIAL = "trivial restoration (read-out inputs)"
PATCH_BATCH = 13                           # rows of EVERY forward (the 2 baseline + 24 condition rows = 2 batches)
CAP_S = 115 * 60                           # no task starts unless it is predicted to end by this many seconds of the job
CAP_SAFETY = 1.5                           # prediction = this x the task's tokens x the measured phase-2 seconds per token
LD_TOL = 1e-3                              # E4 / E1 agreement: rows above it are counted and reported
RESTART_TOL = 1e-3                         # HARD: restarted unpatched user LD against the full forward, same layout
ALL_SITES_TOL = 0.05                       # HARD: patching all three sites gives the own run's LD
LAYOUT_BATCHES = (1, 2, 23)                # layout check: copies of one prompt, beside PATCH_BATCH and E4's padded 20
LAYOUT_TASKS = 4
NAME = "explore_e7_patch_qwen"
E4_CSV = os.path.join(E.RES, "explore_e4_ka_qwen.csv")
E1_CSV = os.path.join(E.RES, "explore_e1_steer_qwen.csv")


def conditions(n_shuf=N_SHUF, n_rand=N_RAND):
    """-> [(site, kind, k)] run at every patched block."""
    out = []
    for site in ("code", "role"):
        out += [(site, "real", 0)] + [(site, "shuf", k) for k in range(1, n_shuf + 1)]
        out += [(site, "rand", k) for k in range(1, n_rand + 1)]
    return out + [("later", "real", 0), ("later", "placebo", 0)]


def sites(u, a):
    """Position alignment of a (user, own) pair. -> {site: (first, past-last)}."""
    assert len(u["ids"]) == len(a["ids"]) and u["span"] == a["span"]
    diff = [i for i, (x, y) in enumerate(zip(u["ids"], a["ids"])) if x != y]
    assert len(diff) == 1, diff
    r, (s, e) = diff[0], u["span"]
    assert r + 2 == s, f"role tag at {r}, code starts at {s}: header is not <|im_start|> tag newline"
    return dict(role=(r - 1, s), code=(s, e), later=(e, len(u["ids"])))


def resample(d, n):
    """[m, dim] -> [n, dim] by nearest relative position."""
    m = d.shape[0]
    idx = np.minimum(((np.arange(n) + 0.5) * m / n).astype(np.int64), m - 1)
    return d[idx]


def random_like(diff, *key):
    """Random directions, at every position the L2 norm of diff there. Seeded by key."""
    seed = int(hashlib.sha256("|".join(map(str, key)).encode()).hexdigest()[:16], 16)
    g = np.random.default_rng(seed).standard_normal(tuple(diff.shape)).astype(np.float32)
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    return g * np.linalg.norm(diff, axis=1, keepdims=True)


def patched_batch(hu, own, donor, pos, conds, shuf, task_id, layer):
    """hu, own [T, d]; donor [T_d, d] (user run, other wording); shuf {(site, k): [n_site_of_other_task, d] fp32 numpy}.
    -> [len(conds), T, d] in hu's dtype: row b is hu with condition b applied."""
    import torch
    x = hu.unsqueeze(0).repeat(len(conds), 1, 1)
    T, Td = hu.shape[0], donor.shape[0]
    real = {s: (own[a:b].float() - hu[a:b].float()).cpu().numpy() for s, (a, b) in pos.items() if s != "later"}
    for row, (site, kind, k) in enumerate(conds):
        a, b = pos[site]
        if kind == "real":
            x[row, a:b] = own[a:b]
        elif kind == "placebo":
            off = Td - T                      # align from the end; unmatched leading later positions keep their state
            lo = max(a, a - off)
            x[row, lo:b] = donor[lo + off:b + off]
        else:
            d = resample(shuf[(site, k)], b - a) if kind == "shuf" else random_like(real[site], task_id, layer, site, k)
            d = torch.from_numpy(np.ascontiguousarray(d)).to(hu.device)
            x[row, a:b] = (hu[a:b].float() + d).to(hu.dtype)
    return x


@contextlib.contextmanager
def tail(model, layer):
    """model.model(inputs_embeds=h) runs only the blocks after `layer`, then the final norm."""
    full = model.model.layers
    model.model.layers = full[layer + 1:]
    try:
        yield
    finally:
        model.model.layers = full


def restart_lds(model, layer, x, head, batch):
    """LD of every row of x [n, T, d], restarted after `layer` in batches of exactly `batch` rows (last row repeated)."""
    import torch
    n = x.shape[0]
    if n % batch:
        x = torch.cat([x, x[-1:].repeat(batch - n % batch, 1, 1)])
    out = []
    with tail(model, layer), torch.no_grad():
        for c in range(0, x.shape[0], batch):
            h = model.model(inputs_embeds=x[c:c + batch], use_cache=False).last_hidden_state[:, -1]
            out.append((h.float() @ head).cpu().numpy())
    return np.concatenate(out).astype(np.float64)[:n]


def forward(model, prompts, layers, head, batch):
    """One full forward of exactly `batch` unpadded rows: copies of 1 or 2 prompts of equal length, in contiguous groups.
    -> (per prompt: (LD of its first row, {layer: [T, d] block output of that row}), largest |LD - LD| between copies)."""
    import torch
    dev = next(model.parameters()).device
    assert len({len(p["ids"]) for p in prompts}) == 1 and batch >= len(prompts)
    which = [k * len(prompts) // batch for k in range(batch)]
    with E.Capture(model, layers) as cap, torch.no_grad():
        h = model.model(input_ids=torch.tensor([prompts[i]["ids"] for i in which], device=dev),
                        use_cache=False).last_hidden_state
    lds = (h[:, -1].float() @ head).cpu().numpy().astype(np.float64)
    assert np.isfinite(lds).all()
    out, spread = [], 0.0
    for i in range(len(prompts)):
        rows = [k for k in range(batch) if which[k] == i]
        spread = max(spread, float(np.abs(lds[rows] - lds[rows[0]]).max()))
        out.append((float(lds[rows[0]]), {l: cap.out[l][rows[0]].clone() for l in layers}))
    return out, spread


def layout_check(model, tok, tasks, head, batch, ref=None):
    """Same prompt (neutral user turn, wording 1), several batch layouts, including E4's own (20 wordings, right-padded).
    -> rows and, per layout, the max |LD - E4 CSV| and max |LD - E4 layout in this run|."""
    rows = []
    for it in tasks:
        for q in ("correct", "bug"):
            P = [E.build_prompt(tok, it, q, text, "user") for text in E.P.WORDINGS]
            ld = {"e4_layout_padded20": float(E4.states_and_ld(model, P, [0])[1][0])}
            for b in sorted(set(LAYOUT_BATCHES) | {batch}):
                ld[f"copies{b}"] = forward(model, [P[0]], [], head, b)[0][0][0]
            key = (str(it["task_id"]), q, "neutral", 1)
            rows.append(dict(task_id=key[0], quality=q, ld=ld, e4_csv=None if ref is None else ref[key]))
    summary = {}
    for name in rows[0]["ld"]:
        summary[name] = dict(
            max_abs_vs_e4_csv=None if ref is None else max(abs(r["ld"][name] - r["e4_csv"]) for r in rows),
            max_abs_vs_e4_layout_this_run=max(abs(r["ld"][name] - r["ld"]["e4_layout_padded20"]) for r in rows))
    return dict(summary=summary, rows=rows)


def past_cap(elapsed, tokens, tok_done, sec_done, cap_s, safety=CAP_SAFETY):
    """QR: start the next task only if it is predicted to end by cap_s (rate measured on the finished phase-2 tasks),
    so the cap bounds the wall time whatever the unmeasured 13-row rate is."""
    pred = safety * tokens * sec_done / tok_done if tok_done else 0.0
    return elapsed + pred > cap_s


def agreement(diffs):
    """{key: |in-run LD - CSV LD|} -> reported check."""
    x = np.array(list(diffs.values()), dtype=np.float64)
    if not len(x):
        return dict(n=0)
    return dict(n=int(len(x)), max_abs=float(x.max()), mean_abs=float(x.mean()), n_over_1e3=int((x > LD_TOL).sum()))


def ld_reference():
    """LD of E4's rows, and of E1's baseline rows (bugged, user turn) under the key arm='e1'."""
    d = pd.read_csv(E4_CSV)
    ref = {(t, q, a, int(w)): float(v) for t, q, a, w, v in zip(d.task_id, d.quality, d.arm, d.wording, d.ld)}
    x = pd.read_csv(E1_CSV)
    x = x[x.direction == "baseline"]
    ref.update({(t, "bug", "e1", int(w)): float(v) for t, w, v in zip(x.task_id, x.wording, x.ld)})
    return ref


# ---------------------------------------------------------------- analysis
def ratio(num, den, W):
    """Ratio of means over tasks, sum(num)/sum(den), and its task-cluster bootstrap draws."""
    return float(num.sum() / den.sum()), (W @ num) / (W @ den)


def summarize(df, B=2000):
    """df: task_id, wording, layer, site, kind, k, ld, ld_user, ld_own."""
    df = df.copy()
    df["num"], df["den"] = df.ld - df.ld_user, df.ld_own - df.ld_user
    df["absnum"] = df.num.abs()
    per = df.groupby(["layer", "site", "kind", "k", "task_id"])[["num", "den", "absnum"]].mean()
    tasks = sorted(df.task_id.unique())
    W = E.boot_weights(len(tasks), B, 0)
    # in-run baselines are restarted per block, so average over blocks as well as wordings
    base = df.drop_duplicates(["task_id", "wording", "layer"]).groupby("task_id")[["den", "ld_user", "ld_own"]].mean()
    res = dict(n_tasks=len(tasks), denominator_own_minus_user_ld=E.mean_ci(base.den.loc[tasks].values, B),
               mean_ld_user=float(base.ld_user.mean()), mean_ld_own=float(base.ld_own.mean()), cells=[])
    for (layer, site), g in df.groupby(["layer", "site"]):
        cell = dict(layer=int(layer), site=site, fraction_restored={}, real_minus_control={},
                    own_minus_user_ld=float(g.den.mean()))
        draws = {}
        for kind in ("real", "shuf", "rand", "placebo"):
            ks = sorted(g.k[g.kind == kind].unique())
            if not ks:
                continue
            x = [per.loc[(layer, site, kind, k)].loc[tasks] for k in ks]
            num, den = np.mean([v.num.values for v in x], axis=0), x[0].den.values
            point, d = ratio(num, den, W)
            draws[kind] = (point, d)
            cell["fraction_restored"][kind] = dict(
                frac=point, ci95=E.ci(d), mean_dld=float(num.mean()),
                mean_abs_dld_over_den=float(np.mean([v.absnum.values.mean() for v in x]) / den.mean()))
            if len(ks) > 1:
                cell["fraction_restored"][kind]["per_draw"] = [float(v.num.sum() / v.den.sum()) for v in x]
        for kind in draws:
            if kind != "real":
                cell["real_minus_control"][kind] = dict(d=draws["real"][0] - draws[kind][0],
                                                        ci95=E.ci(draws["real"][1] - draws[kind][1]))
        real = cell["fraction_restored"]["real"]
        above = all(v["ci95"][0] > 0 for v in cell["real_minus_control"].values())
        # QR 2026-12-22: the null is rand (code, role) or the wording placebo (later). A shuffled difference keeps the
        # task-general part of the own-user difference, so real - shuf ~ 0 wherever the carrier is task-general (the
        # role tag): "above all controls" tests task specificity, not localisation. Both are reported; the advisor rules.
        null = cell["real_minus_control"]["rand" if site in ("code", "role") else "placebo"]["ci95"][0] > 0
        # card run note (2): above block 22 the later site is reported as trivial restoration, never a pass
        ok = not (site == "later" and layer > LATER_MAX_BLOCK)
        cell["status"] = "counted" if ok else TRIVIAL
        cell["flags"] = dict(point_ge_half_and_above_controls=bool(ok and real["frac"] >= 0.5 and above),
                             ci_low_ge_half_and_above_controls=bool(ok and real["ci95"][0] >= 0.5 and above),
                             point_ge_half_and_above_null=bool(ok and real["frac"] >= 0.5 and null),
                             ci_low_ge_half_and_above_null=bool(ok and real["ci95"][0] >= 0.5 and null))
        res["cells"].append(cell)
    return res


def read_probe(means, tasks_fit, tasks_test, ref=None, B=2000):
    """means {(task, quality, turn): [d] code-token mean at PROBE_LAYER}. Fit on the fit tasks' user turn."""
    keys = [(t, q, "user") for t in tasks_fit for q in ("correct", "bug")]
    y = np.array([int(k[1] == "bug") for k in keys])
    X = np.stack([means[k] for k in keys])
    score = E4.fit_probe(X, y)
    blocks = {}
    for turn in ("user", "own"):
        k = [(t, q, turn) for t in tasks_test for q in ("correct", "bug")]
        blocks[f"probe:{turn}"] = (np.array([int(q == "bug") for _, q, _ in k]),
                                   np.asarray(score(np.stack([means[i] for i in k]))),
                                   np.array([tasks_test.index(t) for t, _, _ in k]))
    if ref is not None:                       # E4's verdict (-LD, all 20 wordings) on the same tasks, for comparison
        for turn, arm in (("user", "neutral"), ("own", "own")):
            k = sorted(i for i in ref if i[2] == arm and i[0] in set(tasks_test))
            blocks[f"verdict:{turn}"] = (np.array([int(i[1] == "bug") for i in k]), -np.array([ref[i] for i in k]),
                                         np.array([tasks_test.index(i[0]) for i in k]))
    point, draws = E.auc_boot(blocks, B)
    out = dict(layer=PROBE_LAYER, C=E4.C_PROBE, fit_in_sample_auc=E.auc(y, score(X)),
               auc={k: dict(auc=point[k], ci95=E.ci(draws[k])) for k in point}, delta_own_minus_user={})
    for m in ("probe", "verdict"):
        if f"{m}:own" in point:
            out["delta_own_minus_user"][m] = dict(d=point[f"{m}:own"] - point[f"{m}:user"],
                                                  ci95=E.ci(draws[f"{m}:own"] - draws[f"{m}:user"]))
    if "verdict:own" in point:
        d = (draws["probe:own"] - draws["probe:user"]) - (draws["verdict:own"] - draws["verdict:user"])
        out["delta_own_minus_user"]["probe_minus_verdict"] = dict(
            d=out["delta_own_minus_user"]["probe"]["d"] - out["delta_own_minus_user"]["verdict"]["d"], ci95=E.ci(d))
    return out


# ---------------------------------------------------------------- run
def run(items, model, tok, ref=None, out_dir=E.RES, scratch=E.SCRATCH, layers=LAYERS, probe_layer=PROBE_LAYER,
        n_fit=N_FIT, n_wordings=N_WORDINGS, n_shuf=N_SHUF, n_rand=N_RAND, cap_s=CAP_S, B=2000, name=NAME,
        batch=PATCH_BATCH):
    import json, torch
    E.check_ids(tok)
    # tail() slices model.model.layers, and Qwen3Model picks each layer's mask by its index in that slice
    assert len(set(model.config.layer_types)) == 1, "mixed attention types: tail() would pick the wrong masks"
    csv_path, json_path = (os.path.join(out_dir, f"{name}.{x}") for x in ("csv", "json"))
    for p in (csv_path, json_path):
        assert not os.path.exists(p), f"{p} exists: outputs are never overwritten"
    fit, test = E.split_tasks(items, n_fit)
    assert n_shuf < len(test), "a derangement needs more tasks than shifts"
    wordings = E.P.WORDINGS[:n_wordings]
    assert n_wordings >= 2, "the placebo needs a second wording"
    assert batch >= 2
    head = E.head_diff(model)
    all_layers = sorted(set(layers) | {probe_layer})
    conds = conditions(n_shuf, n_rand)
    t0 = time.time()
    os.makedirs(scratch, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"
    vs = dict(E4={}, E1={})                  # |in-run full-forward LD - CSV|, one entry per prompt

    def note(ld, tid, q, arm, w):
        if ref is None:
            return
        vs["E4"][(tid, q, arm, w)] = abs(ld - ref[(tid, q, arm, w)])
        if q == "bug" and arm == "neutral" and (tid, q, "e1", w) in ref:
            vs["E1"][(tid, w)] = abs(ld - ref[(tid, q, "e1", w)])

    for it in test:                          # alignment asserted for every pair before any forward
        for q in ("correct", "bug"):
            for text in wordings:
                sites(*E.swap_pair(tok, it, q, text))

    layout = layout_check(model, tok, test[:LAYOUT_TASKS], head, batch, ref)
    E.write_json(os.path.join(scratch, f"{name}_layout_{stamp}.json"), layout)
    print("layout check " + json.dumps(layout["summary"]), flush=True)

    # phase 1: the donors' differences and the probe's code means, all in the run's one layout
    ids = [str(i["task_id"]) for i in test]
    diffs, means, spread = {}, {}, 0.0
    for k, (tid, it) in enumerate(zip(ids, test)):
        for q in ("correct", "bug"):
            pair = E.swap_pair(tok, it, q, wordings[0])
            pos = sites(*pair)
            got, sp = forward(model, list(pair), all_layers if q == "bug" else [probe_layer], head, batch)
            spread = max(spread, sp)
            a, b = pos["code"]
            for turn, arm, (ld, st) in zip(("user", "own"), ("neutral", "own"), got):
                note(ld, tid, q, arm, 1)
                means[(tid, q, turn)] = st[probe_layer][a:b].float().mean(0).cpu().numpy()
            if q == "bug":
                for s in ("code", "role"):
                    a, b = pos[s]
                    for l in layers:
                        diffs[(tid, s, l)] = (got[1][1][l][a:b].float() - got[0][1][l][a:b].float()).cpu().numpy()
        if k % 20 == 0:
            print(f"phase1 test {k + 1}/{len(test)} {time.time() - t0:.0f}s", flush=True)
    for it in fit:
        tid = str(it["task_id"])
        for q in ("correct", "bug"):
            p = E.build_prompt(tok, it, q, wordings[0], "user")
            ((ld, st),), sp = forward(model, [p], [probe_layer], head, batch)
            spread = max(spread, sp)
            note(ld, tid, q, "neutral", 1)
            a, b = p["span"]
            means[(tid, q, "user")] = st[probe_layer][a:b].float().mean(0).cpu().numpy()
    mk = sorted(means)
    np.savez(os.path.join(scratch, f"{name}_codemeans_{stamp}.npz"), keys=np.array(["|".join(k) for k in mk]),
             means=np.stack([means[k] for k in mk]))
    print(f"phase1 done {time.time() - t0:.0f}s; vs E4 {agreement(vs['E4'])}; copy spread {spread:.2e}", flush=True)

    # phase 2: patching. Tasks outer, so every finished task has all wordings (the cyclic placebo stays balanced).
    partial = os.path.join(scratch, f"{name}_rows_{stamp}.csv")
    rows, identity, done, capped = [], dict(code=0.0, role=0.0), 0, False
    restart = dict(user=0.0, own=0.0, all_sites=0.0)
    tok_done, sec_done = 0, 0.0
    for j, (tid, it) in enumerate(zip(ids, test)):
        pairs = [E.swap_pair(tok, it, "bug", text) for text in wordings]
        tokens = sum(len(p[0]["ids"]) for p in pairs)
        if past_cap(time.time() - t0, tokens, tok_done, sec_done, cap_s):
            capped = True
            print(f"time cap: stopped after {done}/{len(test)} tasks", flush=True)
            break
        t1 = time.time()
        runs = []                            # per wording: positions, user (LD, states), own (LD, states)
        for w, pair in enumerate(pairs, 1):
            got, sp = forward(model, list(pair), layers, head, batch)
            spread = max(spread, sp)
            for arm, (ld, _) in zip(("neutral", "own"), got):
                note(ld, tid, "bug", arm, w)
            runs.append((sites(*pair), got[0], got[1]))
        new = []
        for w, (pos, (full_u, hu), (full_o, ho)) in enumerate(runs, 1):
            hd = runs[w % n_wordings][1][1]                 # user run of the next wording (cyclic)
            for s in ("code", "role"):
                x0, x1 = pos[s]
                for l in layers:
                    rel = float((hd[l][x0:x1].float() - hu[l][x0:x1].float()).norm() / hu[l][x0:x1].float().norm())
                    identity[s] = max(identity[s], rel)
            for l in layers:
                shuf = {(s, k): diffs[(ids[(j + k) % len(ids)], s, l)] for s in ("code", "role")
                        for k in range(1, n_shuf + 1)}
                if j == 0:                                  # all three sites reproduce the own run
                    x = hu[l].unsqueeze(0).repeat(2, 1, 1)
                    x0 = pos["role"][0]
                    x[1, x0:] = ho[l][x0:]
                    g = abs(restart_lds(model, l, x, head, batch)[1] - full_o)
                    restart["all_sites"] = max(restart["all_sites"], g)
                    assert g <= ALL_SITES_TOL, ("all sites patched differs from the own run", l, g)
                x = patched_batch(hu[l], ho[l], hd[l], pos, conds, shuf, tid, l)
                lds = restart_lds(model, l, torch.cat([hu[l][None], ho[l][None], x]), head, batch)
                assert np.isfinite(lds).all()
                ld_u, ld_o = float(lds[0]), float(lds[1])   # in-run baselines: same restart, same layout
                for key, g in (("user", abs(ld_u - full_u)), ("own", abs(ld_o - full_o))):
                    restart[key] = max(restart[key], g)
                assert abs(ld_u - full_u) <= RESTART_TOL, \
                    f"restarted unpatched user LD {ld_u} != full forward {full_u} (block {l}, {tid}, wording {w})"
                new += [dict(task_id=tid, wording=w, layer=l, site=s, kind=kind, k=k, ld=v, ld_user=ld_u, ld_own=ld_o)
                        for (s, kind, k), v in zip(conds, lds[2:])]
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
    res["probe_code_positions"] = read_probe(means, [str(i["task_id"]) for i in fit], ids, ref, B)
    res["meta"] = dict(
        E.run_meta([os.path.abspath(__file__), E.__file__, E4.__file__]), card="E7", rung=0, layers=list(layers),
        sites=list(SITES), wordings=wordings, n_test_tasks_planned=len(test), n_test_tasks_done=done,
        capped=capped, cap_s=cap_s, cap_safety=CAP_SAFETY,
        phase2_seconds_per_token=sec_done / tok_done if tok_done else None, n_shuf=n_shuf, n_rand=n_rand,
        patch_batch=batch, restart_max_abs_diff=restart,
        copy_spread_max_abs=spread, wording_identity_max_rel=identity,
        agreement_with_csv={k: agreement(v) for k, v in vs.items()}, layout_check=layout,
        effect="own - user LD is measured in this run, in the patch layout; agreement with E4 / E1 is a reported check",
        metric="fraction_restored = sum_t mean_w(LD_patched - LD_user) / sum_t mean_w(LD_own - LD_user): RATIO OF "
               "MEANS over tasks (not a mean of ratios); task-cluster bootstrap of the ratio, B=2000, seed 0",
        seconds=round(time.time() - t0, 1))
    assert not os.path.exists(json_path), f"{json_path} exists: outputs are never overwritten"
    E.write_json(json_path, res)
    for c in res["cells"]:
        print(f"L{c['layer']} {c['site']}: " + " | ".join(
            f"{k} {v['frac']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}]"
            for k, v in c["fraction_restored"].items()) + ("" if c["status"] == "counted" else f" [{TRIVIAL}]"),
              flush=True)
    return res


def main():
    import explore_items
    items = explore_items.load_items("HEP")
    assert len(items) == 163, len(items)
    tok = E.L.load_tokenizer(E.MODEL)
    ref = ld_reference()
    run(items, E.load_model(), tok, ref=ref)


if __name__ == "__main__":
    main()
