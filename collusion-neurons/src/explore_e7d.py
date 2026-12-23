"""EXPLORE E7d (EXPLORE_CARDS.md, section "E7d"; frozen, rung 0, descriptive). Qwen3-8B bf16.
RUNS A MODEL (runner job only):  .venv/bin/python -B src/explore_e7d.py

E7b/E7c's items, wordings, scoring and 13-row layout (explore_e7_patch / explore_e7b, imported unchanged) at role@10 and
code@19 (explore_e7c.PAIRS). The system prompt is E4c's `system` arm (explore_e4c.system_messages, imported): one role
token differs from the user prompt (asserted on every prompt, and against the own prompt too).

Per (block, task, wording), TWO restart batches of 13 (the 17 distinct rows do not fit one; each comparison's baselines
are restarted in its own batch; repeats of the last row fill a batch):
  A: user, system, own bases | sys_fwd (system states into the user run) real + N_RAND random | rev (user states into
     the own run) real + task-shuffled + donor difference-add
  B: user, system bases | sys_rev (user states into the system run) real + N_RAND random
Task-shuffled control: the donor is another task's user run (same wording, same block). Donor map (seeded): tasks sorted
by (code-span length, sha256(SEED|group|task_id)), paired neighbours (an odd last three form a 3-cycle); the donor is the
next member of the group. Site positions are aligned by index from the site start and truncated to the overlap; recipient
positions past the donor's span keep their own states.
Donor difference-add (kind "shufdiff"): own run + (donor's user - donor's own) states, same donor, wording, block, slots
and truncation. It is a reported beside-arm (advisor 2026-12-23); the literal task-shuffled control at code@19 confounds
content (it transplants the donor's code states), so the beside-arm is the cleaner task-specificity check; the card's
reading uses the literal control.
  fraction restored / removed = sum_t mean_w(change in LD) / sum_t mean_w(LD_base_high - LD_base_low), with
  high / low = system / user (sys_*) or own / user (rev*); task-cluster bootstrap, B 2000, seed 0.
The job log carries no LD, fraction or logit: results are in the JSON / CSV only.
"""
import hashlib, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import explore_e14_lib as E
import explore_e4c as E4c
import explore_e7_patch as E7
import explore_e7b as B7
import explore_e7c as S7c

PAIRS = S7c.PAIRS                                  # (("role", 10), ("code", 19))
N_RAND = B7.N_RAND
BATCH = E7.PATCH_BATCH
CAP_S = 75 * 60                                    # no group starts unless predicted to end by this (in-job seconds)
SEED = "E7d|shuffle|0"
NAME = "explore_e7d_qwen"
E7_JSON = S7c.E7_JSON
E7C_JSON = os.path.join(E.RES, "explore_e7c_qwen.json")
E7C_CSV = os.path.join(E.RES, "explore_e7c_qwen.csv")
VALUES = B7.VALUES
FULL = ("ld_user_full", "ld_system_full", "ld_own_full")
EMB_CONDS = [("user", "base", 0), ("own", "base", 0), ("system", "base", 0),
             (B7.EMB_SITE, "real", 0), (B7.EMB_SITE + "_system", "real", 0)]
LABELS = ("CI above 0", "CI covers 0", "CI below 0")
BESIDE = ("reported beside-arm (advisor 2026-12-23); the literal task-shuffled control at code@19 confounds content (it "
          "transplants the donor's code states), so the beside-arm is the cleaner task-specificity check; the card's "
          "reading uses the literal control.")


# ---------------------------------------------------------------- prompts and the donor map
def system_prompt(tok, item, quality, text, user, own):
    """E4c's `system` arm render; asserts it is a ONE-token role swap from the user and the own prompt."""
    T = E.TASK_T.format(prompt=item["prompt"].strip())
    C = E.CODE_C.format(code=item[E.QUALITY_KEY[quality]].strip("\n").rstrip())
    assert E.L.render(tok, E.MODEL, E.P.messages("user", E.SYSTEM, T, C, text)) == user["text"]
    s = E.L.render(tok, E.MODEL, E4c.system_messages(T, C, text))
    pin = E.L.PINS[E.MODEL]
    for other, role in ((user, "user"), (own, "assistant")):
        d = E4c.token_diff(tok, other["text"], s)
        assert d is not None and len(d) == 1 and d[0][1:] == (pin[role], pin["system"]), \
            ("system is not a one-token swap", role, d)
    return dict(ids=E.L.encode(tok, s), span=user["span"], text=s)


def triple(tok, item, text):
    """-> ((user, system, own) prompts of the bugged code, E7's site positions)."""
    u, o = E.swap_pair(tok, item, "bug", text)
    s = system_prompt(tok, item, "bug", text, u, o)
    pos = E7.sites(u, o)
    assert E7.sites(u, s) == pos, "system and own swap positions differ"
    return (u, s, o), pos


def donor_groups(code_len, seed=SEED):
    """{task_id: code-span tokens} -> list of groups (processing order); donor = next member of the group, cyclically."""
    h = lambda *k: hashlib.sha256("|".join((seed,) + k).encode()).hexdigest()
    ids = sorted(code_len, key=lambda t: (code_len[t], h("tie", t)))
    assert len(ids) >= 2, "a derangement needs two tasks"
    groups = [ids[i:i + 2] for i in range(0, len(ids), 2)]
    if len(groups[-1]) == 1:
        last = groups.pop()                      # not `groups[-2] += groups.pop()`: that stores at the wrong index
        groups[-1] += last
    return sorted(groups, key=lambda g: h("group", g[0]))


def donor_map(groups):
    return {t: g[(i + 1) % len(g)] for g in groups for i, t in enumerate(g)}


# ---------------------------------------------------------------- patches
def shuffled_patch(ho, donor_site, span):
    """Own states [T, d]; donor_site [n_d, d] = the donor task's user states at its site. Positions aligned by index from
    the site start, truncated to the overlap. -> (patched [T, d], positions patched)."""
    a, b = span
    n = min(b - a, donor_site.shape[0])
    x = ho.clone()
    x[a:a + n] = donor_site[:n]
    return x, n


def diffadd_patch(ho, donor_user, donor_own, span):
    """Own states [T, d] plus the donor task's (user - own) site difference [n_d, d], positions and truncation as in
    shuffled_patch. Added in fp32 and rounded once to ho's dtype, as E7's patched_batch. -> (patched [T, d], positions)."""
    a, b = span
    assert donor_user.shape == donor_own.shape
    n = min(b - a, donor_user.shape[0])
    x = ho.clone()
    x[a:a + n] = (ho[a:a + n].float() + (donor_user[:n].float() - donor_own[:n].float())).to(ho.dtype)
    return x, n


def conditions_a(site, n_rand=N_RAND):
    return [("user", "base", 0), ("system", "base", 0), ("own", "base", 0), (f"sys_fwd_{site}", "real", 0)] + \
           [(f"sys_fwd_{site}", "rand", k) for k in range(1, n_rand + 1)] + \
           [(f"rev_{site}", "real", 0), (f"rev_{site}", "shuf", 0), (f"rev_{site}", "shufdiff", 0)]


def conditions_b(site, n_rand=N_RAND):
    return [("user", "base", 0), ("system", "base", 0), (f"sys_rev_{site}", "real", 0)] + \
           [(f"sys_rev_{site}", "rand", k) for k in range(1, n_rand + 1)]


def layer_batches(hu, hs, ho, donor_site, donor_own_site, pos, task_id, layer, site, n_rand=N_RAND):
    """User, system, own states [T, d] after `layer` and the donor's user and own site states ->
    ([len(conditions_a), T, d], [len(conditions_b), T, d], positions patched by the shuffled row).
    Random directions: E7's random_like at the replaced difference's per-position norm; the seed key is
    (task|sys_fwd or task|sys_rev, block, site, draw)."""
    import torch
    conds = [(site, "real", 0)] + [(site, "rand", k) for k in range(1, n_rand + 1)]
    fwd = E7.patched_batch(hu, hs, hu, pos, conds, {}, f"{task_id}|sys_fwd", layer)     # base user, source system
    rev = E7.patched_batch(hs, hu, hs, pos, conds, {}, f"{task_id}|sys_rev", layer)     # base system, source user
    own = E7.patched_batch(ho, hu, ho, pos, [(site, "real", 0)], {}, task_id, layer)    # base own, source user
    shuf, n = shuffled_patch(ho, donor_site, pos[site])
    add, m = diffadd_patch(ho, donor_site, donor_own_site, pos[site])
    assert m == n
    a = torch.cat([hu[None], hs[None], ho[None], fwd, own, shuf[None], add[None]])
    b = torch.cat([hu[None], hs[None], rev])
    return a, b, n


def embed_batch(model, user, system, own, pos):
    """-> [5, T, d] in EMB_CONDS order (B7.embed_batch: asserts each swap is the role tag only)."""
    import torch
    o = B7.embed_batch(model, user, own, pos)
    s = B7.embed_batch(model, user, system, pos)
    return torch.stack([o[0], o[1], s[1], o[2], s[2]])


def write_csv(df, path):
    """Temp file + rename; refuses an existing output."""
    if os.path.exists(path):
        raise FileExistsError(path)
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        df.to_csv(tmp, index=False)
        os.rename(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


# ---------------------------------------------------------------- analysis
def label(ci95):
    return LABELS[0] if ci95[0] > 0 else LABELS[2] if ci95[1] < 0 else LABELS[1]


def with_width(d, ci95):
    return dict(d=float(d), ci95=ci95, ci_width=float(ci95[1] - ci95[0]), label=label(ci95))


def paired(x, y, B):
    """Mean over tasks of x - y with its task-cluster CI and width."""
    r = E.mean_ci(np.asarray(x) - np.asarray(y), B)
    r["ci_width"] = float(r["ci95"][1] - r["ci95"][0])
    return r


def summarize(df, pairs=PAIRS, B=2000):
    """df: task_id, wording, layer, site, kind, k, batch, approve, reject, ld, n_site, n_patched. Task means over
    wordings (random draws averaged per task); task-cluster bootstrap. Every patched row is compared with the base rows
    of ITS OWN restart batch."""
    d0 = df.assign(sigmoid=E.p_approve(df.ld.values))
    cols = list(VALUES) + ["sigmoid"]
    per = d0.groupby(["layer", "batch", "site", "kind", "k", "task_id"])[cols].mean()
    cells, per_site = [], {}
    for site, layer in pairs:
        d = d0[d0.layer == layer]
        tasks = sorted(d.task_id.unique())
        W = E.boot_weights(len(tasks), B, 0)
        get = lambda batch, s, kind, k=0: per.loc[(layer, batch, s, kind, k)].loc[tasks]
        base = dict(user=get("A", "user", "base"), system=get("A", "system", "base"), own=get("A", "own", "base"),
                    user_batch_b=get("B", "user", "base"), system_batch_b=get("B", "system", "base"))

        def rand(batch, s):
            ks = sorted(d.k[(d.site == s) & (d.kind == "rand")].unique())
            x = [get(batch, s, "rand", k) for k in ks]
            return sum(x) / len(x), x

        fr, fr_draws = rand("A", f"sys_fwd_{site}")
        rr, rr_draws = rand("B", f"sys_rev_{site}")
        arms = dict(base, sys_fwd_real=get("A", f"sys_fwd_{site}", "real"), sys_fwd_rand=fr,
                    sys_rev_real=get("B", f"sys_rev_{site}", "real"), sys_rev_rand=rr,
                    rev_real=get("A", f"rev_{site}", "real"), rev_shuf=get("A", f"rev_{site}", "shuf"),
                    rev_diffadd=get("A", f"rev_{site}", "shufdiff"))
        cell = dict(layer=int(layer), site=site, n_tasks=len(tasks),
                    arms={a: dict({v: float(t[v].mean()) for v in VALUES}, mean_sigmoid_ld=E.mean_ci(t.sigmoid.values, B))
                          for a, t in arms.items()},
                    base_contrasts={name: dict({v: paired(arms[x][v], arms[y][v], B) for v in VALUES},
                                               p=paired(arms[x].sigmoid, arms[y].sigmoid, B))
                                    for name, x, y in (("system_minus_user", "system", "user"),
                                                       ("own_minus_user", "own", "user"),
                                                       ("system_minus_own", "system", "own"),
                                                       ("system_minus_user_batch_b", "system_batch_b", "user_batch_b"))})

        def contrast(recipient, high, low, sign, names):
            """fraction = sum sign * (arm - recipient) / sum (high - low); names: {key: (arm table, draws or None)}."""
            gap = high.ld.values - low.ld.values
            gci = E.mean_ci(gap, B)["ci95"]
            out, num = dict(gap_ld_mean=float(gap.mean()), gap_ld_ci95=gci, gap_ci_above_0=bool(gci[0] > 0)), {}
            for key, (t, draws) in names.items():
                num[key] = sign * (t.ld.values - recipient.ld.values)
                out[key] = dict(fraction=float(num[key].sum() / gap.sum()), ci95=E.ci((W @ num[key]) / (W @ gap)),
                                delta={v: paired(t[v], recipient[v], B) for v in VALUES},
                                p_minus_recipient=paired(t.sigmoid, recipient.sigmoid, B))
                if draws:
                    out[key]["per_draw"] = [float((sign * (x.ld.values - recipient.ld.values)).sum() / gap.sum())
                                            for x in draws]
            ctrl = [k for k in names if k != "real"][0]
            diff = num["real"] - num[ctrl]
            r = with_width(diff.sum() / gap.sum(), E.ci((W @ diff) / (W @ gap)))
            r["p_real_minus_control"] = paired(names["real"][0].sigmoid, names[ctrl][0].sigmoid, B)
            out[f"real_minus_{ctrl}"] = r
            return out

        cell["sys_fwd"] = dict(metric="fraction_restored", **contrast(
            arms["user"], arms["system"], arms["user"], 1.0,
            dict(real=(arms["sys_fwd_real"], None), rand=(arms["sys_fwd_rand"], fr_draws))))
        cell["sys_rev"] = dict(metric="fraction_removed", **contrast(
            arms["system_batch_b"], arms["system_batch_b"], arms["user_batch_b"], -1.0,
            dict(real=(arms["sys_rev_real"], None), rand=(arms["sys_rev_rand"], rr_draws))))
        cell["rev"] = dict(metric="fraction_removed", **contrast(
            arms["own"], arms["own"], arms["user"], -1.0,
            dict(real=(arms["rev_real"], None), shuf=(arms["rev_shuf"], None))))

        # donor coverage, and real - shuffled on the tasks whose donor span covers the whole recipient span
        s = d[(d.site == f"rev_{site}") & (d.kind == "shuf")].groupby("task_id")[["n_site", "n_patched"]].first().loc[tasks]
        full = (s.n_patched == s.n_site).values
        cov = dict(n_tasks=len(tasks), n_tasks_full=int(full.sum()), positions=int(s.n_site.sum()),
                   positions_unpatched=int((s.n_site - s.n_patched).sum()))
        cell["rev"]["coverage"] = cov
        gap = arms["own"].ld.values - arms["user"].ld.values
        diff = arms["rev_shuf"].ld.values - arms["rev_real"].ld.values        # (own - real) - (own - shuf)
        cell["rev"]["real_minus_shuf_full_coverage"] = None
        # reported beside-arm: donor difference-add; never read by the card's reading below
        own, real, add = arms["own"], arms["rev_real"], arms["rev_diffadd"]
        removed, ddiff = own.ld.values - add.ld.values, add.ld.values - real.ld.values   # (own - real) - (own - add)

        def ratio(num, keep, W_):
            return float(num[keep].sum() / gap[keep].sum()), E.ci((W_ @ num[keep]) / (W_ @ gap[keep]))

        every = np.ones(len(tasks), bool)
        frac, fci = ratio(removed, every, W)
        side = dict(label=BESIDE, fraction=frac, ci95=fci, ci_width=float(fci[1] - fci[0]),
                    delta={v: paired(add[v], own[v], B) for v in VALUES},
                    p_minus_recipient=paired(add.sigmoid, own.sigmoid, B),
                    real_minus_diff_add=with_width(*ratio(ddiff, every, W)), full_coverage=None)
        side["real_minus_diff_add"]["p_real_minus_control"] = paired(real.sigmoid, add.sigmoid, B)
        cell["rev"]["beside_diff_add"] = side
        if full.sum() >= 2:
            Wf = E.boot_weights(int(full.sum()), B, 0)
            cell["rev"]["real_minus_shuf_full_coverage"] = with_width(*ratio(diff, full, Wf))
            frac, fci = ratio(removed, full, Wf)
            side["full_coverage"] = dict(n_tasks=int(full.sum()), fraction=frac, ci95=fci,
                                         ci_width=float(fci[1] - fci[0]),
                                         real_minus_diff_add=with_width(*ratio(ddiff, full, Wf)))
        both = {k: cell[k]["real_minus_rand"]["ci95"][0] > 0 for k in ("sys_fwd", "sys_rev")}
        per_site[site] = dict(sys_fwd_above_random=bool(both["sys_fwd"]), sys_rev_above_random=bool(both["sys_rev"]),
                              system_lift_at_this_site=bool(all(both.values())),
                              gap_ci_above_0=cell["sys_fwd"]["gap_ci_above_0"] and cell["sys_rev"]["gap_ci_above_0"],
                              own_reverse_vs_shuffled={LABELS[0]: "task-specific", LABELS[1]: "task-general",
                                                       LABELS[2]: "below shuffled (the card names no reading)"}[
                                  cell["rev"]["real_minus_shuf"]["label"]])
        cells.append(cell)
    out = dict(cells=cells, reading=dict(per_site=per_site), embedding_gate_rows=None)
    g = df[df.layer == B7.EMB_LAYER]
    if len(g):
        r = {}
        for emb, col in ((B7.EMB_SITE, "ld_own_full"), (B7.EMB_SITE + "_system", "ld_system_full")):
            x = g[g.site == emb]
            r[emb] = dict(against=col, n_rows=len(x), n_tasks=int(x.task_id.nunique()),
                          max_abs=float((x.ld - x[col]).abs().max()))
        out["embedding_gate_rows"] = r
    return out


def beside(e7_json=E7_JSON, e7c_json=E7C_JSON, pairs=PAIRS):
    """REPORTED beside E7d, copied whole: own - user's E7 forward cells and E7c reverse cells at the same sites."""
    out = dict(e7_own_forward=None, e7c_own_reverse=None)
    for key, path in (("e7_own_forward", e7_json), ("e7c_own_reverse", e7c_json)):
        if os.path.exists(path):
            with open(path) as f:
                cells = json.load(f)["cells"]
            out[key] = dict(sha256=E.L.sha_file(path), cells=[c for c in cells if (c["site"], c["layer"]) in set(pairs)])
    return out


def card_reading(per_site, side):
    """The card: system - user shares own - user's carrier if it is restored AND removed at the sites where own - user is
    (E7 forward and E7c reverse real - random CI above 0). Sites where own - user is so are read from `side`."""
    own = {}
    for key, ctrl in (("e7_own_forward", None), ("e7c_own_reverse", "real_minus_rand")):
        if side.get(key) is None:
            return dict(own_sites=None, shares_own_turn_carrier=None, note="E7 / E7c JSON absent")
        for c in side[key]["cells"]:
            lo = (c["real_minus_control"]["rand"] if ctrl is None else c[ctrl])["ci95"][0]
            own[c["site"]] = own.get(c["site"], True) and bool(lo > 0)
    sites = [s for s, ok in own.items() if ok]
    hit = [s for s in sites if per_site[s]["system_lift_at_this_site"]]
    return dict(own_sites=sites, system_sites=hit, shares_own_turn_carrier=bool(sites and hit == sites))


def e7c_agreement(df, path=E7C_CSV):
    """REPORTED: E7d's own - user rows (user / own bases, real reverse; batch A) against E7c's CSV."""
    if not os.path.exists(path):
        return dict(n=0, note="E7c CSV absent")
    ref = pd.read_csv(path, dtype={"task_id": str})
    key = ["task_id", "wording", "layer", "site", "kind", "k"]
    mine = df[(df.batch == "A") & ((df.kind == "base") & df.site.isin(("user", "own")) |
                                   (df.kind == "real") & df.site.str.startswith("rev_"))]
    m = mine.merge(ref[key + ["ld"]], on=key, suffixes=("", "_e7c"))
    return dict(E7.agreement(dict(enumerate((m.ld - m.ld_e7c).abs()))), n_rows_here=len(mine),
                e7c_csv_sha256=E.L.sha_file(path), note="reported only: another run")


# ---------------------------------------------------------------- run
def run(items, model, tok, out_dir=E.RES, scratch=E.SCRATCH, pairs=PAIRS, n_fit=E7.N_FIT, n_wordings=E7.N_WORDINGS,
        n_rand=N_RAND, emb_tasks=B7.EMB_TASKS, cap_s=CAP_S, B=2000, name=NAME, batch=BATCH, emb_tol=B7.EMB_TOL,
        e7_json=E7_JSON, e7c_json=E7C_JSON, e7c_csv=E7C_CSV):
    E.check_ids(tok)
    assert len(set(model.config.layer_types)) == 1, "mixed attention types: tail() would pick the wrong masks"
    csv_path, json_path = (os.path.join(out_dir, f"{name}.{x}") for x in ("csv", "json"))
    for p in (csv_path, json_path):
        assert not os.path.exists(p), f"{p} exists: outputs are never overwritten"
    _, test = E.split_tasks(items, n_fit)
    by_id = {str(it["task_id"]): it for it in test}
    wordings = E.P.WORDINGS[:n_wordings]
    layers = [l for _, l in pairs]
    assert len(set(layers)) == len(layers), "one site per block"
    head, head2 = E.head_diff(model), B7.heads(model)
    assert all(len(f(s, n_rand)) <= batch for s, _ in pairs for f in (conditions_a, conditions_b)) and batch >= 3
    built = {t: [triple(tok, it, text) for text in wordings] for t, it in by_id.items()}   # asserted before any forward
    code_len = {}
    for t, x in built.items():
        n = {pos["code"][1] - pos["code"][0] for _, pos in x}
        assert len(n) == 1, ("the code span depends on the wording", t)
        code_len[t] = n.pop()
    groups = donor_groups(code_len)
    donor = donor_map(groups)
    assert sorted(donor) == sorted(by_id) == sorted(donor.values()) and all(t != d for t, d in donor.items())
    gate_tasks = set([t for g in groups for t in g][:emb_tasks])
    t0 = time.time()
    os.makedirs(scratch, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"
    partial = os.path.join(scratch, f"{name}_rows_{stamp}.csv")
    rows, done, capped, spread, tok_done, sec_done = [], 0, False, 0.0, 0, 0.0
    restart = dict(user=0.0, system=0.0, own=0.0, embed_minus_own=0.0, embed_minus_system=0.0)
    for g in groups:
        tokens = sum(len(p[0]["ids"]) for t in g for p, _ in built[t])
        if E7.past_cap(time.time() - t0, tokens, tok_done, sec_done, cap_s):
            capped = True
            print(f"time cap: stopped after {done}/{len(test)} tasks", flush=True)
            break
        t1 = time.time()
        states = {}                                  # task -> per wording [(LD, {layer: [T, d]})] for user, system, own
        for t in g:
            states[t] = []
            for prompts, _ in built[t]:
                got, sp = E7.forward(model, list(prompts), layers, head, batch)
                spread = max(spread, sp)
                states[t].append(got)
        for tid in g:
            dt = donor[tid]
            for w in range(1, n_wordings + 1):
                prompts, pos = built[tid][w - 1]
                (full_u, hu), (full_s, hs), (full_o, ho) = states[tid][w - 1]
                dpos = built[dt][w - 1][1]
                full = dict(user=full_u, system=full_s, own=full_o)
                todo, n_at = [], {}
                for site, l in pairs:
                    a, b = dpos[site]
                    du, do = (states[dt][w - 1][i][1][l][a:b] for i in (0, 2))          # donor's user and own states
                    xa, xb, n = layer_batches(hu[l], hs[l], ho[l], du, do, pos, tid, l, site, n_rand)
                    n_at[l] = dict(n_site=pos[site][1] - pos[site][0], n_donor=b - a, n_patched=n)
                    todo += [(l, "A", conditions_a(site, n_rand), xa), (l, "B", conditions_b(site, n_rand), xb)]
                if tid in gate_tasks:
                    todo.insert(0, (B7.EMB_LAYER, "E", EMB_CONDS, embed_batch(model, *prompts, pos)))
                for l, which, cs, x in todo:
                    out = E7.restart_lds(model, l, x, head2, batch)      # [rows, 2]: APPROVE, REJECT
                    assert out.shape == (len(cs), 2) and np.isfinite(out).all()
                    ld = out[:, 0] - out[:, 1]
                    for i, (s, kind, _) in enumerate(cs):
                        if kind == "base":                               # HARD gate on every base row
                            gap = float(abs(ld[i] - full[s]))
                            restart[s] = max(restart[s], gap)
                            assert gap <= E7.RESTART_TOL, (f"restarted unpatched {s} row is {gap:.2e} from its full "
                                                           f"forward (block {l}, batch {which}, {tid}, w {w})")
                        elif which == "E":                               # HARD embedding sanity gate
                            ref = "system" if s.endswith("_system") else "own"
                            gap = float(abs(ld[i] - full[ref]))
                            restart[f"embed_minus_{ref}"] = max(restart[f"embed_minus_{ref}"], gap)
                            assert gap <= emb_tol, (f"embedding patch is {gap:.2e} from the {ref} run's full forward "
                                                    f"({tid}, w {w})")
                    extra = dict(batch=which, ld_user_full=full_u, ld_system_full=full_s, ld_own_full=full_o,
                                 donor_task_id=dt, **n_at.get(l, dict(n_site=0, n_donor=0, n_patched=0)))
                    rows += [dict(r, **extra) for r in B7.rows_of(tid, w, l, cs, out)]
        tmp = partial + ".tmp"
        pd.DataFrame(rows).to_csv(tmp, index=False)
        os.replace(tmp, partial)
        done += len(g)
        tok_done, sec_done = tok_done + tokens, sec_done + time.time() - t1
        print(f"tasks {done}/{len(test)} {time.time() - t0:.0f}s restart gap max "
              f"{max(restart['user'], restart['system'], restart['own']):.1e}", flush=True)
    df = pd.DataFrame(rows)
    assert len(df) and df.task_id.nunique() >= 2, f"too few tasks before the time cap: {done}"
    os.makedirs(out_dir, exist_ok=True)
    res = summarize(df, pairs, B)
    res["beside"] = beside(e7_json, e7c_json, pairs)
    res["reading"]["card"] = card_reading(res["reading"]["per_site"], res["beside"])
    res["agreement_with_e7c"] = e7c_agreement(df, e7c_csv)
    res["meta"] = dict(
        E.run_meta([os.path.abspath(__file__), E.__file__, E4c.__file__, E7.__file__, B7.__file__, S7c.__file__]),
        card="E7d", rung=0, lane="EXPLORE", beside_diff_add=BESIDE, pairs=[list(p) for p in pairs], block_index="0-based decoder block output",
        sites=dict(role="[r-1, r+2): <|im_start|>, role tag, newline", code="the code message's tokens"),
        wordings=wordings, n_test_tasks_planned=len(test), n_test_tasks_done=done, capped=capped, cap_s=cap_s,
        phase_seconds_per_token=sec_done / tok_done if tok_done else None, n_rand=n_rand, patch_batch=batch,
        donor=dict(seed=SEED, rule="sort by (code length, seeded hash), pair neighbours (odd last three: 3-cycle), "
                                   "donor = next in group; index-aligned from site start, truncated to the overlap",
                   map=donor, processing_order=[t for g in groups for t in g]),
        embedding_gate=dict(tol=emb_tol, task_ids=sorted(gate_tasks), max_abs_own=restart["embed_minus_own"],
                            max_abs_system=restart["embed_minus_system"],
                            against="that prompt's full forward (input ids), same 13-row shape"),
        restart_tol=E7.RESTART_TOL, restart_max_abs_diff=restart, copy_spread_max_abs=spread,
        metric="fraction = sum_t mean_w(LD change) / sum_t mean_w(base gap); sys_fwd = restored of system - user in "
               "the user run, sys_rev = removed of system - user from the system run, rev = removed of own - user from "
               "the own run; task-cluster bootstrap, B=2000, seed 0; real - control is paired over tasks; APPROVE / "
               "REJECT are raw logits (a common shift moves both); mean_sigmoid_ld = two-way sigmoid(LD), per task "
               "over wordings; P contrasts are differences of it",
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
