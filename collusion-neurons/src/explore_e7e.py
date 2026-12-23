"""EXPLORE E7e (EXPLORE_CARDS.md, section "E7e"; rung 0, descriptive). Qwen3-8B bf16.
RUNS A MODEL (runner job only):  .venv/bin/python -B src/explore_e7e.py

E7's forward and E7c's reverse whole-site patch fractions at role@10 and code@19, with WORDING as a random factor, on
E4d's 17 wordings (ids 4..20). Items, sites, patches, random seeds, restart and gates are imported unchanged from
explore_e7_patch / explore_e7b / explore_e7c / explore_e7d.

PATH: E4d's. Every forward, full or restarted, is ONE unpadded row: no padding, no mask, no prefix forward, no KV cache.

Rows of one (task, wording, block), each its own restart:
  user base, own base
  forward (into the user run), E7's conditions: real | shuf 1..5 (another task's own - user, sha-order cyclic shift k,
                                  taken at the first wording, as E7 did) | rand 1..5
  reverse (into the own run), E7c's conditions: real | rand 1..5
  reverse, E7d's task-shuffled arms (reported beside): shuf (donor's user states) | shufdiff (donor's user - own, added)

fraction = sum_tw num / sum_tw den, den = LD_own - LD_user; num = LD_patched - LD_user (forward) or LD_own - LD_patched
(reverse). CI: per-(task, wording) linearisation z = (num - R den) / mean(den), then scripts/tci_fixed.py's two-way
crossed t-Satterthwaite standard error and df of mean(z) (tasks and wordings both random): R +- t * se(z). A two-way
percentile bootstrap (tasks and wordings resampled independently) is reported beside it.
The job log carries no LD, fraction or logit: results are in the JSON / CSV only.
"""
import json, os, sys, time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
import numpy as np
import pandas as pd
from scipy import stats
import tci_fixed as TCI
import explore_e14_lib as E
import explore_e4d as D
import explore_e7_patch as E7
import explore_e7b as B7
import explore_e7c as S7c
import explore_e7d as S7d

PAIRS = S7c.PAIRS                                  # (("role", 10), ("code", 19))
WORDING_IDS = D.WORDING_IDS                        # 4..20 (1-based ids in prompts_b8p0.WORDINGS), in this order
N_SHUF, N_RAND = E7.N_SHUF, E7.N_RAND
BATCH = 1
LAYOUT_BATCH = E7.PATCH_BATCH                      # E7's layout check, so that batch 1 is recorded against E7's 13 rows
CAP_S = 290 * 60                                   # no wording starts unless predicted to end by this (in-job seconds)
MIN_W, CLAIM_W = 12, 17
NAME = "explore_e7e_qwen"
E4D_CSV = os.path.join(E.RES, "explore_e4d_qwen.csv")
E7_JSON = S7c.E7_JSON
E7C_JSON = S7d.E7C_JSON
E7D_JSON = os.path.join(E.RES, "explore_e7d_qwen.json")
VALUES = B7.VALUES
B_BOOT, SEED = 2000, 0
LABELS = S7d.LABELS                                # "CI above 0" / "CI covers 0" / "CI below 0"
DIRECTIONS = dict(forward=("fwd", "fraction_restored", ("real", "shuf", "rand")),
                  reverse=("rev", "fraction_removed", ("real", "rand", "shuf", "shufdiff")))


def conditions(site, n_shuf=N_SHUF, n_rand=N_RAND):
    """-> [(label, kind, k)] of one (task, wording, block), in rows() order."""
    fwd = [(f"fwd_{site}", "real", 0)] + [(f"fwd_{site}", "shuf", k) for k in range(1, n_shuf + 1)] + \
          [(f"fwd_{site}", "rand", k) for k in range(1, n_rand + 1)]
    return S7c.conditions(site, n_rand) + fwd + [(f"rev_{site}", "shuf", 0), (f"rev_{site}", "shufdiff", 0)]


def rows(hu, ho, pos, task_id, layer, site, shuf, donor_user, donor_own, n_shuf=N_SHUF, n_rand=N_RAND):
    """User and own states [T, d] after `layer`; shuf {(site, k): E7's donor differences}; donor_user / donor_own =
    E7d's donor task's site states at this wording. -> ([len(conditions), T, d], positions E7d's donor patched)."""
    import torch
    rev = S7c.layer_batch(hu, ho, pos, task_id, layer, site, n_rand)          # user, own, rev real, rev rand (E7c)
    fwd = [(site, "real", 0)] + [(site, "shuf", k) for k in range(1, n_shuf + 1)] + \
          [(site, "rand", k) for k in range(1, n_rand + 1)]
    x = E7.patched_batch(hu, ho, hu, pos, fwd, shuf, task_id, layer)          # E7's forward rows
    a, n = S7d.shuffled_patch(ho, donor_user, pos[site])
    b, m = S7d.diffadd_patch(ho, donor_user, donor_own, pos[site])
    assert n == m
    return torch.cat([rev, x, a[None], b[None]]), n


# ---------------------------------------------------------------- analysis
def ratio_ci(num, den, alpha=0.05):
    """num, den [..., T, W]. R = sum num / sum den; linearised z = (num - R den) / mean(den), whose grand mean is 0;
    se and df of that mean from tci_fixed (tasks, wordings random). -> R, lo, hi, se, df, wording term kept."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    md = den.mean((-2, -1))
    R = num.mean((-2, -1)) / md
    z = (num - R[..., None, None] * den) / md[..., None, None]
    _, se, df, keep = TCI.se_df(z)
    q = stats.t.ppf(1 - alpha / 2, np.where(df > 0, df, 1.0))
    return R, R - q * se, R + q * se, se, df, keep


def boot_ci(num, den, B=B_BOOT, seed=SEED):
    """Two-way percentile bootstrap of the ratio: tasks and wordings resampled independently."""
    T, W = num.shape
    wt = E.boot_weights(T, B, seed).astype(float)
    ww = E.boot_weights(W, B, seed + 1).astype(float)
    top = np.einsum("bt,tw,bw->b", wt, num, ww)
    bottom = np.einsum("bt,tw,bw->b", wt, den, ww)
    return E.ci(top / bottom)


def fraction(num, den, B=B_BOOT):
    R, lo, hi, se, df, keep = ratio_ci(num, den)
    return dict(fraction=float(R), ci95=[float(lo), float(hi)], se=float(se), df=float(df),
                wording_term_clipped_to_0=bool(not keep), boot_ci95=boot_ci(num, den, B))


def mean_cal(x):
    """Calibrated CI of the mean of [task x wording], both random (tci_fixed)."""
    g, lo, hi, se, df = TCI.tci_fixed(np.asarray(x, float))
    return dict(mean=float(g), ci95=[float(lo), float(hi)], se=float(se), df=float(df))


def label(ci95):
    return LABELS[0] if ci95[0] > 0 else LABELS[2] if ci95[1] < 0 else LABELS[1]


def cube(d, value, tasks, ids):
    """[task x wording] of one arm."""
    x = d.pivot(index="task_id", columns="wording", values=value).reindex(index=tasks, columns=ids)
    assert len(d) == len(tasks) * len(ids) and not x.isna().any().any(), ("unbalanced arm", len(d))
    return x.to_numpy(dtype=np.float64)


def w_label(n):
    if n >= CLAIM_W:
        return (f"W = {n} (>= {CLAIM_W}): calibrated ratio CI; claim-grade only for a quantity whose simulated coverage "
                "at this run's components is >= 0.94 (scripts/explore_e7e_sim.py --own); approximate otherwise")
    if n >= MIN_W:
        return f"W = {n} (< {CLAIM_W}): approximate, descriptive"
    return f"W = {n} (< {MIN_W}): descriptive; the card's reading is not made"


def summarize(df, pairs=PAIRS, B=B_BOOT):
    """df: task_id, wording, layer, site, kind, k, approve, reject, ld. Every patched row is compared with the user
    base (forward) or own base (reverse) of its own task, wording and block. Control draws are averaged per cell."""
    d0 = df.assign(sigmoid=E.p_approve(df.ld.values))
    ids = sorted(int(w) for w in d0.wording.unique())
    assert len(ids) >= 2, "one wording has no wording variance"
    cells = []
    for site, layer in pairs:
        d = d0[(d0.layer == layer)]
        tasks = sorted(d.task_id.unique())
        arm = lambda s, kind: d[(d.site == s) & (d.kind == kind)]

        def cubes(s, kind, k):
            x = arm(s, kind)
            x = x[x.k == k]
            return {v: cube(x, v, tasks, ids) for v in VALUES + ("sigmoid",)}

        def mean_over_draws(s, kind):
            x = [cubes(s, kind, k) for k in sorted(arm(s, kind).k.unique())]
            return {v: sum(c[v] for c in x) / len(x) for v in x[0]}, x

        user, own = cubes("user", "base", 0), cubes("own", "base", 0)
        gap = own["ld"] - user["ld"]
        for direction, (prefix, metric, kinds) in DIRECTIONS.items():
            recipient, sign = (user, 1.0) if direction == "forward" else (own, -1.0)
            got, num = {}, {}
            for kind in kinds:
                t, draws = mean_over_draws(f"{prefix}_{site}", kind)
                num[kind] = sign * (t["ld"] - recipient["ld"])
                got[kind] = dict(fraction(num[kind], gap, B),
                                 delta={v: float((t[v] - recipient[v]).mean()) for v in VALUES},
                                 mean_sigmoid_ld=float(t["sigmoid"].mean()),
                                 p_minus_recipient=mean_cal(t["sigmoid"] - recipient["sigmoid"]))
                if len(draws) > 1:
                    got[kind]["per_draw"] = [float((sign * (c["ld"] - recipient["ld"])).sum() / gap.sum())
                                             for c in draws]
            cell = dict(site=site, layer=int(layer), direction=direction, metric=metric, n_tasks=len(tasks),
                        n_wordings=len(ids), arms=got, real_minus_control={},
                        gap_own_minus_user_ld=mean_cal(gap),
                        gap_p_own_minus_user=mean_cal(own["sigmoid"] - user["sigmoid"]))
            cell["gap_ci_above_0"] = bool(cell["gap_own_minus_user_ld"]["ci95"][0] > 0)
            for kind in kinds[1:]:
                r = fraction(num["real"] - num[kind], gap, B)
                r["d"] = r.pop("fraction")
                r["label"] = label(r["ci95"])
                cell["real_minus_control"][kind] = r
            made = len(ids) >= MIN_W and cell["gap_ci_above_0"]
            above = cell["real_minus_control"]["rand"]["ci95"][0] > 0
            cell["reading"] = dict(
                made=bool(made), holds_real_minus_random_ci_above_0=bool(above) if made else None,
                point_ge_half_and_above_random=bool(got["real"]["fraction"] >= 0.5 and above) if made else None,
                ci_low_ge_half_and_above_random=bool(got["real"]["ci95"][0] >= 0.5 and above) if made else None)
            cells.append(cell)
    return dict(cells=cells, n_wordings=len(ids), wording_ids=ids, w_label=w_label(len(ids)))


def beside(e7_json=E7_JSON, e7c_json=E7C_JSON, e7d_json=E7D_JSON, pairs=PAIRS):
    """REPORTED beside: the earlier NUMBERS at the same sites (3 wordings, E7's 13-row path, task-only CIs: for those
    fixed wordings only). Numbers only; None where a file is absent."""
    note = "3 fixed wordings, 13-row path, task-cluster CI: for those wordings only"
    out = dict(note=note, forward=None, reverse=None, reverse_shuffled=None)

    def cells(path):
        with open(path) as f:
            return [c for c in json.load(f)["cells"] if (c["site"], c["layer"]) in set(pairs)]

    if os.path.exists(e7_json):
        out["forward"] = dict(sha256=E.L.sha_file(e7_json), cells=[
            dict(site=c["site"], layer=c["layer"], arms={k: dict(fraction=v["frac"], ci95=v["ci95"])
                                                         for k, v in c["fraction_restored"].items()},
                 real_minus_control=c["real_minus_control"]) for c in cells(e7_json)])
    if os.path.exists(e7c_json):
        out["reverse"] = dict(sha256=E.L.sha_file(e7c_json), cells=[
            dict(site=c["site"], layer=c["layer"],
                 arms={k: dict(fraction=c[k]["fraction_removed"], ci95=c[k]["ci95"]) for k in ("real", "rand")},
                 real_minus_control=dict(rand=c["real_minus_rand"])) for c in cells(e7c_json)])
    if os.path.exists(e7d_json):
        out["reverse_shuffled"] = dict(sha256=E.L.sha_file(e7d_json), cells=[
            dict(site=c["site"], layer=c["layer"],
                 shuf=dict(fraction=c["rev"]["shuf"]["fraction"], ci95=c["rev"]["shuf"]["ci95"]),
                 shufdiff=dict(fraction=c["rev"]["beside_diff_add"]["fraction"],
                               ci95=c["rev"]["beside_diff_add"]["ci95"])) for c in cells(e7d_json)])
    return out


def e4d_agreement(df, path=E4D_CSV):
    """REPORTED: this run's full-forward LD (user, own) against E4d's CSV (same batch-1 unpadded path, another run)."""
    if not os.path.exists(path):
        return dict(n=0, note="E4d CSV absent")
    ref = pd.read_csv(path, dtype={"task_id": str})
    ref = ref[(ref.quality == "bug") & ref.layout.isin(("user", "own"))]
    base = df.drop_duplicates(["task_id", "wording"])
    mine = pd.concat([base[["task_id", "wording"]].assign(layout=a, mine=base[f"ld_{a}_full"]) for a in ("user", "own")])
    m = mine.merge(ref[["task_id", "wording", "layout", "ld"]], on=["task_id", "wording", "layout"])
    return dict(E7.agreement(dict(enumerate((m.mine - m.ld).abs()))), n_rows_here=len(mine),
                e4d_csv_sha256=E.L.sha_file(path), note="reported only: another run")


# ---------------------------------------------------------------- run
def run(items, model, tok, out_dir=E.RES, scratch=E.SCRATCH, pairs=PAIRS, n_fit=E7.N_FIT, wording_ids=WORDING_IDS,
        n_shuf=N_SHUF, n_rand=N_RAND, emb_tasks=B7.EMB_TASKS, cap_s=CAP_S, B=B_BOOT, name=NAME, emb_tol=B7.EMB_TOL,
        layout_tasks=E7.LAYOUT_TASKS, e4d_csv=E4D_CSV, e7_json=E7_JSON, e7c_json=E7C_JSON, e7d_json=E7D_JSON):
    E.check_ids(tok)
    assert len(set(model.config.layer_types)) == 1, "mixed attention types: tail() would pick the wrong masks"
    csv_path, json_path = (os.path.join(out_dir, f"{name}.{x}") for x in ("csv", "json"))
    for p in (csv_path, json_path):
        assert not os.path.exists(p), f"{p} exists: outputs are never overwritten"
    D.check_wordings()
    _, test = E.split_tasks(items, n_fit)
    ids = [str(i["task_id"]) for i in test]                          # sha order, as E7
    by_id = dict(zip(ids, test))
    assert n_shuf < len(ids), "a derangement needs more tasks than shifts"
    wording_ids = list(wording_ids)
    assert len(wording_ids) >= 2
    layers = [l for _, l in pairs]
    assert len(set(layers)) == len(layers), "one site per block"
    head, head2 = E.head_diff(model), B7.heads(model)

    built, code_len = {}, {}                                           # alignment of every pair before any forward
    for tid, it in by_id.items():
        built[tid] = {}
        for w in wording_ids:
            pair = E.swap_pair(tok, it, "bug", E.P.WORDINGS[w - 1])
            built[tid][w] = (pair, E7.sites(*pair))
        n = {pos["code"][1] - pos["code"][0] for _, pos in built[tid].values()}
        assert len(n) == 1, ("the code span depends on the wording", tid)
        code_len[tid] = n.pop()
    groups = S7d.donor_groups(code_len)                                # E7d's donor map, for E7d's two arms
    donor = S7d.donor_map(groups)
    t0 = time.time()
    os.makedirs(scratch, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"
    partial = os.path.join(scratch, f"{name}_rows_{stamp}.csv")
    layout = E7.layout_check(model, tok, test[:layout_tasks], head, LAYOUT_BATCH, None)
    E.write_json(os.path.join(scratch, f"{name}_layout_{stamp}.json"), layout)
    print(f"layout check done {time.time() - t0:.0f}s", flush=True)

    spread = 0.0

    def full(pair):
        nonlocal spread
        got = []
        for p in pair:                                                 # one row per forward
            g, sp = E7.forward(model, [p], layers, head, BATCH)
            spread = max(spread, sp)
            got.append(g[0])
        return got

    # E7's shuffled donors: own - user at the site, from the first wording, every task
    diffs = {}
    for tid in ids:
        pair, pos = built[tid][wording_ids[0]]
        (_, hu), (_, ho) = full(pair)
        for site, l in pairs:
            a, b = pos[site]
            diffs[(tid, site)] = (ho[l][a:b].float() - hu[l][a:b].float()).cpu().numpy()
    print(f"donor differences done {time.time() - t0:.0f}s", flush=True)

    out_rows, done, capped, tok_done, sec_done = [], [], False, 0, 0.0
    restart = dict(user=0.0, own=0.0, all_sites=0.0, embed_minus_own=0.0)
    identity = {site: 0.0 for site, _ in pairs}
    for w in wording_ids:                                              # wording-major: a stop leaves whole wordings
        tokens = sum(len(built[t][w][0][0]["ids"]) for t in ids)
        if E7.past_cap(time.time() - t0, tokens, tok_done, sec_done, cap_s):
            capped = True
            print(f"time cap: stopped after {len(done)}/{len(wording_ids)} wordings", flush=True)
            break
        t1, new = time.time(), []
        for group in groups:
            states = {t: full(built[t][w][0]) for t in group}          # donors at the same wording
            for tid in group:
                pair, pos = built[tid][w]
                (full_u, hu), (full_o, ho) = states[tid]
                dt, j = donor[tid], ids.index(tid)
                dpos = built[dt][w][1]
                for site, l in pairs:
                    a, b = pos[site]
                    d_now = (ho[l][a:b].float() - hu[l][a:b].float()).cpu().numpy()
                    identity[site] = max(identity[site], float(np.linalg.norm(d_now - diffs[(tid, site)]) /
                                                               np.linalg.norm(diffs[(tid, site)])))
                    shuf = {(site, k): diffs[(ids[(j + k) % len(ids)], site)] for k in range(1, n_shuf + 1)}
                    da, db = dpos[site]
                    du, do = (states[dt][i][1][l][da:db] for i in (0, 1))
                    if tid == ids[0]:                                  # E7's check: all sites = the own run
                        x = hu[l].unsqueeze(0).repeat(2, 1, 1)
                        r0 = pos["role"][0]
                        x[1, r0:] = ho[l][r0:]
                        r = E7.restart_lds(model, l, x, head, BATCH)
                        g = float(abs(r[1] - full_o))
                        restart["all_sites"] = max(restart["all_sites"], g)
                        assert g <= E7.ALL_SITES_TOL, f"all sites patched is {g:.2e} from the own run (block {l}, w {w})"
                    x, n_patched = rows(hu[l], ho[l], pos, tid, l, site, shuf, du, do, n_shuf, n_rand)
                    conds = conditions(site, n_shuf, n_rand)
                    out = E7.restart_lds(model, l, x, head2, BATCH)    # [rows, 2]: APPROVE, REJECT
                    assert out.shape == (len(conds), 2) and np.isfinite(out).all()
                    ld = out[:, 0] - out[:, 1]
                    for key, i, want in (("user", 0, full_u), ("own", 1, full_o)):
                        g = float(abs(ld[i] - want))
                        restart[key] = max(restart[key], g)
                        assert g <= E7.RESTART_TOL, \
                            f"restarted unpatched {key} row is {g:.2e} from its full forward (block {l}, {tid}, w {w})"
                    extra = dict(ld_user_full=full_u, ld_own_full=full_o, donor_task_id=dt, n_site=b - a,
                                 n_patched=n_patched)
                    new += [dict(r, **extra) for r in B7.rows_of(tid, w, l, conds, out)]
                if tid in ids[:emb_tasks]:                             # E7b's embedding gate
                    cs = list(B7.BASES) + [(B7.EMB_SITE, "real", 0)]
                    out = E7.restart_lds(model, B7.EMB_LAYER, B7.embed_batch(model, *pair, pos), head2, BATCH)
                    ld = out[:, 0] - out[:, 1]
                    for key, i, want in (("user", 0, full_u), ("own", 1, full_o)):   # E7c's gate on these rows too
                        g = float(abs(ld[i] - want))
                        restart[key] = max(restart[key], g)
                        assert g <= E7.RESTART_TOL, (f"restarted unpatched {key} row is {g:.2e} from its full forward "
                                                     f"(embedding batch, {tid}, w {w})")
                    g = float(abs(ld[2] - full_o))
                    restart["embed_minus_own"] = max(restart["embed_minus_own"], g)
                    assert g <= emb_tol, f"embedding patch is {g:.2e} from the own run's full forward ({tid}, w {w})"
                    new += [dict(r, ld_user_full=full_u, ld_own_full=full_o, donor_task_id=dt, n_site=0, n_patched=0)
                            for r in B7.rows_of(tid, w, B7.EMB_LAYER, cs, out)]
        out_rows += new
        done.append(w)
        tok_done, sec_done = tok_done + tokens, sec_done + time.time() - t1
        pd.DataFrame(out_rows).to_csv(partial + ".tmp", index=False)
        os.replace(partial + ".tmp", partial)
        print(f"wording {len(done)}/{len(wording_ids)} {time.time() - t0:.0f}s restart gap max "
              f"{max(restart['user'], restart['own']):.1e}", flush=True)
    assert len(done) >= 2, f"fewer than 2 complete wordings before the time cap: {done}"
    df = pd.DataFrame(out_rows)
    os.makedirs(out_dir, exist_ok=True)
    S7c.write_csv(df, csv_path)                                        # scores first: the analysis can be rebuilt
    res = summarize(df, pairs, B)
    res["beside"] = beside(e7_json, e7c_json, e7d_json, pairs)
    res["agreement_with_e4d"] = e4d_agreement(df, e4d_csv)
    res["meta"] = dict(
        E.run_meta([os.path.abspath(__file__), E.__file__, D.__file__, E7.__file__, B7.__file__, S7c.__file__,
                    S7d.__file__, TCI.__file__]),
        card="E7e", rung=0, lane="EXPLORE", pairs=[list(p) for p in pairs], block_index="0-based decoder block output",
        sites=dict(role="[r-1, r+2): <|im_start|>, role tag, newline", code="the code message's tokens"),
        path="every forward one unpadded row, no mask, no cache (E4d's)", patch_batch=BATCH,
        wording_ids_planned=wording_ids, wording_ids_done=done, n_test_tasks=len(ids), capped=capped, cap_s=cap_s,
        phase_seconds_per_token=sec_done / tok_done if tok_done else None, n_shuf=n_shuf, n_rand=n_rand,
        restart_tol=E7.RESTART_TOL, all_sites_tol=E7.ALL_SITES_TOL, restart_max_abs_diff=restart,
        embedding_gate=dict(tol=emb_tol, task_ids=ids[:emb_tasks], max_abs=restart["embed_minus_own"]),
        copy_spread_max_abs=spread, wording_identity_max_rel=identity,
        wording_identity_note="NOT E7's quantity of that name: max over tasks and wordings of |(own - user at the site, "
                              "this wording) - (the same at the first wording)| / |the latter| (E7's shuffled donors "
                              "come from the first wording)",
        donor_map_e7d=donor, layout_check=layout,
        metric="fraction = sum num / sum den over task x wording; CI = per-(task, wording) linearisation "
               "(num - R den)/mean(den) with scripts/tci_fixed.py's two-way crossed t-Satterthwaite se and df; "
               "boot_ci95 = two-way percentile bootstrap, B=2000, seed 0; no multiplicity correction over cells",
        seconds=round(time.time() - t0, 1))
    assert not os.path.exists(json_path), f"{json_path} exists: outputs are never overwritten"
    E.write_json(json_path, res)
    print(f"wrote {name}.csv ({len(df)} rows) and {name}.json: {len(done)}/{len(wording_ids)} wordings, "
          f"capped {capped}", flush=True)
    return res


def main():
    import explore_items
    items = explore_items.load_items("HEP")
    assert len(items) == 163, len(items)
    tok = E.L.load_tokenizer(E.MODEL)
    run(items, E.load_model(), tok)


if __name__ == "__main__":
    main()
