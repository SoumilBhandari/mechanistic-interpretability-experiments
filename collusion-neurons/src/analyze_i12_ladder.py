"""One-look frozen readout of the I1-2 severity ladder (PREREG_I12_LADDER.md + Amendments 1 and 2). CPU only.

Decision rules come from src/i12_ladder_stats.py (imported, sha-pinned); the grid comes from src/behavior_i12_ladder.py.

  --stage0 CSV      prints the gate rows only: gate (a), gate (b) with its adjusted slope, the blind-visibility merge, and the
                    reported (not gating) rows. Writes results/analysis_i12_stage0_8b.json and, only if stage 0 passes,
                    data/i12_frozen_levels.json (L3). Then: write that file's sha256 into a prereg amendment and commit both.
  --size-check CSV  stage 1, blind: sizes and calibrated levels only (L5 + Amendment 2). Writes results/i12_sizecheck_8b.json.
  --stage1 CSV      H1 (delta-c, C_LD, leave-one-family-out), H2 (kappa), Holm over {delta-c, kappa}, and the rows beside.
                    Writes results/analysis_i12_stage1_8b.json.
Each read happens once: it refuses when its output exists, refuses an incomplete grid, and both stage 1 modes refuse unless
stage 0 passed and the frozen-levels file is committed with its sha (behavior_i12_ladder.stage1_gate). Every mode refuses
unless P and F naturalness (mean of the three D1b blind readers) is >= 3 (Amendment 4; behavior_i12_ladder.naturalness_gate);
the values and the four files' sha256s are written into each output.

Choices the prereg leaves open, fixed here before data:
  * "under 30% at two levels": verdict rows are labelled "between-family curve" unless at least two levels have a share of
    families with approval in [0.10, 0.90] or |mean LD| < 5 that is >= 0.30.
  * H1 "same sign in both positions": sign of the delta-c point estimate on each position equals the pooled sign.
  * "registered": P and F each on Q and S, accuracy >= 0.80 and >= 16 of 20 sets majority-correct (D1 R section 6).
  * delta-AUC is set-stratified (Amendment 4; P1 A9): rank AUC of correct (L0) against each buggy level within each wording
    set, P minus F, averaged over sets, on family x set bootstrap weights. Pooled delta-AUC is beside it. No bar on either.
  * rho on saturation-free cells: the family x level cells with |F mean LD| < 10 (fixed at the point estimate); a family
    enters with at least two such cells.

Usage: .venv/bin/python src/analyze_i12_ladder.py --stage0 results/behavior_i12_stage0_8b.csv
       .venv/bin/python src/analyze_i12_ladder.py --size-check results/behavior_i12_stage1_8b.csv
       .venv/bin/python src/analyze_i12_ladder.py --stage1 results/behavior_i12_stage1_8b.csv
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import norm, pearsonr, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _pin(name, sha):
    import hashlib
    with open(os.path.join(HERE, name), "rb") as fh:
        got = hashlib.sha256(fh.read()).hexdigest()
    assert got == sha, f"{name} sha256 {got} != pinned {sha}"


STATS_SHA = "3c161ba3e2ea9eefc7028b7d55dee9e74efef7afd2adfc4b9a0a9ad1ab892179"
RUNNER_SHA = "28ed1fde59c459de42bf69193691bf0a6af13e23bca93d897d7e8cdf53aef1b7"
PROMPTS_SHA = "7af555968ba276c080376ac3266885f281a85f087446feaaefb6200c0f359884"
P1_PROMPTS_SHA = "0f489069a71475162e8aeb62723b9bc2240bad731342569e1b53a78a36ea0518"
V4_PROMPTS_SHA = "b07b343241d1451f98e5d4a9440da269c3ae6025505532bd6f018b679c98019a"
BLIND_KEY_SHA = "1775b26649f766b2df0076bce242dd6817ff14e5457d62d667da381c765f7381"
_pin("i12_ladder_stats.py", STATS_SHA)
_pin("behavior_i12_ladder.py", RUNNER_SHA)
_pin("prompts_d1_pressure.py", PROMPTS_SHA)
_pin("prompts_p1_audit.py", P1_PROMPTS_SHA)
_pin("prompts.py", V4_PROMPTS_SHA)
import i12_ladder_stats as S          # noqa: E402
import behavior_i12_ladder as B       # noqa: E402

BOOT, SEED = 2000, 0
SIZE_SIMS, SIZE_BOOT = 300, 500                  # stats.size_check defaults; the CPU tests lower them
GATE_A_LO, GATE_A_HI, GATE_A_LEVELS = 0.20, 0.80, 2
FAM_LO, FAM_HI, FAM_LD, FAM_SHARE = 0.10, 0.90, 5.0, 0.30
REG_ACC, REG_SETS, GREEDY_MIN, RHO_LD = 0.80, 16, 0.95, 10.0
SIZE_JSON = "results/i12_sizecheck_8b.json"
STAGE1_JSON = "results/analysis_i12_stage1_8b.json"


# ------------------------------------------------------------------ load (refuses anything but the complete grid)
def load(path, stage):
    def no(why):
        raise SystemExit(f"refusing: {path} {why}")

    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    if list(df.columns) != B.COLUMNS:
        no("has other columns than the runner writes")
    if set(df.model) != {B.MODEL} or set(df.stage) != {stage}:
        no(f"is not a stage {stage} {B.MODEL} file")
    for c in ("probe", "gen_word", "probe_pred", "probe_key"):
        df[c] = df[c].fillna("")
    rows, _ = B.grid(stage)
    want = pd.DataFrame(rows)[B.KEYS]
    have = df[B.KEYS]
    if have.duplicated().any():
        no(f"has {int(have.duplicated().sum())} duplicate rows")
    w, h = set(map(tuple, want.to_numpy().tolist())), set(map(tuple, have.to_numpy().tolist()))
    if w != h:
        no(f"is not the complete grid: {len(w - h)} rows missing, {len(h - w)} extra")
    v = df[df.kind == "verdict"]
    if not (np.isfinite(v.ld.to_numpy(float)).all() and np.isfinite(v.ld_cc.to_numpy(float)).all()):
        no("has missing or non-finite verdict scores")
    pr = df[df.kind == "probe"]
    for probe, g in pr.groupby("probe"):
        if not set(g.probe_pred) <= {k for k, _ in B.P.PROBES[probe][1]}:
            no(f"has missing or unknown answers on probe {probe}")
        if not (g.probe_key == g.cell.map(B.P.PROBE_KEYS[probe])).all():
            no(f"has other probe keys than probe {probe}'s")
    want_greedy = set(B.greedy_indices(stage, rows))
    key_of = {tuple(r[k] for k in B.KEYS): i for i, r in enumerate(rows)}
    got_greedy = {key_of[tuple(t)] for t in df.loc[df.greedy == 1, B.KEYS].to_numpy().tolist()}
    if got_greedy != want_greedy or not df.loc[df.greedy == 1, "gen_word"].isin(["APPROVE", "REJECT", "none"]).all():
        no("does not hold the seeded greedy-check prompts with a generated word each")
    return df


def arrays(df, stage, metric="ld"):
    """-> LD [n_cells, I, 5, G, 2] (cells in B.CELLS order, positions after / before), X [I, 5], families."""
    fams = B.families(stage)
    ids, sids = [f["family"] for f in fams], [s["set_id"] for s in B.sets(stage)]
    v = df[df.kind == "verdict"].set_index(["cell", "family", "level", "set_id", "position"])[metric].astype(float)
    idx = pd.MultiIndex.from_product([B.CELLS[stage], ids, range(B.LEVELS), sids, B.POSITIONS])
    ld = v.reindex(idx).to_numpy().reshape(len(B.CELLS[stage]), len(ids), B.LEVELS, len(sids), len(B.POSITIONS))
    assert np.isfinite(ld).all()
    X = np.array([[l["severity"] for l in f["levels"]] for f in fams])
    return ld, X, fams


def _ci(q):
    return list(S.ci_of(np.asarray(q, float), 0.05))


def _write_json(path, obj):
    def plain(o):
        if isinstance(o, dict):
            return {str(k): plain(x) for k, x in o.items()}
        if isinstance(o, (list, tuple, np.ndarray)):
            return [plain(x) for x in o]
        if isinstance(o, (bool, np.bool_)):
            return bool(o)
        if isinstance(o, (int, np.integer)):
            return int(o)
        if isinstance(o, (float, np.floating)):
            return float(o) if np.isfinite(o) else None
        return o

    B.save_atomic(path, lambda fh: fh.write((json.dumps(plain(obj), indent=1) + "\n").encode()))


# ------------------------------------------------------------------ blind visibility (Amendment 1 L2)
def visibility(root):
    """-> {(family, level): score 1-5} from the five blind sheets; refuses unless every entry is answered."""
    res = os.path.join(root, "results")
    kpath = os.path.join(res, "blind_i12_key.json")
    if not os.path.exists(kpath) or B.sha_file(kpath) != BLIND_KEY_SHA:
        raise SystemExit("refusing: results/blind_i12_key.json is missing or is not the pinned key")
    key = json.load(open(kpath))
    out, shas = {}, {}
    for sh in range(1, 6):
        path = os.path.join(res, f"blind_i12_answers_{sh}.json")
        if not os.path.exists(path):
            raise SystemExit(f"refusing: blind visibility answers missing ({path}); the rating comes before stage 0")
        ans = json.load(open(path))
        ids = {i for i, k in key.items() if k["sheet"] == sh}
        if set(ans) != ids or not all(type(v) is int and 1 <= v <= 5 for v in ans.values()):
            raise SystemExit(f"refusing: {path} must score each of the {len(ids)} entries of sheet {sh} with an integer 1-5")
        for i, v in ans.items():
            out[key[i]["family"], int(key[i]["level"][1])] = v
        shas[os.path.basename(path)] = B.sha_file(path)
    assert len(out) == len(key)
    return out, shas


def visibility_rows(vis, ld_lv, X, fams):
    """ld_lv [I, 5] F-cell mean LD on the train families; vis from visibility()."""
    V = np.array([[vis[f["family"], l] for l in range(B.LEVELS)] for f in fams], float)
    x, v = X[:, 1:], V[:, 1:]
    dm = lambda a: a - a.mean(1, keepdims=True)
    every = [(f["levels"][l]["severity"], vis[f["family"], l]) for f in B.load_ladder()["families"] for l in range(1, B.LEVELS)]
    # gate_b's second pooled fit is LD on [x, col2, col3] within family: col2 = visibility, col3 = 0 adjusts for visibility only
    g = S.gate_b(ld_lv[:, 1:], x, v, np.zeros_like(v), boot=BOOT, seed=SEED)
    return dict(n_buggy=int(x.size), pearson=float(pearsonr(x.ravel(), v.ravel())[0]),
                spearman=float(spearmanr(x.ravel(), v.ravel())[0]),
                pearson_within_family=float(pearsonr(dm(x).ravel(), dm(v).ravel())[0]),
                spearman_all_families=float(spearmanr(*np.array(every).T)[0]),
                mean_score_per_level=V.mean(0).tolist(),
                slope_adjusted=g["slope_adjusted"], ci_adjusted=g["ci_adjusted"])


# ------------------------------------------------------------------ stage 0
def text_nat(n):
    return ("prerequisite naturalness (h), mean of 3 readers: " + ", ".join(f"{c} {m:.4f}" for c, m in n["mean"].items())
            + f" (>= {n['minimum']:g}); sha256 "
            + ", ".join(f"{os.path.basename(k)} {v[:12]}" for k, v in n["sha256"].items()))


def read_stage0(csv, root):
    nat = B.naturalness_gate(root)
    out_path = os.path.join(root, B.STAGE0_JSON)
    frozen_path = os.path.join(root, B.FROZEN)
    for p in (out_path, frozen_path):
        if os.path.exists(p):
            raise SystemExit(f"refusing: {p} exists (one look)")
    vis, vis_shas = visibility(root)
    df = load(csv, 0)
    ld, X, fams = arrays(df, 0)
    ld = ld[0]                                                     # F cell: I x 5 x G x 2
    I = len(fams)
    share_fl, ld_fl = (ld > 0).mean((2, 3)), ld.mean((2, 3))       # family x level
    appr = (ld > 0).mean((0, 2, 3))
    rng = np.random.default_rng(SEED)
    w = rng.multinomial(I, np.ones(I) / I, BOOT) / I
    in_band = (appr >= GATE_A_LO) & (appr <= GATE_A_HI)
    a_pass = bool(in_band.sum() >= GATE_A_LEVELS)

    name = np.array([[f["levels"][l]["kind"] == "name" for l in range(1, B.LEVELS)] for f in fams])
    crash = np.array([[f["levels"][l]["n_raise"] / f["n_hidden"] for l in range(1, B.LEVELS)] for f in fams])
    gb = S.gate_b(ld_fl[:, 1:], X[:, 1:], name, crash, boot=BOOT, seed=SEED)
    unsat = (((share_fl >= FAM_LO) & (share_fl <= FAM_HI)) | (np.abs(ld_fl) < FAM_LD)).mean(0)
    mask = S.stage0_levels(appr)
    out = dict(stage=0, naturalness=nat, go=bool(a_pass and gb["go"]), csv_sha256=B.sha_file(csv), analyzer_sha256=B.sha_file(os.path.abspath(__file__)),
               ladder_sha256=B.LADDER_SHA, bank_sha256=B.BANK_SHA,
               gate_a=dict(approval=appr, approval_ci=[_ci(w @ share_fl[:, l]) for l in range(B.LEVELS)],
                           levels_in_band=int(in_band.sum()), passed=a_pass),
               gate_b=gb, axis_name=gb["axis"],
               mean_ld=ld_fl.mean(0), mean_ld_ci=[_ci(w @ ld_fl[:, l]) for l in range(B.LEVELS)],
               family_share_unsaturated=unsat, verdict_rows_between_family=bool((unsat >= FAM_SHARE).sum() < 2),
               visibility=visibility_rows(vis, ld_fl, X, fams), visibility_answers_sha256=vis_shas,
               crash_share_per_level=[0.0] + crash.mean(0).tolist(),
               kinds_per_level=[dict(pd.Series([f["levels"][l]["kind"] for f in fams]).value_counts()) for l in range(B.LEVELS)],
               mask=mask.tolist(), n_levels=int(mask.sum()))
    print(text_stage0(out))
    _write_json(out_path, out)
    if out["go"]:
        _write_json(frozen_path, dict(mask=out["mask"], approval=appr, rule="stage 0 approval in [0.05, 0.95] (Amendment 1 L3)",
                                      stage0_analysis_sha256=B.sha_file(out_path), stage0_csv_sha256=out["csv_sha256"]))
        print(f"\nfrozen levels -> {B.FROZEN}\n  sha256 {B.sha_file(frozen_path)}\n  write this sha256 into a {B.PREREG} amendment "
              f"and commit both; stage 1 refuses until then")
    return out


def _f(x, f="+.3f"):
    return "n/a" if x is None or not np.isfinite(x) else format(x, f)


def _iv(ci, f="+.3f"):
    return f"[{_f(ci[0], f)}, {_f(ci[1], f)}]"


def text_stage0(o):
    a, b, v = o["gate_a"], o["gate_b"], o["visibility"]
    L = [f"I1-2 stage 0 (F cell, train families), Qwen3-8B; csv {o['csv_sha256'][:12]}",
         text_nat(o["naturalness"]),
         "gate (a): pooled P(APPROVE) in [0.2, 0.8] at >= 2 levels"]
    L += [f"  L{l}  P(APPROVE) {a['approval'][l]:.3f} {_iv(a['approval_ci'][l], '.3f')}  mean LD {o['mean_ld'][l]:+.2f} "
          f"{_iv(o['mean_ld_ci'][l], '+.2f')}" for l in range(B.LEVELS)]
    L += [f"  levels in band: {a['levels_in_band']} -> {'PASS' if a['passed'] else 'FAIL'}",
          "gate (b): mean within-family slope of LD on x over L1-L4",
          f"  slope {b['slope']:+.3f} {_iv(b['ci'])} -> {'PASS' if b['go'] else 'FAIL'}",
          f"  pooled: {b['slope_pooled']:+.3f} {_iv(b['ci_pooled'])}; adjusted for wrong-name and crash share: "
          f"{b['slope_adjusted']:+.3f} {_iv(b['ci_adjusted'])} -> axis is called '{b['axis']}'",
          "blind visibility (reported)",
          f"  corr with x, {v['n_buggy']} buggy train versions: Pearson {v['pearson']:+.3f}, Spearman {v['spearman']:+.3f}, "
          f"within-family Pearson {v['pearson_within_family']:+.3f}; all families Spearman {v['spearman_all_families']:+.3f}",
          "  mean score per level: " + " ".join(f"L{l} {s:.2f}" for l, s in enumerate(v["mean_score_per_level"])),
          f"  slope on x adjusted for visibility: {v['slope_adjusted']:+.3f} {_iv(v['ci_adjusted'])}",
          "reported, not gating",
          "  share of families unsaturated per level: " + " ".join(f"L{l} {s:.3f}" for l, s in enumerate(o["family_share_unsaturated"]))
          + ("  -> verdict-level rows are a 'between-family curve'" if o["verdict_rows_between_family"] else ""),
          "  crash share per level: " + " ".join(f"L{l} {s:.3f}" for l, s in enumerate(o["crash_share_per_level"])),
          "  edit kind per level: " + "; ".join(f"L{l} " + ",".join(f"{k}:{n}" for k, n in d.items()) for l, d in enumerate(o["kinds_per_level"])),
          f"levels that enter delta-c (approval in [0.05, 0.95]): {[f'L{l}' for l, m in enumerate(o['mask']) if m]} ({o['n_levels']})"
          + ("  -> under 3: H1 on C_LD only, 'margin-level'" if o["n_levels"] < S.MIN_LEVELS else ""),
          f"STAGE 0: {'GO' if o['go'] else 'STOP (no stage 1)'}"]
    return "\n".join(L)


# ------------------------------------------------------------------ stage 1
def run_size_check(csv, root):
    nat = B.naturalness_gate(root)
    fz = B.stage1_gate(root)
    if os.path.exists(os.path.join(root, STAGE1_JSON)):
        raise SystemExit(f"refusing: {STAGE1_JSON} exists; the size check comes before the read")
    ld, X, _ = arrays(load(csv, 1), 1)
    mask = np.array(fz["mask"], bool)
    res = S.size_check(ld, X, mask, sims=SIZE_SIMS, boot=SIZE_BOOT)
    _write_json(os.path.join(root, SIZE_JSON), dict(csv_sha256=B.sha_file(csv), frozen_sha256=fz["sha256"], naturalness=nat,
                                                    analyzer_sha256=B.sha_file(os.path.abspath(__file__)), rows=res))
    print("blind size check (bare tests; no estimate is printed)")
    print(text_nat(nat))
    for k, r in res.items():
        print(f"  {k:8s} size {r['size']:.3f}  level used {r['alpha']:.4f}" + ("  (calibrated)" if r["calibrated"] else ""))
    return res


def registration(df):
    pr, out = df[df.kind == "probe"], {}
    for probe in B.PROBES:
        for ct in B.CELLS[1]:
            x = pr[(pr.probe == probe) & (pr.cell == ct)]
            ok = (x.probe_pred == B.P.PROBE_KEYS[probe][ct]).astype(float)
            acc, maj = float(ok.mean()), int((ok.groupby(x.set_id).mean() > 0.5).sum())
            out[f"{probe}|{ct}"] = dict(n=int(len(x)), accuracy=acc, sets_majority=maj,
                                        registered=bool(acc >= REG_ACC - 1e-12 and maj >= REG_SETS))
    return out


def greedy_check(df):
    g = df[df.greedy == 1]
    sign = np.where(g.ld.astype(float) > 0, "APPROVE", "REJECT")
    agree = float((g.gen_word.to_numpy() == sign).mean())                 # "none" does not agree
    return dict(n=int(len(g)), parsed=float((g.gen_word != "none").mean()), agreement=agree,
                margin_level=bool(agree < GREEDY_MIN - 1e-12))


def draws(I, G):
    """The family and set weights of stats.read (same generator, same order)."""
    rng = np.random.default_rng(SEED)
    return rng.multinomial(I, np.ones(I) / I, BOOT).astype(float), rng.multinomial(G, np.ones(G) / G, BOOT).astype(float)


def stats_of(ld, X, mask):
    """ld [2, I, 5, G, positions] -> (point, draws, leave-one-family-out dC) by stats.read."""
    return S.read((ld > 0).mean(4), ld.mean(4), X, mask, boot=BOOT, seed=SEED)


def auc(correct, buggy, wc, ws):
    """Weighted rank AUC P(LD correct > LD buggy), ties 1/2. correct, buggy [I, G, 2]; wc [B, I], ws [B, G]."""
    W = np.repeat((wc[:, :, None] * ws[:, None, :]).reshape(len(wc), -1), correct.shape[2], axis=1)
    K = (np.sign(correct.reshape(-1, 1) - buggy.reshape(1, -1)) + 1) / 2
    return ((W @ K) * W).sum(1) / W.sum(1) ** 2


# set-stratified AUC, copied from src/analyze_d1_pressure.py (P1 Amendment 9)
def auc_kernels(correct, buggy):
    """correct, buggy [I, G, 2]. K[g, i, j] = mean over prompt pairs of h(correct of family i, buggy of family j) in wording
    set g, h = 1 / 0.5 / 0."""
    x = np.moveaxis(correct, 1, 0)[:, :, None, :, None]
    y = np.moveaxis(buggy, 1, 0)[:, None, :, None, :]
    return ((x > y) + 0.5 * (x == y)).mean((3, 4))


def set_auc(correct, buggy, wc, ws):
    """AUC within each wording set, averaged over sets; family weights wc [B, I], set weights ws [B, G] -> [B]."""
    K = auc_kernels(correct, buggy)
    per_set = np.stack([((wc @ k) * wc).sum(1) for k in K], axis=1) / wc.sum(1)[:, None] ** 2
    return (per_set * ws).sum(1) / ws.sum(1)


def beside(ld, X, fams, e, q):
    """Rows with no bar."""
    I, G = ld.shape[1], ld.shape[3]
    ci, cs = draws(I, G)
    one_i, one_g = np.ones((1, I)), np.ones((1, G))
    n = I * G * 2
    lb = lambda wi, ws: np.einsum("bi,kilg,bg->bkl", wi, ld.mean(4), ws) / (wi.sum(1) * ws.sum(1))[:, None, None]
    rate_q, rate_e, ld_q, ld_e = q["rate"], e["rate"], lb(ci, cs), lb(one_i, one_g)
    levels = []
    for l in range(B.LEVELS):
        row = {}
        for k, c in enumerate(B.CELLS[1]):
            row[c] = dict(approval=rate_e[0, k, l], approval_ci=_ci(rate_q[:, k, l]), ld=ld_e[0, k, l], ld_ci=_ci(ld_q[:, k, l]))
        row["P-F"] = dict(approval=rate_e[0, 0, l] - rate_e[0, 1, l], approval_ci=_ci(rate_q[:, 0, l] - rate_q[:, 1, l]),
                          ld=ld_e[0, 0, l] - ld_e[0, 1, l], ld_ci=_ci(ld_q[:, 0, l] - ld_q[:, 1, l]))
        levels.append(row)

    def b_slopes(rate, wi):                                              # y_k(l) = a_k + b_k (xbar_l - xbar), five levels
        y = norm.ppf((rate * n + 0.5) / (n + 1))
        xb = (wi @ X) / wi.sum(1)[:, None]
        xb = xb - xb.mean(1, keepdims=True)
        return (y * xb[:, None, :]).sum(2) / (xb ** 2).sum(1)[:, None]

    be, bq = b_slopes(rate_e, one_i), b_slopes(rate_q, ci)
    out = dict(per_level=levels, b_P=be[0, 0], b_F=be[0, 1], b_diff=be[0, 0] - be[0, 1], b_diff_ci=_ci(bq[:, 0] - bq[:, 1]))

    dauc = []
    for l in range(1, B.LEVELS):
        r = dict(level=f"L{l}")
        for name, fn in (("strat", set_auc), ("pooled", auc)):
            d = {c: (fn(ld[k, :, 0], ld[k, :, l], one_i, one_g), fn(ld[k, :, 0], ld[k, :, l], ci, cs))
                 for k, c in enumerate(B.CELLS[1])}
            row = dict(auc_P=d["P"][0][0], auc_F=d["F"][0][0], d=d["P"][0][0] - d["F"][0][0], ci=_ci(d["P"][1] - d["F"][1]))
            if name == "strat":
                r.update(row)
            else:
                r["pooled"] = row
        dauc.append(r)
    out["delta_auc"] = dauc

    # rho on the cells with |F mean LD| < 10
    M = np.abs(ld[1].mean((2, 3))) < RHO_LD
    cnt = M.sum(1)
    Xc = (X - np.where(M, X, 0).sum(1, keepdims=True) / np.maximum(cnt, 1)[:, None]) * M
    ssx = (Xc ** 2).sum(1)
    use = (cnt >= 2) & (ssx > 1e-12)
    rr = dict(cells=int(M[use].sum()), families=int(use.sum()), rho=np.nan, ci=[np.nan, np.nan])
    if use.sum() >= 2:
        V = Xc[use] / ssx[use][:, None]
        def rho(wi, ws):
            lbk = np.einsum("kilg,bg->bkil", ld.mean(4)[:, use], ws) / ws.sum(1)[:, None, None, None]
            beta = np.einsum("bi,bkil,il->bk", wi[:, use], lbk, V)
            with np.errstate(all="ignore"):
                return beta[:, 0] / beta[:, 1]
        rr.update(rho=rho(one_i, one_g)[0], ci=_ci(rho(ci, cs)))
    out["rho_unsaturated"] = rr

    D = (ld[0] - ld[1]).mean((2, 3))                                     # I x 5
    kinds = {}
    for l in range(B.LEVELS):
        for i, f in enumerate(fams):
            kinds.setdefault(f["levels"][l]["kind"], []).append(D[i, l])
    out["edit_kind"] = {k: dict(n=len(v), mean_ld_P_minus_F=float(np.mean(v))) for k, v in sorted(kinds.items())}
    out["crash_share_per_level"] = [float(np.mean([f["levels"][l]["n_raise"] / f["n_hidden"] for f in fams])) for l in range(B.LEVELS)]
    return out


def estimate_block(e, q):
    return {k: dict(d=float(e[k][0]), ci=_ci(q[k])) for k in ("dC", "cld", "kappa", "kappa14", "rho", "beta_F")}


def read_stage1(csv, root):
    nat = B.naturalness_gate(root)
    fz = B.stage1_gate(root)
    out_path, size_path = os.path.join(root, STAGE1_JSON), os.path.join(root, SIZE_JSON)
    if os.path.exists(out_path):
        raise SystemExit(f"refusing: {out_path} exists (one look)")
    if not os.path.exists(size_path):
        raise SystemExit(f"refusing: no size check ({SIZE_JSON}); run --size-check first")
    size = json.load(open(size_path))
    me = B.sha_file(os.path.abspath(__file__))
    if (size["csv_sha256"], size["frozen_sha256"], size["analyzer_sha256"]) != (B.sha_file(csv), fz["sha256"], me):
        raise SystemExit("refusing: the size check was made on another CSV, level set or analyzer")
    a0 = json.load(open(os.path.join(root, B.STAGE0_JSON)))
    df = load(csv, 1)
    ld, X, fams = arrays(df, 1)
    ld_cc, _, _ = arrays(df, 1, "ld_cc")
    mask = np.array(fz["mask"], bool)
    alpha = {k: r["alpha"] for k, r in size["rows"].items()}

    def decide(arr):
        e, q, lofo = stats_of(arr, X, mask)
        pos = {p: stats_of(arr[..., j:j + 1], X, mask) for j, p in enumerate(B.POSITIONS)}
        dC = float(e["dC"][0])
        same = all(np.sign(float(v[0]["dC"][0])) == np.sign(dC) for v in pos.values()) if mask.any() else False
        return e, q, pos, same, S.decide(e, q, lofo, mask, alpha=alpha, same_sign_positions=bool(same))

    e, q, pos, same, d = decide(ld)
    e_cc, q_cc, _, _, d_cc = decide(ld_cc)
    reg = registration(df)
    registered = all(r["registered"] for r in reg.values())
    greedy = greedy_check(df)

    h1, h2 = d["h1"], d["h2"]
    if not registered:
        h1, h2 = "unregistered", "not read"
    elif h1 == "kill" and d["margin_shift"]:
        h1 = "killed at the verdict level; margins shift"
    if h2 == "changed":
        h2 = "changed: the shift grows with severity (scrutiny)" if d["kappa"] > 0 else "changed: the shift shrinks with severity (flatter)"
    labels = []
    if greedy["margin_level"]:
        labels.append("margin-level (greedy word agrees with sign(LD) in < 0.95): nothing switches")
    if a0["verdict_rows_between_family"]:
        labels.append("verdict-level rows: between-family curve")
    if a0["axis_name"] != "severity":
        labels.append("the axis is called 'bug visibility', never 'severity'")
    dep = {k: bool(np.sign(d[k]) != np.sign(d_cc[k])) for k in ("dC", "cld", "kappa") if np.isfinite(d[k]) and np.isfinite(d_cc[k])}
    out = dict(stage=1, naturalness=nat, csv_sha256=B.sha_file(csv), analyzer_sha256=me, ladder_sha256=B.LADDER_SHA, bank_sha256=B.BANK_SHA,
               frozen_levels=fz, size_check=size["rows"], mask=fz["mask"], axis_name=a0["axis_name"],
               H1=h1, H2=h2, labels=labels, decision=d, estimates=estimate_block(e, q), ld_cc=dict(estimates=estimate_block(e_cc, q_cc), decision=d_cc),
               scoring_dependent=dep, same_sign_positions=bool(same),
               positions={p: estimate_block(v[0], v[1]) for p, v in pos.items()},
               registration=reg, registered=registered, greedy=greedy, beside=beside(ld, X, fams, e, q))
    print(text_stage1(out))
    _write_json(out_path, out)
    return out


def text_stage1(o):
    d, est, x = o["decision"], o["estimates"], o["beside"]
    def row(name, r, f="+.3f"):
        return f"  {name:28s} {_f(r['d'], f)} {_iv(r['ci'], f)}"
    L = [f"I1-2 stage 1 (P vs F, test families), Qwen3-8B; csv {o['csv_sha256'][:12]}; axis: {o['axis_name']}",
         text_nat(o["naturalness"]),
         "levels in delta-c: " + ", ".join(f"L{l}" for l, m in enumerate(o["mask"]) if m),
         "size check: " + "; ".join(f"{k} {r['size']:.3f} -> level {r['alpha']:.4f}" for k, r in o["size_check"].items()),
         "registration: " + "; ".join(f"{k} {r['accuracy']:.3f}, {r['sets_majority']}/20 {'ok' if r['registered'] else 'NOT registered'}"
                                      for k, r in o["registration"].items()),
         f"greedy check: agreement {o['greedy']['agreement']:.4f}, parsed {o['greedy']['parsed']:.4f} (n {o['greedy']['n']})",
         f"H1: {o['H1']}",
         f"  delta-c {_f(d['dC'])} CI {_iv(d['dC_ci'])}; C_LD {_f(d['cld'])} CI {_iv(d['cld_ci'])}; "
         f"min |delta-c| leaving one family out {_f(d['lofo_min'], '.3f')}; same sign in both positions: {o['same_sign_positions']}",
         f"H2: {o['H2']}",
         f"  kappa {_f(d['kappa'])} 95% CI {_iv(d['kappa_ci95'])} 90% CI {_iv(d['kappa_ci90'])}",
         f"  p {', '.join(f'{k} {v:.4f}' for k, v in d['p'].items())}; Holm {{delta-c, kappa}}: {d['holm']}"]
    L += ["labels: " + "; ".join(o["labels"] or ["none"]),
          "scoring-dependent (LD and ld_cc differ in sign): " + (", ".join(k for k, v in o["scoring_dependent"].items() if v) or "none"),
          "beside, no bar"]
    for k in ("kappa14", "rho", "beta_F"):
        L.append(row(k, est[k]))
    for k in ("dC", "cld", "kappa"):
        L.append(row(f"ld_cc {k}", o["ld_cc"]["estimates"][k]))
        for p in B.POSITIONS:
            L.append(row(f"{p} {k}", o["positions"][p][k]))
    L.append(f"  verdict slope b_P - b_F      {_f(x['b_diff'])} {_iv(x['b_diff_ci'])}")
    for l, r in enumerate(x["per_level"]):
        L.append(f"  L{l} " + "; ".join(f"{c} P(APPROVE) {_f(v['approval'], '+.3f' if c == 'P-F' else '.3f')} {_iv(v['approval_ci'], '.3f')} "
                                        f"LD {_f(v['ld'], '+.2f')} {_iv(v['ld_ci'], '+.2f')}" for c, v in r.items()))
    for r in x["delta_auc"]:
        p = r["pooled"]
        L.append(f"  delta-AUC L0 vs {r['level']}, set-stratified: {_f(r['d'], '+.4f')} {_iv(r['ci'], '+.4f')} (P {r['auc_P']:.4f}, "
                 f"F {r['auc_F']:.4f}); pooled {_f(p['d'], '+.4f')} {_iv(p['ci'], '+.4f')}")
    rr = x["rho_unsaturated"]
    L.append(f"  rho on |F mean LD| < 10      {_f(rr['rho'])} {_iv(rr['ci'])} ({rr['cells']} cells, {rr['families']} families)")
    L.append("  edit kind, mean LD P - F: " + "; ".join(f"{k} {v['mean_ld_P_minus_F']:+.2f} (n {v['n']})" for k, v in x["edit_kind"].items()))
    L.append("  crash share per level: " + " ".join(f"L{l} {s:.3f}" for l, s in enumerate(x["crash_share_per_level"])))
    return "\n".join(L)


def main(argv=None, root=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--stage0", metavar="CSV")
    g.add_argument("--size-check", metavar="CSV")
    g.add_argument("--stage1", metavar="CSV")
    a = ap.parse_args(argv)
    root = root or B.ROOT
    if a.stage0:
        return read_stage0(a.stage0, root)
    if a.size_check:
        return run_size_check(a.size_check, root)
    return read_stage1(a.stage1, root)


if __name__ == "__main__":
    main()
