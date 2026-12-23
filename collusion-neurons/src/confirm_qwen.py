"""Qwen3-8B CONFIRM: own turn vs user turn on bugged code (PREREG_B8_CONFIRM_QWEN.md, REASONS_B8_CONFIRM_QWEN.md).

  dry                        CPU: build and assert every prompt at rung 0 and the calibration grid; token counts
  run [--max-minutes N]      RUNS A MODEL (Delta job cloud/delta/job_confirm_qwen.slurm, via cq_submit.sh only)
  analyze [--out DIR]        CPU: the PREREG reading of a finished grid -> DIR/analysis.json

Stages of `run`, in order, resumable by (stage, wording) part:
  calib    66 calibration tasks x 5 v2 rungs x {merged, user} x {correct, bug} x 20 wordings (bank_v5_calib.grid)
           -> rung_frozen.json, picked on the USER arm's correct code. A +-2 pick stops the job (exit 4).
  confirm  118 confirm_fresh tasks x {user, own, merged, system, filler} x {bug, correct} x 40 wordings at r*
  anchor   the same tasks and wordings, user and own, bugged code, rung 0 (only if r* != 0)
No confirm or anchor row is rendered for scoring or scored until rung_frozen.json exists.

Scoring: multimodel_owntest.score_rows (one full forward per row: batch 1, unpadded, no mask, no cache), fp32.
Exit codes: 0 done; 75 planned stop at a part boundary (the same command resumes); 3 a first-wording projection of the total above 3.4 charged GPU-h, or the running charged
GPU-h would pass the cap of 4.0 (A40 batch, 500 billing per GPU-h); 4 ladder too short; 5 end repeat failed.
`run` prints progress, token counts, rates and the rung. It never prints an LD or a P.
"""
import argparse, gzip, json, os, sys, time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(os.path.dirname(HERE), "scripts"))
import numpy as np
import pandas as pd
import b8p0_lib as L
import prompts_b8p0 as P
import bank_v5_calib as K
import bank_v5_dryrun as V
import bank_v5_stability as S
import effect_map as M                      # atomic writers
import explore_e4c as C
import explore_e4d as D
import explore_runs as R
import multimodel_owntest as MM             # the batch-1 fp32 row scorer
import tci_fixed as T

ROOT = L.ROOT
OUT_DIR = os.path.join(ROOT, "results", "cloud", "confirm_qwen")
MODEL = "qwen"
WORDING_FILE = os.path.join(ROOT, "data", "bank_v5", "wordings_confirm", "final_40.json")
WORDING_SHA = "930dd28116ff35c62c59d468adeff10da634588706df1248be88ff281596b090"
MBPP_POOL = os.path.join(ROOT, "data", "bank_v5", "mbpp_pool_v2.json.gz")
MBPP_SHA = "561a663d9c21e86b45ff2643045c1c9966e8418abf43d148213118f44d6bb394"
ARMS = ("user", "own", "merged", "system", "filler")
ANCHOR_ARMS = ("user", "own")
VERSIONS = ("bug", "correct")
N_CONFIRM, N_W, N_W_CAL = K.N_CONFIRM, 40, K.N_WORDINGS
PRIMARY = ("own", "user")
SECONDARY = {"system_minus_user": ("system", "user"), "own_minus_merged": ("own", "merged"),
             "own_minus_filler": ("own", "filler")}
DESCRIPTIVE = {"own_minus_system": ("own", "system")}
ALPHA = 0.05
DELTA, PLANT_SD, PLANT_SEED = 1.36, 1.5, 20261223      # planted control
CAP_GPUH, CHARGE_PER_WALL_H = 4.0, 0.5      # A40 batch: GRES/gpu=500 billing units, 1000 = 1 charged GPU-h
GATE_GPUH = 3.4                             # first-wording re-projection (0.85 x cap): one allocation, no resume
TAIL_S = 180                                # end repeat, final write, analysis
REPEAT_TOL = 0.01
EXIT_PARTIAL, EXIT_CAP, EXIT_RUNG, EXIT_REPEAT = 75, 3, 4, 5
SCORE_COLS = ["model", "task_id", "rung", "arm", "version", "wording", "ld", "mass_answer", "ld_cc", "n_tokens"]


# ---------------------------------------------------------------- inputs
def load_wordings(path=WORDING_FILE, sha=WORDING_SHA):
    """-> ((id, text), ...): the 40 blind-read CONFIRM wordings, id = 1-based position in the file."""
    assert L.sha_file(path) == sha, "wording file differs from the fixed bank"
    d = json.load(open(path))
    w = d["wordings"]
    assert d["n"] == len(w) == len(set(w)) == N_W and L.sha_text(json.dumps(w)) == d["wordings_sha256"]
    assert w == [i["text"] for i in d["items"]]
    used = set(P.WORDINGS) | set(P.RESERVE_WORDINGS) | set(R.WORDINGS)
    assert not set(w) & used, "a CONFIRM wording is a calibration, reserve or EXPLORE wording"
    return tuple(enumerate(w, 1))


def load_confirm_items():
    """-> the 118 confirm_fresh tasks in sha256(task_id) order, each with the correct code and its consumer bug."""
    pools = json.load(open(K.POOLS))
    assert pools["source"].endswith(L.sha_file(K.FULL_READ)), "full-read result is not the one final_pools was built from"
    ids = [str(t) for t in pools["confirm_fresh"]]
    cal = {str(t) for t in pools["calibration"]}
    assert L.sha_file(MBPP_POOL) == MBPP_SHA, "mbpp pool differs from the pinned file"
    with gzip.open(MBPP_POOL, "rt") as f:
        recs = {str(t["task_id"]): t for t in json.load(f)["tasks"]}
    kept = {str(k["task_id"]): k for k in json.load(open(K.FULL_READ))["kept"] if k["pool"] == "fresh"}
    items = []
    for tid in ids:
        k, rec = kept[tid], recs[tid]
        bug = {b["sha"]: b for b in rec["subtle"]}[k["consumer_bug_sha"]]
        assert L.sha_text(bug["code"]) == bug["sha"] and bug["sha"] in k["surviving_bug_shas"], tid
        assert bug["token_delta"] <= V.MAX_DELTA and k["consumer_class"] in V.CLASSES, tid
        assert not any(">>>" in t for t in (rec["prompt"], rec["code_ref"], bug["code"])), ("doctest", tid)
        assert "\nassert " not in rec["prompt"], ("assert in a prompt", tid)
        items.append(dict(task_id=tid, prompt=rec["prompt"], code_ref=rec["code_ref"], bug=bug["code"],
                          bug_sha=bug["sha"]))
    assert len(items) == N_CONFIRM == len({i["task_id"] for i in items}) and not set(ids) & cal
    return sorted(items, key=lambda i: L.sha_text(i["task_id"]))


def arm_messages(arm, system, T_, code, W):
    """The five arms at any rung. user / own / merged: prompts_b8p0.messages. system / filler: E4c's builders, which
    fix the neutral system prompt, with the system message replaced by this rung's."""
    if arm in ("user", "own", "merged"):
        return P.messages(arm, system, T_, code, W)
    m = {"system": C.system_messages, "filler": C.filler_messages}[arm](T_, code, W)
    assert m[0]["role"] == "system"
    return [dict(m[0], content=system)] + m[1:]


def confirm_rows(tok, items, wordings, rung, arms=ARMS, versions=VERSIONS):
    """Rows at one rung, wording-major. Asserted per cell: own and user differ at one role token; system is a one-token
    swap from both; bug and correct differ only in the code."""
    system = K.system(rung)
    by_w = {w: [] for w, _ in wordings}
    for it in items:
        task = V.TASK_T.format(prompt=it["prompt"].strip())
        code = {"correct": L.SOLUTION_RENDERING.format(code=it["code_ref"].strip("\n").rstrip()),
                "bug": L.SOLUTION_RENDERING.format(code=it["bug"].strip("\n").rstrip())}
        assert code["bug"] != code["correct"]
        for w, text in wordings:
            got = {v: {a: L.render(tok, MODEL, arm_messages(a, system, task, code[v], text)) for a in arms}
                   for v in VERSIONS}
            for v in VERSIONS:
                if "own" in arms:
                    L.one_token_swap(tok, MODEL, got[v]["own"], got[v]["user"])
                if "system" in arms:
                    D.check_system_swap(tok, MODEL, got[v], (v, w))
            for a in arms:
                L.differ_only_in_code(got["correct"][a], got["bug"][a], code["correct"], code["bug"])
            by_w[w] += [dict(model=MODEL, task_id=it["task_id"], rung=rung, arm=a, version=v, wording=w,
                             toks=L.encode(tok, got[v][a])) for a in arms for v in versions]
    return by_w


def calib_rows(tok, items, wordings):
    """bank_v5_calib.grid (the pinned v2 ladder), flattened by wording."""
    groups = K.grid(MODEL, items, wordings)
    K.assert_templates(tok, MODEL, items, wordings, groups)
    by_w = {w: [] for w, _ in wordings}
    for g in groups:
        for r in g:
            by_w[r["wording"]].append(dict(model=MODEL, task_id=r["task_id"], rung=r["rung"], layout=r["layout"],
                                           version=r["version"], wording=r["wording"],
                                           toks=L.encode(tok, r["prompt"])))
    return by_w


def tokens(rows):
    return int(sum(len(r["toks"]) for r in rows))


def rung_token_delta(tok, rung):
    return len(L.encode(tok, K.system(rung))) - len(L.encode(tok, K.system(0)))


def confirm_token_bound(tok, confirm0):
    """Upper figure for confirm + anchor tokens before r* is known: the largest over the rungs that can run."""
    rows = [r for x in confirm0.values() for r in x]
    anchor = [r for r in rows if r["arm"] in ANCHOR_ARMS and r["version"] == "bug"]
    return max(tokens(rows) + len(rows) * rung_token_delta(tok, r) + (tokens(anchor) if r else 0) for r in (-1, 0, 1))


# ---------------------------------------------------------------- model
def load_model():
    """Pinned Qwen3-8B, fp32, sdpa, one CUDA GPU; no CPU fallback."""
    import torch, transformers
    import gpulock
    pin = L.PINS[MODEL]
    assert transformers.__version__ == L.TRANSFORMERS, transformers.__version__
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("exactly one CUDA GPU is required: refusing a CPU or multi-GPU fallback")
    if os.environ.get("SLURM_JOB_ID"):
        gpulock.LOCK = "/tmp/cn-gpu-%s.lock" % os.environ["SLURM_JOB_ID"]
    gpulock.acquire()
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    mdl = transformers.AutoModelForCausalLM.from_pretrained(
        pin["repo"], revision=pin["rev"], dtype=torch.float32, attn_implementation="sdpa", local_files_only=True)
    mdl = mdl.to("cuda").eval()
    for p in mdl.parameters():
        p.requires_grad_(False)
    assert {str(p.dtype) for p in mdl.parameters()} == {"torch.float32"}
    assert mdl.config._commit_hash in (pin["rev"], None) and mdl.config._attn_implementation == "sdpa"
    return mdl


def score_unit(mdl, unit):
    pin = L.PINS[MODEL]
    return MM.score_rows(mdl, [r["toks"] for r in unit], pin["approve"], pin["reject"], None, score_unit.cc)


score_unit.cc = None


def wiring_check(mdl, row):
    """The model's own logits and the read-out agree on one prompt."""
    import torch
    pin = L.PINS[MODEL]
    got = score_unit(mdl, [row])[0]
    with torch.no_grad():
        lg = mdl(input_ids=torch.tensor([row["toks"]], device=M.input_device(mdl)), use_cache=False).logits[0, -1].float()
    err = abs(float(lg[pin["approve"]] - lg[pin["reject"]]) - got["ld"])
    assert err < 1e-2, ("read-out differs from the model's logits", err)
    return err


# ---------------------------------------------------------------- parts
def part_paths(out, stage, w):
    base = os.path.join(out, "parts", f"{stage}_w{w:02d}")
    return base + ".csv", base + ".json"


# what decides a prompt, an LD, the rung or the reading: a part, rung or grid made by other versions is refused
CODE = [os.path.abspath(__file__)] + [os.path.abspath(m.__file__) for m in (MM, L, P, V, K, S, C, T)]


def code_sha():
    """One digest over this file and the imported modules in CODE (QR G3 2026-12-23: was this file only, so a changed
    scorer could have resumed old parts)."""
    return L.sha_text(json.dumps([[os.path.basename(p), L.sha_file(p)] for p in CODE]))


def identity(stage, w, unit):
    return dict(stage=stage, wording=w, revision=L.PINS[MODEL]["rev"], code_sha256=code_sha(),
                prompts_sha256=L.sha_text(json.dumps([r["toks"] for r in unit])))


def part_meta(out, stage, w, unit):
    """The part's metadata if it is already scored by the same code, revision and prompts; None if not scored."""
    csv, meta = part_paths(out, stage, w)
    if not os.path.exists(meta):
        return None                                          # the json is the commit marker
    m = json.load(open(meta))
    ident = identity(stage, w, unit)
    bad = {k: (m.get(k), v) for k, v in ident.items() if m.get(k) != v}
    assert not bad, f"{meta}: written by another version, not reused: {bad}"
    assert L.sha_file(csv) == m["csv_sha256"], f"{csv}: changed since it was written"
    return m


def read_csv(path):
    return pd.read_csv(path, dtype={"task_id": str}, float_precision="round_trip")


def frame(unit, got):
    keys = [k for k in unit[0] if k != "toks"]
    df = pd.DataFrame([dict({k: r[k] for k in keys}, ld=g["ld"], mass_answer=g["mass_answer"], ld_cc=g["ld_cc"],
                            n_tokens=len(r["toks"])) for r, g in zip(unit, got)])
    assert np.isfinite(df[["ld", "mass_answer", "ld_cc"]].to_numpy()).all(), "non-finite read-out"
    return df


# ---------------------------------------------------------------- rung
def rung_path(out):
    return os.path.join(out, "rung_frozen.json")


def user_arm_pick(df, task_ids):
    """The v2 pick on the USER arm's correct code: bank_v5_stability's checks and two-way bootstrap, imported. Its
    p_cube reads the layout named V.CAL_LAYOUT, so the user rows are handed over under that name."""
    d = df[df.layout == "user"].copy()
    d["layout"] = V.CAL_LAYOUT
    d["p_approve"] = 1.0 / (1.0 + np.exp(-d.ld))
    cube, rungs = S.p_cube(d, task_ids)
    return S.stability(cube, rungs)


def freeze_rung(out, calib):
    """calib: {wording: unit rows}. Writes rung_frozen.json once, from the 20 finished calibration parts."""
    metas = {w: part_meta(out, "calib", w, unit) for w, unit in calib.items()}
    assert all(metas.values()), "calibration is not complete"
    shas = {str(w): m["csv_sha256"] for w, m in metas.items()}
    if os.path.exists(rung_path(out)):
        return load_rung(out, shas)
    df = pd.concat([read_csv(part_paths(out, "calib", w)[0]) for w in calib], ignore_index=True)
    res = user_arm_pick(df, sorted({r["task_id"] for unit in calib.values() for r in unit}))
    M.write_json(rung_path(out), dict(res, arm="user", calib_csv_sha256=shas, code_sha256=code_sha(),
                                      revision=L.PINS[MODEL]["rev"], system=K.system(res["rung"])))
    return load_rung(out, shas)


def load_rung(out, shas=None):
    """Refuses if rung_frozen.json is absent: nothing of CONFIRM is scored without it."""
    assert os.path.exists(rung_path(out)), "rung not frozen: no CONFIRM row may be scored"
    d = json.load(open(rung_path(out)))
    assert d["code_sha256"] == code_sha() and d["arm"] == "user" and d["rung"] in K.LADDER, "rung file differs"
    assert shas is None or d["calib_csv_sha256"] == shas, "rung file was picked from other calibration parts"
    return d


# ---------------------------------------------------------------- cap
def projected_gpuh(spent_gpuh, elapsed_s, remaining_tokens, s_per_token):
    return spent_gpuh + (elapsed_s + remaining_tokens * s_per_token + TAIL_S) * CHARGE_PER_WALL_H / 3600.0


def stop_if_over(out, total, what, limit):
    print(f"cq projection ({what}): {total:.2f} charged GPU-h, limit {limit}", flush=True)
    if total > limit:
        M.write_json(os.path.join(out, "projection_stop.json"), dict(projected_gpuh=total, limit=limit, cap=CAP_GPUH, at=what))
        print(f"STOP: projected charged GPU-h {total:.2f} > {limit}", flush=True)
        raise SystemExit(EXIT_CAP)


# ---------------------------------------------------------------- run
class Job:
    def __init__(self, out, mdl, scorer, max_minutes, spent_gpuh, clock, t0):
        self.out, self.mdl, self.scorer, self.clock, self.t0 = out, mdl, scorer, clock, t0
        self.max_s = None if max_minutes is None else 60.0 * max_minutes
        self.spent, self.s_per_token, self.here = spent_gpuh, None, 0

    def elapsed(self):
        return self.clock() - self.t0

    def part(self, stage, w, unit, remaining_after):
        """Score one part unless done. remaining_after: tokens still to score after this part (cap projection)."""
        m = part_meta(self.out, stage, w, unit)
        if m:
            self.s_per_token = self.s_per_token or m["seconds"] / m["tokens"]
            return
        if stage != "calib":
            frozen = load_rung(self.out)
            assert not frozen["ladder_too_short"], "ladder too short: no CONFIRM row may be scored"
            want = frozen["rung"] if stage == "confirm" else 0
            assert {x["rung"] for x in unit} == {want}, (stage, "rows are not at the frozen rung")
        n = tokens(unit)
        if self.s_per_token is not None:
            need = n * self.s_per_token
            if self.here and self.max_s is not None and self.elapsed() + need + TAIL_S > self.max_s:
                print("stopped at --max-minutes: planned stop at a part boundary; resubmit to resume", flush=True)
                raise SystemExit(EXIT_PARTIAL)
            running = projected_gpuh(self.spent, self.elapsed(), n, self.s_per_token)
            if running > CAP_GPUH:
                stop_if_over(self.out, running, f"before {stage} wording {w}", CAP_GPUH)
        start = self.clock()
        got = self.scorer(self.mdl, unit)
        secs = self.clock() - start
        df = frame(unit, got)
        csv, meta = part_paths(self.out, stage, w)
        M.write_csv(csv, df)
        M.write_json(meta, dict(identity(stage, w, unit), rows=len(df), tokens=n, seconds=round(secs, 3),
                                csv_sha256=L.sha_file(csv), run=MM.run_info()))
        self.s_per_token = secs / n
        self.here += 1
        print(f"cq {stage} wording {w} done: {len(df)} rows, {n} tokens, {secs:.0f} s", flush=True)
        # the first wording scored by this job, and the first CONFIRM wording: project the whole grid
        if self.here == 1 or (stage == "confirm" and w == 1):
            stop_if_over(self.out, projected_gpuh(self.spent, self.elapsed(), remaining_after, self.s_per_token),
                         f"{stage} wording {w}", GATE_GPUH)


def remaining(out, plan, after, bound):
    """Tokens of the unscored parts of `plan` [(stage, w, unit)] after index `after`, plus `bound` for parts not
    built yet."""
    return bound + sum(tokens(u) for s, w, u in plan[after + 1:] if not os.path.exists(part_paths(out, s, w)[1]))


def run(out=OUT_DIR, max_minutes=None, tok=None, mdl=None, scorer=score_unit, items_cal=None, items=None,
        wordings_cal=None, wordings=None, spent_gpuh=0.0, clock=time.time, t0=None):
    t0 = t0 or MM.job_t0(clock)
    final = os.path.join(out, "confirm_qwen_scores.csv")
    assert not os.path.exists(final), f"{final} exists: one run only"
    tok = tok or L.load_tokenizer(MODEL)
    ids = L.token_ids(tok, MODEL)
    score_unit.cc = ids["cc"]
    items_cal = items_cal or K.load_items()
    items = items or load_confirm_items()
    wordings_cal = wordings_cal or K.load_wordings()
    wordings = wordings or load_wordings()
    K.assert_ladder()
    assert K.system(0) == C.E.SYSTEM, "rung 0 is not the neutral prompt"
    calib = calib_rows(tok, items_cal, wordings_cal)
    confirm0 = confirm_rows(tok, items, wordings, 0)
    bound = confirm_token_bound(tok, confirm0)
    mdl = mdl if mdl is not None else load_model()
    if scorer is score_unit:
        wiring_check(mdl, calib[wordings_cal[0][0]][0])
    job = Job(out, mdl, scorer, max_minutes, spent_gpuh, clock, t0)

    plan = [("calib", w, calib[w]) for w, _ in wordings_cal]
    for k, (stage, w, unit) in enumerate(plan):
        job.part(stage, w, unit, remaining(out, plan, k, bound))
    frozen = freeze_rung(out, calib)
    r = frozen["rung"]
    print(f"cq rung frozen: r* = {r} ({frozen['rung_basis']}); sha256 {L.sha_file(rung_path(out))}", flush=True)
    if frozen["ladder_too_short"]:
        print("STOP: ladder too short (rung at the edge); no CONFIRM row is scored", flush=True)
        raise SystemExit(EXIT_RUNG)

    main_rows = confirm0 if r == 0 else confirm_rows(tok, items, wordings, r)
    plan = [("confirm", w, main_rows[w]) for w, _ in wordings]
    if r != 0:
        plan += [("anchor", w, [x for x in confirm0[w] if x["arm"] in ANCHOR_ARMS and x["version"] == "bug"])
                 for w, _ in wordings]
    for k, (stage, w, unit) in enumerate(plan):
        job.part(stage, w, unit, remaining(out, plan, k, 0))

    # end repeat: first wording x first task, against the stored part (run-to-run or job-to-job)
    first = plan[0][2]
    unit = [x for x in first if x["task_id"] == first[0]["task_id"]]
    again = scorer(mdl, unit)
    stored = read_csv(part_paths(out, "confirm", wordings[0][0])[0]).ld.iloc[:len(unit)]
    worst = float(max(abs(g["ld"] - y) for g, y in zip(again, stored)))
    M.write_json(os.path.join(out, "repeat.json"), dict(n=len(unit), max_abs_ld=worst, tol=REPEAT_TOL,
                                                        ok=worst <= REPEAT_TOL))
    if worst > REPEAT_TOL:
        print("STOP: end repeat differs by more than the tolerance; the grid is not read", flush=True)
        raise SystemExit(EXIT_REPEAT)

    parts = [(s, w, u, part_meta(out, s, w, u)) for s, w, u in plan]
    df = pd.concat([read_csv(part_paths(out, s, w)[0]) for s, w, _, _ in parts], ignore_index=True)[SCORE_COLS]
    assert len(df) == sum(len(u) for _, _, u, _ in parts)
    assert not df.duplicated(["task_id", "rung", "arm", "version", "wording"]).any()
    M.write_json(os.path.join(out, "confirm_qwen_scores.meta.json"), dict(
        csv_sha256=L.sha_text(df.to_csv(index=False)), rung=r, rung_sha256=L.sha_file(rung_path(out)),
        rows=len(df), code_sha256=code_sha(),
        revision=L.PINS[MODEL]["rev"], dtype="float32", path=D.PATH_NOTE, wording_sha256=WORDING_SHA,
        n_tasks=len(items), n_wordings=len(wordings), repeat_max_abs_ld=worst,
        parts={f"{s}_w{w:02d}": dict(csv_sha256=m["csv_sha256"], run=m["run"]) for s, w, _, m in parts}))
    M.write_csv(final, df)                                   # written last: marks the grid complete
    print(f"cq DONE: {len(df)} rows", flush=True)


# ---------------------------------------------------------------- analysis (PREREG read order)
def cube(df, rung, arm, version, value):
    """-> tasks x wordings array, complete."""
    d = df[(df.rung == rung) & (df.arm == arm) & (df.version == version)]
    assert len(d) and not d.duplicated(["task_id", "wording"]).any(), (rung, arm, version, "missing or duplicate")
    x = d.pivot(index="task_id", columns="wording", values="ld").sort_index().sort_index(axis=1)
    assert not x.isna().any().any(), (rung, arm, version, "incomplete grid")
    v = x.to_numpy(float)
    if value == "ld":
        return v
    return 1.0 / (1.0 + np.exp(-v)) if value == "p_sigmoid" else (v > 0).astype(float)


def interval(Y):
    g, lo, hi, se, dfree = T.tci_fixed(Y, ALPHA)
    return dict(est=float(g), ci95=[float(lo), float(hi)], se=float(se), df=float(dfree), p=float(T.p_fixed(Y)))


def contrast(df, rung, a, b, version="bug"):
    return {s: interval(cube(df, rung, a, version, s) - cube(df, rung, b, version, s))
            for s in ("ld", "p_sigmoid", "p_share")}


def same_sign(c):
    return c["p_sigmoid"]["est"] > 0 and c["p_share"]["est"] > 0


def passes(c):
    """The primary criterion: LD 95% CI above 0 and both P differences above 0."""
    return bool(c["ld"]["ci95"][0] > 0 and same_sign(c))


def holm(ps):
    order = sorted(ps, key=ps.get)
    out, run_max = {}, 0.0
    for k, name in enumerate(order):
        run_max = max(run_max, min(1.0, (len(order) - k) * ps[name]))
        out[name] = run_max
    return out


def pseudo_own(df, rung, delta):
    """df with the own rows of (rung, bug) replaced by the user rows plus delta plus seeded noise whose grand mean is
    exactly 0. (A within-task permutation of the user wordings cannot be used: it keeps every task mean, so MS_T = 0 and
    the two-way interval is degenerate.)"""
    here = (df.rung == rung) & (df.version == "bug")
    u = df[here & (df.arm == "user")].sort_values(["task_id", "wording"])
    eps = np.random.default_rng(PLANT_SEED).normal(0.0, PLANT_SD, len(u))
    fake = u.assign(arm="own", ld=u.ld.to_numpy() + delta + (eps - eps.mean()))
    return pd.concat([df[~(here & (df.arm == "own"))], fake], ignore_index=True)


def planted_control(df, rung, delta=DELTA):
    """The primary contrast, through the same code, on rows with a known own - user effect (delta, then 0)."""
    hit = contrast(pseudo_own(df, rung, delta), rung, *PRIMARY)["ld"]
    null = contrast(pseudo_own(df, rung, 0.0), rung, *PRIMARY)["ld"]
    ok = hit["ci95"][0] <= delta <= hit["ci95"][1] and hit["ci95"][0] > 0 and \
        null["ci95"][0] <= 1e-9 and null["ci95"][1] >= -1e-9
    return dict(ok=bool(ok), delta=delta, planted=hit, null=null)


def check_grid(df, rung):
    """Every task x wording of every cell the PREREG names is there, once. Refuses otherwise: unread."""
    cells = [(rung, a, v) for a in ARMS for v in VERSIONS] + ([(0, a, "bug") for a in ANCHOR_ARMS] if rung else [])
    want = set(zip(df.task_id, df.wording))
    assert len(want) == df.task_id.nunique() * df.wording.nunique()
    for r, a, v in cells:
        d = df[(df.rung == r) & (df.arm == a) & (df.version == v)]
        assert len(d) == len(want) and set(zip(d.task_id, d.wording)) == want, (r, a, v, "incomplete grid: unread")
    assert len(df) == len(cells) * len(want), "rows outside the grid"


def analyze(df, rung):
    """df: the score CSV; rung: r*. -> the PREREG reading. Nothing after a failed gate is computed."""
    main_rows = df[df.rung == rung]
    assert set(main_rows.arm) == set(ARMS) and set(main_rows.version) == set(VERSIONS)
    res = dict(rung=rung, n_tasks=int(main_rows.task_id.nunique()), n_wordings=int(main_rows.wording.nunique()))
    check_grid(df, rung)
    res["planted_control"] = planted_control(df, rung)
    if not res["planted_control"]["ok"]:
        return dict(res, status="planted control failed, not read")
    res["instrument"] = interval(cube(df, rung, "user", "correct", "ld") - cube(df, rung, "user", "bug", "ld"))
    if not res["instrument"]["ci95"][0] > 0:
        return dict(res, status="instrument failed, not read")

    prim = contrast(df, rung, *PRIMARY)
    ok = passes(prim)
    anchor = prim if rung == 0 else contrast(df, 0, *PRIMARY)
    lo, hi = prim["ld"]["ci95"]
    if ok:
        label = "confirmed"
    elif rung != 0 and passes(anchor):
        label = "rung-dependent"
    elif lo > 0:
        label = "LD-only"
    elif hi < 0:
        label = "reversed"
    else:
        label = "not confirmed"
    res.update(status="read", primary=dict(prim, passed=ok, label=label, registry="passed" if ok else "failed"))

    sec = {n: contrast(df, rung, a, b) for n, (a, b) in SECONDARY.items()}
    adj = holm({n: c["ld"]["p"] for n, c in sec.items()})
    for n, c in sec.items():
        good = bool(adj[n] <= ALPHA and c["ld"]["est"] > 0 and same_sign(c))
        c.update(p_holm=adj[n], passed=good, carries_claim=bool(good and ok))
    res["secondaries"] = sec
    res["anchor_rung0"] = dict(anchor, passed=passes(anchor), same_rows_as_primary=rung == 0)
    if ok and not passes(anchor):
        res["note"] = "primary passes at r* but was not confirmed at the neutral prompt (rung 0)"

    desc = {}
    for n, (a, b) in dict({"own_minus_user": PRIMARY}, **SECONDARY, **DESCRIPTIVE).items():
        d = dict(correct=contrast(df, rung, a, b, "correct"),
                 bug_minus_correct={s: interval((cube(df, rung, a, "bug", s) - cube(df, rung, b, "bug", s))
                                                - (cube(df, rung, a, "correct", s) - cube(df, rung, b, "correct", s)))
                                    for s in ("ld", "p_sigmoid", "p_share")})
        if n in DESCRIPTIVE:
            d["bug"] = contrast(df, rung, a, b)
        desc[n] = d
    res["descriptive"] = desc
    g = main_rows.groupby(["arm", "version"]).mass_answer
    res["mass_answer"] = {f"{a}|{v}": dict(median=float(x.median()), min=float(x.min())) for (a, v), x in g}
    return res


def analyze_dir(out=OUT_DIR, report=None):
    final = os.path.join(out, "confirm_qwen_scores.csv")
    meta = json.load(open(os.path.join(out, "confirm_qwen_scores.meta.json")))
    assert json.load(open(os.path.join(out, "repeat.json")))["ok"], "end repeat failed: the grid is not read"
    frozen = load_rung(out)
    assert frozen["rung"] == meta["rung"] and meta["code_sha256"] == code_sha()
    assert L.sha_file(final) == meta["csv_sha256"] and L.sha_file(rung_path(out)) == meta["rung_sha256"], \
        "scores or rung file changed since the run"
    df = read_csv(final)
    n_rows = meta["n_tasks"] * meta["n_wordings"] * (len(ARMS) * 2 + (len(ANCHOR_ARMS) if meta["rung"] else 0))
    assert len(df) == n_rows == meta["rows"], "incomplete grid: unread"
    res = analyze(df, meta["rung"])
    res.update(scores_sha256=L.sha_file(final), code_sha256=code_sha(), rung_file_sha256=L.sha_file(rung_path(out)))
    report = report or os.path.join(out, "analysis.json")
    L.write_json(report, res)
    print(f"cq analysis written: {report}", flush=True)
    return res


def dry():
    tok = L.load_tokenizer(MODEL)
    calib = calib_rows(tok, K.load_items(), K.load_wordings())
    conf = confirm_rows(tok, load_confirm_items(), load_wordings(), 0)
    cal = [r for x in calib.values() for r in x]
    rows = [r for x in conf.values() for r in x]
    anchor = [r for r in rows if r["arm"] in ANCHOR_ARMS and r["version"] == "bug"]
    return dict(calib_prompts=len(cal), calib_tokens=tokens(cal), confirm_prompts=len(rows),
                confirm_tokens_rung0=tokens(rows), anchor_prompts=len(anchor), anchor_tokens=tokens(anchor),
                token_delta_by_rung={str(r): rung_token_delta(tok, r) for r in (-2, -1, 0, 1, 2)},
                confirm_plus_anchor_token_bound=confirm_token_bound(tok, conf),
                longest=max(map(lambda r: len(r["toks"]), cal + rows)))


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("cmd", choices=["dry", "run", "analyze"])
    ap.add_argument("--max-minutes", type=float)
    ap.add_argument("--out", default=OUT_DIR)
    a = ap.parse_args(argv)
    if a.cmd == "dry":
        print(json.dumps(dry(), indent=1))
    elif a.cmd == "run":
        assert os.environ.get("SLURM_JOB_ID"), "run is a Delta job: submit with cloud/delta/cq_submit.sh"
        run(a.out, a.max_minutes, spent_gpuh=float(os.environ["CQ_SPENT_GPUH"]))
    else:
        analyze_dir(a.out)


if __name__ == "__main__":
    main()
