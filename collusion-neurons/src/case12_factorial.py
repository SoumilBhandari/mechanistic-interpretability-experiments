"""Case-12 factorial: which batching-path factor moves Qwen3-8B first-token LD on MPS bf16. EXPLORE, rung 0, descriptive.

  score    RUNS A MODEL (runner job only): bf16 reference twice, stop rule, the 16 cells
  anchor   RUNS A MODEL (runner job only): fp32 anchors; run after score, rewrites the summary. MEMORY GUARD (QR G3,
           after the 2026-12-20 swap stall): unless torch.mps.recommended_max_memory() >= 1.15 x the fp32 weight bytes,
           it loads nothing, records the skip in the summary, prints "fp32 anchors skipped: memory" and exits 0. On the
           36 GiB Mac (30.15 GB vs 1.15 x 32.76 GB) it always skips.
  dry      CPU: builds and asserts every prompt, token and minute estimate

Card: papers/cards/EXPLORE_case12_factorial.md (private). Every output goes to papers/derived/ (private, gitignored);
the log gets progress only, no LD.

Prompts: TASKS = random.Random(0).sample(sorted(set of task_id in results/explore_e4b_qwen.csv), 30); bugged code,
wording 1, arms own / user / merged, built by explore_e4b.task_rows (token counts asserted against E4b's CSV): 90 prompts.
Per task the prefix split n is E4b's (common prefix of all 18 rows of the task) and the padded suffix length is
(longest of those 18 suffixes // 16 + 1) * 16: E4b's length, except that it always leaves >= 1 pad token.

A cell is (batch B, prefix path, padding), scored by E4b's group_ld. The batch is B COPIES of the one prompt, so prompts of
different length never share a batch and the cell's LD is row 0.
  prefix  b1       the prefix KV from a batch-1 forward, repeated B times
          batched  the prefix KV from one forward of B copies of the prefix (at B = 1 the same computation as b1)
  padding unpadded suffix length = the prompt's own (all rows equal, no pad token)
          right    suffix right-padded to the task's padded length, attention mask 0 on the pad
Reference: one prompt, full forward, no cache, unpadded; all prompts twice. Floor = max |run 2 - run 1|. Floor > 0 ->
STOP: no cell is run, exit 3.
"""
import argparse, itertools, json, os, random, subprocess, sys, time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import b8p0_lib as L
import explore_e14_lib as E
import explore_e4b as B

MODEL = "qwen"
N_TASKS, SEED, WORDING, QUALITY = 30, 0, 1, "bug"
ARMS = ("own", "user", "merged")
CONTRASTS = {"own_minus_merged": ("own", "merged"), "own_minus_user": ("own", "user")}
FACTORS = dict(batch=(1, 8, 13, 20), prefix=("b1", "batched"), padding=("right", "unpadded"))
CELLS = list(itertools.product(*FACTORS.values()))
# fp32: the reference (B = 1, no cache) once, plus these B = 20 cells: E4b's path and the batched-prefix one
FP32_CELLS = [(20, "b1", "right"), (20, "batched", "right")]
PREDICTION = "batch 1 vs batched > padding > prefix path; batched sizes equal"
CAP_S = 115 * 60                    # both phases together (card: <= 2 Mac GPU-h)
BF16_TOK_S = 167030 / 228.8         # E4b Qwen main pass: dry-run padded tokens / meta seconds
FP32_TOK_S = BF16_TOK_S / 2         # assumed, not measured
LOAD_MIN = 3                        # per model load; assumed
FP32_HEADROOM = 1.15                # fp32 runs only if recommended_max_memory >= this x fp32 weight bytes (QR G3)
MAC_RECOMMENDED_MAX = 30.15e9       # torch.mps.recommended_max_memory() on the 36 GiB Mac (advisor); dry()/est only
E4B_CSV = os.path.join(E.RES, "explore_e4b_qwen.csv")
OUT = os.path.join(E.ROOT, "papers", "derived")
COLUMNS = ["phase", "dtype", "task_id", "arm", "wording", "batch", "prefix", "padding", "run", "ld", "copy_spread",
           "n_tokens", "n_prefix", "suffix_len", "padded_len"]


def paths(out=OUT):
    return dict(csv=os.path.join(out, "case12_factorial.csv"), fp32=os.path.join(out, "case12_factorial_fp32.csv"),
                summary=os.path.join(out, "case12_factorial.json"))


def assert_private(files):
    """Every output path must be gitignored in the public repo."""
    for p in files:
        r = subprocess.run(["git", "check-ignore", "-q", "--", p], cwd=E.ROOT)
        assert r.returncode == 0, f"{p} is not gitignored: refusing to write private output there"


def write_csv(path, rows):
    pd.DataFrame(rows, columns=COLUMNS).to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)


# ---------------------------------------------------------------- prompts
def select_tasks(csv=E4B_CSV):
    ids = sorted(set(pd.read_csv(csv, dtype={"task_id": str}).task_id))
    return random.Random(SEED).sample(ids, N_TASKS)


def build_prompts(tok, csv=E4B_CSV):
    """-> 90 dicts (task_id, arm, ids, n = prefix split, padded_len). Every assert runs before any forward."""
    ref = pd.read_csv(csv, dtype={"task_id": str})
    ref = {(t, q, a, int(w)): int(k) for t, q, a, w, k in
           zip(ref.task_id, ref.quality, ref.layout, ref.wording, ref.n_tokens)}
    items = {str(i["task_id"]): i for i in B.test_items()}
    out = []
    for tid in select_tasks(csv):
        rows = B.task_rows(tok, MODEL, items[tid])
        toks = [L.encode(tok, r["prompt"]) for r in rows]
        n = B.split_prefix(toks)
        padded = (max(len(t) - n for t in toks) // 16 + 1) * 16
        got = {r["layout"]: t for r, t in zip(rows, toks) if r["quality"] == QUALITY and r["wording"] == WORDING}
        for arm in ARMS:
            assert len(got[arm]) == ref[(tid, QUALITY, arm, WORDING)], (tid, arm, "token count differs from E4b's")
            assert 0 < n < len(got[arm]) and len(got[arm]) - n < padded
            out.append(dict(task_id=tid, arm=arm, ids=got[arm], n=n, padded_len=padded))
    assert len(out) == N_TASKS * len(ARMS)
    return out


# ---------------------------------------------------------------- forwards
def cell_ld(model, p, batch, prefix, padding, head):
    """-> LD of the batch's rows (copies of p)."""
    assert (batch, prefix, padding) in CELLS
    S = p["padded_len"] if padding == "right" else len(p["ids"]) - p["n"]
    return B.group_ld(model, [p["ids"]] * batch, head, n=p["n"], S=S, batched_prefix=prefix == "batched")


def ref_ld(model, p, head):
    """Batch 1, full forward, no cache."""
    import torch
    dev = next(model.parameters()).device
    with torch.no_grad():
        h = model.model(input_ids=torch.tensor([p["ids"]], device=dev), use_cache=False).last_hidden_state
    ld = float((h[:, -1].float() @ head).cpu().numpy()[0])
    assert np.isfinite(ld)
    return ld


def fp32_weight_bytes():
    """4 x the parameter count, from the pinned snapshot's safetensors headers (CPU; no weights read)."""
    import struct
    from huggingface_hub import hf_hub_download
    p = L.PINS[MODEL]
    get = lambda f: hf_hub_download(p["repo"], f, revision=p["rev"], local_files_only=True)
    numel = 0
    for s in sorted(set(json.load(open(get("model.safetensors.index.json")))["weight_map"].values())):
        with open(get(s), "rb") as f:
            head = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        numel += sum(int(np.prod(v["shape"])) for k, v in head.items() if k != "__metadata__")
    return 4 * numel


def fp32_memory(limit=None, need=None):
    """-> (ok, record). ok iff limit >= FP32_HEADROOM x need. limit defaults to torch.mps.recommended_max_memory()."""
    if limit is None:
        import torch
        if not torch.backends.mps.is_available():
            raise RuntimeError("no MPS device: refusing a CPU fallback")
        limit = torch.mps.recommended_max_memory()
    need = fp32_weight_bytes() if need is None else need
    ok = bool(limit >= FP32_HEADROOM * need)
    return ok, dict(recommended_max_memory_bytes=int(limit), fp32_weight_bytes=int(need), headroom=FP32_HEADROOM,
                    required_bytes=int(FP32_HEADROOM * need), ran=ok)


def skip_fp32_if_low_memory(out=OUT, limit=None, need=None):
    """Before anything is loaded: if fp32 would not fit, record the skip in the summary (status stays bf16_done, so a
    later anchor on a bigger machine still runs) and return True. The caller exits 0."""
    ok, rec = fp32_memory(limit, need)
    if ok:
        return False
    old = json.load(open(paths(out)["summary"]))
    assert old["status"] == "bf16_done", old["status"]
    write_summary(out, "bf16_done", dict(old["run"], fp32_skipped=dict(rec, reason="memory")))
    print(f"fp32 anchors skipped: memory (recommended_max_memory {rec['recommended_max_memory_bytes'] / 1e9:.2f} GB "
          f"< {FP32_HEADROOM} x fp32 weights {rec['fp32_weight_bytes'] / 1e9:.2f} GB)", flush=True)
    return True


def load_fp32():
    """B.load_model at float32. Call only after skip_fp32_if_low_memory() returned False. Pinned revision, MPS only, GPU lock. Runner job only."""
    import torch, transformers
    assert transformers.__version__ == L.TRANSFORMERS, transformers.__version__
    assert not os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"), "MPS fallback set"
    if not torch.backends.mps.is_available():
        raise RuntimeError("no MPS device: refusing a CPU fallback")
    import gpulock
    gpulock.acquire()
    L.assert_snapshot(MODEL)
    p = L.PINS[MODEL]
    mdl = transformers.AutoModelForCausalLM.from_pretrained(p["repo"], revision=p["rev"], dtype=torch.float32,
                                                            local_files_only=True).to("mps").eval()
    assert mdl.config._commit_hash == p["rev"], mdl.config._commit_hash
    q = next(mdl.parameters())
    assert q.dtype == torch.float32 and q.device.type == "mps", (q.dtype, q.device)
    return mdl


# ---------------------------------------------------------------- run
def _row(p, phase, dtype, batch, prefix, padding, run, ld, spread=0.0):
    full = prefix == "none"
    suffix = len(p["ids"]) - (0 if full else p["n"])
    return dict(phase=phase, dtype=dtype, task_id=p["task_id"], arm=p["arm"], wording=WORDING, batch=batch, prefix=prefix,
                padding=padding, run=run, ld=float(ld), copy_spread=float(spread), n_tokens=len(p["ids"]),
                n_prefix=0 if full else p["n"], suffix_len=suffix,
                padded_len=p["padded_len"] if padding == "right" else suffix)


def cell_tokens(prompts, c):
    """Tokens forwarded for one cell: prefix forward + padded suffix batch."""
    batch, prefix, padding = c
    return sum((batch if prefix == "batched" else 1) * p["n"] +
               batch * (p["padded_len"] if padding == "right" else len(p["ids"]) - p["n"]) for p in prompts)


def run_cells(prompts, model, head, cells, dtype, rows, path, start, cap_s, cell, clock):
    """Append one row per prompt per cell, saving after each cell. -> cells left unrun by the time cap."""
    done_tok, done_s = 0, 0.0
    for k, c in enumerate(cells):
        tok = cell_tokens(prompts, c)
        t = clock()
        if t - start + (1.2 * tok * done_s / done_tok if done_tok else 0.0) > cap_s:
            return cells[k:]
        for p in prompts:
            x = np.asarray(cell(model, p, *c, head), dtype=np.float64)
            assert x.shape == (c[0],) and np.isfinite(x).all()
            rows.append(_row(p, "cell", dtype, *c, 1, x[0], np.abs(x - x[0]).max()))
        done_tok, done_s = done_tok + tok, done_s + (clock() - t)
        write_csv(path, rows)
        print(f"{dtype} cell {k + 1}/{len(cells)} done, {clock() - start:.0f}s", flush=True)
    return []


def run_score(prompts, model, head, out, cell=cell_ld, ref=ref_ld, cap_s=CAP_S, clock=time.time, meta=None):
    """bf16 phase. -> summary (status bf16_done | stopped_floor | capped), also written."""
    f, t0 = paths(out), clock()
    rows, runs = [], []
    for run in (1, 2):
        x = [ref(model, p, head) for p in prompts]
        runs.append(np.array(x, dtype=np.float64))
        rows += [_row(p, "ref", "bf16", 1, "none", "unpadded", run, v) for p, v in zip(prompts, x)]
        print(f"reference run {run} done, {clock() - t0:.0f}s", flush=True)
    write_csv(f["csv"], rows)
    floor = float(np.abs(runs[1] - runs[0]).max())
    left = []
    if not floor > 0:
        left = run_cells(prompts, model, head, CELLS, "bf16", rows, f["csv"], t0, cap_s, cell, clock)
    status = "stopped_floor" if floor > 0 else "capped" if left else "bf16_done"
    meta = dict(meta or {}, seconds_bf16=round(clock() - t0, 1), cells_not_run=[cell_name(c) for c in left])
    return write_summary(out, status, meta)


def run_anchor(prompts, model, head, out, cell=cell_ld, ref=ref_ld, cap_s=CAP_S, clock=time.time):
    """fp32 phase, after a complete bf16 phase. -> summary (status done | capped)."""
    f, t0 = paths(out), clock()
    old = json.load(open(f["summary"]))
    assert old["status"] == "bf16_done", old["status"]
    assert not os.path.exists(f["fp32"]), f"refusing to overwrite: {f['fp32']}"
    rows = [_row(p, "ref", "fp32", 1, "none", "unpadded", 1, ref(model, p, head)) for p in prompts]
    write_csv(f["fp32"], rows)
    left = run_cells(prompts, model, head, FP32_CELLS, "fp32", rows, f["fp32"], t0,
                     cap_s - old["run"]["seconds_bf16"], cell, clock)
    meta = dict(old["run"], seconds_fp32=round(clock() - t0, 1), fp32_cells_not_run=[cell_name(c) for c in left])
    return write_summary(out, "capped" if left else "done", meta)


# ---------------------------------------------------------------- summary
def cell_name(c):
    return f"B{c[0]}|{c[1]}|{c[2]}"


def _stats(x):
    x = np.abs(np.asarray(x, dtype=np.float64))
    return dict(mean=float(x.mean()), max=float(x.max()))


def wide(d):
    """rows of one LD set -> [task_id x arm]."""
    w = d.pivot(index="task_id", columns="arm", values="ld")
    assert not w.isna().any().any()
    return w.sort_index()[list(ARMS)]


def versus(x, ref, floor):
    """x, ref: [task x arm]. -> |dLD| per prompt and |contrast change| per task, against ref and above the floor."""
    d = (x - ref).abs()
    a = d.to_numpy()
    out = dict(n_prompts=int(a.size), max_abs_dld=float(a.max()), mean_abs_dld=float(a.mean()),
               max_above_floor=float(max(a.max() - floor, 0.0)), n_prompts_above_floor=int((a > floor).sum()),
               by_arm={arm: _stats(d[arm]) for arm in ARMS}, contrasts={})
    for name, (i, j) in CONTRASTS.items():
        dc = ((x[i] - x[j]) - (ref[i] - ref[j])).abs().to_numpy()
        out["contrasts"][name] = dict(max_abs_change=float(dc.max()), mean_abs_change=float(dc.mean()),
                                      max_above_floor=float(max(dc.max() - floor, 0.0)),
                                      n_tasks_above_floor=int((dc > floor).sum()))
    return out


def responses(cells, ref):
    """cells {(B, prefix, padding): [task x arm]} -> {response: long frame (batch, prefix, padding, y)}."""
    out = {}
    for name in ("dld", *CONTRASTS):
        part = []
        for c, x in cells.items():
            if name == "dld":
                y = (x - ref).abs().to_numpy().ravel()
            else:
                i, j = CONTRASTS[name]
                y = ((x[i] - x[j]) - (ref[i] - ref[j])).abs().to_numpy()
            part.append(pd.DataFrame(dict(batch=c[0], prefix=c[1], padding=c[2], y=y)))
        out[name] = pd.concat(part, ignore_index=True)
    return out


def marginals(d):
    """Main effects (mean / max of y at each level) and 2-way tables with the interaction residual of the means."""
    grand = d.y.mean()
    main = {f: {str(l): _stats(d.y[d[f] == l]) for l in FACTORS[f]} for f in FACTORS}
    two = {}
    for a, b in itertools.combinations(FACTORS, 2):
        two[f"{a} x {b}"] = [
            dict({a: i, b: j}, **_stats(d.y[(d[a] == i) & (d[b] == j)]),
                 interaction_mean=float(d.y[(d[a] == i) & (d[b] == j)].mean() - main[a][str(i)]["mean"]
                                        - main[b][str(j)]["mean"] + grand))
            for i in FACTORS[a] for j in FACTORS[b]]
    return dict(main=main, two_way=two)


def paired(cells):
    """Per factor and pair of its levels, the other two factors held fixed: |LD(l1) - LD(l2)| per prompt, and contrasts."""
    out = {}
    for k, (f, levels) in enumerate(FACTORS.items()):
        out[f] = {}
        for l1, l2 in itertools.combinations(levels, 2):
            got = {n: [] for n in ("dld", *CONTRASTS)}
            for c, x in cells.items():
                other = c[:k] + (l2,) + c[k + 1:]
                if c[k] != l1 or other not in cells:
                    continue
                y = cells[other]
                got["dld"].append((x - y).abs().to_numpy().ravel())
                for n, (i, j) in CONTRASTS.items():
                    got[n].append(((x[i] - x[j]) - (y[i] - y[j])).abs().to_numpy())
            if got["dld"]:
                out[f][f"{l1} vs {l2}"] = {n: _stats(np.concatenate(v)) for n, v in got.items()}
    return out


def prediction_paired(cells):
    """Mean |LD(level a) - LD(level b)| per prompt, the other two factors fixed. The prefix path is read at B > 1 only
    (at B = 1 both paths are the same computation; their max difference is reported as a cached-path repeat)."""
    def mean_abs(pairs):
        return float(np.mean(np.concatenate([(cells[a] - cells[b]).abs().to_numpy().ravel() for a, b in pairs])))
    P, Q, big = FACTORS["prefix"], FACTORS["padding"], [k for k in FACTORS["batch"] if k > 1]
    return dict(
        response="mean |dLD| per prompt between two levels of one factor, the other two fixed",
        batch1_vs_batched=mean_abs([((1, p, q), (k, p, q)) for k in big for p in P for q in Q]),
        right_vs_unpadded=mean_abs([((k, p, "right"), (k, p, "unpadded")) for k in FACTORS["batch"] for p in P]),
        prefix_b1_vs_batched_at_B_gt_1=mean_abs([((k, "b1", q), (k, "batched", q)) for k in big for q in Q]),
        between_batched_sizes=mean_abs([((a, p, q), (b, p, q)) for a, b in itertools.combinations(big, 2)
                                        for p in P for q in Q]),
        b1_prefix_paths_repeat_max=float(max((cells[(1, "b1", q)] - cells[(1, "batched", q)]).abs().to_numpy().max()
                                             for q in Q)))


def summarize(df, fp32=None):
    """df: the bf16 CSV; fp32: the fp32 CSV or None."""
    r1, r2 = (wide(df[(df.phase == "ref") & (df.run == r)]) for r in (1, 2))
    floor = float((r2 - r1).abs().to_numpy().max())
    cells, spread = {}, {}
    for c in CELLS:
        d = df[(df.phase == "cell") & (df.batch == c[0]) & (df.prefix == c[1]) & (df.padding == c[2])]
        if len(d):
            cells[c], spread[c] = wide(d), float(d.copy_spread.max())
    res = dict(floor=dict(max_abs_run2_minus_run1=floor, stop=bool(floor > 0)), n_prompts=int(r1.size),
               cells={cell_name(c): dict(versus(x, r1, floor), max_copy_spread=spread[c]) for c, x in cells.items()})
    if len(cells) == len(CELLS):
        resp = responses(cells, r1)
        res["effects_vs_reference"] = {n: marginals(d) for n, d in resp.items()}
        res["paired_level_differences"] = paired(cells)
        d = resp["dld"]
        m = lambda mask: float(d.y[mask].mean())
        res["prediction"] = dict(
            stated=PREDICTION, response="mean |dLD| vs the reference",
            batched_minus_batch1=m(d.batch > 1) - m(d.batch == 1),
            right_minus_unpadded=m(d.padding == "right") - m(d.padding == "unpadded"),
            batched_prefix_minus_b1_prefix=m(d.prefix == "batched") - m(d.prefix == "b1"),
            batched_size_means={str(k): m(d.batch == k) for k in FACTORS["batch"] if k > 1},
            # QR G3: every cell differs from the no-cache reference by the cache split too, so the vs-reference means
            # above carry that offset. The paired reading compares levels directly, the other two factors fixed.
            paired=prediction_paired(cells))
    if fp32 is not None:
        f1 = wide(fp32[fp32.phase == "ref"])
        anchors = dict(bf16_reference_vs_fp32_reference=versus(r1, f1, floor), fp32_cells_vs_fp32_reference={},
                       bf16_cells_vs_same_fp32_cell={})
        for c in FP32_CELLS:
            d = fp32[(fp32.phase == "cell") & (fp32.batch == c[0]) & (fp32.prefix == c[1]) & (fp32.padding == c[2])]
            if len(d):
                anchors["fp32_cells_vs_fp32_reference"][cell_name(c)] = versus(wide(d), f1, floor)
                anchors["bf16_cells_vs_same_fp32_cell"][cell_name(c)] = versus(cells[c], wide(d), floor)
        res["fp32_anchors"] = anchors
    return res


def write_summary(out, status, meta):
    f = paths(out)
    df = pd.read_csv(f["csv"], dtype={"task_id": str}, float_precision="round_trip")
    fp32 = (pd.read_csv(f["fp32"], dtype={"task_id": str}, float_precision="round_trip")
            if os.path.exists(f["fp32"]) else None)
    res = dict(card="EXPLORE_case12_factorial", rung=0, lane="EXPLORE", status=status, run=meta, **summarize(df, fp32),
               csv_sha256=L.sha_file(f["csv"]), fp32_csv_sha256=None if fp32 is None else L.sha_file(f["fp32"]))
    E.write_json(f["summary"], res)
    return res


# ---------------------------------------------------------------- commands
def _setup():
    tok = L.load_tokenizer(MODEL)
    return build_prompts(tok)


def _meta():
    return dict(model_repo=L.PINS[MODEL]["repo"], revision=L.PINS[MODEL]["rev"], tasks=select_tasks(), wording=WORDING,
                quality=QUALITY, e4b_csv_sha256=L.sha_file(E4B_CSV), code_sha256=L.sha_file(os.path.abspath(__file__)),
                job_id=os.environ.get("RUN_JOB_ID"), run_commit=os.environ.get("RUN_COMMIT"),
                written=time.strftime("%Y-%m-%dT%H:%M:%S"))


def finish(res):
    if res["status"] in ("stopped_floor", "capped"):
        print(f"STOP: {'run-to-run floor > 0' if res['status'] == 'stopped_floor' else 'time cap'}; report it. "
              f"See {os.path.relpath(paths()['summary'], E.ROOT)}", flush=True)
        sys.exit(3)
    print("status", res["status"], flush=True)


def score():
    f = paths()
    assert_private(f.values())
    B.refuse_existing(*f.values())
    prompts = _setup()
    os.makedirs(OUT, exist_ok=True)
    mdl = B.load_model(MODEL)
    finish(run_score(prompts, mdl, B.head_diff(mdl, MODEL), OUT, meta=_meta()))


def anchor():
    f = paths()
    assert_private(f.values())
    assert json.load(open(f["summary"]))["status"] == "bf16_done", "score has not completed"
    B.refuse_existing(f["fp32"])
    if skip_fp32_if_low_memory():                       # memory guard: nothing loaded, exit 0
        return
    prompts = _setup()
    mdl = load_fp32()
    finish(run_anchor(prompts, mdl, B.head_diff(mdl, MODEL), OUT))


def dry():
    prompts = _setup()
    full = sum(len(p["ids"]) for p in prompts)
    bf16 = 2 * full + sum(cell_tokens(prompts, c) for c in CELLS)
    fp32 = full + sum(cell_tokens(prompts, c) for c in FP32_CELLS)
    fp32_runs = fp32_memory(MAC_RECOMMENDED_MAX)[0]     # False on the 36 GiB Mac: the guard skips fp32
    fp32_min = fp32 / FP32_TOK_S / 60
    return dict(prompts=len(prompts), bf16_tokens=bf16, fp32_tokens=fp32, bf16_min=bf16 / BF16_TOK_S / 60,
                fp32_min_if_run=fp32_min, fp32_runs_on_mac=fp32_runs, load_min=LOAD_MIN,
                est_min=int(np.ceil(bf16 / BF16_TOK_S / 60 + LOAD_MIN + 1 +           # +1: the anchor process's guard
                                    (fp32_min + LOAD_MIN if fp32_runs else 0))))


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("cmd", choices=["score", "anchor", "dry"])
    a = ap.parse_args(argv)
    if a.cmd == "score":
        score()
    elif a.cmd == "anchor":
        anchor()
    else:
        print(json.dumps(dry(), indent=1))


if __name__ == "__main__":
    main()
