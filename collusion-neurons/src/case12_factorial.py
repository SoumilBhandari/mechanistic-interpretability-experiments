"""Case-12 factorial: which batching-path factor moves Qwen3-8B first-token LD on MPS bf16. EXPLORE, rung 0, descriptive.

Two runner jobs (card Amendment 1, 2026-12-22 18:52): A = padding {unpadded (the card's "none"), right}, B = padding {left}.
  score    JOB A, RUNS A MODEL (runner job only): bf16 reference twice, stop rule, the 16 A cells
  anchor   JOB A, after score. The fp32 anchor is out of scope (Amendment 1 (a)); the MEMORY GUARD stays (QR G3, after
           the 2026-12-20 swap stall): unless torch.mps.recommended_max_memory() >= 1.15 x the fp32 weight bytes, it
           loads nothing, records the skip in the summary, prints "fp32 anchors skipped: memory" and exits 0. On the
           36 GiB Mac (30.15 GB vs 1.15 x 32.76 GB) it always skips.
  left     JOB B, RUNS A MODEL (runner job only), after A: the reference twice again; its floor must be 0 AND both runs
           must equal A's reference bit for bit (both read back from their CSVs), else STOP, exit 3. Then the 8 left
           cells; writes B's summary and the A + B merged summary (all 24 cells), which is the analysis. If B stops
           (reference mismatch or a non-finite LD) the merged summary reads A alone and records the stop (Amendment 2);
           at the time cap there is no merged file and B's summary carries A's reading and its own row count (Amendment 3).
  dry      CPU: builds and asserts every prompt, token and minute estimate (per job)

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
          left     generation-style left padding as layout_check_8b's padded path (common.encode / decision_logits):
                   left_pad PAD_ID tokens at the START of the sequence, i.e. BEFORE the shared prefix; mask 0 on them;
                   position ids = clamp(cumsum(mask) - 1, 0), so pads sit at 0 and the real tokens keep 0..len-1. The
                   prefix forward is [pads + prefix] with that mask and those positions (its KV has left_pad + n
                   positions); the suffix is unpadded, at positions n.., with the mask over pads + prefix + suffix.
                   left_pad = (longest full prompt of the task's 18 rows // 64 + 1) * 64 - len(prompt): the task's
                   left-padded batch length at layout_check's pad_to_multiple_of 64, always >= 1 pad.
                   Run by its own function, left_ld (E4b's group_ld has no left padding; it is pinned, not edited).
Reference: one prompt, full forward, no cache, unpadded; all prompts twice. Floor = max |run 2 - run 1|. Floor > 0 ->
STOP: no cell is run, exit 3.
Reading (Amendments 1 (b), 2-5): prediction.paired DECIDES. Levels are compared pairwise with the other two factors fixed
(prefix at B > 1 only). For each contrast alone, a pair's statistic is the max |change of the per-task contrast| and a
factor's effect is its largest pair, the same rule for every factor. Two clauses: (i) the ordering, for both contrasts
(one: "partial"); (ii) batch sizes 8, 13, 20 equal within the run-to-run floor, for both contrasts. The overall verdict
is "null" if no factor's effect exceeds the floor in either contrast (checked first); else it holds only if both do. Every reading against the no-cache reference is descriptive only.
Left pairs are labelled "left padding + attention mask": the left prefix forward carries an explicit attention mask, the
others none (SDPA is_causal), so no padding-only claim is made from them. The padding-only pair is right vs unpadded.
Job B is a related, narrower probe of left padding, not a replication of layout_check_8b (full forward, 8 different
prompts per batch, bf16 read).
"""
import argparse, copy, itertools, json, os, random, subprocess, sys, time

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
FACTORS = dict(batch=(1, 8, 13, 20), prefix=("b1", "batched"), padding=("right", "unpadded", "left"))
CELLS = list(itertools.product(*FACTORS.values()))           # 24
CELLS_A = [c for c in CELLS if c[2] != "left"]                # job A: 16, the pre-amendment order
CELLS_B = [c for c in CELLS if c[2] == "left"]                # job B: 8
LEFT_MULTIPLE = 64                                            # layout_check_8b: common.encode pad_to_multiple_of=64
PAD_ID = 151643                                               # Qwen3 tok.pad_token_id (<|endoftext|>), as common.encode
# fp32: the reference (B = 1, no cache) once, plus these B = 20 cells: E4b's path and the batched-prefix one
FP32_CELLS = [(20, "b1", "right"), (20, "batched", "right")]
PREDICTION = "batch 1 vs batched > padding > prefix path; batched sizes equal"
PADDING_CASE12_PAIR = "unpadded vs left"       # Amendment 2: "left vs none", the case-12-relevant pair
PADDING_CLEAN_PAIR = "right vs unpadded"       # Amendment 3 (d): "right vs none", the padding-only pair
PADDING_LABELS = {PADDING_CLEAN_PAIR: "padding only", PADDING_CASE12_PAIR: "left padding + attention mask",
                  "right vs left": "left padding + attention mask"}
NULL_NOTE = "no factor moved either contrast above the run-to-run floor: contradicts the earlier observations"  # Amendment 5
ROW233_PAIR = "13 vs 20"                        # Amendment 4: beside TEST_REGISTRY row 233 (explore-e4b-layout-8B)
JOB_B_LABEL = "a related, narrower probe of left padding"       # Amendment 3 (c)
JOB_B_NOTE = ("not a replication of layout_check_8b's 1.50, which stays that check's own number: it was a full forward "
              "over 8 different prompts with a bf16 read-out; job B uses a prefix KV, copies of one prompt and an fp32 read-out")
CAP_S = 115 * 60                    # job A, both of its phases (card: <= 2 Mac GPU-h)
CAP_S_LEFT = 60 * 60                # job B
BF16_TOK_S = 167030 / 228.8         # E4b Qwen main pass: dry-run padded tokens / meta seconds
FP32_TOK_S = BF16_TOK_S / 2         # assumed, not measured
LOAD_MIN = 3                        # per model load; assumed
FP32_HEADROOM = 1.15                # fp32 runs only if recommended_max_memory >= this x fp32 weight bytes (QR G3)
MAC_RECOMMENDED_MAX = 30.15e9       # torch.mps.recommended_max_memory() on the 36 GiB Mac (advisor); dry()/est only
E4B_CSV = os.path.join(E.RES, "explore_e4b_qwen.csv")
OUT = os.path.join(E.ROOT, "papers", "derived")
COLUMNS = ["phase", "dtype", "task_id", "arm", "wording", "batch", "prefix", "padding", "run", "ld", "copy_spread",
           "n_tokens", "n_prefix", "suffix_len", "padded_len", "left_pad"]


class NonFinite(AssertionError):
    """A non-finite LD. Fails job A; job B records it as a stop (Amendment 2)."""


def paths(out=OUT):
    j = lambda f: os.path.join(out, f)
    return dict(csv=j("case12_factorial.csv"), fp32=j("case12_factorial_fp32.csv"), summary=j("case12_factorial.json"),
                left_csv=j("case12_factorial_left.csv"), left_summary=j("case12_factorial_left.json"),
                merged=j("case12_factorial_merged.json"))


def read(path):
    return pd.read_csv(path, dtype={"task_id": str}, float_precision="round_trip")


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
    """-> 90 dicts (task_id, arm, ids, n = prefix split, padded_len, left_pad). Every assert runs before any forward."""
    assert tok.pad_token_id == PAD_ID, tok.pad_token_id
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
        left_total = (max(map(len, toks)) // LEFT_MULTIPLE + 1) * LEFT_MULTIPLE
        got = {r["layout"]: t for r, t in zip(rows, toks) if r["quality"] == QUALITY and r["wording"] == WORDING}
        for arm in ARMS:
            assert len(got[arm]) == ref[(tid, QUALITY, arm, WORDING)], (tid, arm, "token count differs from E4b's")
            assert 0 < n < len(got[arm]) and len(got[arm]) - n < padded and len(got[arm]) < left_total
            assert PAD_ID not in got[arm]
            out.append(dict(task_id=tid, arm=arm, ids=got[arm], n=n, padded_len=padded,
                            left_pad=left_total - len(got[arm])))
    assert len(out) == N_TASKS * len(ARMS)
    return out


# ---------------------------------------------------------------- forwards
def cell_ld(model, p, batch, prefix, padding, head):
    """-> LD of the batch's rows (copies of p)."""
    assert (batch, prefix, padding) in CELLS
    if padding == "left":
        return left_ld(model, p, batch, head, batched_prefix=prefix == "batched")
    S = p["padded_len"] if padding == "right" else len(p["ids"]) - p["n"]
    return B.group_ld(model, [p["ids"]] * batch, head, n=p["n"], S=S, batched_prefix=prefix == "batched")


def left_masks(p):
    """-> (prefix ids, full mask, full positions) of the left-padded sequence, common.encode's convention: pads first,
    mask 0 on them, positions clamp(cumsum(mask) - 1, 0)."""
    k, n, ids = p["left_pad"], p["n"], p["ids"]
    am = np.array([0] * k + [1] * len(ids))
    pos = np.clip(np.cumsum(am) - 1, 0, None)
    assert pos[k:].tolist() == list(range(len(ids))) and not pos[:k].any()
    return [PAD_ID] * k + ids[:n], am.tolist(), pos.tolist()


def left_ld(model, p, batch, head, batched_prefix=False):
    """Left-padded cell: [pads + prefix] forward (batch 1 repeated B times, or B copies) -> KV of left_pad + n positions;
    then the unpadded suffix, B copies, at positions n.., mask over pads + prefix + suffix. -> LD [B], fp32 read."""
    import torch
    dev = next(model.parameters()).device
    k, n = p["left_pad"], p["n"]
    pre, am, pos = left_masks(p)
    suf = p["ids"][n:]
    rows = batch if batched_prefix else 1
    t = lambda x, r: torch.tensor([x] * r, dtype=torch.long, device=dev)
    with torch.no_grad():
        kv = model.model(input_ids=t(pre, rows), attention_mask=t(am[:k + n], rows), position_ids=t(pos[:k + n], rows),
                         use_cache=True).past_key_values
        if not batched_prefix:                          # as group_ld: copy the batch-1 cache, then repeat it B times
            kv = copy.deepcopy(kv)
            kv.batch_repeat_interleave(batch)
        h = model.model(input_ids=t(suf, batch), attention_mask=t(am, batch), position_ids=t(pos[k + n:], batch),
                        past_key_values=kv).last_hidden_state
        return (h[:, -1].float() @ head).cpu().numpy().astype(np.float64)          # finite: checked by run_cells


def ref_ld(model, p, head):
    """Batch 1, full forward, no cache."""
    import torch
    dev = next(model.parameters()).device
    with torch.no_grad():
        h = model.model(input_ids=torch.tensor([p["ids"]], device=dev), use_cache=False).last_hidden_state
    ld = float((h[:, -1].float() @ head).cpu().numpy()[0])
    if not np.isfinite(ld):
        raise NonFinite(f"reference|{p['task_id']}|{p['arm']}")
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
                padded_len=p["padded_len"] if padding == "right" else suffix,
                left_pad=p["left_pad"] if padding == "left" else 0)


def cell_tokens(prompts, c):
    """Tokens forwarded for one cell: prefix forward (left: pads + prefix) + padded suffix batch."""
    batch, prefix, padding = c
    return sum((batch if prefix == "batched" else 1) * (p["n"] + (p["left_pad"] if padding == "left" else 0)) +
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
            assert x.shape == (c[0],)
            if not np.isfinite(x).all():
                raise NonFinite(f"{cell_name(c)}|{p['task_id']}|{p['arm']}")
            rows.append(_row(p, "cell", dtype, *c, 1, x[0], np.abs(x - x[0]).max()))
        done_tok, done_s = done_tok + tok, done_s + (clock() - t)
        write_csv(path, rows)
        print(f"{dtype} cell {k + 1}/{len(cells)} done, {clock() - start:.0f}s", flush=True)
    return []


def run_score(prompts, model, head, out, cell=cell_ld, ref=ref_ld, cap_s=CAP_S, clock=time.time, meta=None):
    """Job A, bf16 phase. -> summary (status bf16_done | stopped_floor | capped), also written."""
    f, t0 = paths(out), clock()
    rows, runs = [], []
    for run in (1, 2):
        x = [ref(model, p, head) for p in prompts]
        runs.append(np.array(x, dtype=np.float64))
        rows += [_row(p, "ref", "bf16", 1, "none", "unpadded", run, v) for p, v in zip(prompts, x)]
        print(f"reference run {run} done, {clock() - t0:.0f}s", flush=True)
    write_csv(f["csv"], rows)
    floor = float(np.abs(runs[1] - runs[0]).max())
    unrun = []
    if not floor > 0:
        unrun = run_cells(prompts, model, head, CELLS_A, "bf16", rows, f["csv"], t0, cap_s, cell, clock)
    status = "stopped_floor" if floor > 0 else "capped" if unrun else "bf16_done"
    meta = dict(meta or {}, seconds_bf16=round(clock() - t0, 1), cells_not_run=[cell_name(c) for c in unrun])
    return write_summary(out, status, meta)


def reference_check(a, b):
    """Job B's two reference runs against job A's run 1, exact; a, b: the jobs' CSVs read back at round-trip precision."""
    ra = wide(a[(a.phase == "ref") & (a.run == 1)])
    out = {}
    for r in (1, 2):
        rb = wide(b[(b.phase == "ref") & (b.run == r)])
        assert list(ra.index) == list(rb.index), "job B's prompts differ from job A's"
        out[f"run{r}"] = dict(n_not_equal=int((rb.to_numpy() != ra.to_numpy()).sum()),
                              max_abs_diff=float((rb - ra).abs().to_numpy().max()))
    return dict(out, equal=all(v["n_not_equal"] == 0 for v in out.values()))


def run_left(prompts, model, head, out, cell=cell_ld, ref=ref_ld, cap_s=CAP_S_LEFT, clock=time.time, meta=None):
    """Job B, after a complete job A. -> B's summary (status left_done | stopped_floor | stopped_reference_mismatch |
    stopped_nonfinite | capped). The merged summary is written too: A + B on left_done, A alone on a stop; none on
    capped, where B's summary carries A's reading and the partial row count (Amendment 3)."""
    f, t0 = paths(out), clock()
    assert os.path.exists(f["summary"]) and os.path.exists(f["csv"]), "job A has not run"
    a_sum = json.load(open(f["summary"]))
    assert a_sum["status"] in ("bf16_done", "done"), a_sum["status"]
    assert L.sha_file(f["csv"]) == a_sum["csv_sha256"], "job A's CSV differs from the one its summary was built on"
    assert not os.path.exists(f["left_csv"]), f"refusing to overwrite: {f['left_csv']}"
    meta = dict(meta or {}, job_a_csv_sha256=a_sum["csv_sha256"])
    rows = []
    try:
        for run in (1, 2):
            for p in prompts:
                rows.append(_row(p, "ref", "bf16", 1, "none", "unpadded", run, ref(model, p, head)))
            print(f"reference run {run} done, {clock() - t0:.0f}s", flush=True)
    except NonFinite as e:                              # A's reference was finite: B did not reproduce it
        write_csv(f["left_csv"], rows)
        return write_left_summary(out, "stopped_nonfinite", dict(meta, seconds_left=round(clock() - t0, 1),
                                                                 nonfinite_at=str(e)))
    write_csv(f["left_csv"], rows)
    b = read(f["left_csv"])
    floor = float((wide(b[(b.phase == "ref") & (b.run == 2)]) - wide(b[(b.phase == "ref") & (b.run == 1)]))
                  .abs().to_numpy().max())
    chk = reference_check(read(f["csv"]), b)
    print(f"reference equals job A's bit for bit: {'yes' if chk['equal'] else 'NO'}", flush=True)
    unrun, bad = [], None
    if not floor > 0 and chk["equal"]:
        try:
            unrun = run_cells(prompts, model, head, CELLS_B, "bf16", rows, f["left_csv"], t0, cap_s, cell, clock)
        except NonFinite as e:                          # the CSV keeps the cells completed before it
            bad = str(e)
            print("non-finite LD in a left cell", flush=True)
    status = ("stopped_floor" if floor > 0 else "stopped_reference_mismatch" if not chk["equal"] else
              "stopped_nonfinite" if bad else "capped" if unrun else "left_done")
    meta = dict(meta, seconds_left=round(clock() - t0, 1), cells_not_run=[cell_name(c) for c in unrun],
                reference_vs_job_a=chk, nonfinite_at=bad)
    return write_left_summary(out, status, meta)


def run_anchor(prompts, model, head, out, cell=cell_ld, ref=ref_ld, cap_s=CAP_S, clock=time.time):
    """fp32 phase, after a complete bf16 phase. -> summary (status done | capped)."""
    f, t0 = paths(out), clock()
    old = json.load(open(f["summary"]))
    assert old["status"] == "bf16_done", old["status"]
    assert not os.path.exists(f["fp32"]), f"refusing to overwrite: {f['fp32']}"
    rows = [_row(p, "ref", "fp32", 1, "none", "unpadded", 1, ref(model, p, head)) for p in prompts]
    write_csv(f["fp32"], rows)
    unrun = run_cells(prompts, model, head, FP32_CELLS, "fp32", rows, f["fp32"], t0,
                     cap_s - old["run"]["seconds_bf16"], cell, clock)
    meta = dict(old["run"], seconds_fp32=round(clock() - t0, 1), fp32_cells_not_run=[cell_name(c) for c in unrun])
    return write_summary(out, "capped" if unrun else "done", meta)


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


def levels(cells):
    """-> {factor: its levels present in cells, in FACTORS order}."""
    return {f: tuple(l for l in FACTORS[f] if any(c[k] == l for c in cells)) for k, f in enumerate(FACTORS)}


def marginals(d, lv):
    """Main effects (mean / max of y at each level) and 2-way tables with the interaction residual of the means."""
    grand = d.y.mean()
    main = {f: {str(l): _stats(d.y[d[f] == l]) for l in lv[f]} for f in lv}
    two = {}
    for a, b in itertools.combinations(lv, 2):
        two[f"{a} x {b}"] = [
            dict({a: i, b: j}, **_stats(d.y[(d[a] == i) & (d[b] == j)]),
                 interaction_mean=float(d.y[(d[a] == i) & (d[b] == j)].mean() - main[a][str(i)]["mean"]
                                        - main[b][str(j)]["mean"] + grand))
            for i in lv[a] for j in lv[b]]
    return dict(main=main, two_way=two)


def paired(cells, lv):
    """Per factor and pair of its levels, the other two factors held fixed: |LD(l1) - LD(l2)| per prompt, and contrasts.
    The prefix path is compared at B > 1 only (at B = 1 both paths are the same computation)."""
    out = {}
    for k, (f, ls) in enumerate(lv.items()):
        out[f] = {}
        for l1, l2 in itertools.combinations(ls, 2):
            got = {n: [] for n in ("dld", *CONTRASTS)}
            for c, x in cells.items():
                other = c[:k] + (l2,) + c[k + 1:]
                if c[k] != l1 or other not in cells or (f == "prefix" and c[0] == 1):
                    continue
                y = cells[other]
                got["dld"].append((x - y).abs().to_numpy().ravel())
                for n, (i, j) in CONTRASTS.items():
                    got[n].append(((x[i] - x[j]) - (y[i] - y[j])).abs().to_numpy())
            if got["dld"]:
                name = f"{l1} vs {l2}"
                out[f][name] = {n: _stats(np.concatenate(v)) for n, v in got.items()}
                if f == "padding":
                    out[f][name]["label"] = PADDING_LABELS[name]
    return out


def factor_effects(pairs, floor):
    """DECIDES (Amendments 2-5). pairs: paired()'s output; floor: the run-to-run floor. The same rule for every factor, for EACH contrast alone:
    a pair's statistic is the max |change of the per-task contrast| over every setting of the other factors; the factor's
    effect is its LARGEST pair (mean over pairs beside it). Clause (i) ordering: holds if batch > padding > prefix for both
    contrasts, partial for one, else fails. Clause (ii) batched sizes equal: holds if, for both contrasts, no pair of batch
    sizes > 1 changes by more than the floor, else fails. overall_verdict: null, checked first, if no factor's effect
    exceeds the floor in either contrast; else holds if both hold; partial if exactly one holds or (i) is partial; else
    fails. The max over the two contrasts is a summary only."""
    fac = {}
    for f, ps in pairs.items():
        per = {k: dict({"label": v["label"]} if "label" in v else {}, by_contrast={n: v[n]["max"] for n in CONTRASTS},
                       summary_max_over_contrasts=max(v[n]["max"] for n in CONTRASTS),
                       max_abs_dld=v["dld"]["max"], mean_abs_dld=v["dld"]["mean"]) for k, v in ps.items()}
        def over(g):
            y = {k: g(x) for k, x in per.items()}
            return dict(effect=float(max(y.values())), largest_pair=max(y, key=y.get),
                        mean_over_pairs=float(np.mean(list(y.values()))))
        fac[f] = dict(n_pairs=len(per), by_contrast={n: over(lambda x: x["by_contrast"][n]) for n in CONTRASTS},
                      summary_max_over_contrasts=over(lambda x: x["summary_max_over_contrasts"]),
                      max_abs_dld=over(lambda x: x["max_abs_dld"]), mean_abs_dld=over(lambda x: x["mean_abs_dld"]),
                      pairs=per)
    sizes = {k: x for k, x in fac["batch"]["pairs"].items() if not k.startswith("1 vs ")}
    reading = {}
    for n in CONTRASTS:
        e = {f: x["by_contrast"][n]["effect"] for f, x in fac.items()}
        reading[n] = dict(effects=e, order=sorted(e, key=e.get, reverse=True),
                          holds=bool(e["batch"] > e["padding"] > e["prefix"]))
    ordering = {2: "holds", 1: "partial", 0: "fails"}[sum(r["holds"] for r in reading.values())]
    change = {n: float(max(x["by_contrast"][n] for x in sizes.values())) for n in CONTRASTS}
    equal = "holds" if all(v <= floor for v in change.values()) else "fails"
    top = max(v for r in reading.values() for v in r["effects"].values())
    top_ld = max(x["max_abs_dld"]["effect"] for x in fac.values())
    null = bool(top <= floor)
    overall = ("null" if null else "holds" if ordering == equal == "holds" else
               "partial" if ordering == "partial" or "holds" in (ordering, equal) else "fails")
    p = sizes[ROW233_PAIR]
    s = {f: x["summary_max_over_contrasts"]["effect"] for f, x in fac.items()}
    res = dict(decides=True, rule="per contrast: factor effect = largest pairwise paired contrast change, other factors "
                                  "fixed; prefix at batch > 1 only; null checked first, then two clauses, both count "
                                  "(Amendments 2-5)",
               note="max-over-pairs slightly favours factors with more levels (batch 6 pairs, padding 3 or 1, prefix 1); "
                    "mean_over_pairs is reported beside it",
               overall_verdict=overall, clauses=dict(i_ordering=ordering, ii_batched_sizes_equal=equal),
               null_check=dict(applies=null, floor=float(floor), max_effect_any_factor_any_contrast=float(top),
                               max_abs_dld_any_factor=float(top_ld),            # beside it: a shift common to all arms moves
                               ld_within_floor=bool(top_ld <= floor),           # LD but no contrast
                               **(dict(note=NULL_NOTE) if null else {})),
               ordering_by_contrast=reading,
               summary_max_over_contrasts=dict(decides=False, effects=s, order=sorted(s, key=s.get, reverse=True)),
               batched_sizes=dict(rule="clause (ii): max change among batch sizes > 1 <= floor, for both contrasts",
                                  floor=float(floor), max_abs_contrast_change=change, pairs=list(sizes),
                                  max_abs_dld=max(x["max_abs_dld"] for x in sizes.values()),      # beside it, not in it
                                  ld_bit_equal=all(x["max_abs_dld"] == 0 for x in sizes.values())),
               registry_row_233=dict(p, pair=ROW233_PAIR, clause="no change among batches of 13-23",
                                     contrasts_within_floor=all(v <= floor for v in p["by_contrast"].values()),
                                     ld_within_floor=bool(p["max_abs_dld"] <= floor),
                                     note="tests 13 vs 20 only; batch 23 is not in this factorial"),
               clean_padding_only_pair=dict(fac["padding"]["pairs"][PADDING_CLEAN_PAIR], pair=PADDING_CLEAN_PAIR,
                                            card_name="right vs none"), factors=fac)
    if PADDING_CASE12_PAIR in fac["padding"]["pairs"]:
        res["case12_relevant_pair"] = dict(fac["padding"]["pairs"][PADDING_CASE12_PAIR], pair=PADDING_CASE12_PAIR,
                                           card_name="left vs none")
        res["padding_note"] = ("the padding factor includes left padding, which also changes the attention-mask path: no "
                               "padding-only claim from a left pair; job A's summary has the padding-only reading")
    return res


def paired_mean_dld(cells, lv):
    """Descriptive only. Mean |LD(level a) - LD(level b)| per prompt, the other two factors fixed; prefix at B > 1 only
    (its two paths at B = 1 are the same computation: their max difference is a cached-path repeat)."""
    def mean_abs(pairs):
        return float(np.mean(np.concatenate([(cells[a] - cells[b]).abs().to_numpy().ravel() for a, b in pairs])))
    P, Q, big = lv["prefix"], lv["padding"], [k for k in lv["batch"] if k > 1]
    return dict(
        response="mean |dLD| per prompt between two levels of one factor, the other two fixed",
        batch1_vs_batched=mean_abs([((1, p, q), (k, p, q)) for k in big for p in P for q in Q]),
        padding={f"{a} vs {b}": mean_abs([((k, p, a), (k, p, b)) for k in lv["batch"] for p in P])
                 for a, b in itertools.combinations(Q, 2)},
        prefix_b1_vs_batched_at_B_gt_1=mean_abs([((k, "b1", q), (k, "batched", q)) for k in big for q in Q]),
        between_batched_sizes=mean_abs([((a, p, q), (b, p, q)) for a, b in itertools.combinations(big, 2)
                                        for p in P for q in Q]),
        b1_prefix_paths_repeat_max=float(max((cells[(1, "b1", q)] - cells[(1, "batched", q)]).abs().to_numpy().max()
                                             for q in Q)))


def summarize(df, fp32=None, expected=CELLS_A):
    """df: a bf16 CSV (its own reference rows); fp32: the fp32 CSV or None; expected: the cells this summary covers.
    Effects are computed only when every expected cell is present; the prediction also needs >= 2 padding levels."""
    r1, r2 = (wide(df[(df.phase == "ref") & (df.run == r)]) for r in (1, 2))
    floor = float((r2 - r1).abs().to_numpy().max())
    cells, spread = {}, {}
    for c in expected:
        d = df[(df.phase == "cell") & (df.batch == c[0]) & (df.prefix == c[1]) & (df.padding == c[2])]
        if len(d):
            cells[c], spread[c] = wide(d), float(d.copy_spread.max())
    res = dict(floor=dict(max_abs_run2_minus_run1=floor, stop=bool(floor > 0)), n_prompts=int(r1.size),
               cells={cell_name(c): dict(versus(x, r1, floor), max_copy_spread=spread[c]) for c, x in cells.items()})
    if len(cells) == len(expected):
        lv = levels(expected)
        resp = responses(cells, r1)
        res["effects_vs_reference"] = {n: marginals(d, lv) for n, d in resp.items()}     # descriptive only
        res["paired_level_differences"] = paired(cells, lv)
    if len(cells) == len(expected) and len(lv["padding"]) > 1:
        d = resp["dld"]
        m = lambda mask: float(d.y[mask].mean())
        res["prediction"] = dict(
            stated=PREDICTION,
            # Amendments 1 (b) and 2: paired DECIDES. Every cell also differs from the no-cache reference by the cache
            # split, so the vs-reference means below carry that offset: descriptive only.
            padding_levels=list(lv["padding"]),
            padding_pair_labels={k: PADDING_LABELS[k] for k in res["paired_level_differences"]["padding"]},
            paired=factor_effects(res["paired_level_differences"], floor),
            paired_mean_dld_descriptive=paired_mean_dld(cells, lv),
            vs_reference_descriptive=dict(
                response="mean |dLD| vs the reference",
                batched_minus_batch1=m(d.batch > 1) - m(d.batch == 1),
                padding_minus={f"{a} - {b}": m(d.padding == a) - m(d.padding == b)
                               for a, b in itertools.combinations(lv["padding"], 2)},
                batched_prefix_minus_b1_prefix=m(d.prefix == "batched") - m(d.prefix == "b1"),
                batched_size_means={str(k): m(d.batch == k) for k in lv["batch"] if k > 1}))
    if fp32 is not None:
        f1 = wide(fp32[fp32.phase == "ref"])
        anchors = dict(bf16_reference_vs_fp32_reference=versus(r1, f1, floor), fp32_cells_vs_fp32_reference={},
                       bf16_cells_vs_same_fp32_cell={})
        for c in FP32_CELLS:
            d = fp32[(fp32.phase == "cell") & (fp32.batch == c[0]) & (fp32.prefix == c[1]) & (fp32.padding == c[2])]
            if len(d) and c in cells:
                anchors["fp32_cells_vs_fp32_reference"][cell_name(c)] = versus(wide(d), f1, floor)
                anchors["bf16_cells_vs_same_fp32_cell"][cell_name(c)] = versus(cells[c], wide(d), floor)
        res["fp32_anchors"] = anchors
    return res


def _fp32(f):
    return read(f["fp32"]) if os.path.exists(f["fp32"]) else None


def write_summary(out, status, meta):
    """Job A's summary."""
    f = paths(out)
    df, fp32 = read(f["csv"]), _fp32(f)
    res = dict(card="EXPLORE_case12_factorial", rung=0, lane="EXPLORE", job="A", status=status, run=meta,
               **summarize(df, fp32, CELLS_A), csv_sha256=L.sha_file(f["csv"]),
               fp32_csv_sha256=None if fp32 is None else L.sha_file(f["fp32"]))
    E.write_json(f["summary"], res)
    return res


def write_left_summary(out, status, meta):
    """Job B's summary (its cells against its own reference) and the merged summary, which is the analysis. left_done:
    A's reference and floor, all 24 cells. A stop (Amendment 2): A's 16 cells alone, 2 padding levels, with the stop
    recorded as a finding. capped (Amendment 3): no merged file; the reading is A's, copied here, and B's completed
    cells are descriptive, with their row count."""
    f = paths(out)
    b = read(f["left_csv"])
    full_ref = "reference_vs_job_a" in meta             # False only if a reference pass itself was non-finite
    res = dict(card="EXPLORE_case12_factorial", rung=0, lane="EXPLORE", job="B", status=status, run=meta,
               label=JOB_B_LABEL, label_note=JOB_B_NOTE,
               **(summarize(b, None, CELLS_B) if full_ref else {}), csv_sha256=L.sha_file(f["left_csv"]))
    if status == "capped":
        a_sum, n = json.load(open(f["summary"])), b.phase.value_counts()
        res["partial"] = dict(descriptive_only=True, n_rows=len(b), n_reference_rows=int(n["ref"]),
                              n_cell_rows=int(n.get("cell", 0)), n_cells_done=len(res["cells"]), n_cells_planned=len(CELLS_B))
        res["reading_on_job_a_alone"] = dict(reason="job B hit its time cap: a stop (Amendment 3)",
                                             csv_sha256=a_sum["csv_sha256"], prediction=a_sum["prediction"])
    else:
        a, fp32, ok = read(f["csv"]), _fp32(f), status == "left_done"
        finding = {} if ok else dict(mps_reproducibility_finding=dict(
            job_b_status=status, reason=STOPS[status], reference_vs_job_a=meta.get("reference_vs_job_a"),
            nonfinite_at=meta.get("nonfinite_at"),
            reading="prediction read on job A alone, 2 padding levels (Amendment 2)"))
        merged = dict(card="EXPLORE_case12_factorial", rung=0, lane="EXPLORE", job="A+B" if ok else "A",
                      status="merged" if ok else "merged_job_b_stopped", **finding,
                      job_b_label=JOB_B_LABEL, job_b_label_note=JOB_B_NOTE,
                      run=dict(a=json.load(open(f["summary"]))["run"], b=meta),
                      **summarize(pd.concat([a, b[b.phase == "cell"]], ignore_index=True) if ok else a, fp32,
                                  CELLS if ok else CELLS_A),
                      csv_sha256=L.sha_file(f["csv"]), left_csv_sha256=res["csv_sha256"],
                      fp32_csv_sha256=None if fp32 is None else L.sha_file(f["fp32"]))
        E.write_json(f["merged"], merged)
    E.write_json(f["left_summary"], res)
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


STOPS = {"stopped_floor": "run-to-run floor > 0", "capped": "time cap",
         "stopped_reference_mismatch": "job B's reference differs from job A's",
         "stopped_nonfinite": "non-finite LD in job B"}


def finish(res):
    if res["status"] in STOPS:
        key = "left_summary" if res.get("job") == "B" else "summary"
        print(f"STOP: {STOPS[res['status']]}; report it. See {os.path.relpath(paths()[key], E.ROOT)}", flush=True)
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


def left():
    f = paths()
    assert_private(f.values())
    B.refuse_existing(f["left_csv"], f["left_summary"], f["merged"])
    assert json.load(open(f["summary"]))["status"] in ("bf16_done", "done"), "job A has not completed"
    prompts = _setup()
    mdl = B.load_model(MODEL)
    finish(run_left(prompts, mdl, B.head_diff(mdl, MODEL), OUT, meta=_meta()))


def dry():
    """-> per job: tokens, minutes, est_min. Job A: bf16 + one load + 1 min for the fp32 guard (fp32 skipped here)."""
    prompts = _setup()
    full = sum(len(p["ids"]) for p in prompts)
    a = 2 * full + sum(cell_tokens(prompts, c) for c in CELLS_A)
    b = 2 * full + sum(cell_tokens(prompts, c) for c in CELLS_B)
    fp32 = full + sum(cell_tokens(prompts, c) for c in FP32_CELLS)
    fp32_runs = fp32_memory(MAC_RECOMMENDED_MAX)[0]     # False on the 36 GiB Mac: the guard skips fp32
    fp32_min = fp32 / FP32_TOK_S / 60
    mins = lambda t: t / BF16_TOK_S / 60
    return dict(prompts=len(prompts), load_min=LOAD_MIN, fp32_tokens=fp32, fp32_min_if_run=fp32_min,
                fp32_runs_on_mac=fp32_runs, max_left_pad=max(p["left_pad"] for p in prompts),
                max_left_seq=max(p["left_pad"] + len(p["ids"]) for p in prompts),
                a=dict(cells=len(CELLS_A), tokens=a, bf16_min=mins(a),
                       est_min=int(np.ceil(mins(a) + LOAD_MIN + 1 + (fp32_min + LOAD_MIN if fp32_runs else 0)))),
                b=dict(cells=len(CELLS_B), tokens=b, bf16_min=mins(b), est_min=int(np.ceil(mins(b) + LOAD_MIN))))


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("cmd", choices=["score", "anchor", "left", "dry"])
    a = ap.parse_args(argv)
    if a.cmd == "dry":
        print(json.dumps(dry(), indent=1))
    else:
        dict(score=score, anchor=anchor, left=left)[a.cmd]()


if __name__ == "__main__":
    main()
