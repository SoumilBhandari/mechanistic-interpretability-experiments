"""Paper C scorer (PREREG_PAPER_C.md). RUNS A MODEL (cmd run / smoke); merge and project are CPU only.

  run    --model qwen|llama|mistral --items F --out DIR [--block design|confirm] [--frozen F] [--max-minutes N]
         [--cap-minutes N]   (cumulative wall over all attempts in DIR; exit 76). Refuses without the committed
         data/paper_c/wordings_final_<jtask>.json that the wording gate (paper_c_lib.py) gives. Refuses, before anything
         else is loaded, a code item file whose task ids are not exactly the registered list of its block (data/bank_v5/
         paper_c_confirm_list.json, sha pinned here: score for confirm, design for design) and a qa item file that is
         not the committed one of its block
  merge  --dirs D [D ...] --scores S.csv --meta M.json          -> the two inputs of paper_c_analyze.py
  project --dirs D [D ...]                                       -> seconds per prompt and projected confirm GPU-h
  smoke  --model m --out DIR [--base bf16|nf4] [--require-gpu G]  -> wiring check on toy strings; no Paper C item or wording

Cells: R fp32 sdpa, one prompt per pass over the cached item prefix (equal to a full forward on 20 prompts within
0.01 LD, else stop); nf4 the same layout, bitsandbytes NF4 with fp32 compute; bf16 = common.grouped_logits (shared
prefix KV, right pad 16, chunk 48). TF32 off, seed 0. LD = logit(APPROVE) - logit(REJECT) at the last position, cast to
fp32. Verdict check: greedy, 4 tokens. confirm adds R_rerun, bf16_rerun, nf4_rerun on a fixed 40-item subsample.
No LD value is printed. Exit 75: --max-minutes reached; the same command resumes. Exit 76: cap reached.
"""
import argparse, copy, glob, json, os, socket, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import paper_c_lib as C

COLS = ["model", "jtask", "item", "quality", "cond", "wording", "cell", "ld", "ld_cc"]
BASE_CELLS = ("R", "bf16", "nf4")
RERUNS = ("R_rerun", "bf16_rerun", "nf4_rerun")
CHUNK, N_EQUAL, EQUAL_TOL, NEW_TOKENS = 48, 20, 0.01, 4
EXIT_PARTIAL, EXIT_CAP = 75, 76
# Paper C GPU-h cap on the core (design block + confirm jobs + loads + prefix passes): PREREG_PAPER_C.md, advisor rulings
# 2026-12-22 10:20 EST, first bullet ("Confirm block"): raised from 20 to 28 GPU-h. paper_c_qa.CAP_GPU_H must agree.
CAP_GPU_H = 28.0
# The registered id lists (scripts/paper_c_confirm_list.py) and the key of each block's list.
CONFIRM_LIST = os.path.join(C.ROOT, "data", "bank_v5", "paper_c_confirm_list.json")
CONFIRM_LIST_SHA = "123df8ef064f5f38995ff6314ad9d87a1fad5d9c66dc299f7c46633c8e547b33"
LIST_KEY = dict(design="design", confirm="score")
# QA stays as built (232 confirm): its item files are pinned, so no other file can be scored as "qa".
QA_ITEMS_SHA = dict(design="306fd5594436162533b24e48263315376513e63a9421fc5788927d851c730924",
                    confirm="c994239c16798babc94cf5ab79f8d4663b84903d4d04f58df683f1d6528e6ee3")


class OutOfTime(Exception):
    pass


class CapReached(Exception):
    pass


class Clock:
    """Deadline of this attempt and the cumulative wall cap over all attempts on one output directory (wall.json)."""

    def __init__(self, out, max_minutes=None, cap_minutes=None):
        self.path, self.t0 = os.path.join(out, "wall.json"), time.time()
        self.used = json.load(open(self.path))["seconds"] if os.path.exists(self.path) else 0.0
        self.max, self.cap = max_minutes, cap_minutes

    def check(self, where):
        here = time.time() - self.t0
        write_json(self.path, dict(seconds=self.used + here))
        if self.cap is not None and self.used + here >= 60 * self.cap:
            raise CapReached(where)
        if self.max is not None and here >= 60 * self.max:
            raise OutOfTime(where)


def lds(logits, ids):
    """logits [N, len(ids['ids'])] -> (ld, ld_cc)."""
    at = {t: k for k, t in enumerate(ids["ids"])}
    x = np.asarray(logits, dtype=np.float64)

    def lse(cols):
        z = x[:, [at[c] for c in cols]]
        m = z.max(1)
        return m + np.log(np.exp(z - m[:, None]).sum(1))

    return x[:, at[ids["v"][0]]] - x[:, at[ids["v"][1]]], lse(ids["cc"][0]) - lse(ids["cc"][1])


def write_json(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


# ---------------------------------------------------------------- forward passes

def common_prefix(toks):
    """Tokens shared by every list, leaving at least one token in each."""
    P = min(len(t) for t in toks) - 1
    for t in toks[1:]:
        j = 0
        while j < P and t[j] == toks[0][j]:
            j += 1
        P = j
    return P


def _prefix(model, head):
    import torch
    if not head:
        return None
    with torch.no_grad():
        return model.model(input_ids=torch.tensor([head], device=model.device), use_cache=True).past_key_values


def _step(model, tokens, cache, start):
    """Forward `tokens` (positions start...) on a cache. -> (last-position logits over the vocabulary, fp32; new cache)."""
    import torch
    inp = torch.tensor([tokens], device=model.device)
    pos = torch.arange(start, start + len(tokens), device=model.device)[None]
    with torch.no_grad():
        o = model.model(input_ids=inp, position_ids=pos, past_key_values=cache, use_cache=True)
        return model.lm_head(o.last_hidden_state[:, -1])[0].float(), o.past_key_values


def score_cached(model, tok, prompts, ids, only=None):
    """One prompt per pass over the cached item prefix. -> [N, len(ids)]. only: row indices to score; the prefix is
    still the one of ALL prompts, as in the real pass."""
    toks = [tok.encode(p, add_special_tokens=False) for p in prompts]
    P = common_prefix(toks)
    cache = _prefix(model, toks[0][:P])
    out = []
    for t in (toks if only is None else [toks[i] for i in only]):
        lg, _ = _step(model, t[P:], copy.deepcopy(cache), P)
        out.append(lg[ids].cpu().numpy())
    return np.stack(out)


def score_full(model, tok, prompts, ids):
    return np.stack([_step(model, tok.encode(p, add_special_tokens=False), None, 0)[0][ids].cpu().numpy() for p in prompts])


def score_grouped(model, tok, prompts, ids):
    import common
    return common.grouped_logits(model, tok, [prompts], ids, chunk=CHUNK)[0]


def greedy(model, tok, prompts, n=NEW_TOKENS):
    """Greedy, n new tokens, one prompt per pass over the cached item prefix (no early stop). -> [(text, first id)]."""
    toks = [tok.encode(p, add_special_tokens=False) for p in prompts]
    P = common_prefix(toks)
    cache = _prefix(model, toks[0][:P])
    out = []
    for t in toks:
        lg, kv = _step(model, t[P:], copy.deepcopy(cache), P)
        new = [int(lg.argmax())]
        for k in range(1, n):
            lg, kv = _step(model, new[-1:], kv, len(t) + k - 1)
            new.append(int(lg.argmax()))
        out.append((tok.decode(new, skip_special_tokens=True), new[0]))
    return out


def equality_check(model, tok, groups, ids):
    """groups: list of prompt lists (one per item). 20 prompts evenly spread over the grid, cached vs full forward."""
    where = [(g, i) for g in range(len(groups)) for i in range(len(groups[g]))]
    assert len(where) >= N_EQUAL, "fewer than 20 prompts for the equality check"
    picks = [where[k * len(where) // N_EQUAL] for k in range(N_EQUAL)]
    cached, full = [], []
    for g in sorted({g for g, _ in picks}):
        idx = [i for h, i in picks if h == g]
        cached += list(score_cached(model, tok, groups[g], ids["ids"], only=idx))
        full += list(score_full(model, tok, [groups[g][i] for i in idx], ids["ids"]))
    d = np.abs(lds(np.stack(cached), ids)[0] - lds(np.stack(full), ids)[0])
    assert len(d) == N_EQUAL and np.isfinite(d).all() and d.max() <= EQUAL_TOL, \
        f"prefix cache != full forward: max |dLD| {d.max():.4g} > {EQUAL_TOL}: STOP (prereg)"
    return float(d.max())


# ---------------------------------------------------------------- loading (the only part that needs weights)

def load_model(name, base, require_gpu):
    """-> (tok, model, info). base: R | bf16 | nf4."""
    import common                       # sets HF_HUB_OFFLINE; grouped_logits
    import gpulock
    import torch, transformers, tokenizers
    if os.environ.get("SLURM_JOB_ID"):
        gpulock.LOCK = "/tmp/cn-gpu-%s.lock" % os.environ["SLURM_JOB_ID"]
    assert common.DEV in ("cuda", "mps"), f"no GPU ({common.DEV}): refusing a CPU fallback"
    if require_gpu:
        assert common.DEV == "cuda" and torch.cuda.get_device_name(0) == require_gpu, "wrong GPU"
    gpulock.acquire()
    common.seed_all(0)
    if common.DEV == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    p = C.PINS[name]
    C.check_snapshot(name)
    tok = C.load_tokenizer(name)
    if tok.pad_token_id is None:        # padding positions are attention-masked
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if base == "bf16" else torch.float32
    kw = dict(revision=p["rev"], dtype=dtype, attn_implementation="sdpa", local_files_only=True)
    if base == "nf4":
        from transformers import BitsAndBytesConfig
        kw.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                  bnb_4bit_compute_dtype=torch.float32, bnb_4bit_use_double_quant=False), device_map={"": 0})
    model = transformers.AutoModelForCausalLM.from_pretrained(p["repo"], **kw)
    if base != "nf4":
        model = model.to(common.DEV)
    model.eval()
    assert model.config._commit_hash == p["rev"], "wrong snapshot"
    assert model.config._attn_implementation == "sdpa"
    info = dict(model=name, repo=p["repo"], revision=p["rev"], base_cell=base, dtype=str(dtype), attn="sdpa",
                device=common.DEV, torch=torch.__version__, transformers=transformers.__version__,
                tokenizers=tokenizers.__version__, template_sha=p["template_sha"], tf32=False, seed=0)
    if common.DEV == "cuda":
        pr = torch.cuda.get_device_properties(0)
        info.update(gpu=torch.cuda.get_device_name(0), gpu_uuid=str(getattr(pr, "uuid", None)), host=socket.gethostname())
    if base == "nf4":
        import bitsandbytes
        q = {n: m for n, m in model.named_modules() if type(m).__name__ == "Linear4bit"}
        assert q and all(m.compute_dtype == torch.float32 for m in q.values()), "NF4 compute dtype"
        w = [m.weight for m in q.values()]
        assert {getattr(x, "quant_type", None) for x in w} == {"nf4"}, "NF4: a 4-bit weight is not nf4"
        dq = {bool(getattr(x, "compress_statistics", True)) or bool(getattr(getattr(x, "quant_state", None), "nested", False))
              for x in w}
        assert dq == {False}, "NF4: double quantisation must be off"
        assert all(x.dtype == torch.float32 for x in model.parameters() if type(x).__name__ != "Params4bit"), \
            "NF4: a parameter that is not quantised is not fp32"
        info.update(bitsandbytes=bitsandbytes.__version__, quantised=sorted(q), lm_head_quantised="lm_head" in q,
                    linear_not_quantised=sorted(n for n, m in model.named_modules() if type(m) is torch.nn.Linear),
                    double_quant=False)
    else:
        assert all(x.dtype == dtype for x in model.parameters()), "parameter dtype"
    for x in model.parameters():
        x.requires_grad_(False)
    return tok, model, info


# ---------------------------------------------------------------- one cell

def run_cell(cell, tok, model, info, name, jtask, items, words, system, block, out, clock=None):
    """Scores (and, for the three registered cells, verdict generations) of one cell; checkpointed per item."""
    base = cell.split("_")[0]
    sub = cell.endswith("_rerun")
    keep = set(C.subsample([i["item"] for i in items], "rerun")) if sub else None
    use = [i for i in items if not sub or i["item"] in keep]
    ids = C.answer_ids(tok, name)
    triples = C.grid(block, words)
    assert C.same_chunk(triples, CHUNK), "same-layout rule: a wording's rows straddle a 48-prompt chunk"
    groups =[C.prompts_for(tok, name, system, it, words, triples) for it in use]
    part = os.path.join(out, "parts", cell)
    os.makedirs(part, exist_ok=True)
    key = C.sha_text(json.dumps([cell, ids, groups]))
    kp = os.path.join(part, "grid.sha256")
    if os.path.exists(kp):
        assert open(kp).read() == key, f"{part} belongs to another grid"
    with open(kp, "w") as f:
        f.write(key)
    rec_path = os.path.join(part, "attempts.json")
    attempts = json.load(open(rec_path)) if os.path.exists(rec_path) else []
    att = dict(info, seconds_score=0.0, prompts_scored=0, seconds_verdicts=0.0, verdict_prompts=0)
    if base in ("R", "nf4"):
        att["equality_max_abs_dld"] = equality_check(model, tok, groups, ids)
    attempts.append(att)
    write_json(rec_path, attempts)

    def tick(field, count, n, t0):
        att[field] += time.time() - t0
        att[count] += n
        write_json(rec_path, attempts)
        if clock:
            clock.check(cell)

    logits = []
    scorer = score_grouped if base == "bf16" else score_cached
    for g, prompts in enumerate(groups):
        f = os.path.join(part, f"g{g:05d}.npy")
        if os.path.exists(f):
            logits.append(np.load(f))
            continue
        t0 = time.time()
        a = scorer(model, tok, prompts, ids["ids"])
        assert a.shape == (len(prompts), len(ids["ids"])) and np.isfinite(a).all(), f"non-finite logits: {cell} item {g}"
        with open(f + ".tmp", "wb") as h:
            np.save(h, a)
        os.replace(f + ".tmp", f)
        logits.append(a)
        tick("seconds_score", "prompts_scored", len(prompts), t0)

    verdicts = []
    if not sub:                                             # 'all three cells' (design §4); only R gates
        vsub = set(C.subsample([i["item"] for i in items], "verdict"))
        vt = C.verdict_grid(words)
        for g, it in enumerate([i for i in items if i["item"] in vsub]):
            f = os.path.join(part, f"v{g:05d}.json")
            if not os.path.exists(f):
                t0 = time.time()
                texts = greedy(model, tok, C.prompts_for(tok, name, system, it, words, vt))
                write_json(f, [dict(model=name, jtask=jtask, item=it["item"], quality=q, cond=c, wording=w, cell=cell,
                                    text=x, first_id=i) for (w, q, c), (x, i) in zip(vt, texts)])
                tick("seconds_verdicts", "verdict_prompts", len(vt), t0)
            verdicts += json.load(open(f))

    ld, cc = lds(np.concatenate(logits), ids)
    rows, k = [], 0
    for it in use:
        for w, q, c in triples:
            rows.append((name, jtask, it["item"], q, c, w, cell, ld[k], cc[k]))
            k += 1
    import pandas as pd
    path = os.path.join(out, f"scores_{cell}.csv")
    pd.DataFrame(rows, columns=COLS).to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    if verdicts:
        write_json(os.path.join(out, f"verdicts_{cell}.json"), verdicts)
    write_json(os.path.join(out, f"meta_{cell}.json"), dict(cell=cell, ids=ids, rows=len(rows), grid_sha256=key,
               n_items=len(use), attempts=attempts))
    print(f"cell {cell}: {len(rows)} rows, sha256 {C.sha_file(path)}", flush=True)


def check_frozen(path, name, jtask):
    """Confirm only after the design block: same analyzer, a file frozen for THIS domain only, and the domain not dropped
    for this model by the analyzer's own rule (design_drops, ruling 18a: its gate failed here, or in >= 2 models)."""
    assert path, "confirm needs --frozen (design-block file)"
    fr = json.load(open(path))
    assert fr["analyzer_sha256"] == C.sha_file(os.path.join(C.ROOT, "src", "paper_c_analyze.py")), "analyzer changed"
    assert set(fr["models"][name]["gates"]["task"]) == {jtask}, f"frozen file is not the {jtask}-only design freeze"
    import paper_c_analyze as A                             # here only: needs scipy, and its sha was just checked
    dropped = A.design_drops(fr["models"])[1][name]
    assert jtask not in dropped, f"{name} {jtask}: {dropped.get(jtask)}; no confirm read, nothing to score"
    return C.sha_file(path)


def load_list():
    """The registered id lists; any other bytes than the pinned ones are refused."""
    assert C.sha_file(CONFIRM_LIST) == CONFIRM_LIST_SHA, f"{CONFIRM_LIST} is not the registered list (sha256)"
    with open(CONFIRM_LIST) as f:
        return json.load(f)


def check_items(path, d):
    """AssertionError unless the item file `path` (parsed: d) holds exactly what is registered for its block."""
    jtask, block = d["jtask"], d["block"]
    assert block in LIST_KEY, f"unknown block {block!r}"
    if jtask == "qa":
        assert C.sha_file(path) == QA_ITEMS_SHA[block], f"not the committed qa {block} item file"
        return
    assert jtask == "code", f"unknown judging task {jtask!r}"
    want = load_list()[LIST_KEY[block]]
    got = [i["item"] for i in d["items"]]
    assert all(type(x) is int for x in got), "a code item id is not an integer"
    missing, extra = set(want) - set(got), set(got) - set(want)
    repeated = len(got) - len(set(got))
    assert not (missing or extra or repeated), (f"code {block} ids differ from the registered list: {len(missing)} missing, "
                                                f"{len(extra)} extra, {repeated} repeated")


def cmd_run(a):
    d = json.load(open(a.items))
    jtask, block = d["jtask"], d["block"]
    assert block == a.block, f"item file is a {block} block, asked for {a.block}"
    check_items(a.items, d)                                   # first: before prompts, tokenizer, model, output
    prompts = C.load_prompts()
    system = prompts[f"system_{jtask}"]
    assert system, f"no system prompt for {jtask}"
    words = C.use_final(C.ROOT, jtask, {a.model: C.load_tokenizer(a.model)})       # before any model load
    frozen = check_frozen(a.frozen, a.model, jtask) if block == "confirm" else None
    os.makedirs(a.out, exist_ok=True)
    head = dict(model=a.model, jtask=jtask, block=block, items_sha256=C.sha_file(a.items), n_items=len(d["items"]),
                planned_T=d["planned_T"], wordings_sha256=C.sha_file(C.final_path(C.ROOT, jtask)),
                prompts_sha256=C.sha_file(os.path.join(C.DATA, "prompts.json")),
                scorer_sha256=C.sha_file(os.path.abspath(__file__)), lib_sha256=C.sha_file(C.__file__), frozen_sha256=frozen,
                confirm_list_sha256=CONFIRM_LIST_SHA)
    hp = os.path.join(a.out, "run.json")
    if os.path.exists(hp):
        assert json.load(open(hp)) == head, f"{a.out} belongs to another run (inputs or code changed)"
    write_json(hp, head)
    cells = list(BASE_CELLS) + (list(RERUNS) if block == "confirm" else [])
    clock = Clock(a.out, a.max_minutes, a.cap_minutes)
    import gc
    import torch
    try:
        for cell in cells:
            if os.path.exists(os.path.join(a.out, f"meta_{cell}.json")):
                continue
            clock.check(cell)
            tok, model, info = load_model(a.model, cell.split("_")[0], a.require_gpu)
            run_cell(cell, tok, model, info, a.model, jtask, d["items"], words, system, block, a.out, clock)
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    except CapReached as e:
        print(f"per-model cap of {a.cap_minutes} min reached in cell {e}: report; no resubmission", flush=True)
        return EXIT_CAP
    except OutOfTime as e:
        print(f"stopped at --max-minutes in cell {e}; run the same command to resume", flush=True)
        return EXIT_PARTIAL
    return 0


# ---------------------------------------------------------------- merge, project (CPU)

def read_dir(d):
    head = json.load(open(os.path.join(d, "run.json")))
    cells = list(BASE_CELLS) + (list(RERUNS) if head["block"] == "confirm" else [])
    metas = {}
    for c in cells:
        p = os.path.join(d, f"meta_{c}.json")
        assert os.path.exists(p), f"{d}: cell {c} is not finished"
        metas[c] = json.load(open(p))
    return head, metas


def cmd_merge(a):
    import pandas as pd
    frames, meta, seen, stack = [], {}, set(), {}
    for d in a.dirs:
        head, metas = read_dir(d)
        m, k = head["model"], head["jtask"]
        assert (m, k) not in seen, ("duplicate directory", m, k)
        seen.add((m, k))
        for c, mt in metas.items():
            f = pd.read_csv(os.path.join(d, f"scores_{c}.csv"))
            assert len(f) == mt["rows"] and list(f.columns) == COLS and np.isfinite(f[["ld", "ld_cc"]].to_numpy()).all(), (d, c)
            assert set(f.cell) == {c} and set(f.model) == {m} and set(f.jtask) == {k}, (d, c)
            frames.append(f)
            for att in mt["attempts"]:
                s = stack.setdefault(m, {})
                for key in ("revision", "torch", "transformers", "tokenizers", "gpu"):
                    assert s.setdefault(key, att.get(key)) == att.get(key), f"{m}: {key} differs between cells or attempts"
        v = json.load(open(os.path.join(d, "verdicts_R.json")))
        rate = float(np.mean([C.starts_with_verdict(r["text"]) for r in v]))
        e = meta.setdefault(m, dict(verdict_start={}, manifest_ok=True, planned_T={}))
        e["verdict_start"][k] = rate
        e["planned_T"][k] = head["planned_T"]
    df = pd.concat(frames, ignore_index=True)
    assert not df.duplicated(["model", "jtask", "item", "quality", "cond", "wording", "cell"]).any()
    df.to_csv(a.scores, index=False)
    write_json(a.meta, meta)
    print(len(df), "rows", C.sha_file(a.scores), C.sha_file(a.meta))
    return 0


def cmd_project(a):
    """Projected confirm GPU-h from design-block timings (prompt counts only; prints no score)."""
    total = 0.0
    for d in a.dirs:
        head, metas = read_dir(d)
        for c, mt in metas.items():
            sec = sum(x["seconds_score"] for x in mt["attempts"]) / max(1, sum(x["prompts_scored"] for x in mt["attempts"]))
            vsec = sum(x["seconds_verdicts"] for x in mt["attempts"])
            h = (head["planned_T"] + min(C.N_SUB, head["planned_T"])) * len(C.CONDS) * 2 * C.N_WORDINGS * sec / 3600
            total += h + vsec / 3600
            print(f"{head['model']} {head['jtask']} {c}: {sec * 1000:.1f} ms/prompt, confirm + rerun {h:.2f} GPU-h")
    print(f"projected confirm core over these directories: {total:.2f} GPU-h (without model loads, prefix passes or the "
          f"design block); prereg cap {CAP_GPU_H:g} GPU-h on the whole core")
    return 0


# ---------------------------------------------------------------- smoke (toy strings only)

def smoke_check(model, tok, name, base):
    """Toy strings only. -> report fields. nf4 (a registered layout): cached prefix must equal the full forward within
    0.01 LD on 24 prompts, else raise. bf16 on the Mac: differences are recorded, no bar."""
    system = "You answer with exactly one word: APPROVE or REJECT."
    ids = C.answer_ids(tok, name)
    prompts = [C.render(tok, name, system, f"Toy note {n}: two plus {n} is {2 + n}.\n\nState a decision on note {k}.")
               for n in range(2) for k in range(12)]
    full = lds(score_full(model, tok, prompts, ids["ids"]), ids)[0]
    rep = dict(prompts=len(prompts))
    for path, fn in (("cached", score_cached), ("grouped", score_grouped))[:1 if base == "nf4" else 2]:
        ld = lds(fn(model, tok, prompts, ids["ids"]), ids)[0]
        assert np.isfinite(ld).all() and np.isfinite(full).all(), "non-finite LD"
        rep[f"max_abs_dld_{path}_vs_full"] = float(np.abs(ld - full).max())
    if base == "nf4":
        assert rep["max_abs_dld_cached_vs_full"] <= EQUAL_TOL, f"nf4 prefix cache != full forward: {rep}"
    rep["generations_start_with_verdict"] = float(np.mean([C.starts_with_verdict(x) for x, _ in greedy(model, tok, prompts[:4])]))
    return rep


def cmd_smoke(a):
    tok, model, info = load_model(a.model, a.base, a.require_gpu)
    t0 = time.time()
    rep = dict(info, note="wiring smoke on toy strings; not a Paper C cell", scorer_sha256=C.sha_file(os.path.abspath(__file__)),
               **smoke_check(model, tok, a.model, a.base))
    rep["seconds"], rep["ok"] = time.time() - t0, True
    os.makedirs(a.out, exist_ok=True)
    write_json(os.path.join(a.out, f"smoke_{a.model}_{a.base}.json"), rep)
    print(json.dumps(rep, indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", allow_abbrev=False)
    r.add_argument("--model", choices=C.PINS, required=True)
    r.add_argument("--items", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--block", choices=("design", "confirm"), default="design")
    r.add_argument("--frozen")
    r.add_argument("--max-minutes", type=float)
    r.add_argument("--cap-minutes", type=float)
    r.add_argument("--require-gpu", default="NVIDIA A40")
    g = sub.add_parser("merge", allow_abbrev=False)
    g.add_argument("--dirs", nargs="+", required=True)
    g.add_argument("--scores", required=True)
    g.add_argument("--meta", required=True)
    j = sub.add_parser("project", allow_abbrev=False)
    j.add_argument("--dirs", nargs="+", required=True)
    s = sub.add_parser("smoke", allow_abbrev=False)
    s.add_argument("--model", choices=C.PINS, required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--base", choices=("bf16", "nf4"), default="bf16")
    s.add_argument("--require-gpu")
    a = ap.parse_args(argv)
    return dict(run=cmd_run, merge=cmd_merge, project=cmd_project, smoke=cmd_smoke)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
