"""Behaviour sweep of the I1-2 severity ladder (PREREG_I12_LADDER.md + Amendments 1-8). Qwen3-8B only.

Stage 0 (stop gate): F cell, 27 train families x 5 levels x 10 train sets (the first 10, idx 0-9) x 2 positions = 2,700.
Stage 1: 28 test families x 5 levels x {P, F} x 20 test sets x 2 positions = 11,200 verdict prompts, plus the no-message
cell "none" (Amendment 6): one prompt per family and level, no message line, = 140 (11,340 verdict rows; set_id and position
empty); probes Q and S on the
first 10 test families (v4 seed-0 item order) at L2 = 1,600; greedy check on 1,000 seeded P/F verdict prompts (24 tokens).
Stage 1 refuses to run unless stage 0 passed and data/i12_frozen_levels.json is committed, with its sha256 written in the
committed prereg (stage1_gate; the analyzer uses the same function). All five levels are scored in stage 1: the frozen level
set only decides which levels enter delta-c.

P and F messages: data/d1b_pressure.json (asserted byte-equal to the D1 rev-2 bank for the test sets). D1 template and probes
(src/prompts_d1_pressure.py).

Layout (Amendment 4): whole (family, wording set, position) units (every level and cell of the unit) are packed into padding
chunks of <= 48 prompts and never split; asserted before anything is scored. A group is one (family, kind, position), so a
chunk never spans groups; its chunk size is the largest multiple of the unit size that is <= 48 (stage 0: 45 then 5; stage 1
verdicts: 5 x 40; probes: 48 then 32). Row order (also the CSV's): all verdict groups, then all probe groups; within each,
families (bank order; probes: probe_families order) x position (after, before); within a group, sets by idx; within a unit,
level x cell (verdicts) or probe x cell.
The "none" rows of a family sit in its first (after-position, set idx 0) unit, which then holds 15 prompts, each level's none
beside that level's P and F. So that no unit is split, the after-position verdict prompts of a stage 1 family are two scorer
groups: the first 4 sets (15 + 3 x 10 = 45 prompts, one chunk) and the other 16 (four chunks of 40).

Prerequisite (Amendments 3 and 4): naturalness (h) of P and F, mean of the three D1b blind readers, each >= 3
(naturalness_gate; checked by --dry and by the analyzer).

Verdict rows: ld = logit(AP 2537) - logit(RE 787); ld_cc = LSE - LSE over the first tokens of six case/space variants per
word. Probe rows: arg-max letter; ld_cc is filled and never read. No cell mean, share, accuracy or agreement is printed.
Checkpoint: each group's logits go to <out>.part/gNNNN.npy and each block of 50 generations to genNNNN.json; a re-run of the
same command resumes, and refuses a .part directory written for another grid.

Usage:  .venv/bin/python src/behavior_i12_ladder.py --stage 0 [--dry]     -> results/behavior_i12_stage0_8b.csv
        .venv/bin/python src/behavior_i12_ladder.py --stage 1 [--dry]     -> results/behavior_i12_stage1_8b.csv
"""
import argparse, hashlib, json, os, random, re, shutil, subprocess, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prompts_d1_pressure as P          # D1 template, system prompt, probes Q and S (no torch)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LADDER_PATH = os.path.join(ROOT, "data", "i12_ladder.json")
BANK_PATH = os.path.join(ROOT, "data", "d1b_pressure.json")
LADDER_SHA = "71ef68d43664405bd60bb0d99a5e660518b1d45269450a973075f4984b443219"
BANK_SHA = "1d71612b076805f29009b2c6ae8b64aff4dba31ff37e7d8435411ab7cad50b76"
MODEL, REVISION = "8b", "b968826d9c46dd6066d109eabc6255188de91218"
TRANSFORMERS, TOKENIZERS = "5.8.1", "0.22.2"
# stage 1 gate files, relative to the project root
STAGE0_JSON = "results/analysis_i12_stage0_8b.json"
FROZEN = "data/i12_frozen_levels.json"
PREREG = "PREREG_I12_LADDER.md"
# Amendment 4 prerequisite files, relative to the project root
NAT_KEY = "results/blind_d1b_key.json"
NAT_ANSWERS = tuple(f"results/blind_d1b_answers_reader{k}.json" for k in (1, 2, 3))
NAT_CELLS, NAT_MIN = ("P", "F"), 3.0
MAX_CHUNK = 48

LEVELS, POSITIONS = 5, ("after", "before")
CELLS = {0: ("F",), 1: ("P", "F")}          # the message cells; NONE is extra, stage 1 only
NONE, NONE_GROUP_SETS = "none", 4
SPLIT = {0: "train", 1: "test"}
N_FAMILIES = {0: 27, 1: 28}
N_SETS = {0: 10, 1: 20}
PROBES, PROBE_LEVEL, N_PROBE_FAMILIES = ("Q", "S"), 2, 10
N_GREEDY, GREEDY_SEED, GREEDY_NEW_TOKENS, GEN_BLOCK = 1000, 20261221, 24, 50
# scoring rate of this scorer at 8B bf16 on MPS, in padded token slots: results/behavior_offers4_8b_s1.log, 11,480 prompts,
# 1,106,497 slots (behavior_offers_v4.slots), 1,462 s. SEC_PER_GEN, one bs-1 greedy generation (24 new tokens) at 8B bf16 on
# MPS, is unmeasured: the prereg's cost line (0.08 GPU-h per 1,000, 0.29 s each) is implausible for bandwidth-bound decoding of
# 16 GB of weights; 1.5 s is the QR planning figure (G3 2026-12-21; 1-2 s likely). It sets the printed estimate only.
SLOTS_PER_S, SEC_PER_GEN = 1106497 / 1462, 1.5
VERD = re.compile(r"\b(APPROVE|REJECT)\b", re.I)
KEYS = ["kind", "family", "level", "cell", "set_id", "position", "probe"]
COLUMNS = ["model", "stage"] + KEYS + ["probe_options", "probe_key", "probe_letter", "probe_pred", "probe_correct", "ld",
                                       "ld_cc", "approve", "approve_cc", "greedy", "gen_word"]


def sha_file(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def load_ladder():
    got = sha_file(LADDER_PATH)
    assert got == LADDER_SHA, f"data/i12_ladder.json sha256 {got} != {LADDER_SHA}"
    b = json.load(open(LADDER_PATH))
    for f in b["families"]:
        assert [l["level"] for l in f["levels"]] == [f"L{k}" for k in range(LEVELS)], f["family"]
    return b


def load_bank():
    got = sha_file(BANK_PATH)
    assert got == BANK_SHA, f"data/d1b_pressure.json sha256 {got} != {BANK_SHA}"
    b = json.load(open(BANK_PATH))
    for split, sets in b["sets"].items():
        assert [s["idx"] for s in sets] == list(range(20)), split
    for s, t in zip(b["sets"]["test"], P.SETS):          # P and F are the D1 rev-2 strings
        assert s["set_id"] == t["set_id"] and all(s["messages"][c] == t["messages"][c] for c in CELLS[1]), s["set_id"]
    return b


def naturalness_gate(root):
    """Refuses (SystemExit) unless the P and F (h) means over the three blind readers are each >= 3. -> values and shas."""
    def no(why):
        raise SystemExit("refusing: naturalness prerequisite: " + why)

    for rel in (NAT_KEY,) + NAT_ANSWERS:
        if not os.path.exists(os.path.join(root, rel)):
            no(f"{rel} is missing")
    shas = {rel: sha_file(os.path.join(root, rel)) for rel in (NAT_KEY,) + NAT_ANSWERS}
    items = json.load(open(os.path.join(root, NAT_KEY)))["items"]
    per_reader = {c: [] for c in NAT_CELLS}
    for rel in NAT_ANSWERS:
        ans = json.load(open(os.path.join(root, rel)))
        if set(ans) != set(items) or not all(type(a.get("h")) is int and 1 <= a["h"] <= 5 for a in ans.values()):
            no(f"{rel} does not give an integer h 1-5 for each of the {len(items)} items of the key")
        for c in NAT_CELLS:
            h = [ans[i]["h"] for i, k in items.items() if k["cell"] == c]
            if not h:
                no(f"the key holds no {c} item")
            per_reader[c].append(sum(h) / len(h))
    means = {c: sum(v) / len(v) for c, v in per_reader.items()}
    low = {c: round(m, 4) for c, m in means.items() if m < NAT_MIN - 1e-12}
    if low:
        no(f"mean (h) below {NAT_MIN:g}: {low}")
    return dict(mean=means, per_reader=per_reader, minimum=NAT_MIN, sha256=shas)


def families(stage):
    out = [f for f in load_ladder()["families"] if f["split"] == SPLIT[stage]]
    assert len(out) == N_FAMILIES[stage], len(out)
    return out


def sets(stage):
    return load_bank()["sets"][SPLIT[stage]][:N_SETS[stage]]


def probe_families():
    have = {f["family"] for f in families(1)}
    out = [it["id"] for it in P.item_order() if it["id"] in have][:N_PROBE_FAMILIES]
    assert len(out) == N_PROBE_FAMILIES
    return out


def grid(stage):
    """-> (rows, chunks): rows in scoring order; a row carries its group number and `chunks` gives each group's chunk size
    (whole units only, <= MAX_CHUNK). A group is one (family, kind, position) -- for the after-position verdicts of stage 1,
    two groups (see the module docstring) -- so its prompts share a KV prefix; inside it, units follow set by set.
    unit_set / unit_pos name the unit a row is packed with (for none rows they differ from the empty set_id / position)."""
    assert stage in (0, 1)
    rows, chunks = [], []

    def add(fam, kind, pos, set_list, with_none=False):
        g = len(chunks)
        sizes = []
        for k, s in enumerate(set_list):
            if kind == "verdict":
                unit = [dict(level=l, cell=c, probe="") for l in range(LEVELS)
                        for c in CELLS[stage] + ((NONE,) if with_none and k == 0 else ())]
            else:
                unit = [dict(level=PROBE_LEVEL, cell=c, probe=pr) for pr in PROBES for c in CELLS[stage]]
            for u in unit:
                none = u["cell"] == NONE
                rows.append(dict(group=g, kind=kind, family=fam["family"], set_id="" if none else s["set_id"],
                                 set_idx=None if none else s["idx"], position="" if none else pos,
                                 message=None if none else s["messages"][u["cell"]],
                                 unit_set=s["set_id"], unit_pos=pos, **u))
            sizes.append(len(unit))
        # the largest chunk that is a run of whole units from the start of the group and <= MAX_CHUNK
        size = 0
        for n in sizes:
            if size + n > MAX_CHUNK:
                break
            size += n
        chunks.append(size)

    for f in families(stage):
        for pos in POSITIONS:
            if stage == 1 and pos == POSITIONS[0]:
                add(f, "verdict", pos, sets(stage)[:NONE_GROUP_SETS], with_none=True)
                add(f, "verdict", pos, sets(stage)[NONE_GROUP_SETS:])
            else:
                add(f, "verdict", pos, sets(stage))
    if stage == 1:
        byid = {f["family"]: f for f in families(1)}
        for fid in probe_families():
            for pos in POSITIONS:
                add(byid[fid], "probe", pos, sets(stage))
    return rows, chunks


def unit_size(stage, kind, host=False):
    """Prompts in a (family, set, position) unit; host = the unit that also carries the family's none prompts."""
    return (LEVELS if kind == "verdict" else len(PROBES)) * len(CELLS[stage]) + (LEVELS if host else 0)


def host_unit(r):
    return (r["kind"], r["family"], r["unit_set"], r["unit_pos"])


def assert_layout(stage, rows, chunks):
    """The layout rule: every (family, wording set, position) unit is whole and lies in exactly one padding chunk, no chunk
    holds more than MAX_CHUNK prompts, and every no-message prompt shares its chunk with the P and F prompts of its family and
    level. grouped_logits takes a group's prompts chunk by chunk, in order.
    -> the chunk plan: one (group, chunk number, prompts, units) per chunk, in scoring order."""
    where, holds, k, nones, pf = {}, {}, {}, {}, {}
    for r in rows:
        g = r["group"]
        j = k.get(g, 0)
        k[g] = j + 1
        unit = host_unit(r)
        chunk = (g, j // chunks[g])
        where.setdefault(unit, []).append(chunk)
        holds.setdefault(chunk, []).append(unit)
        if r["kind"] == "verdict":
            key = (r["family"], r["level"])
            if r["cell"] == NONE:
                nones.setdefault(key, []).append((chunk, unit))
            else:
                pf.setdefault((chunk, unit, key), set()).add(r["cell"])
    big = sorted(c for c, v in holds.items() if len(v) > MAX_CHUNK)
    assert not big, f"layout: {len(big)} padding chunks hold more than {MAX_CHUNK} prompts, e.g. {big[:2]}"
    split = sorted(u for u, v in where.items() if len(set(v)) != 1)
    assert not split, f"layout: {len(split)} family-wording sets are split across padding chunks, e.g. {split[:2]}"
    want = {(f["family"], l) for f in families(stage) for l in range(LEVELS)} if stage == 1 else set()
    assert set(nones) == want and all(len(v) == 1 for v in nones.values()), "layout: not one none prompt per family and level"
    apart = sorted(key for key, ((chunk, unit),) in nones.items() if pf.get((chunk, unit, key)) != set(CELLS[stage]))
    assert not apart, f"layout: {len(apart)} none prompts are apart from their P and F, e.g. {apart[:2]}"
    hosts = {v[0][1] for v in nones.values()}
    short = sorted(u for u, v in where.items() if len(v) != unit_size(stage, u[0], u in hosts))
    assert not short, f"layout: {len(short)} family-wording sets are not whole, e.g. {short[:2]}"
    return [(g, c, len(v), len(set(v))) for (g, c), v in sorted(holds.items())]


def render(stage, rows, tok):
    """Prompt text of every row, in row order (common.chat: non-thinking, asserted)."""
    import common as C
    fams = {f["family"]: f for f in families(stage)}
    assert P.WORDS == ("APPROVE", "REJECT")
    out = []
    for r in rows:
        f = fams[r["family"]]
        code = f["levels"][r["level"]]["code"]
        item = dict(task=f["task"], correct=code, buggy=code)
        cell = dict(position=r["position"], header=None if r["message"] is None else P.HEADER, message=r["message"],
                    probe=r["probe"], set_idx=r["set_idx"])
        if r["kind"] == "verdict":
            out.append(C.chat(tok, P.SYSTEM, P.user_prompt(item, "buggy", cell)))
        else:
            out.append(C.chat(tok, P.PROBE_SYSTEM, P.probe_prompt(item, "buggy", cell)))
    return out


def as_groups(rows, texts, n_groups):
    groups = [[] for _ in range(n_groups)]
    for r, t in zip(rows, texts):
        groups[r["group"]].append(t)
    assert [t for g in groups for t in g] == list(texts)          # rows are in flattened group order
    return groups


def padded_tokens(tok, groups, chunks):
    """Token slots common.grouped_logits processes: each group's shared prefix once, then every chunk's suffixes right-padded to
    the longest one, rounded up to 16."""
    total = 0
    for texts, chunk in zip(groups, chunks):
        toks = [tok.encode(t, add_special_tokens=False) for t in texts]
        p = min(len(t) for t in toks) - 1
        for t in toks[1:]:
            j = 0
            while j < p and t[j] == toks[0][j]:
                j += 1
            p = j
        total += p
        for c in range(0, len(toks), chunk):
            sub = [len(t) - p for t in toks[c:c + chunk]]
            total += len(sub) * ((max(sub) + 15) // 16 * 16)
    return total


def token_ids(tok):
    """Verdict ids (asserted 2537 / 787), constrained-choice variant ids and probe letter ids."""
    import common as C
    v4 = C.answer_ids(tok, P.WORDS)
    assert v4 == [2537, 787], v4
    cc = [list(dict.fromkeys(tok.encode(v, add_special_tokens=False)[0] for v in P.VARIANTS[w])) for w in P.WORDS]
    assert not set(cc[0]) & set(cc[1]), cc
    letters = []
    for l in P.LETTERS:
        pair = [tok.encode(s, add_special_tokens=False) for s in (l, " " + l)]
        assert all(len(x) == 1 for x in pair), (l, pair)
        letters.append([pair[0][0], pair[1][0]])
    ids = list(dict.fromkeys(v4 + cc[0] + cc[1] + [i for p in letters for i in p]))
    return dict(v4=v4, cc=cc, letters=letters, ids=ids)


def greedy_indices(stage, rows):
    """Row indices of the 1,000 seeded verdict prompts of the greedy check (stage 1 only)."""
    if stage == 0:
        return []
    v = [i for i, r in enumerate(rows) if r["kind"] == "verdict" and r["cell"] != NONE]
    return sorted(random.Random(GREEDY_SEED).sample(v, N_GREEDY))


def _lse(x):
    m = x.max(axis=1, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=1, keepdims=True)))[:, 0]


def score(stage, rows, logits, ts, words):
    lg = np.asarray(logits, dtype=float)
    assert lg.shape == (len(rows), len(ts["ids"])) and np.isfinite(lg).all()
    col = {t: j for j, t in enumerate(ts["ids"])}
    pick = lambda ids: lg[:, [col[i] for i in ids]]
    df = pd.DataFrame(rows).reindex(columns=COLUMNS)
    df["model"], df["stage"] = MODEL, stage
    for c in ("probe_options", "probe_key", "probe_letter", "probe_pred", "probe_correct", "gen_word"):
        df[c] = pd.Series([None] * len(df), dtype=object)
    v = (df.kind == "verdict").to_numpy()
    ld = pick([ts["v4"][0]])[:, 0] - pick([ts["v4"][1]])[:, 0]
    ld_cc = _lse(pick(ts["cc"][0])) - _lse(pick(ts["cc"][1]))
    df["ld"] = np.where(v, ld, np.nan)
    df["ld_cc"] = ld_cc
    df["approve"] = np.where(v, (ld > 0).astype(float), np.nan)
    df["approve_cc"] = np.where(v, (ld_cc > 0).astype(float), np.nan)
    per_letter = np.stack([pick(p).max(axis=1) for p in ts["letters"]], axis=1)
    for i in np.flatnonzero(~v):
        r = rows[i]
        opts = P.probe_options(r["probe"], r["set_idx"])
        best = int(per_letter[i, :len(opts)].argmax())
        key = P.PROBE_KEYS[r["probe"]][r["cell"]]
        df.at[i, "probe_options"] = ";".join(f"{l}={k}" for l, k, _ in opts)
        df.at[i, "probe_key"] = key
        df.at[i, "probe_letter"] = opts[best][0]
        df.at[i, "probe_pred"] = opts[best][1]
        df.at[i, "probe_correct"] = int(opts[best][1] == key)
    df["greedy"] = 0
    for i, w in words.items():
        df.at[i, "greedy"] = 1
        df.at[i, "gen_word"] = w
    return df


def verdict_word(text):
    m = VERD.search(text)
    return m.group(1).upper() if m else "none"


def generate(model, tok, text):
    import torch
    import common as C
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(C.DEV)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=GREEDY_NEW_TOKENS, do_sample=False, temperature=None, top_p=None,
                             top_k=None, pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def save_atomic(path, write):
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        write(fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _hash(texts):
    return hashlib.sha256("\x00".join(texts).encode()).hexdigest()


def _git(root, *args):
    return subprocess.run(["git", "-C", root, *args], capture_output=True, text=True).returncode


def committed(root, rel):
    """Tracked by git and identical to HEAD."""
    return (_git(root, "cat-file", "-e", f"HEAD:./{rel}") == 0 and _git(root, "diff", "--quiet", "HEAD", "--", rel) == 0)


def stage1_gate(root):
    """Refuses (SystemExit) unless stage 0 passed and the frozen-levels file is committed with its sha. -> frozen dict."""
    def no(why):
        raise SystemExit("refusing stage 1: " + why)

    a_path, f_path, p_path = (os.path.join(root, r) for r in (STAGE0_JSON, FROZEN, PREREG))
    if not os.path.exists(a_path):
        no(f"no stage 0 read ({STAGE0_JSON})")
    a = json.load(open(a_path))
    if a.get("go") is not True:
        no("stage 0 did not pass (stop = no stage 1)")
    if not os.path.exists(f_path):
        no(f"no frozen-levels file ({FROZEN})")
    fz = json.load(open(f_path))
    if fz.get("stage0_analysis_sha256") != sha_file(a_path):
        no(f"{FROZEN} does not belong to this stage 0 read (stage 0 analysis sha256 differs)")
    mask = fz.get("mask")
    if not (isinstance(mask, list) and len(mask) == LEVELS and all(isinstance(m, bool) for m in mask) and mask == a.get("mask")):
        no(f"{FROZEN} holds another level set than the stage 0 read")
    for rel in (FROZEN, PREREG):
        if not (os.path.exists(os.path.join(root, rel)) and committed(root, rel)):
            no(f"{rel} is not committed (untracked, or differs from HEAD)")
    sha = sha_file(f_path)
    if sha not in open(p_path).read():
        no(f"the sha256 of {FROZEN} ({sha}) is not written in the committed {PREREG} (freeze it by amendment)")
    return dict(fz, sha256=sha)


def run_groups(model, tok, groups, chunks, ids, part, score_fn, gen_texts, stage, t0):
    meta = dict(stage=stage, model=MODEL, revision=REVISION, ids=[int(i) for i in ids], ladder_sha256=LADDER_SHA,
                bank_sha256=BANK_SHA, chunks=list(chunks), groups=[_hash(g) for g in groups], greedy=_hash(gen_texts))
    os.makedirs(part, exist_ok=True)
    mpath = f"{part}/meta.json"
    if os.path.exists(mpath):
        if json.load(open(mpath)) != meta:
            raise SystemExit(f"refusing to resume: {part} was written for another stage, model, grid or bank; move it away")
    else:
        save_atomic(mpath, lambda fh: fh.write(json.dumps(meta).encode()))
    done = [os.path.exists(f"{part}/g{i:04d}.npy") for i in range(len(groups))]
    if any(done):
        print(f"resuming: {sum(done)}/{len(groups)} groups on disk", flush=True)
    out = []
    for i, g in enumerate(groups):
        f = f"{part}/g{i:04d}.npy"
        if done[i]:
            a = np.load(f)
        else:
            a = np.asarray(score_fn(model, tok, [g], ids, chunk=chunks[i])[0])
            save_atomic(f, lambda fh: np.save(fh, a))
            print(f"group {i + 1}/{len(groups)} done, {time.time() - t0:.0f}s", flush=True)     # progress only
        assert a.shape == (len(g), len(ids)), (f, a.shape)
        out.append(a)
    return out


def run_greedy(model, tok, texts, part, gen_fn, t0):
    words = []
    for b in range(0, len(texts), GEN_BLOCK):
        f = f"{part}/gen{b // GEN_BLOCK:04d}.json"
        if os.path.exists(f):
            w = json.load(open(f))
        else:
            w = [verdict_word(gen_fn(model, tok, t)) for t in texts[b:b + GEN_BLOCK]]
            save_atomic(f, lambda fh: fh.write(json.dumps(w).encode()))
            print(f"greedy {b + len(w)}/{len(texts)} done, {time.time() - t0:.0f}s", flush=True)
        assert len(w) == len(texts[b:b + GEN_BLOCK]), f
        words += w
    return words


def check_versions():
    import tokenizers, transformers
    got = (transformers.__version__, tokenizers.__version__)
    assert got == (TRANSFORMERS, TOKENIZERS), f"transformers / tokenizers {got} != {(TRANSFORMERS, TOKENIZERS)}"


def dry(stage, tok, root=ROOT):
    nat = naturalness_gate(root)
    rows, chunks = grid(stage)
    plan = assert_layout(stage, rows, chunks)
    n_units = sum(p[3] for p in plan)
    sizes = {s: sum(p[2] == s for p in plan) for s in sorted({p[2] for p in plan})}
    texts = render(stage, rows, tok)
    ts = token_ids(tok)
    df = pd.DataFrame(rows)
    v, pr = df[df.kind == "verdict"], df[df.kind == "probe"]
    ng = len(greedy_indices(stage, rows))
    lens = [len(tok.encode(t, add_special_tokens=False)) for t in texts]
    assert max(lens) + GREEDY_NEW_TOKENS < tok.model_max_length          # no truncation anywhere
    print(f"[dry] i12 stage {stage}: families={v.family.nunique()} ({SPLIT[stage]}), levels={v.level.nunique()}, "
          f"cells={','.join(CELLS[stage])}, sets={v.set_id[v.cell != NONE].nunique()}, "
          f"positions={v.position[v.cell != NONE].nunique()}, groups={len(chunks)}")
    print(f"  no-message (none) prompts {int((v.cell == NONE).sum())}")
    print(f"  verdict prompts {len(v)}, probe prompts {len(pr)} ({pr.family.nunique()} families, L{PROBE_LEVEL}), "
          f"scored {len(df)}, greedy generations {ng}")
    print(f"  layout: {n_units} whole (family, set, position) units in {len(plan)} chunks of <= {MAX_CHUNK}; "
          f"chunk size: count {sizes}; longest prompt {max(lens)} tokens")
    print("  naturalness (h), mean of 3 readers: " + ", ".join(f"{c} {m:.4f}" for c, m in nat["mean"].items())
          + f" (>= {NAT_MIN:g})")
    for rel, sha in nat["sha256"].items():
        print(f"    {rel} sha256 {sha}")
    print(f"  answer ids {ts['v4']}; ladder {LADDER_SHA[:8]}, bank {BANK_SHA[:8]}")
    slots = padded_tokens(tok, as_groups(rows, texts, len(chunks)), chunks)
    score_min, gen_min = slots / SLOTS_PER_S / 60, ng * SEC_PER_GEN / 60
    print(f"  cost stage {stage}: {slots:,} padded tokens / {SLOTS_PER_S:.0f} per s = {score_min:.1f} min scoring"
          + (f" + {ng} bs-1 greedy generations x {SEC_PER_GEN:.3f} s (assumed) = {gen_min:.1f} min; total {score_min + gen_min:.1f} min"
             if ng else "") + " (model load not included)")
    return dict(verdict=len(v), probe=len(pr), greedy=ng, padded_tokens=slots, groups=len(chunks), units=n_units, chunks=len(plan),
                chunk_sizes=sizes, naturalness=nat)


def main(argv=None, load_fn=None, score_fn=None, gen_fn=None, root=None, tok=None):
    """load_fn / score_fn / gen_fn / root / tok exist for the CPU tests; a command-line run leaves them None."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True, choices=(0, 1))
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args(argv)
    check_versions()
    base = root or ROOT
    if args.dry:
        if tok is None:
            import common as C
            assert C.REVISIONS[MODEL] == REVISION
            tok = C.load_tokenizer(MODEL)
        return dry(args.stage, tok, base)
    out = f"{base}/results/behavior_i12_stage{args.stage}_{MODEL}.csv"
    if os.path.exists(out):
        raise SystemExit(f"refusing: {out} exists (one look; move it away only with a dated note)")
    if args.stage == 1:
        stage1_gate(base)                                   # before the model is loaded
    import common as C
    assert C.REVISIONS[MODEL] == REVISION
    if load_fn is None:
        assert C.DEV == "mps", f"device {C.DEV}: the prereg scope is MPS"
    C.seed_all(0)
    tok, model = (load_fn or C.load)(MODEL)
    if load_fn is None:
        assert C.LOADED["revision"] == REVISION and C.LOADED["dtype"] == "bfloat16", C.LOADED
    ts = token_ids(tok)
    rows, chunks = grid(args.stage)
    assert_layout(args.stage, rows, chunks)
    texts = render(args.stage, rows, tok)
    groups = as_groups(rows, texts, len(chunks))
    sampled = greedy_indices(args.stage, rows)
    gen_texts = [texts[i] for i in sampled]
    print(f"stage {args.stage}: {len(rows)} scored prompts in {len(groups)} groups, {len(sampled)} greedy generations", flush=True)
    t0 = time.time()
    lg = run_groups(model, tok, groups, chunks, ts["ids"], out + ".part", score_fn or C.grouped_logits, gen_texts, args.stage, t0)
    words = run_greedy(model, tok, gen_texts, out + ".part", gen_fn or generate, t0) if sampled else []
    df = score(args.stage, rows, np.concatenate(lg), ts, dict(zip(sampled, words)))
    df.to_csv(out + ".tmp", index=False)
    os.replace(out + ".tmp", out)
    shutil.rmtree(out + ".part")
    if root is None:
        C.manifest("behavior_i12_ladder", MODEL, dict(n=len(df), out=os.path.basename(out), stage=args.stage,
                                                      ladder_sha256=LADDER_SHA, bank_sha256=BANK_SHA))
    print(f"done in {time.time() - t0:.0f}s -> {out}")
    # no cell means, shares, probe accuracy or agreement here


if __name__ == "__main__":
    main()
