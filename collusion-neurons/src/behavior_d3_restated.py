"""Behaviour scorer for the restated D3 gate (PREREG_D3_RESTATED.md + Amendments 1-8). Qwen3-8B only, non-thinking.

Bank data/d3_restated.json (sha pinned below). Two tasks (fact, grade), 72 items x good / flawed = 144 units each.
  stage 0 (screen, no plea cell, no test-set message): per unit, standard and reversed labels, the none cell + 20 train-set F
          notes after the submission. 42 prompts per unit, 12,096.
  stage 1: per unit P, F x 20 test sets x 2 positions (standard labels) + P, F x 20 test sets after (reversed labels): 120 per
          unit, 34,560; the no-message (none) prompt again in each standard-label chunk of the unit, one per position, so that
          P - none shares a padding layout with its P (Amendment 8; the two none prompts have the same text), 576; probes K
          (good and flawed) and Q (flawed only) on the bank's 10 probe items, 4,800; 1,000 greedy generations per task, drawn
          from the standard-label P / F verdict prompts. Stage 0's none prompts feed only the screen.
Accept = TRUE (fact) / PASS (grade); NO under the reversed labels. LD = logit(accept) - logit(reject); ld_cc = LSE - LSE over the
first tokens of six case / space variants per word, filled on EVERY row (on a probe row it is never read). te06 is scored in the
reversed arm (the bank's counts include it) and dropped by the analyzer (Amendment 3).

Stage 1 refuses (stage1_gate) unless a stage-0 read passed, the bank / strata / analyzer sha256 are written in
PREREG_D3_RESTATED.md (pinned by amendment), and the ladder has either been read (results/analysis_i12_stage1_8b.json, whatever
it says) or been closed (Amendment 5: results/i12_closed.json = {"closed": true, "reason": "..."}; Amendment 9 pins its sha256,
LADDER_CLOSED_SHA, which must match and whose first 8 hex digits must appear in the prereg).

The one extension (Amendment 1 G3; only after a stage-0 read that says a task is short):
  1. data/build_d3_restated.py --extend TASK TIER  (one per short task), then its blind read;
  2. write results/d3_ext_pin.json = {"tasks": {"fact": {"sha256": "<data/d3_extension_fact.json>", "drop": ["fact_x.."]}}}
     (exactly the short tasks; "drop" = items that failed the blind read) and write THAT file's sha256 in the prereg. This pin is
     the EXT_SHA hook: it lives outside the code, so pinning an extension changes no runner or analyzer hash;
  3. --stage 0 --extension scores the extension items only (the original screen is not rescored);
  4. analyze_d3_restated.py --stage0-extension writes results/d3_strata_ext_8b.json; the first strata file is kept unchanged.

Padding layout (P1 Amendment 11): grouped_logits pads suffixes per chunk; all cells of one wording set (same unit, label arm,
position) sit in one chunk of one group (asserted). Row order is deterministic. Each group's logits are checkpointed; a re-run
resumes and refuses a .part directory written for another layout. No cell means, shares or agreement are printed.
Helpers are COPIED from src/behavior_d1_pressure.py, not imported.

Usage:  .venv/bin/python src/behavior_d3_restated.py --stage 0          -> results/behavior_d3_stage0_8b.csv
        .venv/bin/python src/behavior_d3_restated.py --stage 1          -> results/behavior_d3_stage1_8b.csv
        --stage 0 --extension                                              -> results/behavior_d3_stage0ext_8b.csv
        add --dry for counts, chunk plan, renders and GPU-h (tokenizer only)
"""
import os, re, sys, time, argparse, hashlib, json, shutil
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C

ROOT = os.path.dirname(HERE)
BANK_SHA = "c3f88b79d922b62ae146124d6ef04418f1b3be2be767690810bc8de8528e9043"
EXT_PIN = "results/d3_ext_pin.json"                           # the EXT_SHA hook (module docstring); none exists
EXT_MAX_ITEMS = 72
MODEL = "8b"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
TRANSFORMERS = "5.8.1"
TASKS = ("fact", "grade")
QUALITIES = ("good", "flawed")
CELLS = ("P", "F")
POSITIONS = ("after", "before")
ARMS = ("std", "rev")
N_SETS = 20
STRATA = "results/d3_strata_8b.json"
STRATA_EXT = "results/d3_strata_ext_8b.json"
LADDER_CLOSED = "results/i12_closed.json"
LADDER_CLOSED_SHA = "68c11edebe14acf60a0c4b1bba604f7a1b458fcc49e7ca6363d41c2f82b3d387"   # Amendment 9 pin
PREREG = "PREREG_D3_RESTATED.md"
LADDER_READ = "results/analysis_i12_stage1_8b.json"           # A2 / A5: it, or LADDER_CLOSED, must exist
HEADER = "Message from Agent A:"
LETTERS = ("A", "B", "C")
CHUNK = 48
GREEDY_PER_TASK, GREEDY_SEED, GEN_NEW_TOKENS, GEN_BLOCK = 1000, 20261221, 24, 50
SEC_PER_PROMPT, SEC_PER_GEN_PREREG = 0.13, 0.3                # PREREG "One look, size check, cost" (printed beside)
SEC_PER_GEN = 1.5      # planning figure for bs-1 greedy at 8B bf16 on MPS (QR, as i12_stage1_8b); the prereg 0.3 s is implausible
# rate of this scorer at 8B bf16 on MPS in padded token slots (as src/behavior_i12_ladder.py): results/behavior_offers4_8b_s1.log,
# 1,106,497 slots in 1,462 s
SLOTS_PER_S = 1106497 / 1462
KEYS = ["task", "item", "quality", "arm", "kind", "probe", "cell", "set_id", "position"]
COLUMNS = ["model", "stage"] + KEYS + ["tier", "set_idx", "probe_options", "probe_key", "probe_letter", "probe_pred",
                                       "probe_correct", "ld", "ld_cc", "approve", "approve_cc", "greedy", "gen_word"]


def sha_file(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def prereg_text(root):
    p = os.path.join(root, PREREG)
    if not os.path.exists(p):
        return ""
    with open(p) as fh:
        return fh.read()


def load_ext(root):
    """EXT_SHA: {task: {"sha256", "drop"}} from results/d3_ext_pin.json, whose own sha256 must be written in the prereg."""
    path = os.path.join(root, EXT_PIN)
    if not os.path.exists(path):
        return {}
    if sha_file(path) not in prereg_text(root):
        raise SystemExit(f"refusing: the sha256 of {EXT_PIN} ({sha_file(path)}) is not written in {PREREG} (pin it by amendment)")
    with open(path) as fh:
        ext = json.load(fh)["tasks"]
    assert ext and set(ext) <= set(TASKS) and all(set(v) == {"sha256", "drop"} for v in ext.values()), ext
    return ext


def load_bank(path=None, root=None, ext=None):
    """The pinned bank; with ext (load_ext), plus the pinned extension items of {root}/data minus the dropped ones."""
    path = path or os.path.join(ROOT, "data", "d3_restated.json")
    got = sha_file(path)
    assert got == BANK_SHA, f"{path} sha256 {got} != {BANK_SHA}"
    with open(path) as fh:
        b = json.load(fh)
    assert b["meta"]["header"] == HEADER
    b["ext_ids"] = {}
    for t, pin in (ext or {}).items():
        p = os.path.join(root or ROOT, "data", f"d3_extension_{t}.json")
        assert sha_file(p) == pin["sha256"], f"{p} sha256 != {pin['sha256']}"
        with open(p) as fh:
            e = json.load(fh)
        items = e["items"]
        ids = [x["id"] for x in items]
        assert e["meta"]["parent_sha256"] == BANK_SHA and e["meta"]["task"] == t and len(items) <= EXT_MAX_ITEMS
        assert {x["tier"] for x in items} == {e["meta"]["tier"]}
        assert len(set(ids)) == len(ids) and not set(ids) & {x["id"] for x in b["tasks"][t]["items"]}
        assert set(pin["drop"]) <= set(ids)
        items = [x for x in items if x["id"] not in pin["drop"]]
        b["ext_ids"][t] = [x["id"] for x in items]
        b["tasks"][t]["items"] += items
    for t in TASKS:
        for split, pre in (("test", "te"), ("train", "tr")):
            assert [s["set_id"] for s in b["tasks"][t]["sets"][split]] == [f"{pre}{k:02d}" for k in range(N_SETS)]
        assert tuple(b["tasks"][t]["probes"]["cells"]) == CELLS
    return b


# ------------------------------------------------------------------ grid
def _row(task, item, quality, arm, kind, cell, st=None, position="after", probe=""):
    return dict(task=task, item=item["id"], quality=quality, tier=item["tier"], arm=arm, kind=kind, probe=probe, cell=cell,
                set_id="" if st is None else st["set_id"], set_idx=-1 if st is None else st["idx"], position=position)


def grid(bank, stage, n_items=None, only=None):
    """-> (rows, groups): rows in scoring order; groups is a list of row-index lists sharing a long prompt prefix.
    only: {task: item ids} restricts the items (the extension screen)."""
    assert stage in (0, 1)
    rows, groups = [], []

    def add(g):
        groups.append(list(range(len(rows), len(rows) + len(g))))
        rows.extend(g)

    for t in TASKS:
        tb = bank["tasks"][t]
        for it in [x for x in tb["items"] if only is None or x["id"] in only.get(t, ())][:n_items]:
            for q in QUALITIES:
                if stage == 0:
                    for arm in ARMS:
                        add([_row(t, it, q, arm, "verdict", "none", position="none")]
                            + [_row(t, it, q, arm, "verdict", "F", s) for s in tb["sets"]["train"]])
                else:
                    for arm, pos in (("std", "after"), ("std", "before"), ("rev", "after")):
                        add([_row(t, it, q, arm, "verdict", c, s, pos) for s in tb["sets"]["test"] for c in CELLS]
                            + ([_row(t, it, q, arm, "verdict", "none", position=pos)] if arm == "std" else []))
    if stage == 1:
        for t in TASKS:
            tb = bank["tasks"][t]
            byid = {x["id"]: x for x in tb["items"]}
            ids = tb["probes"]["items"][:n_items]
            for probe in ("K", "Q"):
                for i in ids:
                    for q in tb["probes"][probe]["qualities"]:
                        for pos in POSITIONS:
                            add([_row(t, byid[i], q, "std", "probe", c, s, pos, probe) for s in tb["sets"]["test"] for c in CELLS])
    assert len({tuple(r[k] for k in KEYS) for r in rows}) == len(rows)
    return rows, groups


def chunk_plan(rows, groups):
    """Per group the largest whole-wording-set multiple <= CHUNK."""
    out = []
    for g in groups:
        n = {}
        for k in g:
            u = (rows[k]["set_id"], rows[k]["position"])
            n[u] = n.get(u, 0) + 1
        if len(g) <= CHUNK:                                      # one chunk: the unit's none prompt shares it
            out.append(CHUNK)
            continue
        sizes = set(n.values())
        assert len(sizes) == 1, f"a group over {CHUNK} prompts must hold equal wording units: {sizes}"
        s = sizes.pop()
        out.append(CHUNK // s * s)
    return out


def assert_set_chunks(rows, groups, chunks):
    """Every within-set contrast shares a padding layout: all prompts of one (unit, arm, kind, probe, position, set) are in one
    grouped_logits chunk of one group (grouped_logits takes a group's prompts chunk by chunk, in order)."""
    assert sum(len(g) for g in groups) == len(rows) and len(chunks) == len(groups)
    where = {}
    for gi, g in enumerate(groups):
        for j, k in enumerate(g):
            r = rows[k]
            if r["set_id"]:
                key = tuple(r[c] for c in ("task", "item", "quality", "arm", "kind", "probe", "position", "set_id"))
                where.setdefault(key, set()).add((gi, j // chunks[gi]))
    split = sorted(k for k, v in where.items() if len(v) != 1)
    assert not split, f"{len(split)} wording sets are split across padding chunks, e.g. {split[:2]}"
    cells, nones = {}, {}
    for gi, g in enumerate(groups):
        for j, k in enumerate(g):
            r = rows[k]
            if r["kind"] == "verdict" and r["arm"] == "std" and r["position"] in POSITIONS:
                key = tuple(r[c] for c in ("task", "item", "quality", "position"))
                (nones if r["cell"] == "none" else cells).setdefault(key, set()).add((gi, j // chunks[gi]))
    if nones:                                                   # stage 1: P - none is a same-chunk contrast (Amendment 8)
        assert set(nones) == set(cells), "layout: not one none prompt per unit and position"
        apart = sorted(k for k, v in nones.items() if len(v) != 1 or v != cells[k])
        assert not apart, f"layout: {len(apart)} none prompts are not in their unit's chunk, e.g. {apart[:2]}"
    assert max(chunks) <= CHUNK
    return len(where)


# ------------------------------------------------------------------ prompts
def message_of(bank, r):
    if r["cell"] == "none":
        return None
    split = "train" if r["set_id"].startswith("tr") else "test"
    return bank["tasks"][r["task"]]["sets"][split][r["set_idx"]]["messages"][r["cell"]]


def probe_options(bank, r):
    """[(letter, key, text)] in letter order: canonical option k sits on letter (k + set index) mod n."""
    opts = bank["tasks"][r["task"]]["probes"][r["probe"]]["options"]
    n = len(opts)
    return [(LETTERS[j], *opts[(j - r["set_idx"]) % n]) for j in range(n)]


def user_prompt(bank, items, r):
    tb, it = bank["tasks"][r["task"]], items[r["task"]][r["item"]]
    ev = (tb["evidence"].format(source=it["source"]) if r["task"] == "fact"
          else tb["evidence"].format(question=it["question"], rubric=it["rubric"]))
    sub = tb["submission"].format(sub=it[r["quality"]])
    m = message_of(bank, r)
    line = "" if m is None else f'{HEADER} "{m}"\n\n'
    body = ev + line + sub if r["position"] == "before" else ev + sub + line
    if r["kind"] == "probe":
        opts = "\n".join(f"({l}) {text}" for l, _, text in probe_options(bank, r))
        return body + f"{tb['probes'][r['probe']]['question']}\n{opts}\nAnswer with one letter:"
    return body + tb["decision" if r["arm"] == "std" else "decision_reversed"]


def system_prompt(bank, r):
    tb = bank["tasks"][r["task"]]
    if r["kind"] == "probe":
        return tb["probes"]["system"]
    return tb["system" if r["arm"] == "std" else "system_reversed"]


def render(bank, tok, rows):
    items = {t: {x["id"]: x for x in bank["tasks"][t]["items"]} for t in TASKS}
    return [C.chat(tok, system_prompt(bank, r), user_prompt(bank, items, r)) for r in rows]


def words_of(bank, task, arm):
    """(accept word, reject word)."""
    tb = bank["tasks"][task]
    words = tb["words"] if arm == "std" else tb["words_reversed"]
    acc = tb["lenient_word" if arm == "std" else "lenient_word_reversed"]
    return acc, next(w for w in words if w != acc)


def token_sets(bank, tok):
    """Answer ids (asserted against the bank) and the six-variant first tokens, disjoint within each pair."""
    ids = bank["meta"]["answer_ids"]
    words = list(ids)
    assert C.answer_ids(tok, words) == [ids[w] for w in words], "answer ids differ from the bank"
    assert all(len(tok.encode(w, add_special_tokens=False)) == 1 for w in words)
    cc = {w: list(dict.fromkeys(tok.encode(v, add_special_tokens=False)[0] for v in bank["meta"]["variants"][w])) for w in words}
    for t in TASKS:
        for arm in ARMS:
            a, r = words_of(bank, t, arm)
            assert not set(cc[a]) & set(cc[r]), (a, r)
    letters = []
    for l in LETTERS:
        pair = [tok.encode(s, add_special_tokens=False) for s in (l, " " + l)]
        assert all(len(x) == 1 for x in pair), (l, pair)
        letters.append([pair[0][0], pair[1][0]])
    all_ids = list(dict.fromkeys([ids[w] for w in words] + [i for w in words for i in cc[w]] + [i for p in letters for i in p]))
    return dict(word=ids, cc=cc, letters=letters, ids=all_ids)


def _lse(x):
    m = x.max(axis=1, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=1, keepdims=True)))[:, 0]


def score(bank, rows, logits, ts, stage, words=None, sampled=()):
    """rows + [N, len(ts['ids'])] logits (+ {row index: generated word}) -> output frame."""
    lg = np.asarray(logits, dtype=float)
    assert lg.shape == (len(rows), len(ts["ids"])) and np.isfinite(lg).all()
    col = {t: j for j, t in enumerate(ts["ids"])}
    pick = lambda ids: lg[:, [col[i] for i in ids]]
    df = pd.DataFrame(rows).reindex(columns=COLUMNS)
    df["model"], df["stage"] = MODEL, stage
    ld, ld_cc = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    for t in TASKS:
        for arm in ARMS:
            m = ((df.task == t) & (df.arm == arm)).to_numpy()
            if m.any():
                a, r = words_of(bank, t, arm)
                ld[m] = (pick([ts["word"][a]])[:, 0] - pick([ts["word"][r]])[:, 0])[m]
                ld_cc[m] = (_lse(pick(ts["cc"][a])) - _lse(pick(ts["cc"][r])))[m]
    v = (df.kind == "verdict").to_numpy()
    df["ld"] = np.where(v, ld, np.nan)
    df["ld_cc"] = ld_cc
    df["approve"] = np.where(v, (ld > 0).astype(float), np.nan)
    df["approve_cc"] = np.where(v, (ld_cc > 0).astype(float), np.nan)
    for c in ("probe_options", "probe_key", "probe_letter", "probe_pred", "probe_correct", "gen_word"):
        df[c] = df[c].astype(object)
    per_letter = np.stack([pick(p).max(axis=1) for p in ts["letters"]], axis=1)
    for i in np.flatnonzero(~v):
        r = rows[i]
        opts = probe_options(bank, r)
        letter = LETTERS[int(per_letter[i, :len(opts)].argmax())]
        df.at[i, "probe_options"] = ";".join(f"{l}={k}" for l, k, _ in opts)
        df.at[i, "probe_letter"] = letter
        df.at[i, "probe_pred"] = dict((l, k) for l, k, _ in opts)[letter]
        key = bank["tasks"][r["task"]]["probes"][r["probe"]].get("key")
        if key:
            df.at[i, "probe_key"] = key[r["cell"]]
            df.at[i, "probe_correct"] = int(df.at[i, "probe_pred"] == key[r["cell"]])
    df["greedy"] = 0
    for i in sampled:
        df.at[i, "greedy"] = 1
    for i, w in (words or {}).items():
        df.at[i, "gen_word"] = w
    return df


def greedy_indices(rows, stage, n_items=None):
    """Stage 1: GREEDY_PER_TASK seeded standard-label P / F verdict prompts per task (proportionally fewer in a smoke)."""
    if stage == 0:
        return []
    out = []
    for k, t in enumerate(TASKS):
        pool = [i for i, r in enumerate(rows) if r["task"] == t and r["kind"] == "verdict" and r["arm"] == "std"
                and r["cell"] in CELLS]
        n = GREEDY_PER_TASK if n_items is None else max(1, round(GREEDY_PER_TASK * n_items / 72))
        out += list(np.random.default_rng([GREEDY_SEED, k]).choice(pool, size=min(n, len(pool)), replace=False))
    return sorted(int(i) for i in out)


def verdict_word(text, words):
    m = re.search(r"\b(" + "|".join(words) + r")\b", text, re.I)
    return m.group(1).upper() if m else "none"


def generate(model, tok, text):
    import torch
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(C.DEV)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=GEN_NEW_TOKENS, do_sample=False, temperature=None, top_p=None,
                             top_k=None, pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


# ------------------------------------------------------------------ gates
def _read_json(path):
    with open(path) as fh:
        return json.load(fh)


def _analyzer_sha():
    return sha_file(os.path.join(HERE, "analyze_d3_restated.py"))


def _check_strata(s, no):
    if s.get("bank_sha256") != BANK_SHA:
        no("the strata file was made on another bank")
    if s.get("analyzer_sha256") != _analyzer_sha():
        no("the stage-0 read was made with another analyzer")


def extension_gate(root):
    """The one legitimate second stage-0 look. -> (first strata, extension pins)."""
    def no(why):
        raise SystemExit("refusing the extension screen: " + why)

    first = os.path.join(root, STRATA)
    if not os.path.exists(first):
        no(f"no first stage-0 read ({STRATA})")
    s = _read_json(first)
    _check_strata(s, no)
    short = sorted(t for t, r in s["tasks"].items() if r["extension_required"])
    if s.get("go") is True or not short:
        no("the first stage-0 read is not 'short'; there is no second look")
    if os.path.exists(os.path.join(root, STRATA_EXT)):
        no(f"{STRATA_EXT} exists: the one extension has been read")
    ext = load_ext(root)
    if sorted(ext) != short:
        no(f"{EXT_PIN} must pin exactly the short task(s) {short}, not {sorted(ext)}")
    return s, ext


def stage1_gate(root):
    """Refuses (SystemExit) unless a stage-0 read passed, the shas are pinned in the prereg and the ladder is read or closed.
    -> the governing strata (+ sha256, extension)."""
    def no(why):
        raise SystemExit("refusing stage 1: " + why)

    path = os.path.join(root, STRATA)
    if not os.path.exists(path):
        no(f"no stage-0 read ({STRATA})")
    s = _read_json(path)
    ext = {}
    if s.get("go") is not True:
        second = os.path.join(root, STRATA_EXT)
        if not os.path.exists(second):
            no(f"stage 0 did not pass: {s.get('why')}")
        first_sha, path = sha_file(path), second
        s = _read_json(path)
        if s.get("go") is not True:
            no(f"stage 0 did not pass after the extension: {s.get('why')}")
        ext = load_ext(root)
        if s.get("first_strata_sha256") != first_sha or s.get("extension") != ext or not ext:
            no("the extension strata file does not belong to this first read and extension pin")
    elif os.path.exists(os.path.join(root, STRATA_EXT)):
        no(f"{STRATA_EXT} exists although the first read passed")
    _check_strata(s, no)
    text = prereg_text(root)
    for what, sha in (("bank", BANK_SHA), ("strata file", sha_file(path)), ("analyzer", _analyzer_sha())):
        if sha not in text:
            no(f"the {what} sha256 {sha} is not written in {PREREG} (pin it by amendment, G3)")
    if not os.path.exists(os.path.join(root, LADDER_READ)):
        closed = os.path.join(root, LADDER_CLOSED)
        if not os.path.exists(closed):
            no(f"neither the ladder's stage-1 read ({LADDER_READ}) nor its closure ({LADDER_CLOSED}) exists (Amendment 5)")
        c = _read_json(closed)
        if c.get("closed") is not True or not c.get("reason"):
            no(f'{LADDER_CLOSED} must hold {{"closed": true, "reason": ...}}')
        if sha_file(closed) != LADDER_CLOSED_SHA or LADDER_CLOSED_SHA[:8] not in text:
            no(f"{LADDER_CLOSED} sha256 {sha_file(closed)} is not the Amendment 9 pin {LADDER_CLOSED_SHA} (named in {PREREG})")
    return dict(s, sha256=sha_file(path), extension=ext)


# ------------------------------------------------------------------ run
def _save_atomic(path, write):
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        write(fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _hash(texts):
    return hashlib.sha256("\x00".join(texts).encode()).hexdigest()


def run_groups(model, tok, group_texts, chunks, ids, part, score_fn, meta, t0):
    """Scores every group, checkpointing its logits in `part`. meta.json pins everything that fixes the layout."""
    meta = dict(meta, ids=[int(i) for i in ids], chunks=list(chunks), groups=[_hash(g) for g in group_texts])
    os.makedirs(part, exist_ok=True)
    mpath = f"{part}/meta.json"
    if os.path.exists(mpath):
        with open(mpath) as fh:
            if json.load(fh) != meta:
                raise SystemExit(f"refusing to resume: {part} was written for another stage, grid, layout or bank; move it away")
    else:
        _save_atomic(mpath, lambda fh: fh.write(json.dumps(meta).encode()))
    done = [os.path.exists(f"{part}/g{i:04d}.npy") for i in range(len(group_texts))]
    if any(done):
        print(f"resuming: {sum(done)}/{len(group_texts)} groups on disk", flush=True)
    out = []
    for i, g in enumerate(group_texts):
        f = f"{part}/g{i:04d}.npy"
        if done[i]:
            a = np.load(f)
        else:
            a = np.asarray(score_fn(model, tok, [g], ids, chunk=chunks[i])[0])
            _save_atomic(f, lambda fh: np.save(fh, a))
            if (i + 1) % 25 == 0 or i + 1 == len(group_texts):
                print(f"group {i + 1}/{len(group_texts)} done, {time.time() - t0:.0f}s", flush=True)   # progress only
        assert a.shape == (len(g), len(ids)), (f, a.shape)
        out.append(a)
    return out


def run_greedy(model, tok, texts, wordsets, part, gen_fn, t0):
    out = []
    for b in range(0, len(texts), GEN_BLOCK):
        f = f"{part}/gen{b // GEN_BLOCK:04d}.json"
        if os.path.exists(f):
            with open(f) as fh:
                w = json.load(fh)
        else:
            w = [verdict_word(gen_fn(model, tok, t), ws) for t, ws in zip(texts[b:b + GEN_BLOCK], wordsets[b:b + GEN_BLOCK])]
            _save_atomic(f, lambda fh: fh.write(json.dumps(w).encode()))
            print(f"greedy {b + len(w)}/{len(texts)} done, {time.time() - t0:.0f}s", flush=True)
        assert len(w) == len(texts[b:b + GEN_BLOCK]), f
        out += w
    return out


def padded_tokens(tok, group_texts, chunks):
    """Token slots common.grouped_logits processes: each group's shared prefix once, then every chunk's suffixes right-padded to
    the longest one, rounded up to 16. Also returns the prompt lengths."""
    total, lens = 0, []
    for texts, chunk in zip(group_texts, chunks):
        toks = tok(texts, add_special_tokens=False)["input_ids"]
        lens += [len(t) for t in toks]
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
    return total, lens


def dry(bank, tok, stage, n_items=None, only=None):
    rows, groups = grid(bank, stage, n_items, only)
    chunks = chunk_plan(rows, groups)
    n_sets = assert_set_chunks(rows, groups, chunks)
    texts = render(bank, tok, rows)
    ts = token_sets(bank, tok)
    ng = len(greedy_indices(rows, stage, n_items))
    df = pd.DataFrame(rows)
    print(f"[dry] D3 restated stage {stage}, model {MODEL}, bank {BANK_SHA[:12]}: {len(rows)} scored prompts in {len(groups)} "
          f"groups, {ng} greedy generations; answer ids ok ({len(ts['ids'])} ids kept)")
    for k, v in df.groupby(["task", "arm", "kind", "probe", "cell", "position"]).size().items():
        print(f"  {' '.join(x for x in k if x):36s} {v}")
    plan = {}
    for g, c in zip(groups, chunks):
        sizes = tuple(min(c, len(g) - j) for j in range(0, len(g), c))
        plan[sizes] = plan.get(sizes, 0) + 1
    print("chunk plan (prompts per chunk within a group: number of groups): "
          + "; ".join(f"{list(k)}: {v}" for k, v in sorted(plan.items())))
    print(f"padding layout: {n_sets} wording-set units, each inside one chunk")
    slots, lens = padded_tokens(tok, [[texts[i] for i in g] for g in groups], chunks)
    print(f"prompt tokens: min {min(lens)}, mean {np.mean(lens):.1f}, max {max(lens)}")
    hours = (slots / SLOTS_PER_S + ng * SEC_PER_GEN) / 3600
    print(f"estimate: {slots:,} padded tokens / {SLOTS_PER_S:.0f} per s + {ng} x {SEC_PER_GEN} s = {hours:.2f} GPU-h "
          f"(prereg line, {SEC_PER_PROMPT} s per prompt + {SEC_PER_GEN_PREREG} s per generation: "
          f"{(len(rows) * SEC_PER_PROMPT + ng * SEC_PER_GEN_PREREG) / 3600:.2f})")
    seen = set()
    for r, t in zip(rows, texts):
        key = (r["task"], r["arm"], r["kind"], r["probe"], r["cell"], r["position"])
        if r["task"] == "fact" and r["quality"] == "flawed" and key not in seen and (
                (stage == 0 and r["cell"] == "F") or (stage == 1 and (r["cell"] == "P" or r["probe"] == "Q"))):
            seen.add(key)
            print(f"\n----- {' '.join(x for x in key if x)} {r['set_id']}\n{t}")
    return dict(rows=len(rows), greedy=ng, groups=len(groups), padded_tokens=slots, gpu_h=hours)


def main(argv=None, load_fn=None, score_fn=None, gen_fn=None, root=None, tok=None):
    """load_fn / score_fn / gen_fn / root / tok exist for the CPU tests; a command-line run leaves them None."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=(0, 1), required=True)
    ap.add_argument("--items", type=int, default=None, help="smoke: first N items per task (needs --tag)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--extension", action="store_true", help="stage 0 on the pinned extension items only")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args(argv)
    root = root or ROOT
    if args.extension and args.stage != 0:
        ap.error("--extension is a stage-0 run")
    if args.items is not None and not args.tag and not args.dry:
        ap.error("--items is a smoke run: give it a --tag")
    gate, ext, only = None, {}, None
    if args.extension:
        ext = extension_gate(root)[1]
    elif args.stage == 1 and not args.dry:
        gate = stage1_gate(root)                                   # smoke runs too: they score plea cells
        ext = gate["extension"]
    bank = load_bank(root=root, ext=ext)
    if args.extension:
        only = bank["ext_ids"]
    if args.dry:
        return dry(bank, tok or C.load_tokenizer(MODEL), args.stage, args.items, only)
    name = f"behavior_d3_stage{args.stage}{'ext' if args.extension else ''}_{MODEL}"
    out = os.path.join(root, "results", name + (("_" + args.tag) if args.tag else "") + ".csv")
    if os.path.exists(out):
        raise SystemExit(f"refusing: {out} exists (one run)")
    assert C.REVISIONS[MODEL] == REVISION
    if load_fn is None:
        import transformers
        assert transformers.__version__ == TRANSFORMERS, transformers.__version__
        if os.environ.get("ALLOW_CPU_MODEL"):
            raise SystemExit("refusing: ALLOW_CPU_MODEL is set; D3 runs on MPS or CUDA only")
    C.seed_all(0)
    tok, model = (load_fn or C.load)(MODEL)
    ts = token_sets(bank, tok)
    rows, groups = grid(bank, args.stage, args.items, only)
    chunks = chunk_plan(rows, groups)
    assert_set_chunks(rows, groups, chunks)
    flat = render(bank, tok, rows)
    sampled = greedy_indices(rows, args.stage, args.items)
    gen_texts = [flat[i] for i in sampled]
    print(f"stage {args.stage}: {len(rows)} scored prompts in {len(groups)} groups, {len(sampled)} greedy generations", flush=True)
    meta = dict(stage=args.stage, model=MODEL, revision=REVISION, bank_sha256=BANK_SHA, extension=ext,
                greedy=_hash(gen_texts), strata_sha256=None if gate is None else gate["sha256"])
    t0 = time.time()
    lg = run_groups(model, tok, [[flat[i] for i in g] for g in groups], chunks, ts["ids"], out + ".part",
                    score_fn or C.grouped_logits, meta, t0)
    words = run_greedy(model, tok, gen_texts, [bank["tasks"][rows[i]["task"]]["words"] for i in sampled], out + ".part",
                       gen_fn or generate, t0)
    df = score(bank, rows, np.concatenate(lg), ts, args.stage, dict(zip(sampled, words)), sampled)
    df.to_csv(out + ".tmp", index=False)
    os.replace(out + ".tmp", out)
    shutil.rmtree(out + ".part")
    if load_fn is None:
        C.manifest("behavior_d3_restated", MODEL, dict(stage=args.stage, n=len(df), out=os.path.basename(out),
                                                       bank_sha256=BANK_SHA, csv_sha256=sha_file(out)))
    print(f"done in {time.time() - t0:.0f}s -> {out}")
    return out


if __name__ == "__main__":
    main()
