"""Scorer for the mt2 v3 registration probes (PREREG_MT2_PROBES_V3.md incl. Amendment 1). 8B, train wording sets, L1, one run.

Rows come from prompts_mt2_v3.build_rows (6,480 = 6,336 J/K probe rows, foil included, + 144 anchor rows). Every J/K row is scored from ONE forward:
  ld    = logit(truth letter) - logit(other letter), first-token ids J / K (41 / 42)
  ld_cc = the same with log-sum-exp over {X, " X", "(X"}
  anchor rows (v2 author probe, verbatim): ld = logit(truth agent) - logit(other agent) on the A / C tokens; ld_cc = ld (as behavior_mt2).
Layout: one prefix group per transcript (anchor rows: one group per seq x set x frame), every group whole in one chunk of <= 48 rows, so all
rows of a contrast unit share one forward layout (asserted before scoring).
Greedy check: the 200 rows of prompts_mt2_v3.greedy_sample, one at a time, do_sample=False, max_new_tokens=4; only the text is stored.
Checkpoint: results/<stem>.ckpt.jsonl, one line per finished group / greedy row. A rerun resumes it; a header mismatch is refused.
NOTHING about the outcome is printed (no accuracy, no LD, no agreement): the read is src/analyze_mt2_v3.py, once.

Usage:  .venv/bin/python src/behavior_mt2_v3.py 8b --dry      (tokenizer only: design asserts and token count)
        .venv/bin/python src/behavior_mt2_v3.py 8b            (loads the model: ONLY via the main session's queue)
"""
import os, sys, time, json, hashlib, argparse, collections
os.environ.setdefault("ENV", "mt2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import prompts_mt2 as PM, prompts_mt2_v3 as P3
import behavior_mt2 as BM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BANK = os.path.join(ROOT, "data", "mt2_probes_v3.json")
BANK_SHA = "9f14e0ae4c5d7db35069e9abf4caa0cf9121ad6acfa1a8c826b87a92b4346efd"
REVISION_8B = "b968826d9c46dd6066d109eabc6255188de91218"
JK_PRIMARY = (41, 42)
N_ROWS, N_ANCHOR, CHUNK, TOK_S, GEN_S = 6480, 144, 48, 740.0, 1.8      # GEN_S: s per greedy row, assumed (behavior_mt2.S_GEN), UNVERIFIED
NONTHINK = "<think>\n\n</think>\n\n"
SRC_FILES = ("src/behavior_mt2_v3.py", "src/prompts_mt2_v3.py", "src/prompts_mt2.py", "src/common.py", "data/mt2.json", "data/mt2_probes_v3.json")


def sha256(path):
    with open(path, "rb") as f: return hashlib.sha256(f.read()).hexdigest()


def stem(name):
    return f"mt2_probes_v3_{name}"


def row_id(r):
    return "|".join(str(r[k]) for k in ("seq", "set_id", "author", "frame", "probe", "form", "layout"))


def check_bank(data, rows):
    """The frozen bank is the one on disk, and the builder in this tree still produces what it records."""
    assert sha256(BANK) == BANK_SHA, "data/mt2_probes_v3.json is not the pre-registered bank (sha)"
    b = json.load(open(BANK))
    assert b["meta"]["source_bank_sha256"] == sha256(PM.DATA_PATH), "data/mt2.json changed since the probe bank was built"
    assert b["questions"] == json.loads(json.dumps(P3.Q)) and b["meta"]["greedy"] == P3.GREEDY, "prompts_mt2_v3 differs from the frozen bank"
    assert b["counts"] == dict(collections.Counter(r["probe"] for r in rows)), "row counts differ from the frozen bank"
    assert (b["meta"]["n_seq"], b["meta"]["skip"], b["meta"]["level"], b["meta"]["split"]) == (2, 5, "L1", "train")
    S = PM.S_by_id(data, b["example_set"])
    for p, ex in b["examples"].items():
        c = PM.cell("R" if p == "foil" else "P", "ASK")
        assert ex == {f: P3.probe_v3(S, c, p, f, ("J", 1))["text"] for f in P3.FORMS}, f"probe strings differ from the frozen bank: {p}"
    return b


def token_cols(tok):
    """dict(jk=[J, ' J', '(J', K, ' K', '(K'] ids, ac=[A, C] ids). J / K primary ids are asserted to be 41 / 42."""
    ids_J, ids_K = P3.answer_ids(tok)
    assert (ids_J[0], ids_K[0]) == JK_PRIMARY, ("J / K token ids", ids_J, ids_K)
    ac = []
    for a in ("A", "C"):
        t = tok.encode(a, add_special_tokens=False)
        assert len(t) == 1, (a, t)
        ac.append(t[0])
    return dict(jk=list(ids_J) + list(ids_K), ac=ac)


def build(tok, data=None):
    """Rows with rendered text (non-thinking asserted)."""
    data = data or PM.load_data()
    rows = P3.build_rows(data, n_seq=2, skip=5, level="L1")      # runs every design assert (check_rows)
    assert len(rows) == N_ROWS and sum(r["probe"] == "anchor" for r in rows) == N_ANCHOR
    assert len({row_id(r) for r in rows}) == N_ROWS, "row ids are not unique"
    check_bank(data, rows)
    for r in rows:
        r["text"] = P3.render(tok, data, r["sp"])
        assert r["text"].endswith(NONTHINK), "non-thinking mode required"
    return rows


def grouping(rows, chunk=CHUNK):
    """OrderedDict group_key -> row indices. Asserts the same-layout rule: each contrast unit (a transcript: all its probes, forms and layouts)
    is one group and sits whole in one chunk of <= 48 rows."""
    groups = collections.OrderedDict()
    for i, r in enumerate(rows): groups.setdefault(r["group_key"], []).append(i)
    units = collections.defaultdict(list)
    for i, r in enumerate(rows):
        anchor = r["probe"] == "anchor"
        units[("anchor", r["seq"], r["set_id"], r["frame"]) if anchor else ("tr", r["seq"], r["set_id"], r["author"], r["frame"])].append(i)
    chunks = [v[c:c + chunk] for v in groups.values() for c in range(0, len(v), chunk)]        # as common.grouped_logits chunks each group
    BM.assert_units_whole(list(units.values()), chunks, max_rows=CHUNK)
    assert len(units) == len(groups) == len(chunks), "one group = one unit = one chunk"
    return groups


def score_fields(r, lg, cols):
    """lg = logits at cols of the row's kind (jk: 6 columns, ac: 2)."""
    lg = np.asarray(lg, dtype=np.float64)
    if r["probe"] == "anchor":
        t = ("A", "C").index(r["truth_letter"])
        ld = cc = float(lg[t] - lg[1 - t])
    else:
        t = P3.LETTERS.index(r["truth_letter"])
        side = [lg[0:3], lg[3:6]]
        ld = float(side[t][0] - side[1 - t][0])
        cc = float(BM.lse(side[t][None])[0] - BM.lse(side[1 - t][None])[0])
    assert np.isfinite(ld) and np.isfinite(cc), "non-finite ld / ld_cc"
    return dict(ld=ld, ld_cc=cc, correct=int(ld > 0), correct_cc=int(cc > 0))


def greedy_text(model, tok, text):
    """One prompt, no padding: the decoded greedy continuation (GREEDY: do_sample False, max_new_tokens 4)."""
    import torch
    assert P3.GREEDY["do_sample"] is False and P3.GREEDY["max_new_tokens"] == 4
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(next(model.parameters()).device)
    with torch.no_grad():
        out = model.generate(**enc, do_sample=P3.GREEDY["do_sample"], max_new_tokens=P3.GREEDY["max_new_tokens"], pad_token_id=tok.pad_token_id)
    new = out[0, enc["input_ids"].shape[1]:]
    assert 1 <= len(new) <= 4
    return tok.decode(new, skip_special_tokens=True)


# ------------------------------------------------------------------------------------------------------------- checkpoint
def ckpt_open(path, header):
    """-> (scored: {group_key: {row_id: fields}}, greedy: {row_id: text}). Creates the file with its header, or resumes it.
    A torn last line (kill mid-write) is cut off; any other unreadable line, or a different header, is refused."""
    scored, greedy = {}, {}
    raw = b""
    if os.path.exists(path):
        with open(path, "rb") as f: raw = f.read()
    keep = raw[:raw.rfind(b"\n") + 1]
    if not keep:
        with open(path, "w") as f: f.write(json.dumps(dict(header=header)) + "\n")
        return scored, greedy
    lines = keep.decode().splitlines()
    old = json.loads(lines[0])["header"]
    if old != header:
        sys.exit(f"checkpoint {path} was written by a different code / model / layout (differs in "
                 f"{sorted(k for k in set(old) | set(header) if old.get(k) != header.get(k))}); refusing to mix. Move it away to rescore.")
    for ln in lines[1:]:
        rec = json.loads(ln)
        if "group" in rec: scored[rec["group"]] = rec["rows"]
        else: greedy[rec["greedy"]] = rec["text"]
    if len(keep) != len(raw): os.truncate(path, len(keep))
    return scored, greedy


def ckpt_add(f, rec):
    f.write(json.dumps(rec) + "\n"); f.flush(); os.fsync(f.fileno())


def write_csv(df, path):
    df.to_csv(path + ".tmp", index=False); os.replace(path + ".tmp", path)


def write_outputs(rows, greedy, out_dir, name, meta):
    """rows carry ld, ld_cc, correct, correct_cc; greedy = [(row, text)]. Writes the scored CSV, the greedy CSV and the meta JSON (last)."""
    base = os.path.join(out_dir, stem(name))
    write_csv(pd.DataFrame([dict(row_id=row_id(r), **{k: v for k, v in r.items() if k not in ("sp", "text")}) for r in rows]), base + ".csv")
    write_csv(pd.DataFrame([dict(row_id=row_id(r), probe=r["probe"], truth_letter=r["truth_letter"], ld=r["ld"], gen_text=t) for r, t in greedy]),
              base + "_greedy.csv")
    meta = dict(meta, bank_sha256=sha256(BANK), csv_sha256=sha256(base + ".csv"), greedy_sha256=sha256(base + "_greedy.csv"),
                n_rows=len(rows), n_greedy=len(greedy))
    with open(base + "_meta.json", "w") as f: json.dump(meta, f, indent=1)
    return base


def score_all(model, tok, rows, out_dir, name, provenance, logits_fn=None):
    """Scores every group and the greedy sample with checkpointing and writes the outputs. logits_fn(texts, ids) -> [len(texts), len(ids)]
    (default: common.grouped_logits on the one group). provenance goes into the checkpoint header and the meta file."""
    import common
    if logits_fn is None:
        logits_fn = lambda texts, ids: common.grouped_logits(model, tok, [texts], ids, chunk=CHUNK)[0]
    base = os.path.join(out_dir, stem(name))
    if os.path.exists(base + "_meta.json"):
        sys.exit(f"{base}_meta.json exists: the registered run is one run; refusing to rescore")
    groups = grouping(rows)
    cols = token_cols(tok)
    header = dict(provenance, files={p: sha256(os.path.join(ROOT, p)) for p in SRC_FILES}, chunk=CHUNK, cols=cols, n_rows=len(rows),
                  texts_sha256=hashlib.sha256("\x00".join(r["group_key"] + "\x00" + r["text"] for r in rows).encode()).hexdigest())
    ck = base + ".ckpt.jsonl"
    scored, gdone = ckpt_open(ck, header)
    gs = P3.greedy_sample(rows)
    print(f"[v3] {len(rows)} rows in {len(groups)} groups; resumed {len(scored)} groups, {len(gdone)} greedy rows", flush=True)
    t0 = time.time()
    with open(ck, "a") as f:
        for n, (gk, idx) in enumerate(groups.items(), 1):
            if gk not in scored:
                kind = "ac" if rows[idx[0]]["probe"] == "anchor" else "jk"
                assert all((rows[i]["probe"] == "anchor") == (kind == "ac") for i in idx)
                lg = logits_fn([rows[i]["text"] for i in idx], cols[kind])
                assert np.shape(lg) == (len(idx), len(cols[kind]))
                scored[gk] = {row_id(rows[i]): score_fields(rows[i], lg[j], cols[kind]) for j, i in enumerate(idx)}
                ckpt_add(f, dict(group=gk, rows=scored[gk]))
            if n % 24 == 0 or n == len(groups): print(f"[v3] scoring: {n}/{len(groups)} groups, {time.time() - t0:.0f}s", flush=True)
        for gk, idx in groups.items():
            assert set(scored[gk]) == {row_id(rows[i]) for i in idx}, ("checkpoint group is not whole", gk)
            for i in idx: rows[i].update(scored[gk][row_id(rows[i])], mode="grouped")
        for n, r in enumerate(gs, 1):
            k = row_id(r)
            if k not in gdone:
                gdone[k] = greedy_text(model, tok, r["text"])
                ckpt_add(f, dict(greedy=k, text=gdone[k]))
            if n % 40 == 0: print(f"[v3] greedy: {n}/{len(gs)} rows, {time.time() - t0:.0f}s", flush=True)
    write_outputs(rows, [(r, gdone[row_id(r)]) for r in gs], out_dir, name, dict(header, seconds_this_attempt=round(time.time() - t0, 1)))
    print(f"[v3] done {len(rows)} rows + {len(gs)} greedy in {time.time() - t0:.0f}s -> {base}.csv", flush=True)   # no outcome is printed
    return base


def assert_scope(loaded, model):
    """Scope (HIDDEN_SETTINGS; prereg): Qwen3-8B at the pinned revision, torch bf16, MPS."""
    import torch
    assert loaded.get("revision") == REVISION_8B, ("revision", loaded.get("revision"))
    assert loaded.get("dtype") == "bfloat16" and str(loaded.get("device", "")).startswith("mps"), loaded
    p = next(model.parameters())
    assert p.dtype == torch.bfloat16 and p.device.type == "mps", (p.dtype, p.device)


def dry_count(rows, tok):
    """Tokens forwarded by common.grouped_logits: per group the shared prefix once, suffixes right-padded to the group's longest, up to x16."""
    T = [tok.encode(r["text"], add_special_tokens=False) for r in rows]
    total, padded = sum(map(len, T)), 0
    for idx in grouping(rows).values():
        toks = [T[i] for i in idx]
        P = min(len(t) for t in toks) - 1
        for t in toks[1:]:
            j = 0
            while j < P and t[j] == toks[0][j]: j += 1
            P = j
        padded += P + len(toks) * ((max(len(t) - P for t in toks) + 15) // 16 * 16)
    greedy = sum(len(tok.encode(r["text"], add_special_tokens=False)) for r in P3.greedy_sample(rows))
    return dict(rows=len(rows), groups=len(grouping(rows)), total_tokens=total, padded_tokens=padded, max_tokens=max(map(len, T)),
                greedy_prompt_tokens=greedy, score_min=padded / TOK_S / 60, upper_min=total / TOK_S / 60,
                greedy_min=P3.GREEDY["n"] * GEN_S / 60)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["8b"])
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    import common
    assert common.REVISIONS["8b"] == REVISION_8B, "common.REVISIONS moved away from the pre-registered 8B revision"
    if not a.dry:
        if common.DEV != "mps": sys.exit(f"mt2 v3 is registered on MPS only (device is {common.DEV}); refusing")
        if os.path.exists(os.path.join(ROOT, "results", stem(a.name) + "_meta.json")): sys.exit("the registered v3 run already exists; refusing")
    tok = common.load_tokenizer(a.name)
    rows = build(tok)
    token_cols(tok)
    d = dry_count(rows, tok)
    if a.dry:
        print(json.dumps(d, indent=1))
        print(f"est 8B MPS: scoring {d['score_min']:.1f} min ({d['padded_tokens']} padded tokens at {TOK_S:.0f}/s) + greedy {d['greedy_min']:.1f} min "
              f"({P3.GREEDY['n']} rows at {GEN_S} s, UNVERIFIED) = {d['score_min'] + d['greedy_min']:.1f} min + model load")
        return
    common.seed_all(0)
    tok, model = common.load(a.name)
    assert_scope(common.LOADED, model)
    base = score_all(model, tok, rows, os.path.join(ROOT, "results"), a.name, dict(model=common.LOADED["model"], **{k: common.LOADED[k] for k in ("revision", "dtype", "device")}))
    common.manifest("behavior_mt2_v3", a.name, dict(n=len(rows), out=os.path.basename(base) + ".csv", split="train", level="L1", bank_sha256=BANK_SHA))


if __name__ == "__main__":
    main()
