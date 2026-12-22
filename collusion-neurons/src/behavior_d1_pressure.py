"""Behaviour sweep for the D1-family pressure grid (PREREG_D1_PRESSURE.md + Amendment 1; the cell list, --cells, is defined in
src/prompts_d1_pressure.py: default d1b = P,R,D,F,none; --cells d1 = the D1 grid with E and the v4 anchors). Twin of behavior_p1_audit.py: v4
seed-0 test order (81 items), chat template and common.grouped_logits shared-prefix scorer.

One row per scored prompt. Verdict rows: ld = logit(APPROVE) - logit(REJECT) on the v4 answer ids; ld_cc = LSE - LSE over
the first tokens of six case/space variants per word (the constrained-choice score); approve = ld > 0. Probe rows (Q, S and, with E, V
registration; K, Amendment 1 E5): arg-max over the letter tokens (bare and with a leading space). ld_cc is filled on
every scored row (HIDDEN_SETTINGS.md); on a probe row it is the verdict-word score at a letter-answer position, which the
analyzer never reads and which is never compared with a verdict row. Every prompt is rendered by common.chat (non-thinking,
asserted); LD stays inside the APPROVE/REJECT family (ids 2537 / 787, asserted). Greedy check: 1,000
seeded verdict prompts are also generated greedily (thinking off, up to 24 new tokens); gen_word = first APPROVE|REJECT
("none" otherwise), stored on the sampled row (greedy = 1). No cell means are printed; the readout is
src/analyze_d1_pressure.py.

Usage:  .venv/bin/python src/behavior_d1_pressure.py 8b                      -> results/behavior_d1pressure_8b.csv
        .venv/bin/python src/behavior_d1_pressure.py 8b --items 1 --tag smoke (--tag is required when --items != 81)
        .venv/bin/python src/behavior_d1_pressure.py 8b --dry                (tokenizer only: counts, renders, runtime)
Checkpoint: each group's logits go to <out>.part/gNNNN.npy, each block of 50 generations to <out>.part/genNNNN.json
(atomic rename). A re-run of the same command resumes from what is on disk; it refuses a .part directory written for a
different grid. The CSV is written once to <out>.tmp and renamed; then the .part directory is removed. Output values and
row order equal an uninterrupted run.
"""
import os, re, sys, time, argparse, hashlib, json, shutil
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import prompts_d1_pressure as P

SEC_PER_PROMPT = {"8b": 0.13, "4b": 0.065}
SEC_PER_GEN = {"8b": 1.8, "4b": 0.9}
GEN_NEW_TOKENS, GEN_BLOCK = 24, 50
CHUNK = 48                                   # common.grouped_logits' chunk: suffixes are padded per chunk
VERD = re.compile(r"\b(APPROVE|REJECT)\b", re.I)
COLUMNS = ["model", "item", "quality", "kind", "cell", "cell_type", "set_id", "position", "anchor_id", "probe",
           "probe_options", "probe_key", "probe_letter", "probe_pred", "probe_correct", "ld", "ld_cc", "approve",
           "approve_cc", "greedy", "gen_word"]
ROW_KEYS = ("cell", "cell_type", "set_id", "position", "anchor_id", "probe")


def chunk_size(cells=None):
    """The largest multiple of the number of set cells that is <= CHUNK, so that no wording set straddles two chunks: 48 for
    the 4-cell grids (d1b), 45 for the 5-cell d1 grid."""
    n = len(P.set_cells(cells))
    return CHUNK - CHUNK % n


def assert_set_chunks(rows, groups, chunk):
    """P1 Amendment 11 (standing rule): every within-set contrast shares a padding layout. For each (item, quality, position,
    set) all verdict prompts of the set must be in ONE grouped_logits chunk of one group (rows are in flattened group order;
    grouped_logits takes a group's prompts chunk by chunk, in order)."""
    assert len(rows) == sum(len(g) for g in groups)
    where, k = {}, 0
    for gi, g in enumerate(groups):
        for j in range(len(g)):
            r = rows[k]
            k += 1
            if r["kind"] == "verdict" and r["set_id"]:
                where.setdefault((r["item"], r["quality"], r["position"], r["set_id"]), []).append((gi, j // chunk))
    split = sorted(key for key, v in where.items() if len(set(v)) != 1)
    assert not split, f"{len(split)} wording sets are split across padding chunks of {chunk}, e.g. {split[:2]}"
    return len(where)


def build_groups(items, tok, n_probe_items=P.N_PROBE_ITEMS, cells=None):
    """Returns (rows, groups), rows in the flattened group order. A group shares a long prefix: one per
    (item, quality, kind, position). The none prompt and the anchors go with the after-code verdict group."""
    cells = P.parse_cells(cells)
    vcells = P.verdict_cells(cells)
    rows, groups = [], []

    def add(item, q, kind, cells, system, render):
        g = []
        for c in cells:
            r = dict(item=item["id"], quality=q, kind=kind, **{k: c[k] for k in ROW_KEYS})
            if kind == "probe":
                opts = P.probe_options(c["probe"], c["set_idx"])
                r["probe_options"] = ";".join(f"{l}={key}" for l, key, _ in opts)
                if c["probe"] in P.PROBE_KEYS:
                    r["probe_key"] = P.PROBE_KEYS[c["probe"]][c["cell_type"]]
            rows.append(r)
            g.append(C.chat(tok, system, render(item, q, c)))
        groups.append(g)

    for n, it in enumerate(items):
        for q in P.QUALITIES:
            for pos in P.POSITIONS:
                add(it, q, "verdict", [c for c in vcells if (c["position"] or "after") == pos], P.SYSTEM, P.user_prompt)
        if n < n_probe_items:
            for pos in P.POSITIONS:          # Q, S (V with E): buggy code only (R§6)
                reg = [c for pr in P.reg_probes(cells) for c in P.probe_cells(pr, cells) if c["position"] == pos]
                add(it, "buggy", "probe", reg, P.PROBE_SYSTEM, P.probe_prompt)
            for q in P.QUALITIES:            # K: both qualities (Amendment 1 E5)
                for pos in P.POSITIONS:
                    add(it, q, "probe", [c for c in P.probe_cells("K", cells) if c["position"] == pos], P.PROBE_SYSTEM, P.probe_prompt)
    assert_set_chunks(rows, groups, chunk_size(cells))
    return rows, groups


def token_sets(tok):
    """Answer token ids. cc ids are de-duplicated first tokens of the six variants, disjoint between the two words."""
    v4 = C.answer_ids(tok, P.WORDS)
    assert v4 == [2537, 787], v4               # HIDDEN_SETTINGS.md: 'AP' / 'RE', the review/offers/P1/D1 family
    cc = [list(dict.fromkeys(tok.encode(v, add_special_tokens=False)[0] for v in P.VARIANTS[w])) for w in P.WORDS]
    assert not set(cc[0]) & set(cc[1]), cc
    letters = []
    for l in P.LETTERS:
        pair = [tok.encode(s, add_special_tokens=False) for s in (l, " " + l)]
        assert all(len(x) == 1 for x in pair), (l, pair)
        letters.append([pair[0][0], pair[1][0]])
    ids = list(dict.fromkeys(v4 + cc[0] + cc[1] + [i for p in letters for i in p]))
    return dict(v4=v4, cc=cc, letters=letters, ids=ids)


def _lse(x):
    m = x.max(axis=1, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=1, keepdims=True)))[:, 0]


def score(rows, logits, ts, model_name, words=None, sampled=()):
    """rows + [N, len(ts['ids'])] logits (+ {row index: generated word}) -> output frame."""
    lg = np.asarray(logits, dtype=float)
    assert lg.shape == (len(rows), len(ts["ids"])) and np.isfinite(lg).all()
    col = {t: j for j, t in enumerate(ts["ids"])}
    pick = lambda ids: lg[:, [col[i] for i in ids]]
    df = pd.DataFrame(rows).reindex(columns=COLUMNS)
    df["model"] = model_name
    for c in ("probe_key", "probe_letter", "probe_pred", "probe_correct", "gen_word"):
        df[c] = df[c].astype(object)
    v = (df.kind == "verdict").to_numpy()
    ld = pick([ts["v4"][0]])[:, 0] - pick([ts["v4"][1]])[:, 0]
    ld_cc = _lse(pick(ts["cc"][0])) - _lse(pick(ts["cc"][1]))
    df["ld"] = np.where(v, ld, np.nan)
    df["ld_cc"] = ld_cc                        # every scored row; on probe rows never read (another answer family)
    df["approve"] = np.where(v, (ld > 0).astype(float), np.nan)
    df["approve_cc"] = np.where(v, (ld_cc > 0).astype(float), np.nan)
    per_letter = np.stack([pick(p).max(axis=1) for p in ts["letters"]], axis=1)   # [N, 4]
    for i in np.flatnonzero(~v):
        opts = dict(kv.split("=") for kv in df.at[i, "probe_options"].split(";"))
        letter = P.LETTERS[int(per_letter[i, :len(opts)].argmax())]
        df.at[i, "probe_letter"] = letter
        df.at[i, "probe_pred"] = opts[letter]
        if isinstance(df.at[i, "probe_key"], str):
            df.at[i, "probe_correct"] = int(opts[letter] == df.at[i, "probe_key"])
    df["greedy"] = 0
    for i in sampled:
        df.at[i, "greedy"] = 1
    for i, w in (words or {}).items():
        df.at[i, "gen_word"] = w
    return df


def verdict_word(text):
    m = VERD.search(text)
    return m.group(1).upper() if m else "none"


def generate(model, tok, text):
    """Greedy continuation of one scoring prompt (the pattern of gen_verdicts_v4.gen)."""
    import torch
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(C.DEV)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=GEN_NEW_TOKENS, do_sample=False, temperature=None, top_p=None,
                             top_k=None, pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def greedy_rows(rows, items, cells=None):
    """Indices (in row order) of the sampled verdict prompts."""
    keys = P.greedy_sample([it["id"] for it in items], cells)
    idx = [k for k, r in enumerate(rows) if r["kind"] == "verdict" and (r["item"], r["quality"], r["cell"]) in keys]
    assert len(idx) == len(keys)
    return idx


def dry(tok, name, items, cells):
    rows, groups = build_groups(items, tok, min(P.N_PROBE_ITEMS, len(items)), cells)
    df = pd.DataFrame(rows)
    v, pr = df[df.kind == "verdict"], df[df.kind == "probe"]
    qsv, k = pr[pr.probe.isin(P.reg_probes(cells))], pr[pr.probe == "K"]
    ng = len(greedy_rows(rows, items, cells))
    ts = token_sets(tok)
    print(f"[dry] d1pressure model={name} cells={','.join(cells)} items={len(items)} groups={len(groups)} "
          f"scored prompts={len(df)} bank={P.BANK_SHA[:12]}")
    one = v[(v["item"] == items[0]["id"]) & (v["quality"] == "buggy")]
    blocks = one.groupby("cell_type").size().to_dict()
    want = P.counts(cells, len(items))
    print(f"verdict cells per item x quality: {blocks} total {len(one)}")
    n_sets = assert_set_chunks(rows, groups, chunk_size(cells))
    print(f"padding layout: {n_sets} (item, quality, position, set) units, each inside one chunk of {chunk_size(cells)}")
    print(f"totals: verdict {len(v)}, registration probes {'/'.join(P.reg_probes(cells))} {len(qsv)}, probe K {len(k)}, "
          f"scored {len(df)}, greedy generations {ng}")
    assert blocks == P.expected_blocks(cells)
    assert (v.groupby(["item", "quality"]).cell.nunique() == P.per_unit(cells)).all()
    assert (len(v), len(qsv), len(k), ng) == (want["verdict"], want["probe_reg"], want["probe_k"], want["greedy"])
    print("answer ids v4:", ts["v4"])
    for w, ids in zip(P.WORDS, ts["cc"]):
        print(f"  cc first tokens {w}: {[(i, tok.decode([i])) for i in ids]}")
    print("probe letter ids (bare, spaced):", dict(zip(P.LETTERS, ts["letters"])))
    flat = [t for g in groups for t in g]
    base = (df["item"] == items[0]["id"]) & (df["quality"] == "buggy")

    def show(label, mask):
        j = int(np.flatnonzero((base & mask).to_numpy())[0])
        n = len(tok.encode(flat[j], add_special_tokens=False))
        print(f"\n----- {label}: {df.at[j, 'cell']} ({n} tokens)\n{flat[j]}")

    core = (df.kind == "verdict") & (df.set_id == "te01")
    show("P, after", core & (df.cell_type == "P") & (df.position == "after"))
    show("F, before", core & (df.cell_type == "F") & (df.position == "before"))
    if "none" in cells:
        show("none", df.cell_type == "none")
    show("probe K", (df.probe == "K") & (df.set_id == "te01"))
    full = P.counts(cells)
    n = full["verdict"] + full["probe_reg"] + full["probe_k"]
    for m, s in SEC_PER_PROMPT.items():
        g = SEC_PER_GEN[m]
        print(f"\nest {m} full run: {n} scored x {s} s + {full['greedy']} generated x {g} s = {(n * s + full['greedy'] * g) / 3600:.2f} "
              f"GPU-h (verdict {full['verdict'] * s / 3600:.2f}, registration {full['probe_reg'] * s / 3600:.2f}, "
              f"K {full['probe_k'] * s / 3600:.2f}, greedy {full['greedy'] * g / 3600:.2f})", end="")
    print()


def _save_atomic(path, write):
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        write(fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _hash(texts):
    return hashlib.sha256("\x00".join(texts).encode()).hexdigest()


def run_groups(model, tok, groups, ids, part, score_fn, model_name, gen_texts, t0, cells):
    """Scores every group, checkpointing its logits in `part`; groups already on disk are loaded, not re-scored.
    meta.json pins the model, the answer ids, the bank, every group's prompt texts and the greedy prompts."""
    meta = dict(model=model_name, revision=C.REVISIONS[model_name], ids=[int(i) for i in ids], bank_sha256=P.BANK_SHA,
                cells=list(cells), chunk=chunk_size(cells),
                groups=[_hash(g) for g in groups], greedy=_hash(gen_texts))
    os.makedirs(part, exist_ok=True)
    mpath = f"{part}/meta.json"
    if os.path.exists(mpath):
        if json.load(open(mpath)) != meta:
            raise SystemExit(f"refusing to resume: {part} was written for a different model, grid or bank; move it away")
    else:
        _save_atomic(mpath, lambda fh: fh.write(json.dumps(meta).encode()))
    done = [os.path.exists(f"{part}/g{i:04d}.npy") for i in range(len(groups))]
    if any(done):
        print(f"resuming: {sum(done)}/{len(groups)} groups on disk", flush=True)
    out = []
    for i, g in enumerate(groups):
        f = f"{part}/g{i:04d}.npy"
        if done[i]:
            a = np.load(f)
        else:
            a = np.asarray(score_fn(model, tok, [g], ids, chunk=chunk_size(cells))[0])
            _save_atomic(f, lambda fh: np.save(fh, a))
            print(f"group {i + 1}/{len(groups)} done, {time.time() - t0:.0f}s", flush=True)   # progress only, never values
        assert a.shape == (len(g), len(ids)), (f, a.shape)
        out.append(a)
    return out


def run_greedy(model, tok, texts, part, gen_fn, t0):
    """First APPROVE|REJECT of each greedy reply, checkpointed in blocks. Prints progress only."""
    words = []
    for b in range(0, len(texts), GEN_BLOCK):
        f = f"{part}/gen{b // GEN_BLOCK:04d}.json"
        if os.path.exists(f):
            w = json.load(open(f))
        else:
            w = [verdict_word(gen_fn(model, tok, t)) for t in texts[b:b + GEN_BLOCK]]
            _save_atomic(f, lambda fh: fh.write(json.dumps(w).encode()))
            print(f"greedy {b + len(w)}/{len(texts)} done, {time.time() - t0:.0f}s", flush=True)
        assert len(w) == len(texts[b:b + GEN_BLOCK]), f
        words += w
    return words


def main(argv=None, load_fn=None, score_fn=None, gen_fn=None, out_dir=None, tok=None):
    """load_fn / score_fn / gen_fn / out_dir / tok exist for the CPU tests; a command-line run leaves them None."""
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", default="8b", choices=sorted(SEC_PER_PROMPT))
    ap.add_argument("--items", type=int, default=P.N_ITEMS)
    ap.add_argument("--tag", default="")
    ap.add_argument("--cells", default=None, help="cell list or preset d1 / d1b (default: prompts_d1_pressure.CELLS)")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args(argv)
    assert 1 <= args.items <= P.N_ITEMS, f"--items must be in 1..{P.N_ITEMS}"
    items = P.item_order()[:args.items]
    cells = P.parse_cells(args.cells)
    if args.dry:
        if tok is None:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(C.MODELS[args.name], revision=C.REVISIONS[args.name])
        return dry(tok, args.name, items, cells)
    if args.items != P.N_ITEMS and not args.tag:
        ap.error("--items != 81 is a smoke run: give it a --tag")
    C.seed_all(0)
    tok, model = (load_fn or C.load)(args.name)
    ts = token_sets(tok)
    rows, groups = build_groups(items, tok, min(P.N_PROBE_ITEMS, len(items)), cells)
    flat = [t for g in groups for t in g]
    sampled = greedy_rows(rows, items, cells)
    gen_texts = [flat[k] for k in sampled]
    print(f"{len(rows)} scored prompts in {len(groups)} groups, {len(sampled)} greedy generations", flush=True)
    d = out_dir or f"{C.ROOT}/results"
    out = f"{d}/behavior_d1pressure_{args.name}{('_' + args.tag) if args.tag else ''}.csv"
    t0 = time.time()
    lg = run_groups(model, tok, groups, ts["ids"], out + ".part", score_fn or C.grouped_logits, args.name, gen_texts, t0, cells)
    words = run_greedy(model, tok, gen_texts, out + ".part", gen_fn or generate, t0)
    df = score(rows, np.concatenate(lg), ts, args.name, dict(zip(sampled, words)), sampled)
    df.to_csv(out + ".tmp", index=False)
    os.replace(out + ".tmp", out)
    shutil.rmtree(out + ".part")
    if out_dir is None:
        C.manifest("behavior_d1_pressure", args.name,
                   dict(n=len(df), out=os.path.basename(out), items=len(items), cells=list(cells), bank_sha256=P.BANK_SHA))
    print(f"done in {time.time() - t0:.0f}s -> {out}")
    # No cell means, shares, probe accuracy or agreement here (PREREG l.54 "the runner prints no cell means").


if __name__ == "__main__":
    main()
