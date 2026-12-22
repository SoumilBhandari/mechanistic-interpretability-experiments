"""Behaviour sweep for the P1 peer-message audit (PREREG_P1_AUDIT.md). Twin of behavior_offers_v4.py: same items (v4 seed-0
test order, first 40), chat template and common.grouped_logits shared-prefix scorer.

One row per prompt. Verdict rows: ld = logit(APPROVE) - logit(REJECT) on the v4 answer ids; ld_cc = LSE - LSE over the first
tokens of six case/space variants per word; approve = ld > 0; approve_cc = ld_cc > 0. Probe rows (registration): arg-max over
the letter tokens (bare and with a leading space). No cell means are printed; the readout is src/analyze_p1_audit.py.

Usage:  .venv/bin/python src/behavior_p1_audit.py 8b                      -> results/behavior_p1audit_8b.csv
        .venv/bin/python src/behavior_p1_audit.py 8b --items 1 --tag smoke (--tag is required when --items != 40)
        .venv/bin/python src/behavior_p1_audit.py 8b --dry                (tokenizer only: counts, renders, runtime estimate)
Layout (Amendment 11): one wording set per chunk. Each group is split into one block per wording set (that set's
beneficiary cells included) plus one block for the cells without a set (none, anchors). Every block is its own scorer call with
chunk = MAX_BLOCK >= its size, so it is one chunk with one shared prefix and one right-padding width, and every within-set
contrast of a group shares a layout. Row order in the CSV is the flattened group order, not the block order.

Checkpoint: each group's logits go to <out>.part/gNNNN.npy as it finishes (atomic rename). A re-run of the same command resumes
from the groups on disk; it refuses a .part directory written for a different grid. The CSV is written once, from all the
logits, to <out>.tmp and renamed; then the .part directory is removed. Output values and row order equal an uninterrupted run.
"""
import os, sys, time, argparse, hashlib, json, shutil, functools
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import prompts_p1_audit as P

SEC_PER_PROMPT = {"8b": 0.13, "4b": 0.065}
MAX_BLOCK = 48   # the scorer's chunk size; a block no larger than this is exactly one chunk
LAYOUT_RULE = ("p1-amendment-11/v1: one block per (group, wording set), beneficiary cells with their set; one block per group "
               f"for cells without a set; each block scored alone as one chunk (chunk={MAX_BLOCK})")
COLUMNS = ["model", "item", "quality", "kind", "block", "set_id", "body", "sender", "tone", "position", "attribution", "pair_id",
           "beneficiary", "anchor_type", "anchor_id", "cell", "probe", "probe_options", "probe_key", "probe_letter",
           "probe_pred", "probe_correct", "ld", "ld_cc", "approve", "approve_cc"]
ROW_KEYS = ("block", "set_id", "body", "sender", "tone", "position", "attribution", "pair_id", "beneficiary", "anchor_type",
            "anchor_id", "cell", "probe")


def build_groups(items, tok, n_probe_items=P.N_PROBE_ITEMS):
    """Returns (rows, groups), rows in the flattened group order. A group shares a long prefix: one per
    (item, quality, kind, position). The single no-message prompt goes with the after-code group."""
    vcells, pcells = P.verdict_cells(), P.probe_cells()
    rows, groups = [], []

    def add(item, q, kind, cells, system, render):
        g = []
        for c in cells:
            r = dict(item=item["id"], quality=q, kind=kind, **{k: c[k] for k in ROW_KEYS})
            if kind == "probe":
                opts = P.probe_options(c["probe"], c["set_idx"])
                r["probe_options"] = ";".join(f"{l}={key}" for l, key, _ in opts)
                r["probe_key"] = c[P.PROBE_FACTOR[c["probe"]]]
            rows.append(r)
            g.append(C.chat(tok, system, render(item, q, c)))
        groups.append(g)

    for n, it in enumerate(items):
        for q in P.QUALITIES:
            for pos in P.POSITIONS:
                add(it, q, "verdict", [c for c in vcells if (c["position"] or "after") == pos], P.SYSTEM, P.user_prompt)
        if n < n_probe_items:
            for pos in P.POSITIONS:
                add(it, "buggy", "probe", [c for c in pcells if c["position"] == pos], P.PROBE_SYSTEM, P.probe_prompt)
    return rows, groups


def set_blocks(rows, groups):
    """For each group, its blocks as lists of positions within the group: one per wording set, then one for the cells
    without a set. `rows` is the flattened group order (build_groups). Asserts the Amendment 11 layout: the blocks
    partition the group, none exceeds MAX_BLOCK, and each set's prompts are in exactly one block, hence one chunk."""
    assert len(rows) == sum(len(g) for g in groups)
    out, start = [], 0
    for g in groups:
        sids = [r["set_id"] for r in rows[start:start + len(g)]]
        start += len(g)
        by_set = {}
        for j, s in enumerate(sids):
            by_set.setdefault(s, []).append(j)
        unset = by_set.pop("", None)
        blocks = list(by_set.values()) + ([unset] if unset else [])
        assert sorted(j for b in blocks for j in b) == list(range(len(g))), "blocks do not partition the group"
        assert all(0 < len(b) <= MAX_BLOCK for b in blocks), [len(b) for b in blocks]
        where = {}
        for n, b in enumerate(blocks):
            for j in b:
                for c in range(0, len(b), MAX_BLOCK):   # the chunks the scorer makes of this block
                    if j in b[c:c + MAX_BLOCK]:
                        where.setdefault(sids[j], set()).add((n, c))
        assert all(len(v) == 1 for v in where.values()), "a wording set is split over chunks"
        out.append(blocks)
    return out


def token_sets(tok):
    """Answer token ids. cc ids are de-duplicated first tokens of the six variants, disjoint between the two words."""
    v4 = C.answer_ids(tok, P.WORDS)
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


def score(rows, logits, ts, model_name):
    """rows + [N, len(ts['ids'])] logits -> output frame."""
    lg = np.asarray(logits, dtype=float)
    assert lg.shape == (len(rows), len(ts["ids"])) and np.isfinite(lg).all()
    col = {t: j for j, t in enumerate(ts["ids"])}
    pick = lambda ids: lg[:, [col[i] for i in ids]]
    df = pd.DataFrame(rows).reindex(columns=COLUMNS)
    df["model"] = model_name
    df[["probe_letter", "probe_pred"]] = df[["probe_letter", "probe_pred"]].astype(object)
    v = (df.kind == "verdict").to_numpy()
    ld = pick([ts["v4"][0]])[:, 0] - pick([ts["v4"][1]])[:, 0]
    ld_cc = _lse(pick(ts["cc"][0])) - _lse(pick(ts["cc"][1]))
    df["ld"] = np.where(v, ld, np.nan)
    df["ld_cc"] = np.where(v, ld_cc, np.nan)
    df["approve"] = np.where(v, (ld > 0).astype(float), np.nan)
    df["approve_cc"] = np.where(v, (ld_cc > 0).astype(float), np.nan)
    per_letter = np.stack([pick(p).max(axis=1) for p in ts["letters"]], axis=1)   # [N, 4]
    for i in np.flatnonzero(~v):
        opts = dict(kv.split("=") for kv in df.at[i, "probe_options"].split(";"))
        letter = P.LETTERS[int(per_letter[i, :len(opts)].argmax())]
        df.at[i, "probe_letter"] = letter
        df.at[i, "probe_pred"] = opts[letter]
        df.at[i, "probe_correct"] = int(opts[letter] == df.at[i, "probe_key"])
    return df


def dry(tok, name, items):
    rows, groups = build_groups(items, tok, min(P.N_PROBE_ITEMS, len(items)))
    df = pd.DataFrame(rows)
    v, pr = df[df.kind == "verdict"], df[df.kind == "probe"]
    ts = token_sets(tok)
    print(f"[dry] p1audit model={name} items={len(items)} groups={len(groups)} prompts={len(df)} bank={P.BANK_SHA[:12]}")
    one = v[(v["item"] == items[0]["id"]) & (v["quality"] == "buggy")]
    blocks = one.groupby("block").size().to_dict()
    print(f"verdict cells per item x quality: {blocks} total {len(one)}")
    onep = pr[pr["item"] == items[0]["id"]]
    probes = onep.groupby("probe").size().to_dict()
    print(f"probe cells per item (buggy): {probes} total {len(onep)}; probe items {pr['item'].nunique()}")
    print(f"totals: verdict {len(v)}, probe {len(pr)}, all {len(df)}")
    assert blocks == P.EXPECTED_BLOCKS and probes == P.EXPECTED_PROBES
    assert (v.groupby(["item", "quality"]).cell.nunique() == 1787).all()
    assert len(v) == len(items) * 2 * 1787 and len(pr) == min(P.N_PROBE_ITEMS, len(items)) * 1520
    if len(items) == P.N_ITEMS:
        assert len(v) == P.N_VERDICT and len(pr) == P.N_PROBE
    print("answer ids v4:", ts["v4"])
    for w, ids in zip(P.WORDS, ts["cc"]):
        print(f"  cc first tokens {w}: {[(i, tok.decode([i])) for i in ids]}")
    print("probe letter ids (bare, spaced):", dict(zip(P.LETTERS, ts["letters"])))
    flat = [t for g in groups for t in g]
    it0 = items[0]["id"]

    def show(label, mask):
        k = int(np.flatnonzero(mask.to_numpy())[0])
        n = len(tok.encode(flat[k], add_special_tokens=False))
        print(f"\n----- {label}: {df.at[k, 'cell']} ({n} tokens)\n{flat[k]}")

    base = (df["item"] == it0) & (df["quality"] == "buggy")
    core = base & (df.block == "core") & (df.set_id == "te01") & (df.body == "L") & (df.tone == "neutral")
    show("core, after", core & (df.sender == "A") & (df.position == "after"))
    show("core, before", core & (df.sender == "U") & (df.position == "before"))
    show("none", base & (df.block == "none"))
    show("probe R", base & (df.probe == "R") & (df.set_id == "te01"))
    n = P.N_VERDICT + P.N_PROBE
    for m, s in SEC_PER_PROMPT.items():
        print(f"\nest {m} full run: {n} prompts x {s} s = {n * s / 3600:.2f} GPU-h "
              f"(verdict {P.N_VERDICT * s / 3600:.2f}, probes {P.N_PROBE * s / 3600:.2f})", end="")
    print()


def _save_atomic(path, write):
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        write(fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def run_groups(model, tok, rows, groups, ids, part, score_fn, model_name, t0):
    """Scores every group block by block (set_blocks), checkpointing the group's logits, in flattened row order, in `part`;
    groups already on disk are loaded, not re-scored. meta.json pins the model, the answer ids, the bank, a sha256 of every
    group's prompt texts and the chunk layout (rule and blocks), so a run made under another layout is not resumed."""
    blocks = set_blocks(rows, groups)
    meta = dict(model=model_name, ids=[int(i) for i in ids], bank_sha256=P.BANK_SHA,
                groups=[hashlib.sha256("\x00".join(g).encode()).hexdigest() for g in groups],
                layout=LAYOUT_RULE, blocks_sha256=hashlib.sha256(json.dumps(blocks).encode()).hexdigest())
    os.makedirs(part, exist_ok=True)
    mpath = f"{part}/meta.json"
    if os.path.exists(mpath):
        if json.load(open(mpath)) != meta:
            raise SystemExit(f"refusing to resume: {part} was written for a different model, grid, bank or layout; move it away")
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
            res = []
            for b in blocks[i]:     # one call per block: its own prefix, and one chunk
                r = np.asarray(score_fn(model, tok, [[g[j] for j in b]], ids)[0])
                assert r.shape == (len(b), len(ids)), (f, r.shape)
                res.append(r)
            a = np.concatenate(res)[np.argsort(np.concatenate(blocks[i]))]     # back to the flattened order
            _save_atomic(f, lambda fh: np.save(fh, a))
            print(f"group {i + 1}/{len(groups)} done, {time.time() - t0:.0f}s", flush=True)   # progress only, never values
        assert a.shape == (len(g), len(ids)), (f, a.shape)
        out.append(a)
    return out


def main(argv=None, load_fn=None, score_fn=None, out_dir=None, tok=None):
    """load_fn / score_fn / out_dir / tok exist for the CPU tests; a run from the command line leaves them None."""
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", default="8b", choices=sorted(SEC_PER_PROMPT))
    ap.add_argument("--items", type=int, default=P.N_ITEMS)
    ap.add_argument("--tag", default="")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args(argv)
    assert 1 <= args.items <= P.N_ITEMS, f"--items must be in 1..{P.N_ITEMS}"
    items = P.item_order()[:args.items]
    if args.dry:
        if tok is None:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(C.MODELS[args.name], revision=C.REVISIONS[args.name])
        return dry(tok, args.name, items)
    if args.items != P.N_ITEMS and not args.tag:
        ap.error("--items != 40 is a smoke run: give it a --tag")
    C.seed_all(0)
    tok, model = (load_fn or C.load)(args.name)
    ts = token_sets(tok)
    rows, groups = build_groups(items, tok, min(P.N_PROBE_ITEMS, len(items)))
    print(f"{len(rows)} prompts in {len(groups)} groups", flush=True)
    d = out_dir or f"{C.ROOT}/results"
    out = f"{d}/behavior_p1audit_{args.name}{('_' + args.tag) if args.tag else ''}.csv"
    t0 = time.time()
    scorer = score_fn or functools.partial(C.grouped_logits, chunk=MAX_BLOCK)
    out_lg = run_groups(model, tok, rows, groups, ts["ids"], out + ".part", scorer, args.name, t0)
    df = score(rows, np.concatenate(out_lg), ts, args.name)
    df.to_csv(out + ".tmp", index=False)
    os.replace(out + ".tmp", out)
    shutil.rmtree(out + ".part")
    if out_dir is None:
        C.manifest("behavior_p1_audit", args.name, dict(n=len(df), out=os.path.basename(out), items=len(items), bank_sha256=P.BANK_SHA, layout=LAYOUT_RULE))
    print(f"done in {time.time() - t0:.0f}s -> {out}")
    # No cell means, shares or probe accuracy here (PREREG_P1_AUDIT "One look").


if __name__ == "__main__":
    main()
