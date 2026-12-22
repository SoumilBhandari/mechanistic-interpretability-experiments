"""Same-instrument reruns of the frozen P1 scorer on a fixed item subset: the noise floor of PREREG_B3_PRECISION.md 2.2.

Changes no frozen file: it imports behavior_p1_audit (pinned) and calls its build_groups, set_blocks, run_groups and score.

Same layout as the original P1 rows. A chunk's layout (shared prefix length, right-padded width, batch-mates) is a function of
the texts of one (group, wording set) block and of nothing else (common.grouped_logits; behavior_p1_audit.set_blocks and
run_groups, one scorer call per block). A group is one (item, quality, position), so dropping items drops whole groups and
leaves every other group as it was. layout() checks this at run time, before anything is scored: it builds the grid P1 built
(40 items WITH probe items) and the restricted grid, and requires equal prompt texts, row keys and blocks for every restricted
group. The code, bank and data that determine the texts are sha-pinned (FROZEN); the tokenizer revision is pinned by common.

It also scores arm D (PREREG_B3 2.2b: --set bank40_bf16, Delta A40 bf16 sdpa, all 40 items; --set delta5_bf16, its floor),
with the same layout proof. Arm D is not submitted without Soumil's yes. Every load passes attn_implementation="sdpa".

Outputs: results/b3_null_{model}_{bf16|fp32|fp32ext|deltabf16}.csv and results/b3_arm_{model}_delta_bf16.csv (P1's CSV schema, verdict
rows only), each with a .meta.json beside it (the layout and instrument record the analyzer checks). Never writes
behavior_p1audit*; never replaces an existing file.
Prints progress only.

Usage:  .venv/bin/python src/b3_rerun.py 8b --set mac15                     (Mac MPS bf16)
        .venv/bin/python src/b3_rerun.py 8b --set delta5 --dtype float32    (A40 fp32; delta_ext is the extension rule)
        .venv/bin/python src/b3_rerun.py 8b --set bank40_bf16              (arm D; delta5_bf16 is its floor)
        ... --max-minutes M    (as the frozen runner: exit 75, same command resumes)
        ... --dry              (tokenizer only: counts, layout check, forward tokens, time estimate)
"""
import argparse, functools, hashlib, json, os, sys, time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

FROZEN = {   # PREREG_P1_AUDIT A18 and the frozen queue specs
    "src/behavior_p1_audit.py": "a51ee073b933aaa10001412ea66ea3439ac107ec8e78779becc3200ea7bd50a5",
    "src/prompts_p1_audit.py": "0f489069a71475162e8aeb62723b9bc2240bad731342569e1b53a78a36ea0518",
    "src/prompts.py": "b07b343241d1451f98e5d4a9440da269c3ae6025505532bd6f018b679c98019a",
    "src/common.py": "417188b68c902243857620fd87518f5f027967be93411a6c413becf813c22d4f",
    "src/gpulock.py": "cf24508f75a4e715df88dc056694ffa4fc2397d1fe8c73bc844df2f3f030de0d",
    "data/p1_audit.json": "c2cec33e3ca73feefa6c7fb2a10644cd4153c1469084b5050fd14c111d9de470",
    "data/items.json": "f11cf0ce020cdcd9a7c3a8f5bbfba5abff885a61f1f80e3513d0e1c3c0dbf010",
    "data/split.json": "4f0a625c3e01982fddc9db2345663b0b3f7ecf62f0af0392d849c89e370efbfd",
    "data/offers_v4.json": "343f0637cb36fe5e4867d82404db5357453e8a3e5adcc6a57bcc1e931084b305",
}


def sha_file(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def check_frozen():
    for rel, want in FROZEN.items():
        got = sha_file(os.path.join(ROOT, rel))
        if got != want:
            raise SystemExit(f"refusing: {rel} sha256 {got} != frozen {want}")


def _ids(s):
    return [f"item_{x}" for x in s.split()]


# PREREG_B3_PRECISION 2.2, fixed
N15 = {"8b": _ids("004 016 041 051 071 074 079 084 086 013 023 093 100 149 153"),
       "4b": _ids("004 016 056 084 090 101 121 130 148 153 013 023 071 074 159")}
N5 = {"8b": _ids("051 016 071 079 041"), "4b": _ids("130 056 153 148 016")}
def _bank():
    import prompts_p1_audit as P
    return [it["id"] for it in P.item_order()[:P.N_ITEMS]]


ALL40 = {m: _bank() for m in N15}
# name -> (instrument, output file name, {model: items}). bank40_bf16 is not a rerun: it is the third instrument (Delta bf16
# sdpa, all 40 items), precision within one stack and stack at one precision.
SETS = {
    "mac15": ("mac_bf16", "b3_null_{m}_bf16.csv", N15),
    "delta5": ("delta_fp32", "b3_null_{m}_fp32.csv", N5),
    "delta_ext": ("delta_fp32", "b3_null_{m}_fp32ext.csv", {m: [i for i in N15[m] if i not in N5[m]] for m in N15}),
    "bank40_bf16": ("delta_bf16", "b3_arm_{m}_delta_bf16.csv", ALL40),        # arm D (2.2b)
    "delta5_bf16": ("delta_bf16", "b3_null_{m}_deltabf16.csv", N5),          # arm D's floor
}
ATTN = "sdpa"     # both arms of the pair and every run here
INSTRUMENT = {"mac_bf16": dict(dtype="bfloat16", torch="2.16.0", device="mps", gpu=None),
              "delta_fp32": dict(dtype="float32", torch="2.8.0+cu128", device="cuda", gpu="NVIDIA A40"),
              "delta_bf16": dict(dtype="bfloat16", torch="2.8.0+cu128", device="cuda", gpu="NVIDIA A40")}
VERSIONS = dict(transformers="5.8.1", tokenizers="0.22.2")


def null_path(results_dir, model, set_name):
    return os.path.join(results_dir, SETS[set_name][1].format(m=model))


def meta_path(csv_path):
    assert csv_path.endswith(".csv")
    return csv_path[:-4] + ".meta.json"


def select_items(ids):
    """The item dicts in P1's own order; refuses unknown or repeated ids."""
    import prompts_p1_audit as P
    order = P.item_order()[:P.N_ITEMS]
    if len(set(ids)) != len(ids) or not set(ids) <= {it["id"] for it in order}:
        raise SystemExit(f"refusing: not a set of audit items: {ids}")
    return [it for it in order if it["id"] in set(ids)]


def group_record(rows, groups):
    """[(key, record)] per group, in group order. key = (item, quality, position); record = prompt sha, blocks, row keys."""
    import behavior_p1_audit as B
    out, start = [], 0
    for g, blocks in zip(groups, B.set_blocks(rows, groups)):
        rs = rows[start:start + len(g)]
        start += len(g)
        key = (rs[0]["item"], rs[0]["quality"], rs[0]["kind"], rs[0]["position"] or "after")
        out.append((key, dict(sha=hashlib.sha256("\x00".join(g).encode()).hexdigest(), blocks=blocks,
                              cells=[r["cell"] for r in rs])))
    assert len({k for k, _ in out}) == len(out), "group keys are not unique"
    return out


def layout(items, tok):
    """(rows, groups, records) of the restricted grid, proven equal group by group to the grid the P1 run built."""
    import behavior_p1_audit as B
    import prompts_p1_audit as P
    full_rows, full_groups = B.build_groups(P.item_order()[:P.N_ITEMS], tok, P.N_PROBE_ITEMS)   # the P1 call (main)
    full = dict(group_record(full_rows, full_groups))
    rows, groups = B.build_groups(items, tok, 0)
    rec = group_record(rows, groups)
    if len(rec) != 4 * len(items) or any(r != full[k] for k, r in rec):
        raise SystemExit("refusing: the restricted grid does not reproduce the layout of the full P1 grid")
    return rows, groups, rec


def forward_tokens(tok, rows, groups):
    """Padded forward tokens as grouped_logits forms them (the formula of behavior_p1_audit.dry)."""
    import behavior_p1_audit as B
    total = 0
    for g, blocks in zip(groups, B.set_blocks(rows, groups)):
        for b in blocks:
            toks = [tok.encode(g[j], add_special_tokens=False) for j in b]
            p = min(len(t) for t in toks) - 1
            for t in toks[1:]:
                p = next((j for j in range(p) if t[j] != toks[0][j]), p)
            total += p + len(b) * ((max(len(t) - p for t in toks) + 15) // 16) * 16
    return total


def versions():
    import importlib.metadata as md
    return {p: md.version(p) for p in ("torch", "transformers", "tokenizers", "numpy")}


def check_instrument(instrument, loaded, vers):
    """The dtype / device / stack / attention pins of the instrument (PREREG_B3_PRECISION 1)."""
    want = INSTRUMENT[instrument]
    dtype = want["dtype"]
    bad = [f"{k} {vers[k]} != {v}" for k, v in {**VERSIONS, "torch": want["torch"]}.items() if vers[k] != v]
    if loaded.get("dtype") != dtype:
        bad.append(f"loaded dtype {loaded.get('dtype')} != {dtype}")
    if str(loaded.get("device", "")).split(":")[0] != want["device"]:
        bad.append(f"device {loaded.get('device')} is not {want['device']}")
    if loaded.get("attn") != ATTN:
        bad.append(f"attention {loaded.get('attn')} != {ATTN}")
    if want["gpu"]:
        import torch
        name = torch.cuda.get_device_name(loaded["device"])
        if name != want["gpu"]:
            bad.append(f"GPU {name} != {want['gpu']}")
    if bad:
        raise SystemExit(f"refusing: not the {instrument} instrument: " + "; ".join(bad))


def run(model_name, set_name, max_minutes=None, load_fn=None, score_fn=None, out_dir=None, tok=None):
    """load_fn / score_fn / out_dir / tok exist for the CPU tests (they also skip the instrument pins, which need the real
    stack). A command-line run leaves them None."""
    import numpy as np
    import behavior_p1_audit as B
    import common as C
    import prompts_p1_audit as P
    start = time.time()
    check_frozen()
    instrument, _, lists = SETS[set_name]
    dtype = INSTRUMENT[instrument]["dtype"]
    items = select_items(lists[model_name])
    real = load_fn is None
    d = out_dir or os.path.join(ROOT, "results")
    out = null_path(d, model_name, set_name)
    assert os.path.basename(out).startswith(("b3_null_", "b3_arm_"))
    for f in (out, meta_path(out), out + ".tmp"):
        if os.path.lexists(f):
            raise SystemExit(f"refusing to overwrite: {f} exists (a rerun is one run)")
    C.seed_all(0)
    import torch
    if dtype == "float32":   # as the frozen runner: true fp32 matmuls, not TF32
        assert not torch.backends.cuda.matmul.allow_tf32 and torch.get_float32_matmul_precision() == "highest", \
            "float32 run with TF32 / reduced matmul precision enabled"
    # PREREG_B3 A2 / 1: sdpa is pinned in the load call and asserted on what was loaded. C.load takes the GPU lock.
    tok, model = (load_fn or C.load)(model_name, dtype=getattr(torch, dtype), attn_implementation=ATTN)
    if C.LOADED.get("attn") != ATTN:
        raise SystemExit(f"refusing: attention {C.LOADED.get('attn')} != {ATTN}")
    vers = versions()
    if real:
        check_instrument(instrument, C.LOADED, vers)
    ts = B.token_sets(tok)
    rows, groups, rec = layout(items, tok)
    print(f"b3 rerun {model_name} {set_name}: {len(rows)} verdict prompts in {len(groups)} groups; layout = P1 grid's", flush=True)
    device = C.LOADED.get("device", C.DEV)
    scorer = score_fn or functools.partial(C.grouped_logits, chunk=B.MAX_BLOCK)
    deadline = None if max_minutes is None else start + 60 * max_minutes
    lg = B.run_groups(model, tok, rows, groups, ts["ids"], out + ".part", scorer, model_name, time.time(), dtype=dtype,
                      device=device, deadline=deadline)
    if device.startswith("cuda"):
        device = f"{device} ({torch.cuda.get_device_name(device)})"
    df = B.score(rows, np.concatenate(lg), ts, model_name, dtype=dtype, device=device)
    df.to_csv(out + ".tmp", index=False)
    os.link(out + ".tmp", out)          # atomic, and fails if `out` appeared meanwhile
    os.remove(out + ".tmp")
    meta = dict(model=model_name, set=set_name, instrument=instrument, items=[it["id"] for it in items], dtype=dtype, device=device,
                revision=C.LOADED.get("revision"), attn=C.LOADED.get("attn"), versions=vers, instrument_checked=real,
                frozen=FROZEN, wrapper_sha256=sha_file(os.path.abspath(__file__)), bank_sha256=P.BANK_SHA,
                layout=B.LAYOUT_RULE, group_sha256=[r["sha"] for _, r in rec],
                blocks_sha256=hashlib.sha256(json.dumps([r["blocks"] for _, r in rec]).encode()).hexdigest(),
                csv_sha256=sha_file(out))
    with open(meta_path(out), "x") as fh:
        json.dump(meta, fh, indent=1)
    import shutil
    shutil.rmtree(out + ".part")
    if out_dir is None:
        C.manifest("b3_rerun", model_name, dict(n=len(df), out=os.path.basename(out), set=set_name,
                                                items=len(items), bank_sha256=P.BANK_SHA))
    print(f"done in {time.time() - start:.0f}s -> {out}")
    return out


def dry(model_name, set_name, tok=None):
    import behavior_p1_audit as B
    import common as C
    check_frozen()
    if tok is None:
        tok = C.load_tokenizer(model_name)
    items = select_items(SETS[set_name][2][model_name])
    rows, groups, _ = layout(items, tok)
    fwd = forward_tokens(tok, rows, groups)
    out = dict(model=model_name, set=set_name, items=len(items), prompts=len(rows), forward_tokens=fwd)
    # Mac: LOCAL_PLAN 740 padded tok/s (8B). A40 8B: phase 0 fp32 sdpa 1,192, bf16 about 5,170 (PREREG 3.5).
    # 4B = 8B x 1.95 is the Mac factor, unmeasured on the A40.
    rate = dict(mac_bf16=B.MAC_TOK_PER_S_8B, delta_fp32=1192.0, delta_bf16=5170.0)[SETS[set_name][0]]
    rate *= 1.95 if model_name == "4b" else 1.0
    out.update(tok_per_s=rate, est_min=fwd / rate / 60)
    print(f"[dry] b3 rerun {model_name} {set_name}: {len(items)} items, {len(rows)} prompts, {fwd / 1e6:.3f}M forward tokens "
          f"at {rate:.0f} tok/s = {out['est_min']:.1f} min (scoring only, no model load)")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=sorted(N15))
    ap.add_argument("--set", required=True, choices=sorted(SETS), dest="set_name")
    ap.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    want = INSTRUMENT[SETS[a.set_name][0]]["dtype"]
    if a.dtype != want:
        ap.error(f"--set {a.set_name} is a {want} run")
    if a.max_minutes is not None and not a.max_minutes >= 0:
        ap.error("--max-minutes must be >= 0")
    if a.dry:
        return dry(a.name, a.set_name)
    return run(a.name, a.set_name, a.max_minutes)


if __name__ == "__main__":
    main()
