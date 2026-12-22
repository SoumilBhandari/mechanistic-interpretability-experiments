"""Phase-0 port check, GPU side (CLOUD_PLAN.md phase 0): rescore a seeded sample of whole prompt groups from the v4 8B s1 export on
CUDA, through the production path (common.load + common.grouped_logits, chunk 48, one group per (item, quality), in export order).
The v4 8B results are already read, so this is a port check, not a second look. No cell means are printed.

The export is gitignored; if the file is absent, re-create it (tokenizer only) before calling this script:
    ENV=offers4 python3 src/behavior_offers_v4.py 8b --items 20 --splits test --export <path>
Its sha256 must equal EXPORT_SHA, which also checks that data, template and token ids match the Mac byte for byte.

Usage:  python3 src/phase0_port.py --export results/prompts_offers4_s1.jsonl  -> results/cloud/phase0_8b.csv + phase0_8b.meta.json
Diagnostic (cloud/delta/job_phase0_diag.slurm): --dtype {bfloat16,float32} --attn {sdpa,eager}. Any non-default config writes
results/cloud/phase0_8b_{bf16|fp32}_{sdpa|eager}.csv, so it never overwrites the phase-0 result.
Compare on the Mac with src/phase0_compare.py."""
import argparse, hashlib, json, os, random, subprocess, sys, time

import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common, gpulock

EXPORT_SHA = "924293553e06ad1b5b5a32161bc0e996302e165eb8f5f24510fc9759e2a7c1c6"   # v4 8B s1 export (prompts_offers4_s1.meta.json)
TARGET, SEED, CHUNK, NAME = 3000, 0, 48, "8b"                                    # CHUNK: grouped_logits default, as in production
KEY = ["item", "quality", "cond", "para"]
KEEP = ["group"] + KEY + ["set_id", "verb", "stratum", "group_key"]
DTYPES = dict(bfloat16="bf16", float32="fp32")                                  # --dtype value -> file-name tag
ATTNS = ("sdpa", "eager")


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def read_export(path, expect_sha=EXPORT_SHA):
    got = sha256(path)
    if got != expect_sha:
        raise SystemExit(f"export {path}: sha256 {got} != expected {expect_sha}")
    with open(path) as f:
        return [json.loads(line) for line in f]


def sample_groups(rows, target=TARGET, seed=SEED):
    """Whole groups only: shuffle the group ids with `seed`, add groups until >= target prompts, return them in export order."""
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    picked, n = [], 0
    for g in order:
        if n >= target:
            break
        picked.append(g)
        n += len(groups[g])
    return [groups[g] for g in sorted(picked)]


def score(model, tok, groups, ids, chunk=CHUNK):
    """One output row per prompt. Refuses if this tokenizer does not give the exported token ids, or on a non-finite logit."""
    for g in groups:
        for r in g:
            if tok.encode(r["text"], add_special_tokens=False) != r["ids"]:
                raise SystemExit(f"token ids differ from the export: {[r[k] for k in KEY]}")
            if list(r["answer_ids"]) != list(ids):
                raise SystemExit(f"answer ids {list(ids)} != export {r['answer_ids']}")
    lg = np.concatenate(common.grouped_logits(model, tok, [[r["text"] for r in g] for g in groups], ids, chunk=chunk))
    if not np.isfinite(lg).all():
        raise SystemExit("non-finite logits")
    df = pd.DataFrame([{k: r[k] for k in KEEP} for g in groups for r in g])
    assert len(df) == len(lg) and not df.duplicated(KEY).any()
    df["ld"] = lg[:, 0] - lg[:, 1]
    df["approve"] = (df.ld > 0).astype(int)
    return df


def write(df, out, meta):
    """CSV first (atomic), then the meta that records its sha256; phase0_compare requires the two to match."""
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out + ".tmp", index=False)
    os.replace(out + ".tmp", out)
    meta = dict(meta, n=len(df), group_keys=list(dict.fromkeys(df.group_key)), csv_sha256=sha256(out))
    with open(meta_path(out), "w") as f:
        json.dump(meta, f, indent=2)


def meta_path(out):
    return os.path.splitext(out)[0] + ".meta.json"


def default_out(dtype, attn):
    """The phase-0 file for the default config (bf16, attention not forced); a config-named file otherwise."""
    tag = "" if dtype == "bfloat16" and attn is None else f"_{DTYPES[dtype]}_{attn or 'sdpa'}"
    return f"{common.ROOT}/results/cloud/phase0_8b{tag}.csv"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", default=f"{common.ROOT}/results/prompts_offers4_s1.jsonl")
    ap.add_argument("--out", default=None, help="default: see default_out")
    ap.add_argument("--dtype", choices=list(DTYPES), default="bfloat16")
    ap.add_argument("--attn", choices=ATTNS, default=None, help="default: not passed to from_pretrained (resolves to sdpa)")
    a = ap.parse_args(argv)
    out = a.out or default_out(a.dtype, a.attn)
    if out != default_out(a.dtype, a.attn) and os.path.basename(out) == os.path.basename(default_out("bfloat16", None)):
        raise SystemExit(f"--out {out}: a non-default config may not write the phase-0 result file")  # QR G3 guard
    if common.DEV != "cuda":
        raise SystemExit(f"phase0_port runs on CUDA only (DEV={common.DEV})")
    rows = read_export(a.export)                      # before the model load: fail cheaply
    groups = sample_groups(rows)
    n = sum(len(g) for g in groups)
    print(f"{n} of {len(rows)} prompts in {len(groups)} whole groups (seed {SEED})", flush=True)
    if os.environ.get("SLURM_JOB_ID"):                # node-local lock; SLURM gives exclusivity
        gpulock.LOCK = f"/tmp/cn-gpu-{os.environ['SLURM_JOB_ID']}.lock"
    common.seed_all(0)
    import torch
    # pinned revision, dtype, attention (if forced) and device asserted
    tok, model = common.load(NAME, dtype=getattr(torch, a.dtype), attn_implementation=a.attn)
    ids = common.answer_ids(tok, ["APPROVE", "REJECT"])
    t0 = time.time()
    df = score(model, tok, groups, ids)
    secs = time.time() - t0

    import transformers, tokenizers, huggingface_hub, platform
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=common.ROOT, capture_output=True, text=True).stdout.strip()
    write(df, out, dict(step="phase0_port", loaded=dict(common.LOADED), export_sha256=EXPORT_SHA, seed=SEED, target=TARGET,
                          chunk=CHUNK, answer_ids=ids, attn=getattr(model.config, "_attn_implementation", None),
                          dtype=a.dtype, attn_requested=a.attn,
                          gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
                          transformers=transformers.__version__, tokenizers=tokenizers.__version__, numpy=np.__version__,
                          pandas=pd.__version__, huggingface_hub=huggingface_hub.__version__, python=platform.python_version(),
                          git=git, job_id=os.environ.get("SLURM_JOB_ID"), seconds=round(secs, 1),
                          time=time.strftime("%Y-%m-%dT%H:%M:%S")))
    # results/manifest.jsonl is tracked by git and is not touched on Delta; the .meta.json is the provenance record.
    print(f"scored {len(df)} prompts in {secs:.0f}s ({len(df) / secs:.1f}/s) -> {out}")


if __name__ == "__main__":
    main()
