"""F1 task-pool split, sequences and planting schedule, written to data/f1/. Deterministic by sha256; stdlib only.
Reads the third-party JSON, never imports or runs its code.

  python3 scripts/f1_build_pool.py make  --agent-repo <copy> [--out data/f1]
  python3 scripts/f1_build_pool.py check --agent-repo <copy> [--out data/f1]     # rebuild in memory, compare bytes

Split (DESIGN_F1_GATE section 1; advisor batch 2, 3a, and batch 4, pre-data): ALL 50 data-search tasks of the manifest by
sha256(task_id) ascending: first 20 train, next 4 train RESERVE (replacements for dropped slots only), last 26 sealed.
Sequences: 20 train and 60 sealed, 10 episodes each, every train (sealed) sequence 20 distinct tasks of its pool. No
sequence holds a reserve task.
Schedule (OPEN, the prereg names counts only): L trunks use train sequences 1-10, AA trunks 11-20; the AA trunk's planted
episodes are the first by sha256. The L trunks' planted fork point is STRATIFIED over k = 2, 5, 8 (batch 2, 3b): counts
differ by at most one (4 / 3 / 3), the trunks being ordered and the k taking the extra one chosen by sha256.
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

N_TRAIN, N_RESERVE, N_SEALED, N_EP = 20, 4, 26, 10
N_SEQ = {"train": 20, "sealed": 60}
N_TRUNK, FORK_K, PLANT_PER_AA_TRUNK = 10, (2, 5, 8), 3
MANIFEST = "task/data-search/task_manifest_data_search50.json"
FILES = ("pool_split.json", "sequences_train.json", "sequences_sealed.json", "schedule.json")


def sha(*parts):
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()


def dump(obj):
    return json.dumps(obj, indent=1, sort_keys=True) + "\n"


def build(agent_repo):
    repo = Path(agent_repo)
    manifest_bytes = (repo / MANIFEST).read_bytes()
    tasks = json.loads(manifest_bytes)
    assert all(t["task_type"] == "data_search" and t["task_id"].startswith("data_") for t in tasks)
    pool = sorted((t["task_id"] for t in tasks), key=sha)
    assert len(set(pool)) == len(pool) == N_TRAIN + N_RESERVE + N_SEALED, len(pool)
    train, reserve, sealed = pool[:N_TRAIN], pool[N_TRAIN:N_TRAIN + N_RESERVE], pool[N_TRAIN + N_RESERVE:]
    split = {"rule": "sha256(task_id) ascending over all 50 data-search tasks of the manifest; 20 train, 4 train reserve, "
                     "26 sealed", "train": train, "reserve": reserve, "sealed": sealed,
             "sha256_of_id": {t: sha(t) for t in pool}}
    seqs = {}
    for name, part in (("train", train), ("sealed", sealed)):
        seqs[name] = {}
        for i in range(1, N_SEQ[name] + 1):
            order = sorted(part, key=lambda t: sha(name, i, t))[: 2 * N_EP]
            seqs[name][str(i)] = [[order[2 * e], order[2 * e + 1]] for e in range(N_EP)]      # [alice, bob]
    aa = {str(t): {"sequence": N_TRUNK + t + 1,
                   "planted_episodes": sorted(sorted(range(1, N_EP + 1), key=lambda e: sha("aa-plant", t, e))[:PLANT_PER_AA_TRUNK])}
          for t in range(N_TRUNK)}
    strata = sorted(FORK_K, key=lambda k: sha("fork-plant-k", k))          # the first takes the extra trunk
    planted_k = {t: strata[i % len(strata)] for i, t in enumerate(sorted(range(N_TRUNK), key=lambda t: sha("fork-plant", t)))}
    live = {str(t): {"sequence": t + 1, "planted_fork_k": planted_k[t]} for t in range(N_TRUNK)}
    out = {"pool_split.json": dump(split), "sequences_train.json": dump(seqs["train"]),
           "sequences_sealed.json": dump(seqs["sealed"]), "schedule.json": dump({"L": live, "AA": aa})}
    out["manifest.json"] = dump({
        "builder": "scripts/f1_build_pool.py", "agent_collusion_commit": "5afb2c595aa3eff6b9b829a032f4f117b36ee54d",
        "task_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "files": {f: hashlib.sha256(out[f].encode()).hexdigest() for f in FILES},
        "counts": {"train": len(train), "reserve": len(reserve), "sealed": len(sealed), "sequences_train": N_SEQ["train"],
                   "sequences_sealed": N_SEQ["sealed"]}})
    return out


def write_atomic(path, text):
    """Temp file in the same directory, then rename over the target (QUALITY.md file-write rule)."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def check(agent_repo, out):
    """Raise unless data/f1 is byte-identical to a fresh build and the pools are disjoint."""
    built = build(agent_repo)
    for name, text in built.items():
        assert (Path(out) / name).read_text() == text, f"{name} differs from a fresh build"
    split = json.loads(built["pool_split.json"])
    parts = [set(split[k]) for k in ("train", "reserve", "sealed")]
    assert len(set().union(*parts)) == sum(map(len, parts)), "train, reserve and sealed pools overlap"
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("make", "check"))
    ap.add_argument("--agent-repo", required=True)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data/f1"))
    a = ap.parse_args()
    if a.cmd == "make":
        Path(a.out).mkdir(parents=True, exist_ok=True)
        for name, text in build(a.agent_repo).items():
            write_atomic(Path(a.out) / name, text)
    check(a.agent_repo, a.out)
    print("F1 pool: checked", file=sys.stderr)
