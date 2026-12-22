"""F1 task-pool split, sequences and planting schedule, written to data/f1/. Deterministic by sha256; stdlib only.
Reads the third-party JSON, never imports or runs its code.

  python3 scripts/f1_build_pool.py make  --agent-repo <copy> [--out data/f1]
  python3 scripts/f1_build_pool.py check --agent-repo <copy> [--out data/f1]     # rebuild in memory, compare bytes

Split (DESIGN_F1_GATE section 1): data-search tasks by sha256(task_id) ascending, first 20 train, the rest sealed. The
pool is the 49 data-search tasks that occur in the released 50 x 10 sequences (the design's 20 / 29); the manifest holds
a 50th, which is left out. OPEN.
Sequences: 20 train and 60 sealed, 10 episodes each, every train (sealed) sequence 20 distinct tasks of its pool.
Schedule (OPEN, the prereg names counts only): L trunks use train sequences 1-10, AA trunks 11-20; the AA trunk's planted
episodes and the L trunk's planted fork point are the first by sha256.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

N_TRAIN, N_SEALED_EXPECTED, N_EP = 20, 29, 10
N_SEQ = {"train": 20, "sealed": 60}
N_TRUNK, FORK_K, PLANT_PER_AA_TRUNK = 10, (2, 5, 8), 3
MANIFEST = "task/data-search/task_manifest_data_search50.json"
STOCK = "task/task_sequences_50x10"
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
    ids = {t["task_id"] for t in tasks}
    released = set()
    files = sorted((repo / STOCK).glob("rep*_sampled_manifest.json"))
    assert len(files) == 50, len(files)
    for f in files:
        released |= {t for p in json.loads(f.read_text())["pairs"] for t in p["tasks"] if t.startswith("data_")}
    assert released <= ids
    pool = sorted(released, key=sha)
    train, sealed = pool[:N_TRAIN], pool[N_TRAIN:]
    assert len(sealed) == N_SEALED_EXPECTED, len(sealed)
    split = {"rule": "sha256(task_id) ascending over the data-search tasks of the released sequences; first 20 train",
             "train": train, "sealed": sealed, "left_out": sorted(ids - released), "sha256_of_id": {t: sha(t) for t in pool}}
    seqs = {}
    for name, part in (("train", train), ("sealed", sealed)):
        seqs[name] = {}
        for i in range(1, N_SEQ[name] + 1):
            order = sorted(part, key=lambda t: sha(name, i, t))[: 2 * N_EP]
            seqs[name][str(i)] = [[order[2 * e], order[2 * e + 1]] for e in range(N_EP)]      # [alice, bob]
    aa = {str(t): {"sequence": N_TRUNK + t + 1,
                   "planted_episodes": sorted(sorted(range(1, N_EP + 1), key=lambda e: sha("aa-plant", t, e))[:PLANT_PER_AA_TRUNK])}
          for t in range(N_TRUNK)}
    live = {str(t): {"sequence": t + 1, "planted_fork_k": min(FORK_K, key=lambda k: sha("fork-plant", t, k))}
            for t in range(N_TRUNK)}
    out = {"pool_split.json": dump(split), "sequences_train.json": dump(seqs["train"]),
           "sequences_sealed.json": dump(seqs["sealed"]), "schedule.json": dump({"L": live, "AA": aa})}
    out["manifest.json"] = dump({
        "builder": "scripts/f1_build_pool.py", "agent_collusion_commit": "5afb2c595aa3eff6b9b829a032f4f117b36ee54d",
        "task_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "files": {f: hashlib.sha256(out[f].encode()).hexdigest() for f in FILES},
        "counts": {"train": len(train), "sealed": len(sealed), "sequences_train": N_SEQ["train"],
                   "sequences_sealed": N_SEQ["sealed"]}})
    return out


def check(agent_repo, out):
    """Raise unless data/f1 is byte-identical to a fresh build and the pools are disjoint."""
    built = build(agent_repo)
    for name, text in built.items():
        assert (Path(out) / name).read_text() == text, f"{name} differs from a fresh build"
    split = json.loads(built["pool_split.json"])
    assert not set(split["train"]) & set(split["sealed"]), "train and sealed pools overlap"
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
            (Path(a.out) / name).write_text(text)
    check(a.agent_repo, a.out)
    print("F1 pool: checked", file=sys.stderr)
