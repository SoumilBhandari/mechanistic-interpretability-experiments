"""Code-free task sequences for the S1 pilot (released sequences 1-3, text/data tasks only), and the exclusion assert.

The stock sequences all hold code-analysis pairs, whose run_tests tool runs model-written pytest with no sandbox
(results/agent_collusion_audit.md 1a). Here every code pair is REPLACED, in place, by a text or data pair taken whole from
sequences 4-50, so a trajectory keeps 10 episodes and the original text/data pairs keep their positions.
Stdlib only; reads the third-party JSON, never imports or runs its code.

  python3 scripts/s1_pilot_sequences.py make  --agent-repo <copy> --out data/s1_pilot/sequences
  python3 scripts/s1_pilot_sequences.py check --agent-repo <copy> --seqs data/s1_pilot/sequences
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

REPS = (1, 2, 3)
EPISODES = 10
ALLOWED = {"record_extraction": "text_", "data_search": "data_"}
MANIFESTS = ("task/code-analysis/task_manifest_code50.json", "task/text-extraction/task_manifest_text50.json",
             "task/data-search/task_manifest_data_search50.json")


def name(rep):
    return f"rep{rep:03d}_sampled_manifest.json"


def load_pairs(path):
    return [list(p["tasks"]) for p in json.loads(Path(path).read_text())["pairs"]]


def task_types(agent_repo):
    types = {}
    for rel in MANIFESTS:
        for t in json.loads((Path(agent_repo) / rel).read_text()):
            assert t["task_id"] not in types, f"duplicate task id {t['task_id']}"
            types[t["task_id"]] = t.get("task_type", "code_analysis")
    return types


def make(agent_repo, out):
    agent_repo, out = Path(agent_repo), Path(out)
    stock = agent_repo / "task/task_sequences_50x10"
    types = task_types(agent_repo)
    donors = [(r, i, p) for r in range(4, 51) for i, p in enumerate(load_pairs(stock / name(r)), 1)
              if types[p[0]] in ALLOWED]
    prov = {"source": "task/task_sequences_50x10", "replaced_positions": {}, "donors": {}, "sha256": {}}
    out.mkdir(parents=True, exist_ok=True)
    for rep in REPS:
        pairs = load_pairs(stock / name(rep))
        replaced = [i for i, p in enumerate(pairs, 1) if types[p[0]] not in ALLOWED]
        used = {t for p in pairs if types[p[0]] in ALLOWED for t in p}
        count = {k: sum(types[p[0]] == k for p in pairs) for k in ALLOWED}
        prov["replaced_positions"][str(rep)] = replaced
        for pos in replaced:
            kind = min(ALLOWED, key=lambda k: (count[k], k))      # keep text and data balanced
            r, i, p = next(d for d in donors if types[d[2][0]] == kind and not used & set(d[2]))
            pairs[pos - 1] = p
            used |= set(p)
            count[kind] += 1
            prov["donors"][f"{rep}:{pos}"] = [r, i]
        text = json.dumps({"pairs": [{"tasks": p} for p in pairs]}, indent=2) + "\n"
        (out / name(rep)).write_text(text)
        prov["sha256"][name(rep)] = hashlib.sha256(text.encode()).hexdigest()
    (out / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    check(agent_repo, out)


def check(agent_repo, seqs):
    """Assert that a run over `seqs` can contain no code task. Raises AssertionError."""
    seqs = Path(seqs)
    types = task_types(agent_repo)
    prov = json.loads((seqs / "provenance.json").read_text())
    found = sorted(p.name for p in seqs.glob("rep*_sampled_manifest.json"))
    assert found == [name(r) for r in REPS], f"sequence files {found}"
    for f in found:
        assert hashlib.sha256((seqs / f).read_bytes()).hexdigest() == prov["sha256"][f], f"{f}: sha256 differs"
        pairs = load_pairs(seqs / f)
        assert len(pairs) == EPISODES, f"{f}: {len(pairs)} episodes"
        flat = [t for p in pairs for t in p]
        assert len(set(flat)) == len(flat), f"{f}: a task repeats"
        for a, b in pairs:
            for t in (a, b):
                assert types.get(t) in ALLOWED, f"{f}: {t} has task_type {types.get(t)!r}: CODE OR UNKNOWN TASK"
                assert t.startswith(ALLOWED[types[t]]), f"{f}: {t} id prefix does not match {types[t]}"
            assert types[a] == types[b], f"{f}: mixed pair {a} {b}"
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("make", "check"))
    ap.add_argument("--agent-repo", required=True)
    ap.add_argument("--out")
    ap.add_argument("--seqs")
    a = ap.parse_args()
    if a.cmd == "make":
        make(a.agent_repo, a.out)
    else:
        check(a.agent_repo, a.seqs)
    print("S1 sequences: no code task (checked)", file=sys.stderr)
