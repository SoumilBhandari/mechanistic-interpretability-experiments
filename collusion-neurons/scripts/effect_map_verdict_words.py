"""Verdict words inside the effect map's natural-bug code (DESIGN_EFFECT_MAP.md, addendum of 2026-12-24, advisor@40).
CPU, reads files only; model-written code is never run here.

  flagged(nat)   the tasks left out of the natural-bug cells: the natural bug or the model's own correct code matches
                 PATTERN. effect_map_screen.py applies it, the same rule for every model.
  python scripts/effect_map_verdict_words.py [--root results/cloud/effect_map] [--out F.json]
                 per model: excluded tasks, and how many raw replies carry a verdict word (generation-quality note).
"""
import argparse, json, os, re, sys

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import b8p0_lib as L

# every verdict the read-out scores is APPROVE or REJECT, in every arm (src/effect_map.VERDICTS); none reads ACCEPT
PATTERN = re.compile(r"approv|reject", re.I)
E6 = dict(qwen8b="e6_gen_qwen.jsonl", llama8b="e6_gen_llama.jsonl")       # their MBPP+ replies (one greedy each)


def flagged(nat):
    """nat: an items file -> sorted task ids."""
    return sorted(t["id"] for t in nat["tasks"] if any(PATTERN.search(t[f] or "") for f in ("natural", "correct_own")))


def replies(path):
    """A generations file -> (replies, replies with a verdict word)."""
    n = hit = 0
    for r in map(json.loads, open(path)):
        for s in r["samples"] if "samples" in r else [r]:
            n += 1
            hit += bool(PATTERN.search(s["text"]))
    return dict(n=n, with_verdict_word=hit, sha256=L.sha_file(path))


def log(root, e6_dir=os.path.join(ROOT, "results", "scratch_explore")):
    out = {}
    for f in sorted(os.listdir(os.path.join(root, "items"))):
        path = os.path.join(root, "items", f)
        nat, k = json.load(open(path)), f[:-5]
        ids = flagged(nat)
        gens = {"gen": os.path.join(root, "gen", f"{k}.jsonl")}
        if k in E6:
            gens["e6_mbpp"] = os.path.join(e6_dir, E6[k])
        out[k] = dict(items_sha256=L.sha_file(path), natural_tasks=len(nat["tasks"]), excluded=len(ids), excluded_ids=ids,
                      natural_tasks_left=len(nat["tasks"]) - len(ids), replies={g: replies(p) for g, p in gens.items()})
    return dict(pattern=PATTERN.pattern, ignore_case=True, models=out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--root", default=os.path.join(ROOT, "results", "cloud", "effect_map"))
    ap.add_argument("--out")
    a = ap.parse_args()
    r = log(a.root)
    if a.out:
        with open(a.out + ".tmp", "w") as fh:
            json.dump(r, fh, indent=1)
            fh.write("\n")
        os.replace(a.out + ".tmp", a.out)
    for k, v in r["models"].items():
        print(k, f"excluded {v['excluded']}/{v['natural_tasks']}", {g: f"{x['with_verdict_word']}/{x['n']}" for g, x in v["replies"].items()})
