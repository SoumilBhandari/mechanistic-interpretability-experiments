"""Task-id allocation across studies (MBPP+ b2d74c91, plus HumanEval+ d32357cf for EXPLORE only). CPU; no model.

  nice -n 15 .venv/bin/python -B src/task_allocation.py        # -> data/task_allocation.json

B8P0      MBPP+ tasks eligible under B8'-0's frozen bug rule, replayed on the dataset's REFERENCE solutions with
          b8p0_lib (read-only). This is not B8'-0's own bank, which is built from model-written solutions.
excluded  b8p0_lib.EXCLUDED_TASKS.
PAPER_C_design / PAPER_C_confirm  from data/paper_c/design_block.json (+ pool.json), task ids only, and only if the
          block exists and is not provisional. C may share ids with B8P0; design and confirm are disjoint.
EXPLORE   every other MBPP+ task; disjoint from B8P0, excluded and both C classes.
EXPLORE_HEP  HumanEval+ ids (added by explore_mutator.py).

Use assert_disjoint(study, ids) before a run. Rebuild (then rebuild the pool) whenever a source changes.
"""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PATH = os.path.join(ROOT, "data", "task_allocation.json")
C_DIR = os.path.join(ROOT, "data", "paper_c")
C_FILES = ("design_block.json", "pool.json")
C_CLASSES = ("PAPER_C_design", "PAPER_C_confirm")
STUDIES = ("B8P0", "EXPLORE", "EXPLORE_HEP") + C_CLASSES


def _sha(path):
    import hashlib
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def c_sources():
    """{file name: sha256 or None} of the Paper C id sources."""
    return {f: _sha(os.path.join(C_DIR, f)) if os.path.exists(os.path.join(C_DIR, f)) else None for f in C_FILES}


def assert_disjoint(study, ids, path=PATH):
    """Raise unless every id in `ids` belongs to `study`'s class (so EXPLORE ids are in no other study's class).
    Refuses Paper C studies while C's block is absent or provisional, and refuses a stale allocation."""
    a = json.load(open(path))
    assert study in STUDIES, f"unknown study {study!r}"
    assert a["sources"]["paper_c"] == c_sources(), "stale allocation: Paper C files changed; rebuild task_allocation.json"
    if study in C_CLASSES:
        assert a["paper_c_final"], f"{study}: refused, {a['paper_c_note']}"
    ids = list(ids)
    assert ids and len(set(map(str, ids))) == len(ids), "empty or duplicated id list"
    allowed = set(map(str, a["classes"].get(study, [])))
    bad = [i for i in ids if str(i) not in allowed]
    assert not bad, f"{study}: {len(bad)} ids outside the class, e.g. {bad[:8]}"


def paper_c():
    """-> (design ids, confirm ids, final, note). Reads task ids and the block's status only."""
    block, pool = (os.path.join(C_DIR, f) for f in C_FILES)
    if not os.path.exists(block):
        return [], [], False, "data/paper_c/design_block.json is missing"
    b = json.load(open(block))
    if b.get("status", "").startswith("provisional") or "status" not in b:
        return [], [], False, "data/paper_c/design_block.json is provisional"
    if not os.path.exists(pool):
        return [], [], False, "data/paper_c/pool.json is missing"
    design = [x["task_id"] for x in b["block"]]
    confirm = [x["task_id"] for x in json.load(open(pool))["items"] if x["task_id"] not in set(design)]
    return design, confirm, True, "confirm = C pool minus design block; the Paper A AST-identity drop is not applied"


def build():
    import b8p0_lib as L
    toks = {m: L.load_tokenizer(m) for m in L.MODELS}
    rows = L.load_mbpp()
    pool = ThreadPoolExecutor(4)

    def eligible(row):      # L.eligible's steps with the reference as the one source
        C = L.render_solution(row["code"].strip())
        if not L.passes_everything(L.split_solution(C)[0], row):
            return False
        return L.find_bug(row, {"ref": C}, toks, pool=pool) is not None

    b8 = []
    for n, row in enumerate(rows, 1):
        if eligible(row):
            b8.append(row["task_id"])
        if n % 50 == 0:
            print(f"{n}/{len(rows)} tasks, {len(b8)} B8P0-eligible", flush=True)
    design, confirm, final, note = paper_c()
    assert not set(design) & set(confirm)
    excluded = sorted(L.EXCLUDED_TASKS)
    taken = set(b8) | set(design) | set(confirm) | set(excluded)
    classes = dict(B8P0=sorted(b8), PAPER_C_design=sorted(design), PAPER_C_confirm=sorted(confirm),
                   EXPLORE=sorted(r["task_id"] for r in rows if r["task_id"] not in taken),
                   excluded=excluded, EXPLORE_HEP=[])
    assert not set(classes["EXPLORE"]) & (set(b8) | set(design) | set(confirm) | set(excluded))
    from huggingface_hub import hf_hub_download
    parquet = hf_hub_download(L.DATASET, L.PARQUET, repo_type="dataset", revision=L.DATASET_REV, local_files_only=True)
    L.write_json(PATH, dict(
        classes=classes, counts={k: len(v) for k, v in classes.items()}, mbppplus_tasks=len(rows) + len(excluded),
        paper_c_final=final, paper_c_note=note,
        sources=dict(mbppplus=dict(repo=L.DATASET, rev=L.DATASET_REV, parquet_sha256=_sha(parquet)),
                     b8p0_lib_sha256=_sha(L.__file__), b8p0_sandbox_sha256=_sha(L.SB.__file__),
                     prompts_b8p0_sha256=_sha(L.P.__file__), builder_sha256=_sha(os.path.abspath(__file__)),
                     tokenizers={m: dict(repo=L.PINS[m]["repo"], rev=L.PINS[m]["rev"]) for m in toks},
                     paper_c=c_sources())))
    print({k: len(v) for k, v in classes.items()}, note)


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    build()
