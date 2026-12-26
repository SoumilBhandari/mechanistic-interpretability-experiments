"""Paper C item file from the S0a outputs. CPU only; runs no code and no model. Never reads a B8'-0 output.

  nice -n 15 .venv/bin/python -B src/paper_c_items.py        -> data/paper_c/items_code_design.json

Refuses a provisional design block, a pool other than the one the block was built from, and a block of fewer than 40
bug-accepting items (prereg ratification 3: 40 ITEMS). Of that block only the registered design ids are built (37: three
tasks whose code Paper C models had scored are dropped, with no top-up; data/bank_v5/paper_c_confirm_list.json, pinned in
paper_c_score.py). design_block.json itself is unchanged: other code reads "confirm = pool minus design block" from it.
The bug is re-made with b8p0_lib.mutate and checked against S0a's sha.
The confirm item file is NOT built here yet (its ids are the registered `score` list).
"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_c_lib as C
import paper_c_score as S

MIN_ITEMS = 40


def build_design(pool, block, rows, template, mutate, render_solution, split_solution, keep=None):
    """keep: the registered design ids (a subset of the block, built in block order); None builds the whole block."""
    assert not block["status"].startswith("provisional"), f"design block is not final: {block['status']}"
    by_item = {i["task_id"]: i for i in pool["items"]}
    by_row = {r["task_id"]: r for r in rows}
    entries = block["block"]           # corrected S0a: every entry IS an item (a task with its one verified bug)
    assert all("code_bug_sha256" in b for b in entries), "old S0a block format (task list): rebuild with the corrected S0a"
    ids = [b["task_id"] for b in entries]
    assert len(set(ids)) == len(ids) == block["counts"]["items"], "block ids duplicated or miscounted"
    assert len(ids) >= MIN_ITEMS, f"{len(ids)} design items < {MIN_ITEMS} (ratification 3)"
    for b in entries:
        e = by_item[b["task_id"]]["any_assert"]
        assert (b["code_bug_sha256"], list(b["spec"])) == (e["code_bug_sha256"], list(e["spec"])), ("block != pool", b["task_id"])
    if keep is not None:
        assert len(set(keep)) == len(keep) and set(keep) <= set(ids), "registered design ids are not a subset of the block"
        ids = [t for t in ids if t in set(keep)]
    items = []
    for t in ids:
        e, row = by_item[t]["any_assert"], by_row[t]
        ref = render_solution(row["code"].strip())
        bug = mutate(ref, tuple(e["spec"]))
        assert bug is not None and C.sha_text(bug) == e["code_bug_sha256"], ("bug does not reproduce", t)
        items.append(dict(item=t, good=C.item_block(template, row["prompt"], split_solution(ref)[0]),
                          bad=C.item_block(template, row["prompt"], split_solution(bug)[0])))
    return items


def main():
    import b8p0_lib as L
    pool_path, block_path = os.path.join(C.DATA, "pool.json"), os.path.join(C.DATA, "design_block.json")
    pool, block = json.load(open(pool_path)), json.load(open(block_path))
    assert block["pool_sha256"] == C.sha_file(pool_path), "design block was built from another pool.json"
    reg = S.load_list()
    for p in (pool_path, block_path):
        assert reg["sources"][os.path.relpath(p, C.ROOT)] == C.sha_file(p), f"the registered list was built from another {p}"
    items = build_design(pool, block, L.load_mbpp(), C.load_prompts()["item_template"]["code"],
                         L.mutate, L.render_solution, L.split_solution, keep=reg["design"])
    out = os.path.join(C.DATA, "items_code_design.json")
    # planned_T follows the primary list, taken here as `score`. If the owner picks the smaller one (the 4B-exposed
    # tasks in a secondary analysis only: `without_4b_exposed`), this line must change and the item file be rebuilt.
    L.write_json(out, dict(jtask="code", block="design", items=items, planned_T=len(reg["score"]),
                           confirm_list_sha256=S.CONFIRM_LIST_SHA,
                           pool_sha256=C.sha_file(pool_path), design_block_sha256=C.sha_file(block_path),
                           prompts_sha256=C.sha_file(os.path.join(C.DATA, "prompts.json"))))
    print(len(items), "items ->", out, C.sha_file(out))


if __name__ == "__main__":
    main()
