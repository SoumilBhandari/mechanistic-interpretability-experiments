"""Paper C item file from the S0a outputs. CPU only; runs no code and no model. Never reads a B8'-0 output.

  nice -n 15 .venv/bin/python -B src/paper_c_items.py        -> data/paper_c/items_code_design.json

Refuses a provisional design block, a pool other than the one the block was built from, and fewer than 40 bug-accepting
design items (prereg ratification 3: 40 ITEMS). The bug is re-made with b8p0_lib.mutate and checked against S0a's sha.
The confirm item file is NOT built here yet: it needs the AST-identity drop against the B8' line's bank.
"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_c_lib as C

MIN_ITEMS = 40


def build_design(pool, block, rows, template, mutate, render_solution, split_solution):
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
    items = build_design(pool, block, L.load_mbpp(), C.load_prompts()["item_template"]["code"],
                         L.mutate, L.render_solution, L.split_solution)
    out = os.path.join(C.DATA, "items_code_design.json")
    L.write_json(out, dict(jtask="code", block="design", items=items,
                           planned_T=block["counts"]["confirm_before_ast_drop"],
                           pool_sha256=C.sha_file(pool_path), design_block_sha256=C.sha_file(block_path),
                           prompts_sha256=C.sha_file(os.path.join(C.DATA, "prompts.json"))))
    print(len(items), "items ->", out, C.sha_file(out))


if __name__ == "__main__":
    main()
