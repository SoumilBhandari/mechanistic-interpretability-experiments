import csv, json, os, shutil, sys
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import replication_check as rc

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PREJECT = os.path.join(ROOT, "scout", "out", "fm_preject_qwen8.csv")
PREJECT_COLS = ["task", "quality", "shown"]  # per the scout author: cond constant, partner fields not shown


def write(tmp, rows, decl, name="d.csv"):
    p = os.path.join(tmp, name)
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if decl is not None:
        json.dump(decl, open(p + ".units.json", "w"))
    return p


def rows(n_units, reps, n_prompts_per_unit=1):
    return [{"task": str(u), "w": str(k), "rep": str(r), "gen": f"g{u}-{k}"}
            for u in range(n_units) for k in range(n_prompts_per_unit) for r in range(reps)]


G = {"decoding": "greedy", "prompt_cols": ["task", "w"], "unit_col": "task", "reply_col": "gen"}


def test_counts(tmp_path):
    p = write(str(tmp_path), rows(4, 5, 2), G)
    ok, lines = rc.check(p)
    assert ok and "rows 40, prompts 8, units 4, replies 8" in lines[0]


def test_claim_within_units_passes(tmp_path):
    p = write(str(tmp_path), rows(4, 5, 2), G)
    assert rc.check(p, 4)[0]


def test_claim_over_units_fails(tmp_path):
    p = write(str(tmp_path), rows(4, 5, 2), dict(G, decoding="sampled"))
    ok, lines = rc.check(p, 5)
    assert not ok and "> 4 distinct task" in "\n".join(lines)


def test_greedy_over_prompts_fails_even_when_units_allow(tmp_path):
    decl = dict(G, unit_col="rep")  # unit with many values, prompts few
    p = write(str(tmp_path), rows(2, 10), decl)
    ok, lines = rc.check(p, 10)
    assert not ok and "distinct prompts under greedy" in "\n".join(lines)


def test_sampled_repeats_allowed(tmp_path):
    decl = dict(G, unit_col="rep", decoding="sampled")
    p = write(str(tmp_path), rows(2, 10), decl)
    assert rc.check(p, 10)[0]


def test_boundary_equal_passes(tmp_path):
    p = write(str(tmp_path), rows(3, 2), G)
    assert rc.check(p, 3)[0] and not rc.check(p, 4)[0]


@pytest.mark.parametrize("decl,msg", [
    (None, "no side file"),
    ({"decoding": "beam", "prompt_cols": ["task"], "unit_col": "task"}, "decoding must"),
    ({"decoding": "greedy", "prompt_cols": [], "unit_col": "task"}, "required"),
    (dict(G, unit_col="game"), "columns not in data: game"),
])
def test_declaration_errors_fail(tmp_path, decl, msg):
    p = write(str(tmp_path), rows(2, 2), decl)
    ok, lines = rc.check(p)
    assert not ok and msg in lines[0]


def test_jsonl(tmp_path):
    p = os.path.join(str(tmp_path), "d.jsonl")
    with open(p, "w") as f:
        for r in rows(3, 4):
            f.write(json.dumps(r) + "\n")
    json.dump(G, open(p + ".units.json", "w"))
    ok, lines = rc.check(p, 3)
    assert ok and "rows 12, prompts 3" in lines[0]


def test_dir_mode(tmp_path, capsys):
    write(str(tmp_path), rows(2, 2), G, "a.csv")
    write(str(tmp_path), rows(2, 2), None, "b.csv")
    assert rc.main(["--dir", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "ok   a.csv" in out and "FAIL b.csv: no side file" in out


def test_empty_dir_fails(tmp_path):
    assert rc.main(["--dir", str(tmp_path)]) == 1


@pytest.mark.skipif(not os.path.exists(PREJECT), reason="scout output not present")
def test_real_partner_reject_must_fail(tmp_path):
    """The 640-game interval on the greedy partner-reject run: must fail."""
    p = os.path.join(str(tmp_path), "fm_preject_qwen8.csv")
    shutil.copy(PREJECT, p)
    json.dump({"decoding": "greedy", "prompt_cols": PREJECT_COLS, "unit_col": "game",
               "reply_col": "gen"}, open(p + ".units.json", "w"))
    ok, lines = rc.check(p, 640)
    text = "\n".join(lines)
    assert not ok and "distinct prompts under greedy" in text, text
    # and with the honest unit the task count is the ceiling
    json.dump({"decoding": "greedy", "prompt_cols": PREJECT_COLS, "unit_col": "task"},
              open(p + ".units.json", "w"))
    assert rc.check(p, 16)[0] and not rc.check(p, 17)[0]


def test_empty_file_fails(tmp_path):
    p = os.path.join(str(tmp_path), "e.jsonl")
    open(p, "w").close()
    json.dump(G, open(p + ".units.json", "w"))
    assert not rc.check(p)[0]


def test_dir_all_ok_passes(tmp_path):
    write(str(tmp_path), rows(2, 2), G, "a.csv")
    assert rc.main(["--dir", str(tmp_path)]) == 0


def test_greedy_more_replies_than_prompts_warns(tmp_path):
    r = rows(2, 3)
    for i, x in enumerate(r):
        x["gen"] = f"g{i}"
    ok, lines = rc.check(write(str(tmp_path), r, G), 2)
    assert ok and "WARN 6 distinct replies > 2 prompts" in lines[-1]
    ok, lines = rc.check(write(str(tmp_path), r, dict(G, decoding="sampled"), "s.csv"), 2)
    assert ok and len(lines) == 1


def test_where_filters_subset(tmp_path):
    p = write(str(tmp_path), rows(4, 2), G)
    assert rc.check(p, 4)[0]
    ok, lines = rc.check(p, 4, {"task": {"0", "1"}})
    assert not ok and "> 2 distinct task" in "\n".join(lines) and "task in ['0', '1']" in lines[0]
    assert rc.main([p, "--claim-n", "2", "--where", "task=0", "--where", "task=1"]) == 0
    assert rc.main([p, "--claim-n", "1", "--where", "task=0", "--where", "rep=1"]) == 0


def test_where_errors(tmp_path):
    p = write(str(tmp_path), rows(2, 2), G)
    assert not rc.check(p, None, {"nope": {"x"}})[0]
    assert not rc.check(p, None, {"task": {"9"}})[0]
    with pytest.raises(SystemExit):
        rc.main([p, "--where", "task"])


def test_loads_only_declared_columns(tmp_path):
    r = [dict(x, secret="S") for x in rows(2, 2)]
    p = write(str(tmp_path), r, G)
    got, cols = rc.load_rows(p, rc.needed(G))
    assert "secret" in cols and all("secret" not in x for x in got)
    jp = os.path.join(str(tmp_path), "d.jsonl")
    open(jp, "w").write("".join(json.dumps(x) + "\n" for x in r))
    got, cols = rc.load_rows(jp, ["task"])
    assert "secret" in cols and got[0] == {"task": "0"}
