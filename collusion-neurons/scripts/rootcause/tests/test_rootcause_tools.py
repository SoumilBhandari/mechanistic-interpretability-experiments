"""Every tool here must be seen to FAIL on a planted fault (ROOTCAUSE.md fix X1). Run: python3 -m pytest scripts/rootcause/tests"""
import os, shutil, subprocess, sys
import pytest
HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
sys.path.insert(0, TOOLS)
import shell_lint, claim_lint


def test_shell_lint_catches_fail_open_pipe():
    bad = "#!/bin/bash\nchk x bash -c 'python3 check.py | tail -n 1'\n"
    codes = {c for _, c, _ in shell_lint.lint_text("x.sh", bad)}
    assert {"F1", "F2"} <= codes


def test_shell_lint_passes_fixed_pipe():
    good = "#!/bin/bash\nset -uo pipefail\nchk x bash -c 'set -o pipefail; python3 check.py | tail -n 1'\n"
    assert shell_lint.lint_text("x.sh", good) == []


def test_shell_lint_ignores_case_patterns():
    s = "#!/bin/bash\nset -o pipefail\nbash -c 'case $1 in a|b) exit 1 ;; esac'\n"
    assert shell_lint.lint_text("x.sh", s) == []


def test_pipefail_semantics_are_real():  # the premise itself, on this machine's bash
    assert subprocess.run(["bash", "-c", "false | tail -n 1"]).returncode == 0
    assert subprocess.run(["bash", "-c", "set -o pipefail; false | tail -n 1"]).returncode != 0


def test_target_compile_catches_312_only_syntax(tmp_path):
    py = subprocess.run(["uv", "python", "find", "3.11"], capture_output=True, text=True).stdout.strip()
    if not py:
        import pytest; pytest.skip("no 3.11")
    f = tmp_path / "x.py"; f.write_text('x = f"{"nested"}"\n')  # PEP 701: legal in 3.12, SyntaxError in 3.11
    r = subprocess.run([py, "-c", "import sys; compile(open(sys.argv[1]).read(), sys.argv[1], 'exec')", str(f)])
    assert r.returncode != 0
    assert subprocess.run([sys.executable, "-c", "compile(open(%r).read(), 'x', 'exec')" % str(f)]).returncode == 0 \
        or sys.version_info < (3, 12)


def test_claim_lint_flags_error17_wording():
    hits = claim_lint.lint_lines([(1, "E7 sites are necessary and sufficient (restore 0.64)")])
    assert any(c == "W" for _, c, _ in hits)


def test_claim_lint_flags_error10_unpaired_compare():
    hits = claim_lint.lint_lines([(1, "+0.96 is close to the noise 0.71 [row: e4c-x]")])
    assert any(c == "A" for _, c, _ in hits)


def test_claim_lint_passes_licensed_quote():
    ok = "own − system +0.99 [+0.62, +1.36] LD, W = 17, rung 0 [row: explore-e4d-qwen-8B]"
    assert claim_lint.lint_lines([(1, ok)]) == []


def test_mutate_finds_survivor_and_restores(tmp_path):
    mod = tmp_path / "gate.py"; mod.write_text("def go(x):\n    return x >= 0.5\n")
    weak = tmp_path / "t_weak.py"; weak.write_text("import gate\nassert gate.go(0.9)\n")
    strong = tmp_path / "t_strong.py"; strong.write_text("import gate\nassert gate.go(0.9) and gate.go(0.5) and gate.go(0.6) and not gate.go(0.1)\n")
    before = mod.read_text()
    run = lambda t: subprocess.run([sys.executable, os.path.join(TOOLS, "mutate.py"), str(mod), "--",
                                    sys.executable, str(t)], cwd=tmp_path, capture_output=True, text=True)
    w = run(weak); assert w.returncode == 1 and "SURVIVOR" in w.stdout   # 0.5 -> 0.75 survives a one-point test
    assert run(strong).returncode == 0, run(strong).stdout
    assert mod.read_text() == before



def test_mutate_refuses_when_disk_low(tmp_path):
    mod = tmp_path / "gate.py"; mod.write_text("def go(x):\n    return x >= 0.5\n")
    r = subprocess.run([sys.executable, os.path.join(TOOLS, "mutate.py"), str(mod), "--min-free-gb", "1e9", "--",
                        sys.executable, "-c", "0"], capture_output=True, text=True)
    assert r.returncode != 0 and "GB free" in r.stderr
    assert not list(tmp_path.glob(".mut_orig_*"))


def test_mutate_restore_uses_no_new_data(tmp_path):
    sys.path.insert(0, TOOLS); import mutate
    b = tmp_path / "b"; b.write_text("orig"); t = tmp_path / "t"; t.write_text("mutant")
    (tmp_path / "t.mut_rst").write_text("stale")
    mutate.restore(str(b), str(t))
    assert t.read_text() == "orig" and os.stat(b).st_ino == os.stat(t).st_ino
    assert not (tmp_path / "t.mut_rst").exists()

# Regression: the committed dryrun_cpu.sh lines 355 and 379 (main's defect 16, 2026-12-23). chk runs `bash -c`, a child
# shell that does NOT inherit the parent's pipefail; only ( ) subshells do.
DRY355 = """#!/bin/bash
main() { set -uo pipefail; }
    chk "$m --check (tokenizer, template, prompts, verdict ids)" bash -c 'cd "$1" && python3 -B src/multimodel_owntest.py --check --model "$2" | tail -c 200' _ "$REPO" "$m"
  chk "confirm_qwen.py dry (tokenizer, items, wordings, every prompt)" bash -c 'cd "$1" && nice -n 15 python3 -B src/confirm_qwen.py dry | tr "\\n" " " | tail -c 300' _ "$REPO"
"""


def test_regression_dryrun_355_379_flagged_despite_parent_pipefail():
    f2 = [ln for ln, c, _ in shell_lint.lint_text("dryrun_cpu.sh", DRY355) if c == "F2"]
    assert f2 == [3, 4]


def test_child_bash_does_not_inherit_pipefail():
    assert subprocess.run(["bash", "-c", "set -o pipefail; bash -c 'false | tail -n 1'"]).returncode == 0
    assert subprocess.run(["bash", "-c", "set -o pipefail; ( false | tail -n 1 )"]).returncode != 0


def test_claim_lint_quantifier_only_with_number():
    assert claim_lint.lint_lines([(1, "each builder lists every open reading")]) == []
    assert any(c == "W" for _, c, _ in claim_lint.lint_lines([(1, "all cells move +0.5")]))


def test_mutate_skips_strings_comments_and_flags():
    import mutate
    text = 'y = g(f"a and b", flush=True) or z  # p and q\n'
    got = list(mutate.mutants(text.rstrip("\n"), mutate.dead_spans(text).get(1, [])))
    assert got == ['y = g(f"a and b", flush=True) and z  # p and q']


def test_covering_tests_finds_every_importer(tmp_path):
    import mutate
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_a.py").write_text("import f1_run\n")
    (tmp_path / "tests" / "test_b.py").write_text("from src.f1_run import go\n")
    (tmp_path / "tests" / "test_c.py").write_text("import other\n")
    (tmp_path / "tests" / "test_d.py").write_text("import test_a as T\n")   # transitive, as test_f1_runner_decisions
    got = mutate.covering_tests("src/f1_run.py", str(tmp_path / "tests"))
    assert [os.path.basename(p) for p in got] == ["test_a.py", "test_b.py", "test_d.py"]


def _hook_repo(tmp_path):
    import shutil
    r = tmp_path / "repo"; (r / "collusion-neurons" / "scripts").mkdir(parents=True)
    shutil.copytree(TOOLS, r / "collusion-neurons" / "scripts" / "rootcause",
                    ignore=shutil.ignore_patterns("tests", "__pycache__", "*.jsonl"))
    g = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=r,
                                  capture_output=True, text=True)
    g("init", "-q"); (r / "README").write_text("x\n"); g("add", "README"); g("commit", "-qm", "init")
    hook = lambda: subprocess.run(["bash", str(r / "collusion-neurons/scripts/rootcause/precommit.sh")], cwd=r,
                                  capture_output=True, text=True)
    return r, g, hook


def _plant(r, g, rel):
    p = r / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text("{}\n"); g("add", "-f", rel)


def test_hook_refuses_planted_private_files(tmp_path):
    r, g, hook = _hook_repo(tmp_path)
    for rel in ("collusion-neurons/data/paper_c/private/innocent_name.json", "collusion-neurons/papers/x"):
        _plant(r, g, rel)
        h = hook(); assert h.returncode == 1 and "BLOCK private path" in h.stdout, h.stdout
        g("rm", "-q", "--cached", rel)


def test_hook_allows_public_paper_c_and_untracking(tmp_path):
    r, g, hook = _hook_repo(tmp_path)
    _plant(r, g, "collusion-neurons/data/paper_c/pool.json")
    assert hook().returncode == 0, hook().stdout
    g("commit", "-qm", "inputs", "--no-verify")
    g("rm", "-q", "--cached", "collusion-neurons/data/paper_c/pool.json")
    assert hook().returncode == 0                                  # untracking passes


def test_tracked_mode_for_sync(tmp_path):
    r, g, hook = _hook_repo(tmp_path)
    _plant(r, g, "collusion-neurons/papers/x.tex"); g("commit", "-qm", "leak", "--no-verify")
    chk = subprocess.run([sys.executable, str(r / "collusion-neurons/scripts/rootcause/private_paths.py"), "--tracked"],
                         cwd=r, capture_output=True, text=True)
    assert chk.returncode == 1 and "papers/x.tex" in chk.stdout
    t = subprocess.run([sys.executable, str(r / "collusion-neurons/scripts/rootcause/private_paths.py"), "--tree", "HEAD"],
                       cwd=r, capture_output=True, text=True)
    assert t.returncode == 1 and "papers/x.tex" in t.stdout
    t0 = subprocess.run([sys.executable, str(r / "collusion-neurons/scripts/rootcause/private_paths.py"), "--tree", "HEAD~1"],
                        cwd=r, capture_output=True, text=True)
    assert t0.returncode == 0


# Regression: main's feed 41 (old sync_main.sh guard). Under pipefail, `ls-tree | grep -q` returns 141 on a match.
SYNC_OLD = """#!/bin/bash
set -euo pipefail
if git ls-tree -r --name-only origin/x | grep -qiE '(^|/)papers/'; then echo REFUSE; exit 2; fi
"""
SYNC_FIXED = """#!/bin/bash
set -euo pipefail
TRACKED=$(git ls-tree -r --name-only origin/x)
if grep -qE '(^|/)papers/' <<< "$TRACKED"; then echo REFUSE; exit 2; fi
"""


def test_f4_flags_early_exit_reader_under_pipefail():
    assert [c for _, c, _ in shell_lint.lint_text("sync_main.sh", SYNC_OLD)] == ["F4"]
    assert shell_lint.lint_text("sync_main.sh", SYNC_FIXED) == []


def test_f4_premise_sigpipe_reads_match_as_no_match():
    r = subprocess.run(["bash", "-c", "set -o pipefail; if seq 1 300000 | grep -q 5; then echo m; else echo n; fi"],
                       capture_output=True, text=True)
    assert r.stdout.strip() == "n"


def test_remap_shas_only_known_commits(tmp_path):
    import remap_shas
    mp = tmp_path / "map.tsv"
    mp.write_text("old_sha\tnew_sha\told_subject\n" + "a" * 7 + "1" * 33 + "\t" + "b" * 40 + "\tx\n")
    f = tmp_path / "doc.md"; f.write_text("commit aaaaaaa1 and file pin 15d07901 stay apart\n")
    assert remap_shas.main([str(mp), str(f), "--write"]) == 0
    assert f.read_text() == "commit bbbbbbbb and file pin 15d07901 stay apart\n"


# ---- facts.py: each check must FAIL on a fault planted in a copy of the REAL files (X1), and pass on them as they are.
REPO = os.path.dirname(os.path.dirname(TOOLS))


def _facts(tmp_path, edit_file=None, old=None, new=None):
    import facts, shutil
    for f in ("HIGHLIGHTS.md", "INSTRUMENTS.md"):
        shutil.copy(os.path.join(REPO, f), tmp_path / f)
    shutil.copy(os.path.join(REPO, "results/TEST_REGISTRY.md"), tmp_path / "TEST_REGISTRY.md")
    if edit_file:
        p = tmp_path / edit_file; t = p.read_text()
        assert old in t, f"planting needs '{old}' in {edit_file}"
        p.write_text(t.replace(old, new, 1))
    facts.EXEMPT.clear(); facts._HIST.clear()
    return facts.main(["check", str(tmp_path / "HIGHLIGHTS.md"), str(tmp_path / "INSTRUMENTS.md"),
                       "--registry", str(tmp_path / "TEST_REGISTRY.md"), "--instruments", str(tmp_path / "INSTRUMENTS.md")])


def test_facts_real_files_pass(tmp_path):
    assert _facts(tmp_path) == 0


def test_facts_k1_unknown_row(tmp_path):
    assert _facts(tmp_path, "HIGHLIGHTS.md", "registry explore-e7c-8B", "registry explore-e7z-8B") == 1


def test_facts_k2_rung_above_warrant(tmp_path):
    assert _facts(tmp_path, "HIGHLIGHTS.md", "- [rung 0] EXPLORE E4e", "- [rung 1] EXPLORE E4e") == 1


def test_facts_k3_missing_provisional(tmp_path):
    assert _facts(tmp_path, "HIGHLIGHTS.md", "- [rung 0] PROVISIONAL (R4: patched-state readout not yet decode-checked). EXPLORE E7c",
                  "- [rung 0] EXPLORE E7c") == 1


def test_facts_k3_stale_label(tmp_path):
    assert _facts(tmp_path, "HIGHLIGHTS.md", "- [rung 0] PROVISIONAL (R4: patched-state readout not yet decode-checked). EXPLORE E7c",
                  "- [rung 0] PROVISIONAL (R1: x). PROVISIONAL (R4: x). EXPLORE E7c") == 1


def test_facts_k4_pin_matches_no_version(tmp_path):
    assert _facts(tmp_path, "HIGHLIGHTS.md", "results/explore_e7c_qwen.json 3b3cfb86", "results/explore_e7c_qwen.json 3b3cfb87") == 1


def test_facts_k5_row_tagged_number_must_match(tmp_path):
    import facts, registry as Rg
    rows = Rg.rows(os.path.join(REPO, "results/TEST_REGISTRY.md")); insts = Rg.instruments(os.path.join(REPO, "INSTRUMENTS.md"))
    est = rows["explore-e4d-qwen-8B"]["estimate"]
    good = next(n for n in facts.NUM.findall(est) if "." in n)
    bad = facts.norm_num(good) + "7"
    ok = facts.check_line("x", 1, f"own − system {good} [row: explore-e4d-qwen-8B]", rows, insts, False)
    ko = facts.check_line("x", 1, f"own − system {bad} [row: explore-e4d-qwen-8B]", rows, insts, False)
    assert not [o for o in ok if o[3] == "K5"] and [o for o in ko if o[3] == "K5"]


def test_facts_k6_instrument_copies_disagree(tmp_path):
    """The hand-kept row table is retired; if a second copy comes back it must agree with the dependents column."""
    import facts, registry as Rg
    ins = os.path.join(REPO, "INSTRUMENTS.md")
    assert Rg.provisional_table(ins) == {}                               # one source: no second table
    rows = Rg.rows(os.path.join(REPO, "results/TEST_REGISTRY.md")); insts = Rg.instruments(ins)
    body = [f"| {r} | {', '.join(p)} |\n" for r in rows if (p := Rg.provisional(r, insts, Rg.label_exemptions(ins)))]
    head = "## Registry rows that are PROVISIONAL\n"
    assert _facts(tmp_path, "INSTRUMENTS.md", head, head + "".join(body)) == 0            # agreeing copy
    short = "".join(b for b in body if not b.startswith("| explore-e7c-8B |"))
    assert _facts(tmp_path, "INSTRUMENTS.md", head, head + short) == 1                    # one row missing


def test_facts_render_matches_registry():
    import facts, registry as Rg
    rows = Rg.rows(os.path.join(REPO, "results/TEST_REGISTRY.md")); insts = Rg.instruments(os.path.join(REPO, "INSTRUMENTS.md"))
    line = facts.render_line(rows["explore-e7c-8B"], insts)
    assert line.startswith("[rung 0] PROVISIONAL (R4) explore-e7c-8B")


def test_facts_parsers_nested_labels_braces_italics():
    import facts
    assert facts.label_ids("**PROVISIONAL (B8: no catches (D1, D1b); B7: one reader).** x") == {"B8", "B7"}
    rows = {"i12-H1-8B": 1, "i12-H2-8B": 1, "i12-H3-8B": 1, "d3-s0-fact-a-8B": 1, "d3-s0-grade-b-8B": 1, "mt2-V-8B": 1}
    assert facts.expand("i12-H{1,2}-8B", rows) == ["i12-H1-8B", "i12-H2-8B"]
    assert facts.expand("d3-s0-{fact,grade}-*-8B", rows) == ["d3-s0-fact-a-8B", "d3-s0-grade-b-8B"]
    assert facts.cited("*Rung 0; registry: mt2-V-8B.*", rows) == ["mt2-V-8B"]
    assert facts.cited("Registry rows i12-H{1,2}-8B and mt2-V-8B.", rows) == ["i12-H1-8B", "i12-H2-8B", "mt2-V-8B"]


def test_facts_sync_is_noop_on_real_highlights_and_regenerates_a_planted_drift(tmp_path):
    import facts, shutil
    shutil.copy(os.path.join(REPO, "HIGHLIGHTS.md"), tmp_path / "H.md")
    reg, ins = os.path.join(REPO, "results/TEST_REGISTRY.md"), os.path.join(REPO, "INSTRUMENTS.md")
    args = lambda *x: ["sync", str(tmp_path / "H.md"), *x, "--registry", reg, "--instruments", ins]
    facts.EXEMPT.clear()
    assert facts.main(args()) == 0                                       # real file: nothing to generate
    t = (tmp_path / "H.md").read_text()
    drift = t.replace("- [rung 0] PROVISIONAL (R4: patched-state readout not yet decode-checked). EXPLORE E7c",
                      "- [rung 2] EXPLORE E7c", 1)
    assert drift != t
    (tmp_path / "H.md").write_text(drift)
    assert facts.main(args("--write")) == 1
    fixed = (tmp_path / "H.md").read_text()
    line = next(l for l in fixed.split("\n") if "EXPLORE E7c" in l)
    assert line.startswith("- [rung 0] PROVISIONAL (R4") and "E7c (reverse patches" in line   # prose kept
    assert facts.main(args()) == 0                                       # idempotent


def test_hook_facts_warns_on_staged_drift_and_blocks_on_request(tmp_path):
    import shutil
    r, g, hook = _hook_repo(tmp_path)
    for src, dst in (("HIGHLIGHTS.md", "HIGHLIGHTS.md"), ("RESULTS.md", "RESULTS.md"), ("INSTRUMENTS.md", "INSTRUMENTS.md"),
                     ("results/TEST_REGISTRY.md", "results/TEST_REGISTRY.md")):
        d = r / "collusion-neurons" / dst; d.parent.mkdir(parents=True, exist_ok=True); shutil.copy(os.path.join(REPO, src), d)
        g("add", str(d))
    assert hook().returncode == 0                                        # real facts: clean
    g("commit", "-qm", "facts", "--no-verify")
    h = r / "collusion-neurons/HIGHLIGHTS.md"
    h.write_text(h.read_text().replace("- [rung 0] EXPLORE E4e", "- [rung 1] EXPLORE E4e", 1)); g("add", str(h))
    w = hook(); assert w.returncode == 0 and "WARN facts" in w.stdout and "K2" in w.stdout, w.stdout
    b = subprocess.run(["bash", str(r / "collusion-neurons/scripts/rootcause/precommit.sh")], cwd=r, capture_output=True,
                       text=True, env={**os.environ, "ROOTCAUSE_FACTS_BLOCK": "1"})
    assert b.returncode == 1


# ---- K7 / K8 / EXPERIMENTS citations (main's request, 12-23 evening). Each planted on copies of the REAL files; the
# assertion is on the CHANGE in findings, so a pre-existing real finding does not mask or fake the planted one.
def _k78(tmp_path, reg_edit=None, ins_edit=None):
    import facts, registry as Rg, shutil
    reg, ins = tmp_path / "TEST_REGISTRY.md", tmp_path / "INSTRUMENTS.md"
    shutil.copy(os.path.join(REPO, "results/TEST_REGISTRY.md"), reg); shutil.copy(os.path.join(REPO, "INSTRUMENTS.md"), ins)
    for path, edit in ((reg, reg_edit), (ins, ins_edit)):
        if edit:
            t = path.read_text(); assert edit[0] in t, edit[0]; path.write_text(t.replace(edit[0], edit[1], 1))
    facts.EXEMPT.clear(); facts.EXEMPT.update(Rg.label_exemptions(str(ins)))
    rows, insts = Rg.rows(str(reg)), Rg.instruments(str(ins))
    return {(k, m) for _, _, _, k, m in facts.check_registry_labels(rows, insts, "reg") + facts.check_counts(rows, insts, str(ins))}


def test_k7_missing_label_in_registry(tmp_path):
    base = _k78(tmp_path)
    got = _k78(tmp_path, reg_edit=("[−0.337, −0.003] LD PROVISIONAL (C14) |", "[−0.337, −0.003] LD |"))
    assert any(k == "K7" and "carries no PROVISIONAL" in m for k, m in got - base)


def test_k7_label_without_dependent(tmp_path):
    import registry as Rg
    rows = Rg.rows(os.path.join(REPO, "results/TEST_REGISTRY.md"))
    rid = next(i for i, r in rows.items() if "PROVISIONAL" not in r["estimate"] and r["estimate"].strip().endswith(("|", ")", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9")) and r["estimate"].strip())
    est = rows[rid]["estimate"]
    base = _k78(tmp_path)
    got = _k78(tmp_path, reg_edit=(est + " |", est + " PROVISIONAL (R4) |"))
    assert any(k == "K7" and "no such instrument lists it" in m for k, m in got - base)


def test_k8_count_line_and_row_sentence(tmp_path):
    base = _k78(tmp_path)
    assert not [m for k, m in base if k == "K8"]                      # the real file agrees with itself today
    import re
    m = re.search(r"(\d+) VALIDATED, ", open(os.path.join(REPO, "INSTRUMENTS.md")).read())   # read today's count, don't pin it
    got = _k78(tmp_path, ins_edit=(m.group(0), f"{int(m.group(1)) + 1} VALIDATED, "))
    assert any(k == "K8" and "count line" in m for k, m in got)
    m = re.search(r"(\d+) rows with a reported result", open(os.path.join(REPO, "INSTRUMENTS.md")).read())
    got = _k78(tmp_path, ins_edit=(m.group(0), f"{int(m.group(1)) - 1} rows with a reported result"))
    assert any(k == "K8" and "PROVISIONAL rows" in m for k, m in got)


def test_experiments_backtick_citation_rung_checked():
    import facts, registry as Rg
    rows = Rg.rows(os.path.join(REPO, "results/TEST_REGISTRY.md")); insts = Rg.instruments(os.path.join(REPO, "INSTRUMENTS.md"))
    ok = facts.check_line("E", 1, "  - Status: killed. `mt2-reach-8B`, rung 0.", rows, insts, False)
    ko = facts.check_line("E", 1, "  - Status: killed. `mt2-reach-8B`, rung 2.", rows, insts, False)
    typo = facts.check_line("E", 1, "  - Status: killed. `mt2-reach-8B`, rung 0. See registry mt2-reachh-8B.", rows, insts, False)
    assert not ok and [o for o in ko if o[3] == "K2"] and [o for o in typo if o[3] == "K1"]
    assert facts.cited("`e0-refusal-4B`, `i0-*`, PROVISIONAL (R17).", rows)[0] == "e0-refusal-4B"


def test_covering_tests_ignores_bare_word_but_finds_own_tests(tmp_path):
    import mutate
    t = tmp_path / "tests"; t.mkdir()
    (t / "test_mode.py").write_text('MODE = "widget"\n')                       # the word, not an import
    (t / "test_imp.py").write_text("import widget\n")
    (t / "test_path.py").write_text('SRC = "src/widget.py"\n')
    tool = tmp_path / "tool"; (tool / "tests").mkdir(parents=True)
    (tool / "tests" / "test_own.py").write_text("import widget\n")
    got = mutate.covering_tests(str(tool / "widget.py"), str(t))
    assert [os.path.basename(p) for p in got] == ["test_imp.py", "test_path.py"]
    cwd = os.getcwd(); os.chdir(tmp_path)
    try:
        own = mutate.covering_tests("tool/widget.py")
    finally:
        os.chdir(cwd)
    assert sorted(os.path.basename(p) for p in own) == ["test_imp.py", "test_own.py", "test_path.py"]


@pytest.mark.parametrize("cmd", [
    'until ! pgrep -f "scripts/run_x.py"; do sleep 30; done',
    'while pgrep -f run_x.py >/dev/null; do sleep 5; done',
    'sleep 1; until ! pgrep -af "run_x"; do sleep 9; done',
    '  while pgrep -fl run_x > /dev/null; do sleep 1; done',
    "cd x && { until ! pgrep -f 'src/f1.py'; do sleep 60; done; echo done; }",
])
def test_f5_flags_pgrep_f_wait_loops_in_a_command_line(cmd):
    assert [c for _, c, _ in shell_lint.lint_cmd(cmd)] == ["F5"]
    assert shell_lint.main(["--cmd", cmd]) == 1


@pytest.mark.parametrize("cmd", [
    'while kill -0 "$pid" 2>/dev/null; do sleep 5; done',
    'until [ -f out/DONE ]; do sleep 30; done',
    'while pgrep -x python >/dev/null; do sleep 5; done',        # -x matches process names, not command lines
    'pgrep -f run_x || echo gone',                                # a one-off check, not a wait loop
    '# until ! pgrep -f run_x; do sleep 30; done',
])
def test_f5_leaves_safe_waits_alone(cmd):
    assert shell_lint.lint_cmd(cmd) == [] and shell_lint.main(["--cmd", cmd]) == 0


def test_f5_in_files_only_when_it_can_self_match():
    head = "#!/bin/bash\nset -euo pipefail\n"
    other = head + 'while pgrep -f "src/.*\\.py" >/dev/null; do sleep 5; done\n'       # bash q.sh does not show the loop
    own = head + 'while pgrep -f "queue_.*\\.sh" >/dev/null; do sleep 5; done\n'        # but it does show its own path
    inner = head + "ssh d bash -c 'until ! pgrep -f run_x; do sleep 9; done'\n"         # a bash -c child carries the text
    codes = lambda p, t: [c for _, c, _ in shell_lint.lint_text(p, t)]
    assert "F5" not in codes("scripts/queue_a.sh", other)
    assert "F5" in codes("scripts/queue_a.sh", own)
    assert "F5" in codes("scripts/w.sh", inner)


def test_f5_premise_two_waiters_on_one_pattern_keep_each_other_alive():
    """Two concurrent pgrep -f waiters on one token: each sees the other on every poll (poll limit keeps it finite)."""
    if not shutil.which("pgrep"):
        pytest.skip("no pgrep")
    tag = f"rootcause_f5_{os.getpid()}"
    loop = f"n=0; m=0; until [ $n -ge 8 ]; do pgrep -f '{tag}' >/dev/null && m=$((m+1)); n=$((n+1)); sleep 0.2; done; echo $m"
    ps = [subprocess.Popen(["bash", "-c", loop], stdout=subprocess.PIPE, text=True) for _ in range(2)]
    got = [int(p.communicate(timeout=30)[0].strip()) for p in ps]
    assert got == [8, 8]


def test_every_registry_row_states_its_independent_unit():
    import re, registry as Rg
    rows = Rg.rows(os.path.join(REPO, "results/TEST_REGISTRY.md"))
    end = re.compile(r"; (checked|unchecked|unchecked \(unit unsure\)|unchecked \(shared with an unread row\)|FAILS check: .+)$")
    bad = {i: r["unit"] for i, r in rows.items() if not end.search(r["unit"])}
    assert not bad, bad
    # a row nobody has read cannot have been checked against its raw file
    assert not [i for i, r in rows.items() if r["status"].startswith("unread") and r["unit"].endswith("; checked")]
    assert not [i for i, r in rows.items() if r["unit"].endswith("; checked") and not re.search(r"\(\d", r["unit"])]
