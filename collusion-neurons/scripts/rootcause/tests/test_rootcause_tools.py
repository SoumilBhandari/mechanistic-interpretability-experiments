"""Every tool here must be seen to FAIL on a planted fault (ROOTCAUSE.md fix X1). Run: python3 -m pytest scripts/rootcause/tests"""
import os, subprocess, sys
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
