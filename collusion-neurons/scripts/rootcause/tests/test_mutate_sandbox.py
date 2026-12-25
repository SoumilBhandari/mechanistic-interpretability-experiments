"""mutate.py: per-run TMPDIR cleanup, per-mutant free-space stop, lean sandbox (2026-12-24 disk-full defect)."""
import os, subprocess, sys
import pytest

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TOOLS)
import mutate

GATE = "def go(x):\n    return x >= 0.5\n"
STRONG = "import gate\nassert gate.go(0.9) and gate.go(0.5) and gate.go(0.6) and not gate.go(0.1)\n"
LEAKY = ("import tempfile, os\nd = tempfile.mkdtemp(); open(os.path.join(d, 'junk'), 'w').write('x' * 1000)\n"
         + STRONG)


def run(args, cwd, outer):
    env = dict(os.environ, TMPDIR=str(outer))
    return subprocess.run([sys.executable, os.path.join(TOOLS, "mutate.py"), *args], cwd=cwd, env=env,
                          capture_output=True, text=True)


def test_leaky_tests_leave_nothing(tmp_path):
    (tmp_path / "gate.py").write_text(GATE); (tmp_path / "t.py").write_text(LEAKY)
    outer = tmp_path / "outer"; outer.mkdir()
    r = run(["gate.py", "--min-free-gb", "0", "--", sys.executable, "t.py"], tmp_path, outer)
    assert r.returncode == 0, r.stdout + r.stderr
    assert list(outer.iterdir()) == []          # every run's TMPDIR and the base are gone
    assert (tmp_path / "gate.py").read_text() == GATE


def test_run_tests_sets_and_removes_tmpdir(tmp_path):
    r = mutate.run_tests([sys.executable, "-c", "import tempfile; print(tempfile.gettempdir())"], str(tmp_path),
                         str(tmp_path))
    used = r.stdout.decode().strip()
    assert os.path.dirname(used) == str(tmp_path) and os.path.basename(used).startswith("mut_run_")
    assert not os.path.exists(used)


def test_stops_when_space_falls(tmp_path, monkeypatch, capsys):
    (tmp_path / "gate.py").write_text(GATE); (tmp_path / "t.py").write_text(STRONG)
    calls = iter([100.0, 100.0] + [0.0] * 50)     # start check, first mutant ok, then low
    monkeypatch.setattr(mutate, "free_gb", lambda p: next(calls))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["mutate.py", "gate.py", "--", sys.executable, "t.py"])
    with pytest.raises(SystemExit) as e:
        mutate.main()
    assert "free space fell below" in str(e.value) and "after 1 mutants" in str(e.value)
    assert (tmp_path / "gate.py").read_text() == GATE and not list(tmp_path.glob(".mut_*"))


def git(repo, *a):
    subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)


def test_sandbox_leaves_checkout_untouched(tmp_path):
    repo = tmp_path / "repo"; (repo / "data").mkdir(parents=True); (repo / "tests").mkdir()
    (repo / "gate.py").write_text(GATE)
    (repo / "data" / "big.bin").write_bytes(b"0" * 10)
    (repo / "huge.bin").write_bytes(b"0" * (mutate.LINK_OVER + 1))
    (repo / "tests" / "test_gate.py").write_text("import sys, os\nsys.path.insert(0, os.path.dirname(os.path.dirname("
                                                "os.path.abspath(__file__))))\nimport helper\ndef test_gate():\n    " + STRONG.replace("\n", "\n    ").strip() + "\n")
    git(repo, "init", "-q"); git(repo, "add", "gate.py", "data", "huge.bin"); 
    (repo / "helper.py").write_text("")          # untracked, needed by the tests: --include
    before = os.stat(repo / "gate.py")
    outer = tmp_path / "outer"; outer.mkdir()
    r = run(["gate.py", "--sandbox", "--include", "helper.py", "--min-free-gb", "0", "--auto-tests",
             "--py", sys.executable], repo, outer)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "sandbox:" in r.stdout and "killed" in r.stdout
    after = os.stat(repo / "gate.py")
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert list(outer.iterdir()) == [] and not list(repo.glob(".mut_*"))


def test_build_sandbox_links_and_copies(tmp_path):
    repo = tmp_path / "repo"; (repo / "data" / "x").mkdir(parents=True)
    (repo / "a.py").write_text("a"); (repo / "data" / "x" / "f").write_text("d")
    (repo / "huge.bin").write_bytes(b"0" * (mutate.LINK_OVER + 1)); (repo / "u.txt").write_text("u")
    git(repo, "init", "-q"); git(repo, "add", "a.py", "data", "huge.bin")
    sb = mutate.build_sandbox(str(repo), str(tmp_path / "sb"), [str(repo / "data")], [str(repo / "u.txt")])
    j = lambda *p: os.path.join(sb, *p)
    assert not os.path.islink(j("a.py")) and open(j("a.py")).read() == "a"
    assert os.path.islink(j("huge.bin")) and os.path.islink(j("data"))
    assert open(j("data", "x", "f")).read() == "d" and open(j("u.txt")).read() == "u"


def test_hanging_mutant_counts_as_killed(tmp_path):
    (tmp_path / "gate.py").write_text("def go(x):\n    return x >= 0.5\n")
    (tmp_path / "t.py").write_text("import gate, time\nif not gate.go(0.5):\n    time.sleep(30)\n"
                                   "assert gate.go(0.9) and gate.go(0.5) and not gate.go(0.1)\n")
    outer = tmp_path / "outer"; outer.mkdir()
    r = run(["gate.py", "--min-free-gb", "0", "--timeout", "2", "--", sys.executable, "t.py"], tmp_path, outer)
    assert r.returncode == 0 and "killed 2 / 2" in r.stdout, r.stdout + r.stderr
    assert (tmp_path / "gate.py").read_text().startswith("def go(x):\n    return x >= 0.5")


def test_baseline_failure_shows_output(tmp_path):
    (tmp_path / "gate.py").write_text(GATE); (tmp_path / "t.py").write_text("print('BOOM-OUT')\nraise SystemExit(1)\n")
    outer = tmp_path / "outer"; outer.mkdir()
    r = run(["gate.py", "--min-free-gb", "0", "--", sys.executable, "t.py"], tmp_path, outer)
    assert r.returncode != 0 and "fix first" in r.stderr and "BOOM-OUT" in r.stderr
    assert "--sandbox" not in r.stderr


def test_survivor_line_numbers_and_max_cap(tmp_path):
    # line 1 holds a string full of operators (dead span, never mutated); line 3 is the decision
    (tmp_path / "gate.py").write_text('S = "a >= b and c == d"\n\ndef go(x):\n    return x >= 0.5 and x != 0.7\n')
    (tmp_path / "t.py").write_text("import gate\n")     # no assertion: every mutant survives
    outer = tmp_path / "outer"; outer.mkdir()
    r = run(["gate.py", "--min-free-gb", "0", "--max", "2", "--", sys.executable, "t.py"], tmp_path, outer)
    lines = [l for l in r.stdout.splitlines() if l.startswith("SURVIVOR")]
    assert lines and all(l.startswith("SURVIVOR gate.py:4:") for l in lines), r.stdout
    assert len(lines) == 2 and "killed 0 / 2" in r.stdout
