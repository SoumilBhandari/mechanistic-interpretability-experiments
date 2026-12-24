"""private_text.py: main's feed 42 replayed. Fixtures here are exempt by path (scripts/rootcause/tests/)."""
import os, subprocess, sys
TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TOOLS)
import private_text as P


def test_blocks_repo_sha_and_file_warns_dir():
    hits = P.scan("DESIGN.md", [(1, "per the ruling (papers@1a2b3c4d)"), (2, "see papers/PAPER_PLAN.md"),
                                (3, "never open papers/ledger_test")], None)
    assert [(h[0], h[2]) for h in hits] == [("BLOCK", 1), ("BLOCK", 2), ("WARN", 3)]


def test_label_from_private_list_blocks_without_echo(tmp_path):
    lab = tmp_path / "LABELS.txt"; lab.write_text("# private\nSecret Working Title\n")
    hits = P.scan("x.md", [(7, "relaying: the secret working title needs a rung")], P.load_labels(str(lab)))
    assert hits and hits[0][0] == "BLOCK" and "Secret" not in hits[0][3] and "#1" in hits[0][3]


def test_clean_public_text_passes():
    assert P.scan("x.md", [(1, "a private review file says the bar holds"), (2, "Paper C data in data/paper_c/")], None) == []


def test_hook_blocks_added_line_not_legacy(tmp_path):
    import shutil
    r = tmp_path / "repo"; (r / "collusion-neurons" / "scripts").mkdir(parents=True)
    shutil.copytree(TOOLS, r / "collusion-neurons" / "scripts" / "rootcause", ignore=shutil.ignore_patterns("tests", "__pycache__", "*.jsonl"))
    g = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=r, capture_output=True, text=True)
    hook = lambda: subprocess.run(["bash", str(r / "collusion-neurons/scripts/rootcause/precommit.sh")], cwd=r, capture_output=True, text=True,
                                  env={**os.environ, "ROOTCAUSE_PRIVATE_LABELS": str(tmp_path / "none")})
    d = r / "collusion-neurons/DESIGN_X.md"
    d.write_text("legacy: never open papers/ledger_test\n"); g("init", "-q"); g("add", "-A"); g("commit", "-qm", "i", "--no-verify")
    d.write_text(d.read_text() + "new: noted\n"); g("add", str(d))
    assert hook().returncode == 0                                     # legacy rule text does not block
    d.write_text(d.read_text() + "ruling at papers@deadbeef1\n"); g("add", str(d))
    h = hook(); assert h.returncode == 1 and "private reference" in h.stdout, h.stdout


def test_file_mode_skips_binary_and_keeps_scanning(tmp_path):
    b = tmp_path / "a.gz"; b.write_bytes(b"\x1f\x8b\x08\x00binary")
    t = tmp_path / "z.md"; t.write_text("see papers@deadbeef1\n")
    r = subprocess.run([sys.executable, os.path.join(TOOLS, "private_text.py"), str(b), str(t)], capture_output=True, text=True,
                       env={**os.environ, "ROOTCAUSE_PRIVATE_LABELS": str(tmp_path / "none")})
    assert r.returncode == 1 and "papers@deadbeef1" in r.stdout


def test_generic_label_exempt_only_in_append_only_logs(tmp_path):
    lab = tmp_path / "LABELS.txt"; lab.write_text("Paper Q\nSecret Working Title\n")
    L = P.load_labels(str(lab))
    assert P.scan("queue/events.jsonl", [(1, '{"note": "Paper Q stage A"}')], L) == []            # generic: exempt here
    assert P.scan("DESIGN.md", [(1, "Paper Q stage A")], L)                                       # ...but not elsewhere
    assert P.scan("queue/events.jsonl", [(1, '{"t": "Secret Working Title"}')], L)                # titles block everywhere
    assert P.scan("results/manifest.jsonl", [(1, '{"p": "papers/plan.md"}')], L)                  # paths block everywhere


def test_hook_checks_results_only_commits(tmp_path):
    import shutil
    r = tmp_path / "repo"; (r / "collusion-neurons" / "scripts").mkdir(parents=True)
    shutil.copytree(TOOLS, r / "collusion-neurons" / "scripts" / "rootcause", ignore=shutil.ignore_patterns("tests", "__pycache__", "*.jsonl"))
    g = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=r, capture_output=True, text=True)
    g("init", "-q"); (r / "README").write_text("x\n"); g("add", "README"); g("commit", "-qm", "i", "--no-verify")
    f = r / "collusion-neurons/results/out.json"; f.parent.mkdir(parents=True); f.write_text('{"spec": "papers@cafe1234"}\n')
    g("add", str(f))
    h = subprocess.run(["bash", str(r / "collusion-neurons/scripts/rootcause/precommit.sh")], cwd=r, capture_output=True, text=True,
                       env={**os.environ, "ROOTCAUSE_PRIVATE_LABELS": str(tmp_path / "none")})
    assert h.returncode == 1 and "private reference" in h.stdout, h.stdout
