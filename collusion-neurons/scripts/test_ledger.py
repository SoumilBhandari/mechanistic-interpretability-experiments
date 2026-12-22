#!/usr/bin/env python3
"""Tests of ledger_sync.py and ledger_mac.py in a temp dir: stub sacct output, fake events, fake ssh.
Run: python3 scripts/test_ledger.py"""
import csv, json, os, shutil, subprocess, sys, tempfile

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import ledger_mac, ledger_sync as ls

T = tempfile.mkdtemp(prefix="ledgertest.")
C = os.path.join(T, "results", "cloud")
MD, CSV = os.path.join(C, "LEDGER.md"), os.path.join(C, "ledger_measured.csv")
TRES = "billing=1280,cpu=8,gres/gpu=1,mem=80G,node=1"
L = lambda j, n, part, sec, tres, state, code="0:0", start="2026-12-22T01:00:00": \
    f"{j}|{n}|{part}|{start}|2026-12-22T02:00:00|{sec}|{tres}|{state}|{code}"


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        f.write(text)


def rows():
    return {r["job_id"]: r for r in csv.DictReader(open(CSV))}


try:
    # --- Delta
    head = "# Cloud ledger\n\n| a | b |\n|---|---|\n| hand | row ×  |\n\n- note\n\n"
    tail = "\n## Hand section after\nkeep me  \nno newline at end"
    write(MD, head + ls.HEADING + " (by hand)\n| old | table |\ntrailing note\n" + tail)
    first = "\n".join([
        L(1, "cn-smoke", "a40", 0, "", "CANCELLED by 101285", start="None"),
        L(2, "cn-p1-8b", "a40-int", 3600, TRES, "FAILED", "75:0"),
        L(3, "cns.em_a40.gen|x", "a40-int", 1800, "billing=2000,gres/gpu:a40=2", "RUNNING"),
        L("4_[1-3]", "cns.s1pilot.q", "h200", 0, "", "PENDING"),
        L(5, "cn-pc-design", "a40", 100, TRES, "NODE_FAIL"),
        L(5, "cn-pc-design", "a40", 260, TRES, "COMPLETED", start="2026-12-22T03:00:00")])
    assert ls.sync(T, first)
    r = rows()
    assert sorted(r) == ["1", "2", "3", "4_[1-3]", "5"]
    assert r["2"]["gpu_h"] == "1.000000" and r["2"]["charged"] == "1.280000" and r["2"]["study"] == "P1"
    assert r["3"]["gpus"] == "2" and r["3"]["gpu_h"] == "1.000000" and r["3"]["charged"] == "1.000000"
    assert r["3"]["job_name"] == "cns.em_a40.gen|x" and r["3"]["study"] == "effect map" and r["3"]["final"] == "0"
    assert r["5"]["elapsed_s"] == "360" and r["5"]["attempts"] == "2" and r["5"]["gpu_h"] == "0.100000"
    assert r["5"]["start"] == "2026-12-22T01:00:00" and r["5"]["state"] == "COMPLETED"
    doc = ls.read(MD)
    assert doc.startswith(head + ls.BEGIN) and doc.endswith(ls.END + "\n" + tail), "outside the section changed"
    assert "trailing note" not in doc and "| old | table |" not in doc and "em_a40.gen\\|x" in doc
    assert "**Overall: 5 jobs, 2.100 GPU-h, 2.408 charged.** Not yet final: 2" in doc, doc
    assert "0.265 | 1280 | 0.339" in ls.render(ls.parse(L(7, "cn-x", "a40", 953, TRES, "COMPLETED"))), "rounding, not truncation"
    before = (ls.read(CSV), doc, os.stat(MD).st_mtime_ns, os.stat(CSV).st_mtime_ns)
    assert not ls.sync(T, first), "second run of the same input changed something"
    assert before == (ls.read(CSV), ls.read(MD), os.stat(MD).st_mtime_ns, os.stat(CSV).st_mtime_ns)
    # hand edits outside the markers survive; job 3 becomes final; the array placeholder turns into a task; 2 is purged
    write(MD, "PREPENDED\n" + doc + "\nappended by hand\n")
    later = "\n".join([L(3, "cns.em_a40.gen|x", "a40-int", 3600, "billing=2000,gres/gpu:a40=2", "COMPLETED"),
                       L("4_1", "cns.s1pilot.q", "h200", 36, TRES, "RUNNING"),
                       L(5, "cn-pc-design", "a40", 260, TRES, "COMPLETED")])
    assert ls.sync(T, later)
    r = rows()
    assert sorted(r) == ["1", "2", "3", "4_1", "5"] and r["3"]["final"] == "1" and r["3"]["gpu_h"] == "2.000000"
    assert r["5"]["elapsed_s"] == "360", "a final row must not shrink"
    assert len(ls.read(CSV).splitlines()) == 6, "duplicated rows"
    d2 = ls.read(MD)
    assert d2.startswith("PREPENDED\n" + head + ls.BEGIN) and d2.endswith(tail + "\nappended by hand\n")
    assert d2.count(ls.BEGIN) == 1 and d2.count(ls.HEADING) == 1
    # a broken marker pair is refused
    try:
        ls.splice("x " + ls.BEGIN + " y", "s")
        raise AssertionError("bad markers accepted")
    except ValueError:
        pass
    assert not [f for f in os.listdir(C) if f.startswith(".ledger.tmp.")]

    # --- ssh: down is quiet and changes nothing; the interval holds; an ok call writes
    fake = os.path.join(T, "bin", "ssh")
    write(fake, '#!/bin/bash\necho "$*" >> "$F/args"\n[ -z "${DOWN:-}" ] || { echo "Connection refused" >&2; exit 255; }\ncat "$F/out"\n')
    os.chmod(fake, 0o755)
    write(os.path.join(T, "out"), L(9, "cn-new", "a40", 3600, TRES, "COMPLETED") + "\n")

    def run(*args, **env):
        return subprocess.run([sys.executable, os.path.join(H, "ledger_sync.py"), "--root", T, *args], capture_output=True,
                              text=True, env=dict(os.environ, F=T, PATH=os.path.join(T, "bin") + os.pathsep + os.environ["PATH"], **env))

    calls = lambda: len(ls.read(os.path.join(T, "args")).splitlines())
    before = ls.read(CSV), ls.read(MD)
    p = run(DOWN="1")
    assert (p.returncode, p.stdout, p.stderr) == (0, "", "") and (ls.read(CSV), ls.read(MD)) == before
    p = run("--min-interval", "900")
    assert p.returncode == 0 and calls() == 1, "interval not respected"
    os.utime(os.path.join(C, ".ledger_sync.stamp"), (1, 1))
    p = run("--min-interval", "900")
    assert p.returncode == 0 and "updated" in p.stdout and calls() == 2 and rows()["9"]["study"] == "unmapped", p.stderr
    a = ls.read(os.path.join(T, "args"))
    assert "-o BatchMode=yes" in a and "delta sacct -D -X -n -P -u $USER -S 2026-12-01" in a

    # --- Mac
    ev = [("2026-12-21T09:00:00", "runner_start", None, {}),
          ("2026-12-21T10:00:00", "start", "g1", {}), ("2026-12-21T11:00:00", "finish", "g1", dict(ok=True, seconds=3600.0)),
          ("2026-12-21T11:00:00", "start", "c1", {}), ("2026-12-21T11:30:00", "finish", "c1", dict(ok=False, seconds=1800.0)),
          ("2026-12-21T12:00:00", "start", "g1", {}), ("2026-12-21T12:30:00", "recovered_interrupted", "g1", {}),
          ("2026-12-21T12:30:00", "runner_start", None, {}),
          ("2026-12-22T01:00:00", "start", "nospec", {}), ("2026-12-22T01:10:00", "finish", "nospec", dict(ok=True, seconds=360.0)),
          ("2026-12-22T02:00:00", "start", "r1", {})]
    write(os.path.join(T, "queue", "events.jsonl"),
          "".join(json.dumps(dict(time=t, event=k, **({"job": j} if j else {}), **kw)) + "\n" for t, k, j, kw in ev) + '{"half')
    write(os.path.join(T, "queue", "done", "g1.json"), '{"id": "g1", "gpu": true}')
    write(os.path.join(T, "queue", "failed", "c1-attempt1.json"), '{"id": "c1-attempt1", "gpu": false}')
    write(os.path.join(T, "queue", "running", "r1.json"), '{"id": "r1"}')
    MM, MC = os.path.join(T, "results", "LEDGER_MAC.md"), os.path.join(T, "results", "ledger_mac.csv")
    write(MM, "# Mac\n\nhand table above\n\n" + ledger_mac.BEGIN + "\nold\n" + ledger_mac.END + "\nhand below\n")
    assert ledger_mac.build(T)
    m = list(csv.DictReader(open(MC)))
    assert [(x["job"], x["seconds"], x["ok"], x["gpu"], x["source"]) for x in m] == [
        ("g1", "3600.0", "True", "True", "measured"), ("c1", "1800.0", "False", "False", "measured"),
        ("g1", "1800.0", "False", "True", "upper_bound"), ("nospec", "360.0", "True", "True", "measured"),
        ("r1", "", "", "True", "running")], m
    doc = ls.read(MM)
    assert "| **total** | 4 | 1.600 | 0.500 |" in doc and "counted as GPU (runner default): nospec." in doc, doc
    assert "Unreadable event lines: 1" in doc and "Running now (not counted): r1." in doc
    assert doc.startswith("# Mac\n\nhand table above\n\n") and doc.endswith(ledger_mac.END + "\nhand below\n")
    assert not ledger_mac.build(T), "not idempotent"
    print("ALL PASS")
finally:
    shutil.rmtree(T)
