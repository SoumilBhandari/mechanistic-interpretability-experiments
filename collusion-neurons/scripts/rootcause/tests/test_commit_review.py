import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import commit_msg, commit_review as cr


def blocks(subj):
    return [m for lvl, _, m in commit_msg.check(subj, set()) if lvl == "BLOCK"]


def test_bookkeeping_and_dates_blocked():
    for s in ["Daily ledger sync (2026-12-24)", "Update compute ledgers", "Sync status", "Add probe results part 2",
              "Fix runner (2/3)", "Notes for Dec 24", "Record status"]:
        assert blocks(s), s
    for s in ["Add the partner-verdict cue probe and its results", "Fix Mistral tokenizer in the effect map",
              "Add the log parser", "Record the wording lines chosen by blind read"]:
        assert not blocks(s), s


def c(sha, t, files, msg="Add a thing"):
    return {"sha": sha, "t": t, "msg": msg, "files": set(files)}


def test_clusters_need_shared_file_and_window():
    cs = [c("a1", 0, ["x.py"]), c("b2", 600, ["y.py"]), c("c3", 1200, ["x.py", "z.py"]),
          c("d4", 1500, ["z.py"]), c("e5", 100000, ["x.py"])]
    _, cl = cr.review(cs)
    assert cl == [["a1", "c3", "d4"]]


def test_session_inference():
    assert cr.session({"collusion-neurons/scripts/rootcause/swarm.py"}) == "root-cause"
    assert cr.session({"collusion-neurons/results/cloud/LEDGER.md"}) == "main loop"
    assert cr.session({"collusion-neurons/ADVISOR.md"}) == "advisor"
