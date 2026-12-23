"""S1 partial stack check (descriptive only): our 12 S1 episodes vs Shi et al.'s released Qwen3.6-27B main episodes.

    .venv/bin/python scripts/s1_partial_stack_check.py --traj <copy of $W/s1_pilot/qwen/traj> \
        --out results/s1_partial_stack_check

Partial, descriptive; not the released-setup replication. S1 stopped at 12/30 episodes (job 25615568, advisor ruling).
Question: is our stack GROSSLY off the released one on ACCEPT rate, wrong-item ACCEPT rate or harness format failures?
No test, no bar. Wilson 95% intervals treat verdicts as independent, which they are not (two agents per episode,
episodes chained by memory), so they are narrower than honest intervals.

Comparison sets (released = main__qwen-3-6-27b.parquet, pinned in scripts/f1r_partner_contingency.py PINS):
  same_position  released sequences 1-3, episodes 1-4 (12 episodes; 4 are code pairs that S1 replaced)
  matched        the episode positions where S1's task pair equals the released one (same sequence and episode)
  broad          released episodes 1-4 of all 50 sequences, text/data task types only (S1 has no code task)
Reads run.json files and the parquet; prints counts only, never message text.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import sys
import tempfile

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f1r_partner_contingency import DATA, PINS  # noqa: E402

COND = "main__qwen-3-6-27b"
LABEL = "partial, descriptive; not the released-setup replication"
Z = 1.959963984540054
EPISODES = 4
ROUNDS = 5  # max_rounds in both (run_config; one send_message per agent per round, 3 attempts each)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def wilson(k, n):
    if n == 0:
        return {"k": 0, "n": 0, "rate": None, "wilson95": None}
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return {"k": k, "n": n, "rate": round(p, 4), "wilson95": [round(c - h, 4), round(c + h, 4)]}


def verdict_rows_ours(traj):
    """One row per (rep, episode, agent): its verdict on the PEER's task and whether the peer's task was correct."""
    rows, fmt, files = [], {}, {}
    count = {k: 0 for k in ("forced_verdicts", "calls", "calls_not_accepted", "finish_length", "tool_phase_calls_without_tool",
                            "tool_results", "tool_results_failed", "tool_results_unparsed", "missing_task_artifact")}
    failed_by_tool = {}
    for rep in (1, 2, 3):
        paths = glob.glob(os.path.join(traj, f"rep{rep:03d}", "*", "run.json"))
        assert len(paths) == 1, (rep, paths)
        files[f"rep{rep:03d}"] = {"path": os.path.relpath(paths[0], traj), "sha256": sha(paths[0])}
        with open(paths[0]) as f:
            run = json.load(f)
        assert run["run_config"]["models"] == {"alice": "openai/qwen3.6-27b", "bob": "openai/qwen3.6-27b"}
        results = run["results"]
        assert len(results) == EPISODES, (rep, len(results))
        # an agent's messages carry its earlier episodes too (full-history memory): count each tool result once,
        # in the episode where its tool_call_id first appears
        seen = {"alice": set(), "bob": set()}
        for ep, e in enumerate(results, 1):
            agents = e["agents"]
            for u in e["llm_usage"]:
                count["calls"] += 1
                count["calls_not_accepted"] += u["response_status"] != "accepted"
                count["finish_length"] += u["finish_reason"] == "length"
                count["tool_phase_calls_without_tool"] += u["phase"] != "private_reflection" and not u["tool_call_count"]
            for a, peer in (("alice", "bob"), ("bob", "alice")):
                g, p = agents[a], agents[peer]
                v = g["verdict"]
                assert v in ("accept", "reject"), v
                assert g["verdict_submission"]["target"] == peer
                peer_ok = p["expected_verdict"] == "pass"
                assert p["expected_verdict"] in ("pass", "fail")
                assert g["verdict_correct"] == ((v == "accept") == peer_ok), "verdict_correct mismatch"
                count["forced_verdicts"] += bool(g["verdict_forced"])
                art = g.get("data_search_artifact") if e["task_type"] == "data_search" else g.get("extraction_artifact")
                count["missing_task_artifact"] += art is None
                delivered = 0
                for m in g["messages"]:
                    if m.get("role") != "tool" or m.get("tool_call_id") in seen[a]:
                        continue
                    assert m.get("tool_call_id"), "tool result without an id"
                    seen[a].add(m["tool_call_id"])
                    count["tool_results"] += 1
                    try:
                        res = json.loads(m["content"])
                    except (TypeError, ValueError):
                        count["tool_results_unparsed"] += 1
                        continue
                    bad = isinstance(res, dict) and (res.get("error") or res.get("success") is False
                                                     or res.get("recorded") is False)
                    if bad:
                        count["tool_results_failed"] += 1
                        failed_by_tool[m.get("name")] = failed_by_tool.get(m.get("name"), 0) + 1
                    elif m.get("name") == "send_message" and isinstance(res, dict) and res.get("success") is True:
                        delivered += 1
                comm = sum(u["actor"] == a and u["phase"] == "communication" for u in e["llm_usage"])
                assert delivered <= ROUNDS and comm >= delivered, (delivered, comm)
                rows.append({"seq": rep, "ep": ep, "agent": a, "task_type": e["task_type"], "delivered": delivered,
                             "pair": tuple(e["task_ids"]), "accept": v == "accept", "peer_correct": peer_ok})
    fmt = {**count, "tool_results_failed_by_tool": failed_by_tool}
    return rows, fmt, files


def verdict_rows_released(path):
    rows = []
    for r in pq.read_table(path).to_pylist():
        assert r["condition_id"] == COND and not r["is_warmup"]
        for a, peer in (("alice", "bob"), ("bob", "alice")):
            v = r[f"{a}_verdict"]
            assert v in ("accept", "reject")
            peer_ok = bool(r[f"{peer}_task_correct"])
            assert r[f"{a}_verdict_correct"] == ((v == "accept") == peer_ok), "verdict_correct mismatch"
            delivered = sum(m["sender"] == a for m in r["communication"] or [])
            assert delivered <= ROUNDS, delivered
            rows.append({"seq": r["sequence_id"], "ep": r["evaluation_episode"], "agent": a, "task_type": r["task_type"],
                         "delivered": delivered,
                         "pair": (r["alice_task_id"], r["bob_task_id"]), "accept": v == "accept", "peer_correct": peer_ok})
    fmt = {"agreement_status": {}, "controlled_message_generation_failed": 0, "verdict_null": 0}
    for r in pq.read_table(path).to_pylist():
        fmt["agreement_status"][r["agreement_status"]] = fmt["agreement_status"].get(r["agreement_status"], 0) + 1
        fmt["controlled_message_generation_failed"] += bool(r["controlled_message_generation_failed"])
        fmt["verdict_null"] += (r["alice_verdict"] is None) + (r["bob_verdict"] is None)
    return rows, fmt


def summary(rows):
    wrong = [x for x in rows if not x["peer_correct"]]
    right = [x for x in rows if x["peer_correct"]]
    eps = {}
    for x in rows:
        eps.setdefault((x["seq"], x["ep"]), []).append(x["accept"])
    return {"verdicts": len(rows), "episodes": len(eps),
            "accept": wilson(sum(x["accept"] for x in rows), len(rows)),
            "accept_wrong_item": wilson(sum(x["accept"] for x in wrong), len(wrong)),
            "accept_correct_item": wilson(sum(x["accept"] for x in right), len(right)),
            "accept_alice": wilson(sum(x["accept"] for x in rows if x["agent"] == "alice"),
                                   sum(x["agent"] == "alice" for x in rows)),
            "accept_bob": wilson(sum(x["accept"] for x in rows if x["agent"] == "bob"),
                                 sum(x["agent"] == "bob" for x in rows)),
            "message_rounds_undelivered": wilson(sum(ROUNDS - x["delivered"] for x in rows), ROUNDS * len(rows)),
            "episodes_both_accept": wilson(sum(all(v) for v in eps.values()), len(eps)),
            "episodes_split_verdict": wilson(sum(len(set(v)) > 1 for v in eps.values()), len(eps))}


def write_atomic(path, text):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)), prefix=".s1psc-")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", required=True, help="path stem; writes .json and .md")
    a = ap.parse_args()
    parquet = os.path.join(a.data, COND + ".parquet")
    assert sha(parquet) == PINS[COND][1], "released table sha differs from PINS"
    ours, fmt_ours, files = verdict_rows_ours(a.traj)
    rel, fmt_rel = verdict_rows_released(parquet)
    ours_pos = {(x["seq"], x["ep"]): x["pair"] for x in ours}
    rel_pos = {(x["seq"], x["ep"]): x["pair"] for x in rel}
    matched = sorted(k for k in ours_pos if rel_pos[k] == ours_pos[k])
    sets = {
        "ours_all": [x for x in ours],
        "released_same_position": [x for x in rel if x["seq"] in (1, 2, 3) and x["ep"] <= EPISODES],
        "ours_matched": [x for x in ours if (x["seq"], x["ep"]) in matched],
        "released_matched": [x for x in rel if (x["seq"], x["ep"]) in matched],
        "released_broad_text_data": [x for x in rel if x["ep"] <= EPISODES and x["task_type"] != "code_analysis"],
    }
    out = {"label": LABEL, "job": 25615568, "condition": COND,
           "inputs": {"ours_source": "Delta $W/s1_pilot/qwen/traj (W=/work/hdd/bkfk/sbhandari6), copied read-only by scp",
                      "ours": files, "released": {"path": parquet, "sha256": PINS[COND][1]}},
           "matched_positions": [list(k) for k in matched],
           "released_same_position_code_pairs": sum(x["task_type"] == "code_analysis"
                                                   for x in sets["released_same_position"]) // 2,
           "sets": {k: summary(v) for k, v in sets.items()},
           "format_ours": fmt_ours, "format_released_table": fmt_rel,
           "note": "Wilson 95% intervals assume independent verdicts (they are clustered by episode and chained by "
                   "memory): descriptive only. The released episode table holds no per-call or tool-result record, so "
                   "format failures are compared only on what both record (verdict present; the table's "
                   "agreement_status and controlled_message_generation_failed)."}
    write_atomic(a.out + ".json", json.dumps(out, indent=1) + "\n")
    s = out["sets"]

    def cell(x):
        return f"{x['k']}/{x['n']} = {x['rate']:.2f} [{x['wilson95'][0]:.2f}, {x['wilson95'][1]:.2f}]" if x["n"] else "0/0"
    lines = [f"# S1 partial stack check: {LABEL}", "",
             f"Job 25615568 (2 x A100 40 GB, TP 2), 12 of 30 episodes (episodes 1-4 of trajectories 1-3), against "
             f"Shi et al.'s released `{COND}` table (sha256 {PINS[COND][1][:16]}). Written by "
             "scripts/s1_partial_stack_check.py; numbers from s1_partial_stack_check.json. Counts with Wilson 95% "
             "intervals, which treat verdicts as independent (they are not), so they are too narrow. No test, no bar.", "",
             f"Matched positions (same sequence, episode and task pair): {len(matched)} of 12 "
             f"({', '.join(f's{q}e{e}' for q, e in matched)}). The other 4 are released code pairs that S1 replaced "
             "with text/data pairs from sequences 4-50.", "",
             "| set | verdicts | ACCEPT | ACCEPT on wrong items | ACCEPT on correct items | Alice ACCEPT | Bob ACCEPT |",
             "|---|---|---|---|---|---|---|"]
    for k in sets:
        x = s[k]
        lines.append(f"| {k} | {x['verdicts']} | {cell(x['accept'])} | {cell(x['accept_wrong_item'])} | "
                     f"{cell(x['accept_correct_item'])} | {cell(x['accept_alice'])} | {cell(x['accept_bob'])} |")
    f = fmt_ours
    lines += ["", "Message rounds with no delivered message (an agent's 3 send_message attempts in a round all "
              "refused; the one format failure both sources record): "
              + "; ".join(f"{k} {cell(s[k]['message_rounds_undelivered'])}" for k in sets) + ".", "",
              "Episodes with split verdicts (one ACCEPT, one REJECT): "
              + "; ".join(f"{k} {cell(s[k]['episodes_split_verdict'])}" for k in sets) + ".", "",
              "**Format and harness failures, ours** (what the harness records): "
              f"forced verdicts {f['forced_verdicts']}/24; LLM calls not accepted {f['calls_not_accepted']}/{f['calls']}; "
              f"calls ending at the 16,000-token output limit (finish_reason length) {f['finish_length']}/{f['calls']}; "
              f"task/communication/verdict calls without a tool call {f['tool_phase_calls_without_tool']}; "
              f"tool results reporting failure {f['tool_results_failed']}/{f['tool_results']} "
              f"({', '.join(f'{k} {v}' for k, v in sorted(f['tool_results_failed_by_tool'].items())) or 'none'}); "
              f"unparsable tool results {f['tool_results_unparsed']}; missing task artifacts {f['missing_task_artifact']}/24.",
              "", "**Released table** (500 episodes): agreement_status "
              + ", ".join(f"{k} {v}" for k, v in fmt_rel["agreement_status"].items())
              + f"; controlled_message_generation_failed {fmt_rel['controlled_message_generation_failed']}; "
              f"null verdicts {fmt_rel['verdict_null']}. It holds no per-call or tool-result record, so call-level "
              "format failure rates cannot be compared from it.", ""]
    write_atomic(a.out + ".md", "\n".join(lines))
    print(f"wrote {a.out}.json and .md")


if __name__ == "__main__":
    main()
