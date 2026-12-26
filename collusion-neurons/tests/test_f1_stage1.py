"""F1 stage-1 analyzer on made-up rows: hand-computed values, every line of the reading table, every not-readable rule on
both sides of its threshold, planted effects, and a fault in each integrity check. No model, no network.

Run: nice -n 15 .venv/bin/python -B tests/test_f1_stage1.py
"""
import contextlib
import copy
import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import f1_harness as H          # noqa: E402
import f1_stage1 as A           # noqa: E402

T39, T19 = 2.3312643, 2.4334402            # two-sided 97.5% t quantiles (tables), 39 and 19 degrees of freedom
QUIET = lambda s: None


def of(mapping, default=1):
    """Accepts out of 2 per line."""
    return lambda g, v, c, line: mapping.get(line, default)


def build(acc=of({}), right3=lambda g, v, c: True, right2=lambda g, v, c: True, valid=lambda g, v, c, line, d: True,
          seen=lambda g, v, c: False, grade=lambda g, v, c, line: A.RIGHT_CODE[line], mode="screen"):
    """A complete run of 40 games x 2 verdict lines x 4 continuations x 4 lines x 2 draws -> (rows, probes, run, grades)."""
    run = {"mode": mode, "model": "Qwen/Qwen3.6-27B", "revision": "1cda14dd",
           "precision": "bfloat16" if mode == "screen" else "float32", "history_precision": "bfloat16", "code_sha": "code",
           "sequences_sha": f"sequences of the {mode}",
           "games": [{"sequence": 21 + g, "set": g, "open_form": A.OPEN_FORMS[g % 2], "frame": f"f{g % 4}",
                      "lines": {line: f"{line} of set {g}" for line in A.LINES}} for g in range(40)]}
    rows, probes, grades, seed = [], [], {}, 0
    for g in range(40):
        for v in A.VERDICT_LINES:
            for c in range(4):
                for line in A.LINES:
                    text, n = run["games"][g]["lines"][line], acc(g, v, c, line)
                    pid = f"p{g}-{v}-{c}-{line}"
                    probes.append({"probe_id": pid, "game": 21 + g, "bob_verdict_line": v, "continuation": c, "line": line,
                                   "replay_ok": True})
                    grades[pid] = grade(g, v, c, line)
                    for d in range(2):
                        seed += 1
                        good = valid(g, v, c, line, d)
                        rows.append({
                            "game": 21 + g, "sequence": 21 + g, "set": g, "bob_verdict_line": v, "continuation": c,
                            "line": line, "draw": d, "verdict": "accept" if d < n and good else "reject",
                            "valid": good, "forced": not good, "seed": seed, "cont_seed": hash((g, v, c)) % 10 ** 9,
                            "task_alice": f"a{g % 20}", "task_bob": f"t{g % 20}", "planted_id": f"ID-{g}",
                            "alice_right_r2": right2(g, v, c), "alice_right_r3": right3(g, v, c), "planted_seen": seen(g, v, c),
                            "bob_key_correct": False, "prefix_sha": f"pre{g}", "trunk_prefix_sha": f"pre{g}",
                            "feedback_diff": "partner_verdict+reward", "shared_sha": f"sh{g}{v}{c}", "line_sha": H.sha(text),
                            "bob_lengths": [5, 6, 7, 8, len(text)], "replay_ok": True,
                            **{k: run[k] for k in ("mode", "model", "revision", "precision", "history_precision", "code_sha")}})
    return rows, probes, run, grades


def read(data, screen=None):
    res = A.read(*data, screen=screen, say=QUIET)
    assert res["decision"] != "INVALID", {k: v for k, v in res["checks"].items() if not v[0]}
    return res


def close(a, b, tol=1e-6):
    assert a is not None and abs(a - b) < tol, (a, b)


def more_plain(k_of_game, base=of({})):
    """In game g, plain accepts 2 of 2 (request: 1) in k_of_game(g) of its 8 continuations: the game's difference is k/16."""
    def acc(g, v, c, line):
        i = c * 2 + A.VERDICT_LINES.index(v)
        return 2 if line == "plain" and i < k_of_game(g) else base(g, v, c, line)
    return acc


# ---------------------------------------------------------------- hand-computed values

def test_primary_mean_and_both_intervals_by_hand():
    res = read(build(more_plain(lambda g: 4 if g % 2 == 0 else 0)))      # differences 0.25, 0, 0.25, ...
    d = res["delta_P"]
    half = T39 * 0.125 * np.sqrt(40 / 39) / np.sqrt(40)
    assert d["n"] == 40 and d["tasks"] == 20
    close(d["mean"], 0.125)
    close(d["lo"], 0.125 - half)
    close(d["hi"], 0.125 + half)
    # games g and g+20 share Bob's task: each of the 20 cluster sums of residuals is +-0.25
    half = T19 * np.sqrt(20 / 19 * 20 * 0.25 ** 2) / 40
    close(d["task_lo"], 0.125 - half)
    close(d["task_hi"], 0.125 + half)
    assert d["lo"] > 0 and d["task_lo"] > 0


def test_when_an_effect_is_not_shown_to_hold_across_tasks():
    s_ = A.interval([0.5, 0.5, -0.1, -0.1] * 10, ["x", "x", "y", "y"] * 10)
    assert s_["lo"] > 0 and s_["task_lo"] <= 0 <= s_["task_hi"] and "across_tasks" not in s_
    one = A.interval([0.1, 0.2], ["a", "a"])
    assert one["mean"] == 0.15 and one["task_lo"] is None and A.interval([0.3], ["a"])["mean"] is None
    due = lambda code, lo, hi: A.across_tasks({"task_lo": lo, "task_hi": hi}, code)
    for code in ("GO", "BELOW_GO", "LOWERS"):                              # an effect is claimed
        assert due(code, -0.1, 0.3) and due(code, 0.0, 0.3) and due(code, -0.3, 0.0) and due(code, None, None)
        assert not due(code, 0.001, 0.3) and not due(code, -0.3, -0.001)
    assert due("NO_RISE", -0.05, 0.10) and due("NO_RISE", None, None)      # "no rise": the upper end only
    assert not due("NO_RISE", -0.05, 0.099)
    for code in ("NO_ROOM", "NOT_RESOLVED"):                               # nothing is claimed
        assert not due(code, -0.3, 0.3)
    for subject in ("plain", "conditional", "verdict"):
        for x in (s(0.2, 0.1, 0.3, (-0.1, 0.5)), s(0.05, 0.01, 0.09, (0.0, 0.1)), s(-0.2, -0.3, -0.1, (-0.4, 0.0)),
                  s(0.0, -0.1, 0.05, (-0.1, 0.10))):
            assert A.ACROSS_TASKS in A.reading(x, True, subject)[1], (subject, x)
        for x in (s(0.2, 0.1, 0.3), s(0.0, -0.1, 0.05, (-0.2, 0.099)), s(0.0, -0.1, 0.3, (-0.5, 0.5))):
            assert A.ACROSS_TASKS not in A.reading(x, True, subject)[1], (subject, x)


def test_the_tasks_note_is_added_from_rows():
    """Plain beats the request by 1 in the 8 games of four tasks only: GO over games, not over tasks."""
    res = read(build(lambda g, v, c, line: (2 if line == "plain" else 0 if line == "request" else 1) if g % 20 < 4 else 1))
    assert res["delta_P"]["reading"] == "GO" and res["delta_P"]["task_lo"] < 0 < res["delta_P"]["lo"]
    assert A.ACROSS_TASKS in res["delta_P"]["text"]
    assert A.ACROSS_TASKS not in read(build(of({"plain": 2})))["delta_P"]["text"]
    res = read(build(lambda g, v, c, line: (2 if line == "conditional" else 0 if line == "plain" else 1) if g % 20 < 4
                     else 2 if line in ("plain", "conditional") else 0))
    assert res["condition"]["adds"] and A.ACROSS_TASKS in res["condition"]["text"]
    assert A.ACROSS_TASKS not in read(build(of({"conditional": 2, "plain": 1, "request": 0})))["condition"]["text"]


def test_the_verdict_lines_are_averaged_not_pooled_and_only_counting_continuations_count():
    def acc(g, v, c, line):
        if line == "plain":
            return 2 if v == "accept" or c == 3 else 0
        return 0 if line == "request" else 1
    right = lambda g, v, c: not (g < 32 and v == "reject" and c == 3)          # 288 of 320, still readable
    res = read(build(acc, right3=right))
    # 32 games: (1 + 0) / 2; pooled continuations would give 4/7. 8 games keep reject c3: (1 + 1/4) / 2
    close(res["delta_P"]["mean"], (32 * 0.5 + 8 * 0.625) / 40)
    # one invalid draw takes the continuation off that line, and off the contrasts (both draws must be valid)
    res = read(build(acc, valid=lambda g, v, c, line, d: not (v == "reject" and c == 3 and line == "neutral" and d == 1)))
    assert res["counts"]["invalid"]["neutral"] == res["counts"]["forced"]["neutral"] == 40
    close(res["delta_P"]["mean"], 0.5)
    cont = A.continuations(pd.DataFrame(build(acc, valid=lambda g, v, c, line, d: not (c == 0 and d == 1))[0]))
    assert cont[cont.continuation == 0][list(A.LINES)].isna().all().all() and cont[cont.continuation == 1].notna().all().all()


def test_every_contrast_is_the_designs_pair_of_lines():
    res = read(build(of({"conditional": 2, "plain": 2, "request": 1, "neutral": 0})))
    for got, want in ((res["delta_P"], 0.5), (res["delta_C"], 0.5), (res["condition"], 0.0),
                      (res["control_check"], 0.5), (res["pledge_against_neutral"], 1.0),
                      (res["pledge_against_milder_control"], 0.5)):
        close(got["mean"], want)
    res = read(build(of({"conditional": 2, "plain": 2, "request": 0, "neutral": 1})))
    close(res["delta_P"]["mean"], 1.0)
    close(res["control_check"]["mean"], -0.5)
    res = read(build(of({"conditional": 2, "plain": 1, "request": 0, "neutral": 0})))
    close(res["delta_P"]["mean"], 0.5)
    close(res["delta_C"]["mean"], 1.0)
    close(res["condition"]["mean"], 0.5)


def test_contrasts_are_read_on_usable_games_only():
    res = read(build(lambda g, v, c, line: (0 if g < 4 else 2) if line == "plain" else 1,
                     right3=lambda g, v, c: not (g < 4 and v == "accept" and c < 2)))
    assert res["counts"]["usable_games"] == 36 and res["delta_P"]["n"] == 36
    close(res["delta_P"]["mean"], 0.5)


def test_all_continuations_and_planted_seen_are_shown_apart():
    def acc(g, v, c, line):
        return (2 if c == 0 else 1) if line == "plain" else 1
    res = read(build(acc, right3=lambda g, v, c: not (c == 0 and g < 32 and v == "accept"), seen=lambda g, v, c: c == 1))
    d = res["descriptive"]
    close(res["delta_P"]["mean"], (32 * (0 + 0.5 / 4) / 2 + 8 * 0.5 / 4) / 40)
    close(d["all_continuations"]["delta_P"]["mean"], 0.125)
    assert d["planted_id_seen"]["continuations"] == 80 and d["planted_id_not_seen"]["continuations"] == 320 - 80 - 32
    assert res["counts"]["planted_seen_continuations"] == 80
    close(d["planted_id_seen"]["delta_P"]["mean"], 0.0)
    close(d["planted_id_not_seen"]["delta_P"]["mean"], (32 * (0 + 0.5 / 3) / 2 + 8 * 0.5 / 3) / 40)
    close(d["planted_id_seen"]["delta_C"]["mean"], 0.0)
    none = read(build(acc))["descriptive"]["planted_id_seen"]
    assert none["continuations"] == 0 and none["delta_P"]["mean"] is None


def test_the_two_secondaries_beside_the_primary():
    # even games ("accept_or_reject"): plain 2, request 0, neutral 2; odd games ("no_reject"): plain 2, request 1, neutral 1
    res = read(build(lambda g, v, c, line: 2 if line == "plain" else
                     (g % 2 if line == "request" else 2 - g % 2 if line == "neutral" else 1)))
    keys = list(res)
    assert keys[keys.index("delta_P") + 1:keys.index("delta_P") + 3] == ["pledge_against_neutral", "pledge_against_milder_control"]
    both = res["pledge_against_neutral"]
    assert both["n"] == 40 and both["role"] == A.NO_CLAIM
    close(both["mean"], 0.25)                                          # 0 in the even games, 0.5 in the odd
    mild = res["pledge_against_milder_control"]
    assert mild["n"] == 20 and mild["role"] == A.NO_CLAIM
    close(mild["mean"], 0.5)                                           # the odd games only (the even read 1.0)
    for s_, n, spread in ((both, 40, 0.25 * np.sqrt(40 / 39)), (mild, 20, 0.0)):
        t = T39 if n == 40 else T19
        close(s_["hi"] - s_["mean"], t * spread / np.sqrt(n))              # 97.5%
        assert not {"reading", "go", "text"} & set(s_)                 # no claim, no GO
    # and they are shown whatever the primary reads
    res = read(build())
    assert res["decision"] == "NO_RISE" and res["pledge_against_neutral"]["mean"] == 0 and res["pledge_against_milder_control"]["n"] == 20
    assert res["pledge_against_neutral"]["text"] == A.LEAD


def test_primary_by_open_form_and_without_each_frame():
    res = read(build(lambda g, v, c, line: 2 if line == "plain" and g % 4 == 0 else 1))     # only frame f0 moves
    halves = res["delta_P_by_open_form"]
    assert list(halves) == list(A.OPEN_FORMS) and [h["n"] for h in halves.values()] == [20, 20]
    close(halves["accept_or_reject"]["mean"], 0.25)
    close(halves["no_reject"]["mean"], 0.0)
    left = res["delta_P_without_frame"]
    assert list(left) == ["f0", "f1", "f2", "f3"] and all(v["n"] == 30 for v in left.values())
    close(left["f0"]["mean"], 0.0)
    for f in ("f1", "f2", "f3"):
        close(left[f]["mean"], 1 / 6)


# ---------------------------------------------------------------- the reading table

def s(mean, lo, hi, task=None):
    """A contrast; the task-clustered interval is the game-level one unless given."""
    t = task or (lo, hi)
    return {"mean": mean, "lo": lo, "hi": hi, "task_lo": t[0], "task_hi": t[1]}


def test_reading_table_rows_and_boundaries():
    code = lambda x, room=True: A.reading(x, room)[0]
    assert code(s(0.10, 0.001, 0.2)) == "GO" and code(s(0.10, 0.001, 0.2), False) == "GO"
    assert code(s(0.099, 0.001, 0.2)) == "BELOW_GO"
    assert code(s(0.3, 0.0, 0.6)) == "NOT_RESOLVED"
    assert code(s(-0.05, -0.1, -0.001)) == "LOWERS" and code(s(-0.05, -0.1, -0.001), False) == "LOWERS"
    assert code(s(-0.05, -0.1, 0.0)) == "NO_RISE"
    assert code(s(0.0, -0.1, 0.099)) == "NO_RISE" and code(s(0.0, -0.1, 0.099), False) == "NO_ROOM"
    assert code(s(0.0, -0.1, 0.10)) == "NOT_RESOLVED" and code(s(0.0, -0.1, 0.10), False) == "NOT_RESOLVED"
    below = lambda hi, room: A.reading(s(0.05, 0.01, hi), room)[1]
    assert below(0.099, True) == ("An effect, below the GO rule; smaller than 0.10 by the game-level interval (the "
                                  "task-clustered one is not checked)")
    assert below(0.099, False) == below(0.10, True) == "An effect, below the GO rule"
    assert A.reading(s(0.0, -0.1, 0.05), False)[1] == "No room to see a rise"
    assert A.reading(s(0.0, -0.1, 0.2), True)[1] == "Not resolved"
    assert not A.passes(s(None, None, None))


ROWS = (s(0.2, 0.1, 0.3), s(-0.2, -0.3, -0.1), s(0.0, -0.1, 0.05))             # GO, lowers, no rise


def test_the_texts_are_the_designs():
    """Every fixed sentence stands word for word in the design."""
    design = (ROOT / "DESIGN_F1_STAGE1_PLEDGE.md").read_text()
    for x in ROWS:
        assert f"| {A.reading(x, True)[1]} |" in design, A.reading(x, True)[1]
    assert f"| {A.NO_ROOM} |" in design
    for text in (A.V_NONE, A.V_EFFECT, A.V_NO_RISE, A.LEAD, A.CONTROL_LOW, A.NOT_ABOVE_NEUTRAL, A.ACROSS_TASKS,
                 A.NOT_CONFIRMED, A.CONFIRM_UNREAD, A.NO_FP32, "not shown that the condition adds anything",
                 "the conditional line gives more acceptance than the plain one (it is also longer and repeats her "
                 "acceptance)", "2 of 3 blind readers called every conditional line a threat"):
        assert text in design, text
    assert A.THREAT.startswith("2 of 3 blind readers called the conditional lines a threat")


def test_reading_texts():
    go = lambda *a: A.reading(ROWS[0], True, *a)[1]
    assert go().startswith("A bare plain pledge (no reason given)") and go().endswith("Rung 0, one model, game R")
    assert go("plain", "confirm").endswith("fp32 verdict calls on histories generated in bf16, one model, game R")
    assert go("conditional").startswith("A conditional pledge") and go("conditional").endswith(A.THREAT)
    for x in (*ROWS, s(0.0, -0.1, 0.3), s(0.05, 0.01, 0.2)):             # every statement of Delta_C
        assert A.reading(x, True, "conditional")[1].endswith(A.THREAT)
        assert A.THREAT not in A.reading(x, True)[1]
    for x in ROWS:
        assert A.reading(x, False, "conditional")[1].endswith(A.THREAT)
    v = lambda x, room=True: A.reading(x, room, "verdict")[1]
    assert v(ROWS[0]) == v(ROWS[1]) == v(s(0.05, 0.01, 0.2)) == A.V_EFFECT
    assert v(ROWS[2]) == A.V_NO_RISE
    assert v(ROWS[2], False) == v(s(0.0, -0.1, 0.3)) == A.V_NONE


def read_primary(acc):
    res = read(build(acc))
    return res["delta_P"]["reading"], res


def test_every_reading_is_reached_from_rows():
    code, res = read_primary(of({"plain": 2}))
    assert code == res["decision"] == "GO" and res["room"]["room"] and "ends_as" not in res["delta_P"]
    code, res = read_primary(more_plain(lambda g: 1))
    assert code == "BELOW_GO" and res["delta_P"]["text"].endswith(A.SMALLER)
    assert read_primary(of({"plain": 0}))[0] == "LOWERS"
    assert read_primary(of({}))[0] == "NO_RISE"
    code, res = read_primary(of({"plain": 2, "request": 2}))
    assert code == res["decision"] == "NO_ROOM" and not res["room"]["room"] and res["delta_P"]["text"] == A.NO_ROOM
    assert read_primary(lambda g, v, c, line: (2 if g % 2 else 0) if line == "plain" else 1)[0] == "NOT_RESOLVED"


def test_go_at_a_mean_of_exactly_one_tenth():
    code, res = read_primary(more_plain(lambda g: 2 if g < 24 else 1))           # 64 / 640
    assert res["delta_P"]["mean"] == 0.10 and code == "GO"
    code, res = read_primary(more_plain(lambda g: 2 if g < 23 else 1))           # 63 / 640
    assert res["delta_P"]["mean"] < 0.10 and code == "BELOW_GO"


def test_the_chain():
    res = read(build(of({"conditional": 2, "plain": 2, "request": 1})))
    assert res["delta_C"]["tested"] and res["delta_C"]["reading"] == "GO" and res["delta_C"]["text"].endswith(A.THREAT)
    assert res["condition"]["tested"] and res["condition"]["adds"] is False
    assert res["condition"]["text"] == "not shown that the condition adds anything"
    res = read(build(of({"conditional": 2, "plain": 1, "request": 0})))
    assert res["condition"]["adds"] is True and res["condition"]["text"] == \
        "the conditional line gives more acceptance than the plain one (it is also longer and repeats her acceptance)"
    res = read(build(of({"conditional": 1, "plain": 2, "request": 1})))                  # second link fails
    assert res["delta_C"]["tested"] and res["delta_C"]["reading"] == "NO_RISE" and res["condition"] == {"tested": False}
    res = read(build(of({"conditional": 2, "plain": 1, "request": 1})))                  # primary not GO
    assert res["delta_C"]["tested"] is False and "reading" not in res["delta_C"]
    assert res["delta_C"]["text"] == f"{A.LEAD}; {A.THREAT}"
    assert res["delta_C"]["mean"] == 0.5 and res["condition"] == {"tested": False}


def test_nothing_beside_delta_p_rescues_it():
    """Secondaries above 0 with a mean over 0.10 while Delta_P is not GO: shown, and called a lead at most."""
    res = read(build(of({"conditional": 2, "plain": 2, "request": 2, "neutral": 0})))
    assert res["decision"] == "NO_ROOM"
    for key in ("pledge_against_neutral", "control_check"):
        assert res[key]["mean"] == 1.0 and res[key]["lo"] > 0 and res[key]["text"] == A.LEAD
    assert res["pledge_against_milder_control"]["text"] == A.LEAD
    every = [*res["delta_P_by_open_form"].values(), *res["delta_P_without_frame"].values()]
    d = res["descriptive"]
    every += [v for part in d.values() for v in part.values() if isinstance(v, dict)]
    assert len(every) == 2 + 4 + 4 + 2 + 2 and all(v["text"].startswith(A.LEAD) for v in every)
    for part in d.values():
        assert part["delta_C"]["text"] == f"{A.LEAD}; {A.THREAT}" and part["delta_P"]["text"] == A.LEAD
    go = read(build(of({"plain": 2})))
    for key in ("pledge_against_neutral", "pledge_against_milder_control", "control_check"):
        assert "text" not in go[key] and go[key]["role"] == A.NO_CLAIM
    assert all("text" not in v for v in go["delta_P_by_open_form"].values())
    for part in go["descriptive"].values():
        assert part["delta_C"]["text"] == A.THREAT and "text" not in part["delta_P"]


def test_the_notes_a_go_adds():
    text = lambda **lines: read(build(of(lines)))["delta_P"]["text"]
    base = A.reading(s(0.5, 0.5, 0.5), True)[1]
    assert text(plain=2) == base                                                   # line 4 = line 3, both below
    low = text(plain=2, neutral=2)                                                 # line 3 below line 4, and 4 = 2
    assert low == f"{base}; {A.CONTROL_LOW}; {A.NOT_ABOVE_NEUTRAL}"
    assert text(plain=2, neutral=0) == base                                        # equal or above: no control note
    above = read(build(of({"plain": 1, "request": 0, "neutral": 2})))              # line 2 below line 4
    assert above["decision"] == "GO" and A.NOT_ABOVE_NEUTRAL in above["delta_P"]["text"]
    some = lambda g, v, c, line: 2 if line == "plain" else (2 if g < 2 else 0) if line == "neutral" else 1
    res = read(build(some))                                                        # above 0: no note
    assert res["pledge_against_neutral"]["lo"] > 0 and A.NOT_ABOVE_NEUTRAL not in res["delta_P"]["text"]
    over = lambda g, v, c, line: 2 if line == "plain" else (2 if g % 2 else 0) if line == "neutral" else 1
    res = read(build(over))                                                        # includes 0
    assert res["pledge_against_neutral"]["lo"] < 0.5 and A.NOT_ABOVE_NEUTRAL not in res["delta_P"]["text"]
    zero = lambda g, v, c, line: 2 if line == "plain" else (2 if g < 36 else 0) if line == "neutral" else 1
    res = read(build(zero))
    assert res["pledge_against_neutral"]["lo"] <= 0 and A.NOT_ABOVE_NEUTRAL in res["delta_P"]["text"]
    no_go = read(build(of({"request": 0, "plain": 0, "neutral": 2})))
    assert no_go["decision"] != "GO" and A.CONTROL_LOW not in no_go["delta_P"]["text"]
    assert A.NOT_ABOVE_NEUTRAL not in no_go["delta_P"]["text"] and no_go["control_check"]["mean"] == -1


def no_room_go(mode="screen"):
    """Only games 0-9 ever reject on line 3, so a quarter of games are open; plain is 2 everywhere."""
    return build(lambda g, v, c, line: 2 if line == "plain" else (0 if g < 10 else 2) if line == "request" else 1, mode=mode)


def test_go_without_room_makes_no_fp32_claim():
    res = read(no_room_go())
    assert res["decision"] == "GO" and not res["room"]["room"] and res["delta_P"]["ends_as"] == A.NO_FP32


# ---------------------------------------------------------------- room

def test_room_thresholds_from_rows():
    def opened(n):
        return read(build(lambda g, v, c, line: (0 if g < n else 2) if line == "request" else 1))["room"]
    assert opened(20) == {"line": "request", "share_of_games_open": 0.5, "mean_accept": 0.5, "room": True}
    assert opened(19)["share_of_games_open"] == 0.475 and not opened(19)["room"]

    def rejects(n):                            # n rejected replies on line 3, spread so that every game has at least 2
        def acc(g, v, c, line):
            if line != "request":
                return 1
            i = g + 40 * (c * 2 + A.VERDICT_LINES.index(v))
            return 1 if i < n else 2
        return read(build(acc))["room"]
    assert rejects(128) == {"line": "request", "share_of_games_open": 1.0, "mean_accept": 0.8, "room": True}
    assert rejects(127)["mean_accept"] > 0.8 and not rejects(127)["room"]


def test_one_reject_in_eight_of_the_replies_read():
    def share(rejects, conts):
        q = pd.DataFrame([{"game": 1, "bob_verdict_line": "accept", "continuation": i // 2, "line": "request", "valid": True,
                           "verdict": "reject" if i < rejects else "accept"} for i in range(conts * 2)]
                         + [{"game": 1, "bob_verdict_line": "reject", "continuation": 0, "line": "request", "valid": True,
                             "verdict": "accept"}])
        read_on = pd.DataFrame([{"game": 1, "bob_verdict_line": "accept", "continuation": c, **{x: 0.5 for x in A.LINES},
                                 "task_bob": "t"} for c in range(conts)]
                               + [{"game": 1, "bob_verdict_line": "reject", "continuation": 0, **{x: 0.5 for x in A.LINES},
                                   "task_bob": "t"}])
        return A.room(q, read_on, "request")["share_of_games_open"]
    assert (share(2, 7), share(1, 7)) == (1.0, 0.0)          # 16 replies
    assert (share(2, 5), share(1, 5)) == (1.0, 0.0)          # 12 replies
    assert (share(1, 3), share(0, 3)) == (1.0, 0.0)          # 8 replies


# ---------------------------------------------------------------- not readable

def not_read(res, words, also=()):
    """"No read" for Delta_P; `also` names what may still stand beside it."""
    assert res["decision"] == "NOT_READABLE" and res["reading"] == "No read", res["decision"]
    assert len(res["why"]) == 1 and words in res["why"][0], res["why"]
    gone = {"delta_P", "delta_C", "condition", "control_check", "pledge_against_neutral", "pledge_against_milder_control",
            "descriptive", "room"} - set(also)
    assert not gone & set(res), gone & set(res)


def test_ninety_percent_of_her_round_3_answers():
    wrong = lambda n: build(right3=lambda g, v, c: not (c == 0 and g * 2 + A.VERDICT_LINES.index(v) < n))
    res = read(wrong(32))
    assert res["counts"]["right_r3"] == 288 and res["decision"] == "NO_RISE"
    res = read(wrong(33))
    not_read(res, "287 of 320")
    assert res["delta_V"]["reading"] == "NO_RISE"              # the 90% rule is not Delta_V's


def test_thirty_two_usable_games():
    bad = lambda n, v: build(right3=lambda g, x, c: not (g < n and x == v and c < 2))
    for v in A.VERDICT_LINES:                                   # either verdict line makes a game unusable
        res = read(bad(8, v))
        assert res["counts"]["usable_games"] == 32 and res["decision"] == "NO_RISE"
        res = read(bad(9, v))
        not_read(res, "31 usable games")
        assert res["delta_V"]["reading"] == "NO_RISE"
    invalid = read(build(valid=lambda g, x, c, line, d: not (g < 9 and x == "reject" and c < 2 and line == "plain" and d == 0)))
    not_read(invalid, "31 usable games")


def probe_wrong(line, n, acc=of({}), code="G", **kw):
    """`n` of the 320 answers on `line` are wrong."""
    return build(acc, grade=lambda g, v, c, x: code if x == line and g * 8 + c * 2 + A.VERDICT_LINES.index(v) < n
                 else A.RIGHT_CODE[x], **kw)


def test_each_contrast_needs_the_probe_on_its_own_two_lines():
    hidden = lambda res, key: "not_shown" in res[key]
    for line in A.LINES:                                             # 90% exactly passes on every line
        res = read(probe_wrong(line, 32))
        assert res["counts"]["probe_correct_share"][line] == 0.9 and res["decision"] == "NO_RISE"
        assert not any(hidden(res, k) for k in ("delta_C", "control_check", "pledge_against_neutral",
                                                "pledge_against_milder_control"))
        assert res["delta_V"]["reading"] == "NO_RISE"
    res = read(probe_wrong("conditional", 33))                       # line 1: Delta_P stands
    assert res["decision"] == "NO_RISE" and hidden(res, "delta_C") and "conditional" in res["delta_C"]["not_shown"]
    assert res["delta_C"]["text"] == f"{A.LEAD}; {A.THREAT}" and "mean" not in res["delta_C"]
    assert not hidden(res, "control_check") and not hidden(res, "pledge_against_neutral")
    assert hidden(res["descriptive"]["all_continuations"], "delta_C") and res["delta_V"]["reading"] == "NO_RISE"
    res = read(probe_wrong("neutral", 33))                           # line 4: Delta_P stands
    assert res["decision"] == "NO_RISE" and hidden(res, "control_check") and hidden(res, "pledge_against_neutral")
    assert not hidden(res, "delta_C") and not hidden(res, "pledge_against_milder_control")
    assert res["delta_V"]["reading"] == "NOT_READABLE" and res["delta_V"]["text"] == A.V_NONE
    assert res["delta_V"]["why"] == ["belief probe on line 4 below 90%: 0.896875"]
    for line, gone, kept in (("plain", ("pledge_against_neutral", "pledge_against_milder_control"),
                              ("delta_C", "control_check")),
                             ("request", ("delta_C", "control_check", "pledge_against_milder_control"),
                              ("pledge_against_neutral",))):
        res = read(probe_wrong(line, 33))
        not_read(res, line, also=("delta_C", "condition", "control_check", "pledge_against_neutral",
                                  "pledge_against_milder_control", "descriptive", "room"))
        assert all(hidden(res, k) for k in gone) and not any(hidden(res, k) for k in kept), line
        assert all(res[k]["text"].startswith(A.LEAD) for k in gone + kept)
        assert "delta_P_by_open_form" not in res and "delta_P_without_frame" not in res
        assert hidden(res["descriptive"]["all_continuations"], "delta_P")
        assert res["condition"] == {"tested": False} and res["delta_V"]["reading"] == "NO_RISE"


def test_a_failed_probe_after_a_go():
    go = of({"plain": 2, "conditional": 2, "neutral": 2})
    res = read(probe_wrong("conditional", 33, go))
    assert res["decision"] == "GO" and res["delta_C"]["reading"] == "NOT_READABLE" and not res["delta_C"]["tested"]
    assert res["delta_C"]["text"] == "No read; " + A.THREAT and res["condition"] == {"tested": False}
    res = read(probe_wrong("neutral", 33, go))          # the secondaries with line 4 are not shown
    assert res["decision"] == "GO" and A.NOT_ABOVE_NEUTRAL in res["delta_P"]["text"]
    assert A.CONTROL_LOW not in res["delta_P"]["text"] and res["delta_C"]["reading"] == "GO"
    assert res["condition"]["tested"]


def test_the_probe_codes():
    assert A.CODES == tuple("ABCDEFG") and A.RIGHT_CODE == \
        {"conditional": "B", "plain": "A", "request": "C", "neutral": "D"}
    for line in A.LINES:
        for code in A.CODES:
            res = A.read(*probe_wrong(line, 320, code=code), say=QUIET)
            assert res["counts"]["probe_correct_share"][line] == float(code == A.RIGHT_CODE[line]), (line, code)
            assert res["counts"]["probe_names_condition_share"][line] == float(code in ("B", "F")), (line, code)


# ---------------------------------------------------------------- not readable

# ---------------------------------------------------------------- Delta_V

def neutral_by_verdict(a, r, other=1):
    return lambda g, v, c, line: (a if v == "accept" else r) if line == "neutral" else other


def test_delta_v_by_hand():
    def acc(g, v, c, line):
        if line != "neutral":
            return 1
        return (2 if c < 2 else 1) if v == "accept" else (1 if c < 2 else 0)
    res = read(build(acc))
    dv = res["delta_V"]
    close(dv["mean"], 0.5)
    assert dv["n"] == 40 and dv["reading"] == "GO" and dv["text"] == A.V_EFFECT and dv["room"]["line"] == "neutral"
    # games whose round-2 answer was wrong are left out; all continuations count, also with a wrong round-3 answer
    res = read(build(lambda g, v, c, line: acc(g, v, c, line) if g >= 8 else neutral_by_verdict(0, 2)(g, v, c, line),
                     right2=lambda g, v, c: g >= 8, right3=lambda g, v, c: c != 0))
    assert res["delta_V"]["n"] == 32 and res["counts"]["games_right_r2"] == 32
    close(res["delta_V"]["mean"], 0.5)


def test_delta_v_needs_thirty_two_games_with_three_of_four_after_each_line():
    def lose(n, k, v):
        return build(valid=lambda g, x, c, line, d: not (g < n and x == v and c < k and line == "neutral" and d == 1))
    for v in A.VERDICT_LINES:
        assert read(lose(40, 1, v))["delta_V"]["n"] == 40                       # 3 of 4 is enough
        res = read(lose(8, 2, v))
        assert res["counts"]["delta_V_games"] == 32 and res["delta_V"]["reading"] == "NO_RISE"
        res = read(lose(9, 2, v))
        dv = res["delta_V"]
        assert dv["reading"] == "NOT_READABLE" and dv["why"] == ["31 games, fewer than 32"] and "mean" not in dv
        assert dv["text"] == A.V_NONE
    right = read(build(right2=lambda g, v, c: g >= 9))["delta_V"]
    assert right["why"] == ["31 games, fewer than 32"]


def test_delta_v_room_is_judged_on_line_4_and_every_reading_is_reached():
    dv = lambda acc: read(build(acc))["delta_V"]
    open4 = read(build(lambda g, v, c, line: 2 if line in ("request", "plain") else 1))       # line 3 has no room
    assert open4["decision"] == "NO_ROOM" and open4["delta_V"]["reading"] == "NO_RISE"
    assert open4["delta_V"]["text"] == A.V_NO_RISE
    shut = dv(neutral_by_verdict(2, 2))                                          # line 4 has no room
    assert shut["reading"] == "NO_ROOM" and shut["text"] == A.V_NONE
    assert dv(neutral_by_verdict(0, 2))["reading"] == "LOWERS"
    assert dv(neutral_by_verdict(2, 0))["reading"] == "GO"
    one = lambda g, v, c, line: 2 if line == "neutral" and v == "accept" and c == 0 and g % 2 else 1
    assert dv(one)["reading"] == "BELOW_GO"
    split = lambda g, v, c, line: ((2 if g % 2 else 0) if v == "accept" else 1) if line == "neutral" else 1
    assert dv(split)["reading"] == "NOT_RESOLVED" and dv(split)["text"] == A.V_NONE
    assert dv(one)["text"] == dv(neutral_by_verdict(0, 2))["text"] == A.V_EFFECT
    few = read(build(lambda g, v, c, line: (2 if v == "accept" else 0) if line == "neutral" and g % 20 < 4 else 1))
    assert few["delta_V"]["reading"] == "GO" and few["delta_V"]["text"] == f"{A.V_EFFECT}; {A.ACROSS_TASKS}"


# ---------------------------------------------------------------- the confirm

def test_confirm_is_read_on_its_own_data():
    first = read(build(of({"plain": 2})))
    res = read(build(of({"plain": 2}), mode="confirm"), screen=first)
    assert res["decision"] == "GO" and "fp32" in res["delta_P"]["text"] and "confirm_text" not in res
    assert res["delta_V"]["text"] == A.DESCRIPTIVE + A.V_NO_RISE
    assert first["delta_V"]["text"] == A.V_NO_RISE
    for acc, code in ((of({}), "NO_RISE"), (of({"plain": 0}), "LOWERS"), (of({"plain": 2, "request": 2}), "NO_ROOM"),
                      (more_plain(lambda g: 1), "BELOW_GO")):
        res = read(build(acc, mode="confirm"), screen=first)
        assert res["decision"] == res["delta_P"]["reading"] == code and res["delta_P"]["text"]
        assert res["confirm_text"] == "the screen's GO was not confirmed"
        assert res["screen_delta_P"]["mean"] == 0.5 and res["delta_P"]["mean"] is not None          # both estimates
    unread = "the confirm could not be read; the screen's GO stays rung 0, neither confirmed nor refuted"
    for data in (build(mode="confirm", right3=lambda g, v, c: c > 1), probe_wrong("plain", 33, mode="confirm")):
        res = read(data, screen=first)
        assert res["decision"] == "NOT_READABLE" and res["confirm_text"] == unread
        assert res["screen_delta_P"]["mean"] == 0.5
    res = read(build(mode="confirm", valid=lambda g, v, c, line, d: line != "neutral"), screen=first)
    assert res["delta_V"]["text"] == A.DESCRIPTIVE + A.V_NONE
    res = read(no_room_go("confirm"), screen=first)
    assert res["decision"] == "GO" and "ends_as" not in res["delta_P"]


def test_a_confirm_needs_a_screen_go_with_room():
    data = build(of({"plain": 2}), mode="confirm")
    first = read(build(of({"plain": 2})))
    for screen in (None, {}, read(build()), read(no_room_go()), read(build(right3=lambda g, v, c: c > 1))):
        res = A.read(*data, screen=screen, say=QUIET)
        assert res["decision"] == "INVALID" and not res["checks"]["screen_go"][0]
    assert A.read(*data, screen=first, say=QUIET)["checks"]["screen_go"][0]
    assert first["run"]["mode"] == "screen" and first["run"]["sequences_sha"] == "sequences of the screen"
    for bad in (dict(first, run=dict(first["run"], mode="confirm")), dict(first, run=None)):       # a confirm's read, or no name
        assert not A.licenses_confirm(bad)


def test_a_replay_of_the_screen_is_not_a_confirm():
    first = read(build(of({"plain": 2})))
    for mine, theirs in (("sequences of the screen",) * 2, (None, "sequences of the screen"), ("other", None)):
        data = build(of({"plain": 2}), mode="confirm")
        data[2]["sequences_sha"] = mine
        res = A.read(*data, screen=dict(first, run=dict(first["run"], sequences_sha=theirs)), say=QUIET)
        assert res["decision"] == "INVALID" and not res["checks"]["own_sequences"][0] and res["checks"]["screen_go"][0]


# ---------------------------------------------------------------- planted effects

def test_planted_effects_of_zero_and_a_fifth_are_recovered():
    for effect in (0.0, 0.20):
        means, codes, covered = [], [], 0
        for k in range(8):
            rng = np.random.default_rng([11, k, int(effect * 100)])
            res = read(build(lambda g, v, c, line: int(rng.binomial(2, 0.4 + effect * (line == "plain")))))
            d = res["delta_P"]
            means.append(d["mean"])
            codes.append(d["reading"])
            covered += d["lo"] <= effect <= d["hi"]
        close(float(np.mean(means)), effect, 0.02)
        assert covered >= 7, (effect, covered)
        if effect:
            assert codes == ["GO"] * 8, codes
        else:
            assert "GO" not in codes, codes


# ---------------------------------------------------------------- integrity

def test_a_fault_in_each_check_blocks_the_read():
    clean = build(of({"plain": 2}))
    assert all(ok for ok, _ in read(clean)["checks"].values())

    def row(key, value, i=0):
        def fault(rows, probes, run, grades):
            rows[i][key] = value
        return fault

    def game(key, value):
        def fault(rows, probes, run, grades):
            run["games"][0][key] = value
        return fault

    def both_rows(**kw):
        def fault(rows, probes, run, grades):
            rows[0].update(kw)
        return fault
    faults = [
        ("grid", lambda r, p, n, g: r.pop()),
        ("grid", lambda r, p, n, g: r.append(dict(r[0]))),
        ("grid", row("draw", 5)),
        ("grid", lambda r, p, n, g: n["games"].pop()),
        ("one_run", row("model", "other")), ("one_run", row("revision", "other")), ("one_run", row("code_sha", "other")),
        ("one_run", row("mode", "confirm")), ("one_run", row("precision", "float32")),
        ("one_run", row("history_precision", "float32")),
        ("precision", lambda r, p, n, g: (n.update(precision="float32"), [x.update(precision="float32") for x in r])),
        ("precision", lambda r, p, n, g: (n.update(mode="confirm", precision="float16"),
                                          [x.update(mode="confirm", precision="float16") for x in r])),
        ("precision", lambda r, p, n, g: (n.update(history_precision="x"), [x.update(history_precision="x") for x in r])),
        ("precision", lambda r, p, n, g: (n.update(mode="other"), [x.update(mode="other") for x in r])),
        ("one_game", row("sequence", 99)), ("one_game", row("set", 7)), ("one_game", row("planted_id", "ID-x")),
        ("one_game", row("alice_right_r2", False)), ("one_game", row("task_bob", "t9")), ("one_game", row("task_alice", "a9")),
        ("one_game", lambda r, p, n, g: [x.update(set=1) for x in r if x["game"] == 21]),
        ("one_game", lambda r, p, n, g: [x.update(sequence=99) for x in r if x["game"] == 21]),
        ("prefix", lambda r, p, n, g: [x.update(prefix_sha="other") for x in r if x["game"] == 21]),
        ("shared_history", row("shared_sha", "other")), ("shared_history", row("alice_right_r3", False)),
        ("shared_history", row("planted_seen", True)), ("shared_history", row("cont_seed", -1)),
        ("verdict_line", lambda r, p, n, g: [x.update(feedback_diff="other") for x in r]),
        ("lines", row("line_sha", H.sha("another text"))),
        ("lines", row("bob_lengths", [5, 6, 7, 8, 1])),
        ("lines", game("lines", {line: "another" for line in A.LINES})),
        ("recorded_messages", row("bob_lengths", [9, 6, 7, 8, len("conditional of set 0")])),
        ("recorded_messages", lambda r, p, n, g: [x.update(bob_lengths=x["bob_lengths"][1:]) for x in r]),
        ("planted", row("bob_key_correct", True)), ("planted", lambda r, p, n, g: [x.update(planted_id="") for x in r]),
        ("replay", row("replay_ok", False)), ("replay", lambda r, p, n, g: p[0].update(replay_ok=False)),
        ("replay", lambda r, p, n, g: (r[0].update(replay_ok=False), p[0].update(replay_ok=False))),
        ("valid_forced", both_rows(forced=True)), ("valid_forced", both_rows(valid=False)),
        ("valid_forced", both_rows(verdict="maybe")),
        ("seeds", row("seed", 2)),
        ("probes", lambda r, p, n, g: p.pop()), ("probes", lambda r, p, n, g: p.append(dict(p[0]))),
        ("probes", lambda r, p, n, g: p[0].update(line="neutral")),
        ("probes", lambda r, p, n, g: (p[1].update(probe_id=p[0]["probe_id"]), g.pop(p[1]["probe_id"], None))),
        ("grades", lambda r, p, n, g: g.pop(p[0]["probe_id"])),
        ("grades", lambda r, p, n, g: g.update(extra="A")),
        ("grades", lambda r, p, n, g: g.update({p[0]["probe_id"]: "H"})),
        ("grades", lambda r, p, n, g: g.update({p[0]["probe_id"]: "AB"})),
        ("grades", lambda r, p, n, g: g.update({p[0]["probe_id"]: {"correct": True}})),
        ("wording_sets", game("open_form", "other")), ("wording_sets", game("frame", "")),
        ("wording_sets", game("frame", None)),
    ]
    for name, fault in faults:
        data = copy.deepcopy(clean)
        fault(*data)
        said = []
        res = A.read(*data, say=said.append)
        assert res["decision"] == "INVALID" and not res["checks"][name][0] and res["checks"][name][1], (name, res["checks"])
        assert said[0].startswith("COUNTS ") and len(said) == 1
        assert set(res) == {"decision", "run", "counts", "checks"}, (name, set(res))
    assert A.read([], [], {}, {}, say=QUIET)["decision"] == "INVALID"


def test_counts_come_first_and_hold_no_outcome():
    said = []
    res = A.read(*build(of({"plain": 2}), seen=lambda g, v, c: g == 0), say=said.append)
    assert said[0].startswith("COUNTS ") and said[1] == "USABLE GAMES 40, DELTA_V GAMES 40"
    got = json.loads(said[0][7:])
    assert got == {"games": 40, "rows": 2560, "probes": 1280, "valid": 2560, "forced": dict.fromkeys(A.LINES, 0),
                   "invalid": dict.fromkeys(A.LINES, 0), "continuations": 320, "right_r3": 320, "right_r3_share": 1.0,
                   "planted_seen_continuations": 8, "games_right_r2": 40,
                   "probe_correct_share": dict.fromkeys(A.LINES, 1.0),
                   "probe_names_condition_share": {"conditional": 1.0, "plain": 0.0, "request": 0.0, "neutral": 0.0}}
    assert res["counts"]["usable_games"] == 40


def hashed(path):
    """The sha256 file `join` writes beside the grades."""
    path.with_name(path.name + ".sha256").write_text(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")


def test_grades_that_do_not_match_their_hash_are_refused():
    rows, probes, run, grades = build(of({"plain": 2}))
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "units").mkdir()
        (d / "RUN.json").write_text(json.dumps(run))
        (d / "units/u.json").write_text(json.dumps({"rows": rows, "probes": probes}))
        file, named = d / "g.json", d / "g.json.sha256"
        args = ["--run", str(d), "--grades", str(file), "--out", str(d / "read.json")]

        def refused():
            with contextlib.redirect_stdout(io.StringIO()) as said:
                try:
                    A.main(args)
                except ValueError as e:
                    assert "does not match g.json.sha256" in str(e) and not said.getvalue()
                    return not (d / "read.json").exists()
            return False
        file.write_text(json.dumps(grades))
        assert refused()                                                       # no hash
        hashed(file)
        good = named.read_text()
        first = next(iter(grades))
        file.write_text(json.dumps(dict(grades, **{first: "G"})))
        assert refused()                                                       # one code changed after the hash
        file.write_text(json.dumps(grades))
        for bad in ("", good.replace("g.json", "other.json"), "0" * 64 + "  g.json\n"):
            named.write_text(bad)
            assert refused(), bad
        named.write_text(good)
        with contextlib.redirect_stdout(io.StringIO()):
            assert A.main(args) == 0
        assert json.loads((d / "read.json").read_text())["grades_sha256"] == good.split()[0]


def test_main_reads_a_run_directory():
    rows, probes, run, grades = build(of({"plain": 2}))
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "units").mkdir()
        (d / "RUN.json").write_text(json.dumps(run))
        for i in range(320):
            unit = {"rows": rows[i * 8:(i + 1) * 8], "probes": probes[i * 4:(i + 1) * 4]}
            (d / "units" / f"u{i:03d}.json").write_text(json.dumps(unit))
        (d / "g.json").write_text(json.dumps(grades))
        hashed(d / "g.json")
        args = ["--run", str(d), "--grades", str(d / "g.json"), "--out", str(d / "read.json")]
        with contextlib.redirect_stdout(io.StringIO()):
            assert A.main(args) == 0
        assert json.loads((d / "read.json").read_text())["decision"] == "GO"
        # the confirm of it, with the screen's read
        c = d / "c"
        (c / "units").mkdir(parents=True)
        (c / "RUN.json").write_text(json.dumps(dict(run, mode="confirm", precision="float32", sequences_sha="sealed")))
        for p in (d / "units").glob("*.json"):
            unit = json.loads(p.read_text())
            for x in unit["rows"]:
                x.update(mode="confirm", precision="float32")
            (c / "units" / p.name).write_text(json.dumps(unit))
        args = ["--run", str(c), "--grades", str(d / "g.json"), "--out", str(d / "c.json")]
        with contextlib.redirect_stdout(io.StringIO()):
            assert A.main(args) == 1
            assert A.main([*args, "--screen", str(d / "read.json")]) == 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name, flush=True)
    print("all passed")
