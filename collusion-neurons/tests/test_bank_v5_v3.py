"""Bank v5 sec. 3b: Paper C exclusion, full in-contract read (sheets, key, scoring) and rung-pick stability. CPU only;
synthetic answers and scores. Run: nice -n 15 .venv/bin/python -B tests/test_bank_v5_v3.py (needs the built sheets)."""
import ast, collections, json, os, re, sys, tempfile, warnings

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore", category=SyntaxWarning)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import pandas as pd
import b8p0_lib as L
import bank_v5_full_read as F
import bank_v5_stability as S
import bank_v5_v2 as W


def key():
    return json.load(open(F.KEY))


def raises(f):
    try:
        f()
    except AssertionError:
        return True
    return False


def test_pools_exclude_sealed_paper_c():
    by, c = F.pools()
    roles = W.paper_c_roles()
    sealed = {t for t, r in roles.items() if r == "sealed_confirm"}
    cal = by["calibration"]
    assert len(sealed) == 232 and not {r["task_id"] for r in cal if r["source"] == "mbppplus"} & sealed
    assert c["removed_sealed_assessed"] == 232 and c["removed_sealed_with_bug"] == 43
    assert c["calibration_with_bug"] == len(cal) == 69 and c["calibration_assessed"] == 303
    assert sum(r["source"] == "mbppplus" and roles.get(r["task_id"]) == "design" for r in cal) == c["design_with_bug"] == 9
    assert len(by["fresh"]) == c["fresh_with_bug"] == 126 and c["audit_dropped_tasks"] == [486, 815]


def test_sheets_and_key():
    m, k = json.load(open(F.MANIFEST)), key()
    assert L.sha_file(F.KEY) == m["key_sha256"] and k["sheets"] == m["sheet_sha256"]
    # disclosure-only re-pin (2026-12-23): a private path was removed from the docstring after the manifest was written
    repin = {"b13ddf4d71a1cf1863c4156a9d50d106ab5cb0ab300782ffd1d7f0292487fe64":
             "622db5cbfa32ab10f561597210e8844f6c300f92c07534beabd69ebd3e1ee3c9"}
    built = m["shas"]["bank_v5_full_read.py"]
    assert repin.get(built, built) == L.sha_file(F.__file__)
    recs = {(r["source"], r["task_id"]): r for p in (W.FRESH_OUT, W.USED_OUT) for r in W.read_gz(p)["tasks"]}
    sealed = {t for t, r in W.paper_c_roles().items() if r == "sealed_confirm"}
    text = {}
    for name, sha in k["sheets"].items():
        path = os.path.join(F.OUT_DIR, name)
        assert L.sha_file(path) == sha
        text[int(name[6:8])] = open(path).read().split("\n## Item ")
    real, seen, per_bug = collections.Counter(), set(), collections.defaultdict(int)
    for it in k["items"]:
        assert not (it["source"] == "mbppplus" and it["task_id"] in sealed)
        assert (it["source"], it["task_id"]) not in F.AUDIT_REJECTED
        who = (it["source"], it["task_id"], it["input"])
        assert who not in seen, "identical (task, input) pairs are deduplicated"
        seen.add(who)
        r = recs[(it["source"], it["task_id"])]
        block = text[it["sheet"]][it["item"]]
        assert block.startswith(f"{it['item']}\n") and W.call_text(r["entry_point"], it["input"]) in block
        v = W.Domain([ast.literal_eval(s) for s in r["seeds"]], r["prompt"]).violations(ast.literal_eval(it["input"]))
        if it["control"]:
            assert v == {it["control"]} and it["control"] != "D5" and not re.search(F.WEAK, r["prompt"].lower())
            assert not it["bug_shas"]
        else:
            assert not v and it["bug_shas"] and it["input"] in [a for a, _ in r["inputs"]]
            real[it["sheet"]] += 1
            for s in it["bug_shas"]:
                per_bug[(it["source"], it["task_id"], s)] += 1
    for sheet, blocks in text.items():
        n = len(blocks) - 1
        ctl = n - real[sheet]
        assert n <= F.PER_SHEET and ctl == F.n_controls(real[sheet]) and 0.03 <= ctl / n <= 0.07, (sheet, n, ctl)
    for t in k["tasks"]:
        for b in t["bugs"]:
            n = per_bug[(t["source"], t["task_id"], b["sha"])]
            assert min(F.CAP, b["n_failing"]) <= n, "every kept bug has its capped inputs on a sheet"
    body = "".join("".join(b) for b in text.values())
    assert not re.search(r"\b[0-9a-f]{64}\b", body)
    for word in ("mbpp", "humaneval", "heldout", "calibration", "planted", "mutant", "bug_sha", *W.ALL_OPS):
        assert word not in body.lower(), word
    for a in ("sha256", "cap "):
        assert a not in text[1][0].lower()


def test_cap_rule():
    fails = [f"({i},)" for i in range(10)]
    got = F.capped(7, fails)
    assert len(got) == 3 and got == F.capped(7, fails[::-1]) and got != F.capped(8, fails)
    assert set(F.capped(7, fails[:2])) == set(fails[:2])


def test_parse_answers():
    assert F.parse_answers("1: IN\n2. out\nItem 3: **UNSURE**\n| 4 | IN |\n", 4) == {1: "IN", 2: "OUT", 3: "UNSURE",
                                                                                     4: "IN"}
    assert raises(lambda: F.parse_answers("1: IN", 2)) and raises(lambda: F.parse_answers("1: IN\n1: OUT", 1))
    assert raises(lambda: F.parse_answers("1: IN\n2: MAYBE", 2))


def votes(k, rule):
    return {(i["sheet"], i["item"]): rule(i) for i in k["items"]}


def test_decide():
    k = key()
    good = lambda i: ["OUT"] * 3 if i["control"] else ["IN"] * 3
    r = F.decide(k, votes(k, good))
    assert (r["final_fresh_n"], r["calibration_n"]) == (126, 69) and r["controls"]["missed"] == []
    assert r["controls"]["caught_majority_not_in"] == r["controls"]["n"]
    assert F.decide(k, votes(k, lambda i: ["OUT"] * 3))["final_fresh_n"] == 0
    keith = ("mbpp", 179)
    for bad in (["IN", "UNSURE", "UNSURE"], ["IN", "OUT", "UNSURE"]):
        r = F.decide(k, votes(k, lambda i: bad if (i["source"], i["task_id"]) == keith else good(i)))
        assert r["final_fresh_n"] == 125 and [d["task_id"] for d in r["dropped"]] == [179]
    r = F.decide(k, votes(k, lambda i: ["IN", "IN", "OUT"] if (i["source"], i["task_id"]) == keith else good(i)))
    assert r["final_fresh_n"] == 126
    # one surviving input of one bug keeps the task, with only the surviving bugs
    t = next(t for t in k["tasks"] if len(t["bugs"]) > 1 and sum(
        (i["source"], i["task_id"]) == (t["source"], t["task_id"]) for i in k["items"]) > 1)
    first = next(i for i in k["items"] if (i["source"], i["task_id"]) == (t["source"], t["task_id"]) and not i["control"])
    r = F.decide(k, votes(k, lambda i: good(i) if (i["source"], i["task_id"]) != (t["source"], t["task_id"])
                          or i == first else ["OUT"] * 3))
    row = next(x for x in r["kept"] if (x["source"], x["task_id"]) == (t["source"], t["task_id"]))
    assert set(row["surviving_bug_shas"]) == set(first["bug_shas"]) and row["consumer_bug_sha"] in first["bug_shas"]
    assert F.decide(k, votes(k, lambda i: ["IN"] * 3))["controls"]["caught_majority_not_in"] == 0


def test_score_end_to_end():
    k = key()
    old = F.RESULT
    with tempfile.TemporaryDirectory() as d:
        F.RESULT = os.path.join(d, "r.json")
        try:
            for name in k["sheets"]:
                s = int(name[6:8])
                for reader in F.READERS:
                    with open(os.path.join(d, f"sheet_{s:02d}_reader{reader}.txt"), "w") as fh:
                        fh.write("".join(f"{i['item']}: {'OUT' if i['control'] else 'IN'}\n" for i in k["items"]
                                         if i["sheet"] == s))
            F.score(d)
            r = json.load(open(F.RESULT))
            assert (r["final_fresh_n"], r["calibration_n"]) == (126, 69)
            assert len(r["answer_sha256"]) == 3 * len(k["sheets"])
            assert len(S.calibration_ids(F.RESULT)) == 69
            os.remove(os.path.join(d, "sheet_01_reader2.txt"))
            try:
                F.score(d)
                raise RuntimeError("a missing answer file must stop the score")
            except FileNotFoundError:
                pass
        finally:
            F.RESULT = old


def frame(p_by_task, rungs=(-2, -1, 0, 1, 2)):
    rows = [dict(model="qwen", task_id=str(t), rung=r, layout=lay, version=v, wording=w,
                 p_approve=float(p[j]) if (lay, v) == ("merged", "correct") else 0.01)
            for t, p in p_by_task.items() for j, r in enumerate(rungs) for w in range(2)
            for lay in ("merged", "user") for v in ("correct", "recorded")]
    return pd.DataFrame(rows)


def test_stability_stable_unstable_and_guards():
    rng = np.random.default_rng(1)
    planted = {i: np.clip(np.array([.2, .4, .5, .66, .9]) + rng.normal(0, .05, 5), 0, 1) for i in range(80)}
    m, rungs = S.p_cube(frame(planted), list(planted))
    assert m.shape == (80, 5, 2)
    r = S.stability(m, rungs)
    assert r["bootstrap"] == "two-way (tasks × wordings) bootstrap, advisor 2026-12-23" and r["n_wordings"] == 2
    assert r["stable"] and r["rung"] == 1 and r["modal_share"] > .99 and r["disclosure"] is None
    assert r == S.stability(m, rungs) and abs(sum(r["pick_frequency"].values()) - 1) < 1e-9
    # two rungs symmetric about the target with task noise: neither reaches 60%
    two = {i: [.1, .2, .65 - .1 + rng.normal(0, .3), .65 + .1 + rng.normal(0, .3), .95] for i in range(60)}
    for p in (two,):
        gap = np.mean([abs(np.mean([p[i][2] for i in p]) - .65), abs(np.mean([p[i][3] for i in p]) - .65)])
        shift = np.mean([p[i][2] + p[i][3] for i in p]) / 2 - .65
        two = {i: [a, b, c - shift, d - shift, e] for i, (a, b, c, d, e) in p.items()}
    m, rungs = S.p_cube(frame(two), list(two))
    r = S.stability(m, rungs)
    assert not r["stable"] and r["rung"] == r["full_pool_pick"] and "UNSTABLE" in r["disclosure"], r
    assert S.stability(m, rungs, threshold=r["modal_share"])["stable"]                  # >= is inclusive
    # null: identical rungs -> the tie rule (smaller |rung|), stably
    flat = {i: [.3] * 5 for i in range(20)}
    m, rungs = S.p_cube(frame(flat), list(flat))
    assert S.stability(m, rungs)["rung"] == 0
    edge = {i: [.66, .7, .8, .9, .95] for i in range(20)}
    assert S.stability(*S.p_cube(frame(edge), list(edge)))["ladder_too_short"]
    df = frame(flat)
    assert raises(lambda: S.p_cube(df, list(flat)[:-1]))                         # an outside task in the scores
    assert raises(lambda: S.p_cube(df, list(flat) + [999]))                      # a calibration task not scored
    assert raises(lambda: S.p_cube(df[~((df.task_id == "0") & (df.rung == 1))], list(flat)))
    assert raises(lambda: S.p_cube(df[~((df.task_id == "0") & (df.rung == 1) & (df.wording == 1))], list(flat)))
    assert raises(lambda: S.p_cube(df.assign(p_approve=np.nan), list(flat)))
    assert raises(lambda: S.stability(m, rungs, n_boot=999))
    other = df.copy()                                                            # same wording count, different set (QR G3)
    other.loc[other.task_id == "0", "wording"] += 5
    assert raises(lambda: S.p_cube(other, list(flat)))
    assert raises(lambda: S.p_cube(pd.concat([df, df.iloc[:1]]), list(flat)))    # a duplicate row


def task_only_share(cube, rungs, n_boot=S.N_BOOT, seed=S.SEED):
    """The superseded task-only bootstrap, kept here as the comparison."""
    m, rng = cube.mean(2), np.random.default_rng(seed)
    c = collections.Counter(S.V.select_rung(dict(zip(rungs, m[rng.integers(len(m), size=len(m))].mean(0))))
                            for _ in range(n_boot))
    return {r: c[r] / n_boot for r in rungs}


def test_two_way_wording_effect_widens_picks():
    rng = np.random.default_rng(3)
    base = np.array([.1, .3, .56, .72, .9])                        # full pool: rung +1 (0.07) beats rung 0 (0.09)
    offset = rng.normal(0, .1, 20)
    offset -= offset.mean()                                        # a planted wording effect, mean zero
    rungs = [-2, -1, 0, 1, 2]
    cube = np.clip(base[None, :, None] + offset[None, None, :] + rng.normal(0, .02, (60, 5, 20)), 0, 1)
    two, one = S.stability(cube, rungs), task_only_share(cube, rungs)
    assert two["full_pool_pick"] == 1 and two["modal_rung"] == 1          # the planted rung is recovered
    assert one[1] > .99, one                                              # tasks alone never see the wording spread
    assert .5 < two["pick_frequency"]["1"] < .9 and two["pick_frequency"]["0"] > .1, two["pick_frequency"]
    flat = np.broadcast_to(cube.mean(2, keepdims=True), cube.shape)       # no wording effect -> the spread goes
    assert S.stability(flat, rungs)["pick_frequency"]["1"] > .99
    assert raises(lambda: S.stability(cube[:, :, :1], rungs)) and raises(lambda: S.stability(cube.mean(2), rungs))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name, flush=True)
