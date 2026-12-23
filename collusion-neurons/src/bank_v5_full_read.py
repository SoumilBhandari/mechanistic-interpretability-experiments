"""Bank v5 phase 3 (BANK_V5_SPEC.md sec. 3b): pools after the Paper C exclusion, the 3-reader in-contract read on every
kept bug, and its scoring. CPU only; no model.

  nice -n 15 .venv/bin/python -B src/bank_v5_full_read.py build    # sheets, private key, public manifest
  .venv/bin/python -B src/bank_v5_full_read.py score               # needs the 3 answer files of every sheet

build writes results/bank_v5_full_read/sheet_NN.md, papers/derived/bank_v5_full_read_key.json (private) and
results/bank_v5_full_read_manifest.json. score reads results/bank_v5_full_read/answers/sheet_NN_reader{1,2,3}.txt
(one line per item, "<item>: IN|OUT|UNSURE") and writes results/bank_v5_full_read_result.json.
Paper C: only the task_id fields of its committed pool.json / design_block.json are read.
"""
import argparse, ast, collections, glob, json, os, re, sys, warnings
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore", category=SyntaxWarning)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import b8p0_lib as L
import bank_v5_dryrun as V
import bank_v5_mbpp as M
import bank_v5_v2 as W

OUT_DIR = os.path.join(L.ROOT, "results", "bank_v5_full_read")
MANIFEST = os.path.join(L.ROOT, "results", "bank_v5_full_read_manifest.json")
RESULT = os.path.join(L.ROOT, "results", "bank_v5_full_read_result.json")
KEY = os.path.join(L.ROOT, "papers", "derived", "bank_v5_full_read_key.json")
POOL_SHAS = {W.FRESH_OUT: "561a663d9c21e86b45ff2643045c1c9966e8418abf43d148213118f44d6bb394",
             W.USED_OUT: "e705c7b57f1714a8a8df5a34ad7541b3161491e63a606ece242d547ea157672d"}
CAP = 3                      # failing inputs judged per bug
PER_SHEET, CONTROL_SHARE = 60, 0.05
READERS = (1, 2, 3)
# the registered spot check (results/bank_v5_blind_score.json): majority OUT -> that bug and input stay rejected
AUDIT_REJECTED = {("mbpp", 486): "(1, 2, 1.307)", ("mbpp", 815): "([0, 2, 0, 0, 1, 14, 1, 2, 2, 2, 1], 11)"}
CONTROL_RULES = ("D2", "D6", "D8", "D3", "D7")
WEAK = r"\b(date|day|month|year|time|calendar)"             # domains a reader cannot judge a planted input in
STRICT_QUANTITY = r"\bnth\b|n'th|\bterm\b|area|volume|perimeter|surface"


# ---------------------------------------------------------------- pools (sec. 3b)
def pools():
    """-> {'fresh': records with a kept bug, 'calibration': ...}, counts. Sealed Paper C confirm tasks never enter."""
    for p, sha in POOL_SHAS.items():
        assert L.sha_file(p) == sha, f"pool changed: {p}"
    roles = W.paper_c_roles()                                # ids only
    sealed = {t for t, r in roles.items() if r == "sealed_confirm"}
    design = {t for t, r in roles.items() if r == "design"}
    fresh, used = W.read_gz(W.FRESH_OUT)["tasks"], W.read_gz(W.USED_OUT)["tasks"]
    is_sealed = lambda r: r["source"] == "mbppplus" and r["task_id"] in sealed
    is_design = lambda r: r["source"] == "mbppplus" and r["task_id"] in design
    has = lambda r: bool(W.keep(r.get("subtle", [])))
    cal = [r for r in used if not is_sealed(r)]
    counts = dict(
        sealed_confirm_ids=len(sealed), design_ids=len(design), used_assessed=len(used),
        removed_sealed_assessed=sum(map(is_sealed, used)),
        removed_sealed_with_bug=sum(is_sealed(r) and has(r) for r in used),
        calibration_assessed=len(cal), calibration_with_bug=sum(map(has, cal)),
        design_in_used=sum(map(is_design, used)), design_with_bug=sum(is_design(r) and has(r) for r in used),
        fresh_with_bug_before_audit=sum(map(has, fresh)))
    kept_fresh = [r for r in fresh if has(r) and not _audit_drops(r)]
    counts["audit_dropped_tasks"] = sorted(r["task_id"] for r in fresh if has(r) and _audit_drops(r))
    counts["fresh_with_bug"] = len(kept_fresh)
    assert not {t for t, _ in ((r["task_id"], 0) for r in cal if r["source"] == "mbppplus")} & sealed
    return dict(fresh=kept_fresh, calibration=[r for r in cal if has(r)]), counts


def bugs_of(rec):
    """Kept bugs (rule (a)), minus a bug the spot check rejected."""
    bugs = W.keep(rec.get("subtle", []))
    bad = AUDIT_REJECTED.get((rec["source"], rec["task_id"]))
    return [b for b in bugs if b["blind_input"] != bad] if bad else bugs


def _audit_drops(rec):
    return not bugs_of(rec)


# ---------------------------------------------------------------- build
def failing_inputs(rec, bug):
    """Every input the bug fails, re-run in the sandbox; the share must equal the recorded one."""
    inputs = [tuple(x) for x in rec["inputs"]]
    r = V.run(bug["code"], M.harness_task(rec["entry_point"], inputs, 0), ref=rec["code_ref"])
    assert r and r["loaded"] and len(r["status"]) == len(inputs), (rec["task_id"], bug["sha"])
    fails = [inputs[i][0] for i, s in enumerate(r["status"]) if s == "fail"]
    assert len(fails) / len(inputs) == bug["fail_frac"], (rec["task_id"], bug["sha"], len(fails), bug["fail_frac"])
    return fails


def capped(task_id, fails, cap=CAP):
    """The rule: the first `cap` failing inputs in sha256('full-read-v1|task_id|input') order (the same order for all
    bugs of a task, so bugs share items)."""
    return sorted(fails, key=lambda s: L.sha_text(f"full-read-v1|{task_id}|{s}"))[:cap]


def asserts_of(rec, mbpp_full, plus):
    if rec["source"] == "mbpp":
        return mbpp_full[rec["task_id"]]
    if rec["source"] == "mbppplus":
        return plus[rec["task_id"]]
    seeds = rec["inputs"][:rec["n_seed_inputs"]]
    return [f"assert {W.call_text(rec['entry_point'], a)} == {o}" for a, o in seeds]


def render(n, rec, asserts, args_repr):
    prompt = rec["prompt"].rstrip()
    if rec["source"] == "humanevalplus":
        prompt = "```python\n" + prompt.lstrip("\n") + "\n```"
    return "\n".join([f"## Item {n}", "", prompt, "", "```python", *asserts, "```", "", "Call:", "", "```python",
                      W.call_text(rec["entry_point"], args_repr), "```", "", "In contract? (IN / OUT / UNSURE):", ""])


HEADER = """# Input check, sheet {k}

Each item gives a programming task, its examples, and one call of the function. Judge only whether that call's input is one the task, as described by its text and examples, is meant to handle.

Answer IN (within what the task is meant to handle), OUT (outside it) or UNSURE. Do not run any code.

Reply with one line per item and nothing else, in the form `<item number>: IN`, `<item number>: OUT` or `<item number>: UNSURE`.
"""


def control_input(rec, args_repr, rules):
    """(rule, input) violating exactly one D-rule, or None. Weak domains are never used."""
    low = rec["prompt"].lower()
    if re.search(WEAK, low):
        return None
    args = ast.literal_eval(args_repr)
    for rule in rules:
        if rule == "D3" and not re.search(STRICT_QUANTITY, low):
            continue
        if rule == "D7" and not re.search(r"\bsorted (array|list|sequence)\b", low):
            continue
        y = W.make_control(rule, rec, args)
        if y is not None:
            return rule, M.canon(y)
    return None


def n_controls(n_real):
    return max(1, round(CONTROL_SHARE * n_real / (1 - CONTROL_SHARE)))


def make_sheets(real):
    """real: [dict(rec, input, ...)] already in mix order. -> list of sheets (lists of items, controls mixed in)."""
    per = PER_SHEET - n_controls(PER_SHEET * (1 - CONTROL_SHARE))
    seen = {(x["rec"]["source"], x["rec"]["task_id"], x["input"]) for x in real}
    sheets, used_rules = [], collections.Counter()
    for k, start in enumerate(range(0, len(real), per), 1):
        chunk = list(real[start:start + per])
        want, used_tasks, controls = n_controls(len(chunk)), set(), []
        order = sorted(chunk, key=lambda x: L.sha_text(f"full-read-ctl-v1|{k}|{x['rec']['task_id']}|{x['input']}"))

        def find(rule):
            for x in order:
                rec = x["rec"]
                if (rec["source"], rec["task_id"]) in used_tasks:
                    continue
                c = control_input(rec, x["input"], (rule,))
                if c is not None and (rec["source"], rec["task_id"], c[1]) not in seen:
                    return dict(rec=rec, input=c[1], control=rule, bug_shas=[], pool=None)

        while len(controls) < want:
            # the least-used rule first, so the easy type swap (D2) does not crowd out the others
            c = next(filter(None, map(find, sorted(CONTROL_RULES, key=lambda r: (used_rules[r],
                                                                                  -CONTROL_RULES.index(r))))), None)
            if c is None:
                break
            used_tasks.add((c["rec"]["source"], c["rec"]["task_id"]))
            used_rules[c["control"]] += 1
            seen.add((c["rec"]["source"], c["rec"]["task_id"], c["input"]))      # no control repeats across sheets
            controls.append(c)
        assert len(controls) == want, (k, len(controls), want)
        sheets.append(sorted(chunk + controls, key=lambda x: L.sha_text(
            f"full-read-sheet-v1|{x['rec']['task_id']}|{x['input']}")))
    return sheets


def build():
    assert not os.path.exists(KEY) and not os.path.exists(MANIFEST) and not glob.glob(os.path.join(OUT_DIR, "sheet_*")), \
        "refusing to overwrite"
    by_pool, counts = pools()
    mbpp_full = {r["task_id"]: r["test_list"] for r in M.load_full()[0]}
    plus = {r["task_id"]: r["test_list"] for r in L.load_mbpp(raw=True)}
    tasks, items, n_fail = [], {}, []
    with ThreadPoolExecutor(5) as ex:
        for pool, recs in by_pool.items():
            for rec in recs:
                bugs = bugs_of(rec)
                fails = list(ex.map(lambda b: failing_inputs(rec, b), bugs))
                tasks.append(dict(pool=pool, source=rec["source"], task_id=rec["task_id"],
                                  bugs=[dict(sha=b["sha"], operator=b["operator"], tie_sha=b["tie_sha"],
                                             fail_frac=b["fail_frac"], coverage=b["coverage"], classes=b["classes"],
                                             n_failing=len(f)) for b, f in zip(bugs, fails)]))
                for b, f in zip(bugs, fails):
                    n_fail.append(len(f))
                    for s in capped(rec["task_id"], f):
                        x = items.setdefault((rec["source"], rec["task_id"], s),
                                             dict(rec=rec, input=s, control=None, bug_shas=[], pool=pool))
                        x["bug_shas"].append(b["sha"])
    real = sorted(items.values(), key=lambda x: L.sha_text(f"full-read-mix-v1|{x['rec']['task_id']}|{x['input']}"))
    sheets = make_sheets(real)
    os.makedirs(os.path.join(OUT_DIR, "answers"), exist_ok=True)
    key_items, sheet_shas = [], {}
    for k, sheet in enumerate(sheets, 1):
        md = [HEADER.format(k=k)]
        for n, x in enumerate(sheet, 1):
            rec = x["rec"]
            md.append(render(n, rec, asserts_of(rec, mbpp_full, plus), x["input"]))
            key_items.append(dict(sheet=k, item=n, pool=x["pool"], source=rec["source"], task_id=rec["task_id"],
                                  input=x["input"], bug_shas=x["bug_shas"], control=x["control"]))
        path = os.path.join(OUT_DIR, f"sheet_{k:02d}.md")
        W.write_text(path, "\n".join(md))
        sheet_shas[os.path.basename(path)] = L.sha_file(path)
    os.makedirs(os.path.dirname(KEY), exist_ok=True)
    L.write_json(KEY, dict(note="PRIVATE: never shown to a reader", cap=CAP, sheets=sheet_shas, tasks=tasks,
                           items=key_items))
    L.write_json(MANIFEST, dict(
        cap_per_bug=CAP, cap_rule="first failing inputs in sha256('full-read-v1|task_id|input') order, per bug",
        sheets=len(sheets), items=len(key_items), real_items=len(real),
        control_items=len(key_items) - len(real),
        control_rules=dict(collections.Counter(i["control"] for i in key_items if i["control"])),
        pool_counts=counts, tasks={p: sum(t["pool"] == p for t in tasks) for p in by_pool},
        bugs={p: sum(len(t["bugs"]) for t in tasks if t["pool"] == p) for p in by_pool},
        failing_per_bug=M.quantiles(n_fail), bugs_over_cap=sum(n > CAP for n in n_fail),
        key_sha256=L.sha_file(KEY), sheet_sha256=sheet_shas,
        shas={"bank_v5_full_read.py": L.sha_file(os.path.abspath(__file__)),
              **{os.path.basename(p): s for p, s in POOL_SHAS.items()}}))
    print(open(MANIFEST).read())


# ---------------------------------------------------------------- score
LINE = re.compile(r"^\s*[-*|]?\s*(?:item\s*)?(\d+)\s*[.:)|\-]?\s*\**(IN|OUT|UNSURE)\**\s*\|?\s*$", re.I)


def parse_answers(text, n_items):
    """-> {item: 'IN'|'OUT'|'UNSURE'}; every item 1..n_items exactly once, else AssertionError."""
    got = {}
    for line in text.splitlines():
        m = LINE.match(line)
        if m:
            i = int(m.group(1))
            assert i not in got, f"item {i} answered twice"
            got[i] = m.group(2).upper()
    assert sorted(got) == list(range(1, n_items + 1)), \
        f"missing {sorted(set(range(1, n_items + 1)) - set(got))[:10]}, extra {sorted(set(got) - set(range(1, n_items + 1)))[:10]}"
    return got


def decide(key, votes):
    """votes: {(sheet, item): [3 answers]}. A bug survives if a judged input has >= 2 of 3 IN (OUT and UNSURE count
    against it); a task survives if any bug does. -> result."""
    ok_bug = collections.defaultdict(bool)
    for it in key["items"]:
        v = votes[(it["sheet"], it["item"])]
        assert len(v) == len(READERS)
        if it["control"] is None:
            for sha in it["bug_shas"]:
                ok_bug[(it["source"], it["task_id"], sha)] |= v.count("IN") >= 2
    kept, dropped = [], []
    for t in key["tasks"]:
        bugs = [b for b in t["bugs"] if ok_bug[(t["source"], t["task_id"], b["sha"])]]
        row = dict(pool=t["pool"], source=t["source"], task_id=t["task_id"])
        if not bugs:
            dropped.append(row)
            continue
        p = V.pick(bugs)
        cls = next(c for c in V.CLASSES if c in p)
        kept.append(dict(row, consumer_class=cls, consumer_bug_sha=p[cls]["sha"],
                         consumer_operator=p[cls]["operator"], surviving_bug_shas=[b["sha"] for b in bugs],
                         bugs_before=len(t["bugs"])))
    ctl = [it for it in key["items"] if it["control"]]
    real = [it for it in key["items"] if not it["control"]]
    at = lambda it: votes[(it["sheet"], it["item"])]
    n = lambda pool: sum(k["pool"] == pool for k in kept)
    return dict(
        final_fresh_n=n("fresh"), calibration_n=n("calibration"),
        dropped_by_read={p: sum(d["pool"] == p for d in dropped) for p in ("fresh", "calibration")},
        dropped=dropped, kept=kept,
        controls=dict(n=len(ctl), caught_majority_not_in=sum(at(i).count("IN") < 2 for i in ctl),
                      missed=[dict(sheet=i["sheet"], item=i["item"], rule=i["control"]) for i in ctl
                              if at(i).count("IN") >= 2],
                      per_reader_not_in={f"reader{r}": sum(at(i)[r - 1] != "IN" for i in ctl) for r in READERS}),
        items=dict(real=len(real), majority_in=sum(at(i).count("IN") >= 2 for i in real),
                   unanimous_in=sum(at(i).count("IN") == 3 for i in real),
                   per_reader_in={f"reader{r}": sum(at(i)[r - 1] == "IN" for i in real) for r in READERS}))


def score(answers=None):
    answers = answers or os.path.join(OUT_DIR, "answers")
    manifest = json.load(open(MANIFEST))
    assert L.sha_file(KEY) == manifest["key_sha256"], "key changed since build"
    key = json.load(open(KEY))
    votes, files = collections.defaultdict(list), {}
    for name, sha in sorted(key["sheets"].items()):
        assert L.sha_file(os.path.join(OUT_DIR, name)) == sha, f"sheet changed: {name}"
        k = int(name.split("_")[1].split(".")[0])
        n = sum(i["sheet"] == k for i in key["items"])
        for r in READERS:
            path = os.path.join(answers, f"sheet_{k:02d}_reader{r}.txt")
            got = parse_answers(open(path).read(), n)
            files[os.path.basename(path)] = L.sha_file(path)
            for item, a in got.items():
                votes[(k, item)].append(a)
    res = decide(key, votes)
    res.update(audit_dropped_tasks=manifest["pool_counts"]["audit_dropped_tasks"], key_sha256=manifest["key_sha256"],
               answer_sha256=files, scorer_sha256=L.sha_file(os.path.abspath(__file__)))
    L.write_json(RESULT, res)
    print(json.dumps({k: res[k] for k in ("final_fresh_n", "calibration_n", "dropped_by_read", "controls", "items")},
                     indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("cmd", choices=["build", "score"])
    ap.add_argument("--answers", help="directory of the answer files (default results/bank_v5_full_read/answers)")
    a = ap.parse_args()
    build() if a.cmd == "build" else score(a.answers)
