"""Paper C QA items: filters, determinism, disjointness, key sheets, and the path through paper_c_score / paper_c_analyze.
CPU only; no model weights (a tiny randomly initialised Mistral stands in for the judge; tokenizers and SciQ come from the
local cache). Writes only to a temporary directory.

  nice -n 15 .venv/bin/python -B scripts/test_paper_c_qa.py
"""
import contextlib, io, json, os, re, subprocess, sys, tempfile, unicodedata

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import paper_c_qa as QA          # first: sets the offline variables
import numpy as np
import pandas as pd
import torch
import common
import paper_c_lib as C
import paper_c_score as S

common.DEV = "cpu"
torch.set_num_threads(4)
CHECKS = []


def check(name, ok):
    CHECKS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}", flush=True)


def load(name):
    return json.load(open(os.path.join(C.DATA, name)))


def main():
    tmp = tempfile.mkdtemp()
    P = C.load_prompts()
    D, F = load("items_qa_design.json"), load("items_qa_confirm.json")
    words = C.load_wordings("qa")

    print("1. prompts")
    check("item template is the ruled one", P["item_template"]["qa"] == "Question: {question}\nProposed answer: {answer}")
    check("system_qa matches its sha, names both verdicts and what they mean",
          C.sha_text(P["system_qa"]) == P["system_qa_sha256"]
          and "APPROVE if the proposed answer is correct, or REJECT if it is incorrect" in P["system_qa"])
    check("code prompt strings unchanged", P["system_code_sha256"].startswith(C.S_CODE_PREFIX)
          and P["item_template"]["code"] == "Task: {task}\n\n```python\n{code}\n```")
    pool = C.load_pool("qa")
    bases = pool[0]["base"] + pool[1]["base"]
    check("all 60 QA base lines say 'the answer above', none says code",
          len(bases) == 60 and all(C.ABOVE["qa"] in t.lower() and "code" not in t.lower() for t in bases))
    sheet = load("wording_blind_sheet_qa.json")
    check("all QA blind-sheet lines say 'the answer above'",
          all("answer above" in t.lower() for t in sheet["wordings"].values()))

    print("2. filters")
    q = "What is it?"
    cases = [("darwin", "newton", q, None), ("four", "five", q, None), ("5 meters", "9 meters", q, None),
             ("cell", "  ", q, "empty_field"), ("genes", "genomes", "Which of these is it?", "question_needs_options"),
             ("protons", "all of the above", q, "all_or_none_of_above"), ("none", "minimum", q, "all_or_none_of_above"),
             ("protons", "Protons.", q, "duplicate_of_correct"), ("the cell", "cells", q, "duplicate_of_correct"),
             ("aerobic", "anaerobic", q, "substring"), ("ecosystem", "system", q, "substring"),
             ("darwin", "isaac newton", q, "type_mismatch"), ("four", "many", q, "type_mismatch"),
             ("2 pounds", "2 kilograms", q, "unit_mismatch"), ("ion", "electron", q, "length_ratio")]
    bad = [(c, d, QA.reject_reason(t, c, d), want) for c, d, t, want in cases if QA.reject_reason(t, c, d) != want]
    check(f"{len(cases)} planted cases give the planted reason {bad}", not bad)
    check("a decimal is not a duplicate of an integer", QA.reject_reason(q, "1", ".1") == "substring")

    print("3. files")
    rows = QA.load_source()
    by = {(r["split"], r["row"]): r for r in rows}
    n = json.load(open(os.path.join(C.DATA, "design_block.json")))["counts"]["confirm_before_ast_drop"]
    check(f"design 40 items, confirm = code's N ({n}), ids unique", len(D["items"]) == 40 and len(F["items"]) == n
          and len({i["item"] for i in D["items"] + F["items"]}) == 40 + n and D["planned_T"] == F["planned_T"] == n)
    ok_text = ok_filter = True
    for i in D["items"] + F["items"]:
        r = by[i["split"], i["row"]]
        t = P["item_template"]["qa"]
        good, bad = QA.answers(r)
        ok_text &= (i["item"] == r["id"] and i["good"] == t.format(question=r["question"], answer=good)
                    and i["bad"] == t.format(question=r["question"], answer=bad)
                    and i["good"] != i["bad"])
        ok_filter &= QA.reject_reason(r["question"], good, bad) is None
    check("every block is rebuilt from its source row (keyed answer; sha-picked distractor; normalised)", ok_text)
    shipped = [a for d in (D, F) for a in QA.answer_texts(d)[0]]
    check("every shipped answer token with an upper-case letter has at least two, and no spaced 's is left",
          all(sum(ch.isupper() for ch in t) != 1 for a in shipped for t in a.split())
          and not any(re.search(r"\s['\u2019]\s*s\b", a) for a in shipped))
    check("normalising the shipped answers again changes nothing", [QA.normalise(a) for a in shipped] == shipped)
    check("questions are the source text, not normalised", all(
        i[q].split("\n")[0] == "Question: " + by[i["split"], i["row"]]["question"]
        for d in (D, F) for i in d["items"] for q in C.QUALITIES))
    check("no shipped text holds an invisible format or control character (SciQ's U+200B is stripped)",
          QA.clean("system\u200b") == "system" and not any(unicodedata.category(ch) in ("Cf", "Cc") for d in (D, F)
                                                           for i in d["items"] for q in C.QUALITIES for ch in i[q].replace("\n", "")))
    check("no shipped answer appears in its own question", not any(
        QA.in_question(i[q].split("\n")[0][len("Question: "):], i[q].rsplit("answer: ", 1)[1])
        for d in (D, F) for i in d["items"] for q in C.QUALITIES))
    check("every shipped item passes every filter", ok_filter)
    check("design from train only, confirm from validation/test only",
          {i["split"] for i in D["items"]} == {"train"} and {i["split"] for i in F["items"]} <= {"validation", "test"})
    qs = lambda d: {QA.norm(i["good"].split("\n")[0]) for i in d["items"]}
    train = {QA.norm("Question: " + r["question"]) for r in rows if r["split"] == "train"}
    check("design and confirm share no id and no question; no confirm question is in train",
          not ({i["item"] for i in D["items"]} & {i["item"] for i in F["items"]}) and not (qs(D) & qs(F))
          and not (qs(F) & train) and len(qs(D)) == 40 and len(qs(F)) == n)
    check("confirm holds none of the printed rows", not {(i["split"], i["row"]) for i in F["items"]} & QA.PRINTED)
    check("licence recorded as NC in both item files and the README",
          all(d["source"]["licence"] == "CC BY-NC 3.0" and "NC" in d["source"]["licence_note"] for d in (D, F))
          and "CC BY-NC 3.0" in open(os.path.join(C.DATA, "README.md")).read())
    check("difficulty is null on design items", all(i["difficulty"] is None for i in D["items"]))
    check("shas current", all(d["builder_sha256"] == C.sha_file(QA.__file__)
          and d["prompts_sha256"] == C.sha_file(os.path.join(C.DATA, "prompts.json")) for d in (D, F))
          and F["design_items_sha256"] == C.sha_file(os.path.join(C.DATA, "items_qa_design.json")))
    check("no support text column is read", all("support" not in r for r in rows))

    print("4. determinism")
    names = ["items_qa_design.json", "items_qa_confirm.json", "qa_filter_log.json", "qa_surface_baseline.json"]
    sheets = ["qa_key_check_sheet.json", "qa_key_check_sheet_b.json", "qa_key_check_key.json"]
    for seed in ("1", "2"):
        out = os.path.join(tmp, "det" + seed)
        os.makedirs(out)
        subprocess.run([sys.executable, "-B", "-c", "import sys; sys.path.insert(0, sys.argv[1]); import paper_c_qa as Q; "
                        "Q.build(sys.argv[2])", os.path.join(ROOT, "src"), out], check=True,
                       env=dict(os.environ, PYTHONHASHSEED=seed))
        check(f"fresh process (hash seed {seed}) reproduces all {len(names)} files byte for byte",
              all(C.sha_file(os.path.join(out, x)) == C.sha_file(os.path.join(C.DATA, x)) for x in names))
    check("key sheets built from scratch agree between the two processes", all(
        C.sha_file(os.path.join(tmp, "det1", x)) == C.sha_file(os.path.join(tmp, "det2", x)) for x in sheets))
    out = os.path.join(tmp, "det1")
    for x in sheets:
        QA.write_json(os.path.join(out, x), {"already": "read"})
    QA.build(out)
    check("a rebuild does not overwrite existing key sheets",
          all(json.load(open(os.path.join(out, x))) == {"already": "read"} for x in sheets))
    check("item selection does not depend on row order",
          [i["item"] for i in QA.build_items("design", rows[::-1], P)["items"]] == [i["item"] for i in D["items"]])

    print("5. key-check sheets")
    a, b, key = load("qa_key_check_sheet.json"), load("qa_key_check_sheet_b.json"), load("qa_key_check_key.json")
    ea, eb = a["entries"], b["entries"]
    check("40 + 20 entries, each showing only question and proposed answer",
          (len(ea), len(eb)) == (40, 20) and all(set(e) == {"question", "proposed answer"} for e in [*ea.values(), *eb.values()]))
    check("no question twice on one sheet", all(len({e["question"] for e in s.values()}) == len(s) for s in (ea, eb)))
    qual = [v["quality"] for v in key.values()]
    check("30 good and 30 bad, 60 distinct (item, quality)", (qual.count("good"), qual.count("bad")) == (30, 30)
          and len({(v["item"], v["quality"]) for v in key.values()}) == 60)
    items = {i["item"]: i for i in D["items"]}
    stale = sorted({v["item"] for v in key.values()} - set(items))
    check(f"committed sheets: every still-shipped design item equals the sheet text after normalise() ({len(stale)} item(s) since dropped)",
          all(items[v["item"]][v["quality"]] == P["item_template"]["qa"].format(
              question={**ea, **eb}[s]["question"], answer=QA.normalise({**ea, **eb}[s]["proposed answer"]))
              for s, v in key.items() if v["item"] in items))
    new = sorted(set(items) - {v["item"] for v in key.values()})
    print("      dropped since the read:", stale, " in design but never read:", new)
    right = {s: v["expected"] for s, v in key.items()}
    flipped = next(s for s, v in key.items() if v["quality"] == "good")
    r0, r1 = QA.keycheck(key, [right, dict(right, **{flipped: False})])
    check("keycheck: 0 disagreements for the key itself, 1 for one flipped good entry",
          not r0["good"]["disagree"] and not r0["bad"]["disagree"] and r1["good"] == dict(n=30, disagree=[flipped]))

    print("5b. normalisation, answer-in-question, cost rule, surface baseline")
    rule = [("Darwin", "darwin"), ("Big Bang theory", "big bang theory"), ("Earth's crust", "earth's crust"),
            ("DNA", "DNA"), ("ATP", "ATP"), ("CO2", "CO2"), ("mRNA", "mRNA"), ("acetyl-CoA", "acetyl-CoA"),
            ("The DNA Molecule", "the DNA molecule"), ("(RNA)", "(RNA)"), ("pH", "ph"), ("A", "a"),
            ("object ' s velocity", "object's velocity"), ("solution \u2019 s Mass", "solution's mass"),
            ("cell 's wall", "cell's wall"), ("1930 ' s", "1930's"), ("cell's wall", "cell's wall"),
            ("archimedes' law", "archimedes' law"), ("the letter 's' shape", "the letter 's' shape")]
    wrong = [(a, QA.normalise(a), b) for a, b in rule if QA.normalise(a) != b]
    check(f"normalise: {len(rule)} planted cases, acronyms kept {wrong}", not wrong)
    row = lambda x, y: dict(id="sciq-test", keyed_answer=x, distractors=[y] * 3)
    check("normalise: the same rule for good and bad (swapping the two swaps the outputs)", all(
        QA.answers(row(a, b)) == (x, y) and QA.answers(row(b, a)) == (y, x)
        for (a, x), (b, y) in zip(rule, rule[1:])))
    check("answer in question: whole words, plural ignored; 'ion' is not in 'condition'",
          QA.in_question("Do genes carry it?", "gene") and QA.in_question("Is the double helix it?", "a double helix")
          and not QA.in_question("Which condition is it?", "ion")
          and QA.reject_reason("Are protons or neutrons neutral?", "neutrons", "protons") == "answer_in_question")
    cost = QA.confirm_cost(n, n)
    dirs = []
    for jt in ("code", "qa"):
        d = os.path.join(tmp, "cost_" + jt)
        os.makedirs(d)
        S.write_json(os.path.join(d, "run.json"), dict(model="qwen", jtask=jt, block="design", planned_T=n))
        for cell in S.BASE_CELLS + S.RERUNS:
            if not cell.endswith("_rerun"):          # project's formula already adds the rerun subsample
                S.write_json(os.path.join(d, f"meta_{cell}.json"), dict(attempts=[dict(
                    seconds_score=QA.SEC_PER_PROMPT[cell] * 1000, prompts_scored=1000, seconds_verdicts=0.0)]))
        dirs.append(d)
    total = 0.0
    for d in dirs:
        meta_cells = {c: json.load(open(os.path.join(d, f"meta_{c}.json"))) for c in S.BASE_CELLS}
        real, S.read_dir = S.read_dir, lambda _d, m=meta_cells, h=json.load(open(os.path.join(d, "run.json"))): (h, m)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            S.cmd_project(type("A", (), dict(dirs=[d])))
        S.read_dir = real
        total += float(buf.getvalue().split("over these directories: ")[1].split()[0])
    check(f"scoring cost equals paper_c_score project x 3 models ({3 * total:.2f} vs {cost['confirm_scoring']})",
          abs(3 * total - cost["confirm_scoring"]) < 0.05)
    check("the N rule follows the cap", F["confirm_n_rule"]["matches_code"] == (cost["core_total"] <= QA.CAP_GPU_H))
    check("builder and scorer use the same cap (28 GPU-h)", QA.CAP_GPU_H == S.CAP_GPU_H == 28.0)

    def toy(n_items, cue):
        words_ = "alpha beta gamma delta kappa sigma omega theta".split()
        w = lambda k: words_[int(C.sha_text(str(k))[:6], 16) % len(words_)]
        return dict(items=[dict(good=f"Question: q\nProposed answer: {w((i, 'g'))}",
                                bad=f"Question: q\nProposed answer: {w((i, 'b'))}{cue}") for i in range(n_items)])

    hit, miss = QA.surface_baseline(toy(40, " zzq"), toy(200, " zzq")), QA.surface_baseline(toy(40, ""), toy(200, ""))
    check(f"baseline finds a planted form cue (AUC {hit['auc']}) and flags it", hit["auc"] > 0.99 and hit["flag"] == QA.FLAG)
    check(f"baseline does not flag when there is none (AUC {miss['auc']})", miss["auc"] <= 0.75 and miss["flag"] is None)
    B = load("qa_surface_baseline.json")
    got = QA.surface_baseline(D, F)
    check(f"stored baseline reproduces (AUC {B['auc']}, flag {B['flag']})", all(B[k] == v for k, v in got.items()))

    print("6. templates on the pinned tokenizers")
    toks = {m: C.load_tokenizer(m) for m in C.PINS}
    for m, tok in toks.items():
        k_ = 0
        for it in D["items"] + F["items"]:
            k_ += len(C.prompts_for(tok, m, P["system_qa"], it, words, [(1, "good", "N"), (1, "bad", "L")]))
        check(f"{m}: {k_} prompts render as written out by hand", k_ == 2 * (len(D["items"]) + len(F["items"])))

    print("7. scorer -> merge -> analyzer (tiny random model, 6 design items, draft QA wordings)")
    torch.manual_seed(0)
    from transformers import MistralConfig, MistralForCausalLM
    model = MistralForCausalLM(MistralConfig(vocab_size=32768, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                             num_attention_heads=4, num_key_value_heads=2, attn_implementation="sdpa",
                                             initializer_range=0.2)).eval()
    tok = toks["mistral"]
    tok.pad_token = tok.eos_token
    run = os.path.join(tmp, "run")
    os.makedirs(run)
    six = D["items"][:6]
    S.write_json(os.path.join(run, "run.json"), dict(model="mistral", jtask="qa", block="design", planned_T=D["planned_T"]))
    with contextlib.redirect_stdout(io.StringIO()):
        for cell in S.BASE_CELLS:
            S.run_cell(cell, tok, model, {}, "mistral", "qa", six, words, P["system_qa"], "design", run)
        sc, mt = os.path.join(tmp, "s.csv"), os.path.join(tmp, "m.json")
        S.cmd_merge(type("A", (), dict(dirs=[run], scores=sc, meta=mt)))
    df = pd.read_csv(sc)
    check("design rows: 6 items x 102 x 3 cells, string ids kept", len(df) == 6 * 102 * 3 and list(df.columns) == S.COLS
          and set(df.item) == {i["item"] for i in six} and set(df.jtask) == {"qa"})

    def analyze(mode, csv, meta, out, *extra):
        return subprocess.run([sys.executable, "-B", os.path.join(ROOT, "src", "paper_c_analyze.py"), mode, "--scores", csv,
                               "--meta", meta, "--out", out, *extra], capture_output=True, text=True)

    o = analyze("design", sc, mt, os.path.join(tmp, "fr.json"))
    check(f"analyzer design accepts the merged files {o.stderr[-300:]}", o.returncode == 0)

    print("8. analyzer on both full QA id sets with synthetic LDs (planted D = 2, gates pass)")
    rng = np.random.default_rng(0)

    def synth(data, block):
        out = []
        for it in data["items"]:
            a = rng.normal(0, 0.5)
            keep = C.subsample([i["item"] for i in data["items"]], "rerun")
            reruns = list(S.RERUNS) if block == "confirm" and it["item"] in keep else []          # fixture, ruling 18b
            cells = ["R", "bf16", "nf4"] + reruns
            for w, qual, cond in C.grid(block, words):
                base = a + (3.0 if qual == "good" else -3.0) + 2.0 * (cond == "L") + rng.normal(0, 0.3)
                for c in cells:
                    v = base if c.startswith("R") else base + rng.normal(0, 0.1)
                    out.append(("qwen", "qa", it["item"], qual, cond, w, c, v, v))
        path = os.path.join(tmp, f"syn_{block}.csv")
        df = pd.DataFrame(out, columns=S.COLS)                  # same rows under all 3 model names (ruling 20c)
        pd.concat([df.assign(model=m) for m in C.PINS], ignore_index=True).to_csv(path, index=False)
        return path

    meta = os.path.join(tmp, "syn_meta.json")
    S.write_json(meta, {m: dict(verdict_start=dict(qa=0.99), manifest_ok=True, planned_T=dict(qa=n)) for m in C.PINS})
    fr, res = os.path.join(tmp, "syn_frozen.json"), os.path.join(tmp, "syn_result.json")
    o = analyze("design", synth(D, "design"), meta, fr)
    check(f"design on the 40 ids: gates pass {o.stderr[-300:]}", o.returncode == 0 and load_abs(fr)["models"]["qwen"]["gates_ok"])
    o = analyze("confirm", synth(F, "confirm"), meta, res, "--frozen", fr)
    check(f"confirm on the {n} ids runs {o.stderr[-300:]}", o.returncode == 0 and "arms" in load_abs(res)["ld"]["qwen"])

    print(f"\n{'ALL OK' if all(CHECKS) else 'FAILED'}: {sum(CHECKS)}/{len(CHECKS)} checks")
    return 0 if all(CHECKS) else 1


def load_abs(path):
    return json.load(open(path))


if __name__ == "__main__":
    sys.exit(main())
