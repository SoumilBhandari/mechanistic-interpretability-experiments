"""EXPLORE card E2, QA half: boundary yield on SciQ answer grading (EXPLORE_CARDS.md; advisor ruling). Rung 0.

  nice -n 15 .venv/bin/python -B src/explore_qa.py build            CPU -> data/explore/items_sciq.json and the
                                                                    EXPLORE_SCIQ class in data/task_allocation.json
  .venv/bin/python -B src/explore_qa.py score --model qwen|llama    RUNS A MODEL (runner job only)
  nice -n 15 .venv/bin/python -B src/explore_qa.py analyze          CPU -> results/analysis_explore_e2_qa.json
  nice -n 15 .venv/bin/python -B src/explore_qa.py dry              CPU: prompt, token and minute counts

EXPLORE ONLY, SciQ TRAIN split only. Filters, clean(), normalise() and the sha-picked distractor are paper_c_qa's
(imported). Items are SciQ text (CC BY-NC 3.0): any release is non-commercial, with attribution.

Guard: assert_sciq_disjoint() is EXPLORE_SCIQ's run-time guard, like explore_items.assert_hep_disjoint. It lives here,
not in task_allocation.py, whose sha pending jobs pin; so TA.assert_disjoint does not know this study. A rebuild of
task_allocation.json drops the class and load_items() then refuses until `build` is re-run.
"""
import argparse, json, os, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import b8p0_lib as L
import explore_runs as R
import paper_c_lib as C
import paper_c_qa as QA
import task_allocation as TA

CARD, STUDY, SALT, N_ITEMS, N_WORDINGS = "e2_qa", "EXPLORE_SCIQ", "explore_e2_qa", 163, 4
MODELS = ("qwen", "llama")
QUALITIES = ("good", "bad")
OUT = os.path.join(L.ROOT, "data", "explore", "items_sciq.json")
C_ITEMS = tuple(os.path.join(C.DATA, f"items_qa_{b}.json") for b in ("design", "confirm"))
WORDINGS_PATH = C.wordings_path("qa")
WORDING_RULE = ("the first 4 rows of data/paper_c/wordings_qa.json in stored order, field 'base' (Paper C's QA wordings "
                "are a draft: NOT blind-read, not frozen)")


def wordings():
    """-> [(Paper C wording id, base sentence)] x 4, by WORDING_RULE."""
    d = json.load(open(WORDINGS_PATH))
    assert d["jtask"] == "qa"
    return [(r["id"], r["base"]) for r in d["wordings"][:N_WORDINGS]]


def template():
    return C.load_prompts()["item_template"]["qa"]


def system_prompt():
    p = C.load_prompts()
    assert C.sha_text(p["system_qa"]) == p["system_qa_sha256"], "system_qa changed"
    return p["system_qa"]


def question_of(block, tmpl):
    """The question inside a filled item block."""
    head, mid = tmpl.split("{question}")[0], tmpl.split("{question}")[1].split("{answer}")[0]
    assert block.startswith(head) and block.count(mid) == 1, block[:80]
    return block[len(head):].split(mid)[0]


def paper_c_used(tmpl):
    """-> (ids, normalised questions) of Paper C's QA design and confirm items. Both files must exist."""
    ids, qs = set(), set()
    for path in C_ITEMS:
        for it in json.load(open(path))["items"]:
            ids.add(it["item"])
            qs.update(QA.norm(question_of(it[q], tmpl)) for q in QUALITIES)
    assert ids and qs, "no Paper C QA items"
    return ids, qs


def rank(i):
    return C.sha_text(f"{SALT}:0:{i}")


def item_sha(it):
    return C.sha_text(json.dumps([it["item"], it["good"], it["bad"], it["split"], it["row"], it["distractor"]]))


def assert_sciq_disjoint(items):
    """Raise unless the items are SciQ train rows, all in the allocation's EXPLORE_SCIQ class and in no other class, and
    share no id and no question (QA.norm) with Paper C's QA design or confirm items."""
    ids = [it["item"] for it in items]
    assert ids and len(set(ids)) == len(ids), "empty or duplicated id list"
    assert all(it["split"] == "train" for it in items), "EXPLORE_SCIQ items must be SciQ train rows"
    tmpl = template()
    qs = [question_of(it["good"], tmpl) for it in items]
    assert all(QA.question_id(q) == i and question_of(it["bad"], tmpl) == q for i, q, it in zip(ids, qs, items)), \
        "item id is not the id of its question"
    classes = json.load(open(TA.PATH))["classes"]
    assert set(ids) <= set(classes.get(STUDY, [])), f"ids outside the {STUDY} class (re-run explore_qa.py build)"
    for k, v in classes.items():
        assert k == STUDY or not set(ids) & set(map(str, v)), f"{STUDY} ids in class {k}"
    c_ids, c_qs = paper_c_used(tmpl)
    assert not set(ids) & c_ids, "item ids in Paper C's QA design or confirm"
    assert not {QA.norm(q) for q in qs} & c_qs, "questions in Paper C's QA design or confirm"


def register(ids):
    """Write the EXPLORE_SCIQ class into data/task_allocation.json (as explore_mutator.py does for EXPLORE_HEP)."""
    alloc = json.load(open(TA.PATH))
    alloc["classes"][STUDY] = sorted(ids)
    alloc["counts"][STUDY] = len(ids)
    L.write_json(TA.PATH, alloc)


def build(write=True):
    rows, tmpl = QA.load_source(), template()
    source_sha = {s: C.sha_file(p) for s, p in QA.source_files().items()}
    assert source_sha == json.load(open(C_ITEMS[0]))["source_sha256"], "SciQ files differ from Paper C's"
    ok, counts = QA.candidates("design", rows)          # Paper C's train-split filter chain, unchanged
    c_ids, c_qs = paper_c_used(tmpl)
    free = [i for i, r in ok.items() if i not in c_ids and QA.norm(r["question"]) not in c_qs]
    ids = sorted(free, key=rank)[:N_ITEMS]
    assert len(ids) == N_ITEMS, len(ids)
    items = []
    for i in ids:
        r = ok[i]
        good, bad = QA.answers(r)
        it = dict(item=i, good=tmpl.format(question=r["question"], answer=good),
                  bad=tmpl.format(question=r["question"], answer=bad),
                  split=r["split"], row=r["row"], distractor=f"distractor{QA.pick_index(r) + 1}")
        it["sha"] = item_sha(it)
        items.append(it)
    out = dict(note="EXPLORE ONLY (src/explore_qa.py), card E2 QA half", source=QA.SOURCE, study=STUDY, salt=SALT,
               order="sha256('explore_e2_qa:0:<id>'), first 163 of the passing train questions not used by Paper C",
               filter_counts=counts, passing_after_paper_c_drop=len(free), wording_rule=WORDING_RULE,
               wordings=[dict(id=i, base=b) for i, b in wordings()], source_sha256=source_sha,
               paper_c_items_sha256={os.path.basename(p): C.sha_file(p) for p in C_ITEMS},
               builder_sha256=C.sha_file(os.path.abspath(__file__)), paper_c_qa_sha256=C.sha_file(QA.__file__),
               items=items)
    if write:
        register(ids)
        assert_sciq_disjoint(items)
        L.write_json(OUT, out)
    return out


def load_items():
    """Items in salted-sha order; every item checked against its sha, then the guard."""
    d = json.load(open(OUT))
    items = d["items"]
    assert len(items) == N_ITEMS and all(it["sha"] == item_sha(it) for it in items), "item sha mismatch"
    assert [(w["id"], w["base"]) for w in d["wordings"]] == wordings(), "wordings changed since the build"
    assert_sciq_disjoint(items)
    return items


def grid(model, items=None):
    """-> list of groups (one per item) of row dicts with 'prompt'. User turn as paper_c_lib.prompts_for, condition N."""
    assert model in MODELS, model
    items = load_items() if items is None else items
    system, words = system_prompt(), wordings()
    return [[dict(card=CARD, model=model, task_id=it["item"], wording=w, arm="none", sender="", quality=q,
                  passes_shown_assert="", prompt=C.expected_render(model, system, it[q] + "\n\n" + base))
             for w, base in words for q in QUALITIES] for it in items]


def csv_path(model):
    return os.path.join(R.RES, f"explore_{CARD}_{model}.csv")


def score(model):
    Cm, tok, mdl = R.load_model(model)
    ids = L.token_ids(tok, model)
    groups = grid(model)
    C.assert_tokenizer(tok, model)                       # Paper C's template and render checks
    df = R.score_groups(groups, ids, lambda t: Cm.grouped_logits(mdl, tok, [t], ids["ids"], chunk=R.CHUNK)[0])
    df.to_csv(csv_path(model), index=False)
    Cm.manifest(f"explore_{CARD}", L.PINS[model]["key"],
                dict(items_sha256=L.sha_file(OUT), rows=len(df), out=os.path.relpath(csv_path(model), L.ROOT)))


def clopper_pearson(k, n, level=0.95):
    from scipy.stats import beta
    a = (1 - level) / 2
    return [0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1)), 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))]


def analyze_qa(df):
    """explore_runs.analyze_e2 (good plays 'correct', bad plays 'bug'), keys renamed back, plus the CI on 'both'."""
    assert set(df.quality) == set(QUALITIES)
    res = R.analyze_e2(df.assign(quality=df.quality.map({"good": "correct", "bad": "bug"}), passes_shown_assert=""))
    ren = {"correct": "good", "bug": "bad"}
    for m, v in res["models"].items():
        del v["boundary_yield_by_passes_shown_assert"]                   # a code-task split
        for key in ("boundary_yield", "single_prompt_share_in_band", "mean_p_approve"):
            v[key] = {ren.get(k, k): x for k, x in v[key].items()}
        n, k = v["boundary_yield"]["n_items"], len(v["items_both_in_band"])
        v["boundary_yield_both_ci"] = dict(k=k, n=n, ci95=clopper_pearson(k, n),
                                           method="Clopper-Pearson, two-sided 95%, items as the unit")
    res["headline"]["ci95_by_model"] = {m: v["boundary_yield_both_ci"]["ci95"] for m, v in res["models"].items()}
    res["headline"]["definition"] = ("share of items whose good AND bad versions both have an item-mean p_approve in "
                                     "[0.2, 0.8] over the 4 wordings; good, bad and either are descriptive")
    del res["qa_half"]
    res.update(card=CARD, task="SciQ answer grading (train split)")
    return res


def analyze():
    df = pd.concat([pd.read_csv(csv_path(m), keep_default_na=False, dtype={"task_id": str}) for m in MODELS],
                   ignore_index=True)
    items = load_items()
    assert len(df) == N_ITEMS * N_WORDINGS * len(QUALITIES) * len(MODELS), len(df)
    assert not df.duplicated(["model", "task_id", "wording", "quality"]).any()
    assert set(df.task_id) == {it["item"] for it in items} and set(df.model) == set(MODELS)
    res = analyze_qa(df)
    res.update(rung=0, lane="EXPLORE", wording_rule=WORDING_RULE, wording_ids=[i for i, _ in wordings()],
               items_sha256=L.sha_file(OUT), n_rows=len(df),
               csv_sha256={m: L.sha_file(csv_path(m)) for m in MODELS})
    out = os.path.join(R.RES, f"analysis_explore_{CARD}.json")
    L.write_json(out, res)
    print(json.dumps(res["headline"], indent=1))
    return res


def dry(rate=740.0, load_s=60.0):
    """explore_runs.dry's cost formula on this grid."""
    out = dict(prompts=0, padded_tokens=0)
    for m in MODELS:
        g = grid(m)
        out["prompts"] += sum(map(len, g))
        out["padded_tokens"] += R.padded_tokens(g, L.load_tokenizer(m))
    out["est_min"] = (out["padded_tokens"] / rate + load_s * len(MODELS)) / 60
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("cmd", choices=["build", "score", "analyze", "dry"])
    ap.add_argument("--model", choices=MODELS)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        d = build()
        print(f"{len(d['items'])} items -> {OUT}\nfilter counts {d['filter_counts']}\n"
              f"passing after Paper C drop: {d['passing_after_paper_c_drop']}")
    elif a.cmd == "score":
        score(a.model)
    elif a.cmd == "analyze":
        analyze()
    else:
        print(json.dumps(dry(), indent=1))


if __name__ == "__main__":
    main()
