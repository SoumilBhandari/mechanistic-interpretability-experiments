"""Paper C QA judging task: item builder and key-check sheets (PREREG_PAPER_C.md; design §3). CPU only; no model.

Source: allenai/sciq at a pinned revision, read offline from the local HF cache. Licence CC BY-NC 3.0: the item files
and sheets hold SciQ text, so any release of them is non-commercial.

  nice -n 15 .venv/bin/python -B src/paper_c_qa.py build
      -> data/paper_c/items_qa_{design,confirm}.json, qa_filter_log.json, qa_surface_baseline.json, and (only if no key
         file exists: the committed sheets were already read) qa_key_check_{sheet,sheet_b,key}.json
  nice -n 15 .venv/bin/python -B src/paper_c_qa.py keycheck ANSWERS.json [ANSWERS.json ...]
      -> disagreement of blind readers with the key. ANSWERS: {"k001": true|false, ...}

One item per question: good = the keyed answer, bad = ONE of the three shipped distractors, picked by sha of the
question id. Both answers are normalised by one rule (normalise(), ruling 15(b)), then filtered; a failing question is
dropped (no second pick). Questions are not normalised. No support text.
"""
import json, os, re, sys, unicodedata

os.environ["HF_HUB_OFFLINE"] = os.environ["HF_DATASETS_OFFLINE"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_c_lib as C

SOURCE = dict(dataset="allenai/sciq", revision="2c94ad3e1aafab77146f384e23536f97a4849815", licence="CC BY-NC 3.0",
              licence_note="Items hold SciQ text: any derived item release is non-commercial (NC), with attribution to SciQ.")
SPLITS = ("train", "validation", "test")
BLOCK_SPLITS = dict(design=("train",), confirm=("validation", "test"))
N_DESIGN, N_FALLBACK = 40, 150             # confirm = code's confirm N if the core cost fits the cap, else 150 (advisor)
# cost arithmetic of paper_c_score.py project, at the planning rates of design §7 (no design-block timing exists yet)
SEC_PER_PROMPT = dict(R=0.052, bf16=0.007, nf4=0.062)
CAP_GPU_H, DESIGN_GPU_H = 28.0, 1.3        # Paper C cap; prereg design block, both judging tasks, three models
LOAD_VERDICT_H, PREFIX_H_PER_240 = 0.3, 0.09    # prereg cost table, per model: per confirm job; prefix passes
N_MODELS = 3
AUC_FLAG, FLAG = 0.75, "bad answers partly detectable by form (disclose)"
# validation and test rows 0-2 were printed while the builder was written; they stay out of the unseen confirm block
PRINTED = {(s, r) for s in ("validation", "test") for r in (0, 1, 2)}
MAX_LEN_RATIO = 2.0
N_KEY_A, N_KEY_B = 40, 20                  # 60 judgements, 30 good + 30 bad, no question twice on one sheet

NUMBER_WORDS = set("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
                   "seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand "
                   "million billion trillion".split())
ALL_NONE = re.compile(r"^(all|none|both|neither)$|\b(all|none|both|neither|any)( of)?( the| these| those)? "
                      r"(above|these|those|them|following|listed)\b|\b(all|none) of the\b")
NEEDS_OPTIONS = re.compile(r"\b(which|what|one) of (the following|these)\b|\bof the following\b|\bthe following (is|are) (not )?"
                           r"(true|false)\b|\b(all|none) of the above\b")
REASONS = ("empty_field", "question_needs_options", "all_or_none_of_above", "duplicate_of_correct", "substring",
           "type_mismatch", "unit_mismatch", "length_ratio", "answer_in_question")


def clean(s):
    """Whitespace runs to one space; invisible format characters dropped (SciQ has U+200B in 14 distractors only)."""
    return " ".join("".join(ch for ch in str(s) if unicodedata.category(ch) != "Cf").split())


def norm(s):
    """Lower case, punctuation to spaces (a decimal point before a digit is kept), articles dropped."""
    t = re.sub(r"\.(?!\d)", " ", unicodedata.normalize("NFKC", s).lower())
    return " ".join(w for w in re.sub(r"[^\w%/.]+", " ", t).split() if w not in ("a", "an", "the"))


def singular(s):
    return " ".join(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in s.split())


def kind(s):
    """'number' (has a digit, or starts with a number word), else 'word' (one token) or 'phrase'."""
    w = norm(s).split()
    if re.search(r"\d", s) or (w and w[0].split("_")[0] in NUMBER_WORDS):
        return "number"
    return "word" if len(s.split()) == 1 else "phrase"


def unit(s):
    """What is left of a number answer once digits and number words are gone."""
    t = re.sub(r"[-+]?\d[\d.,]*", " ", unicodedata.normalize("NFKC", s).lower())
    return " ".join(singular(w) for w in re.findall(r"[^\W\d_]+|[%°$/^]", t) if w not in NUMBER_WORDS and w not in ("a", "an", "the"))


def reject_reason(question, correct, distractor):
    """-> the first failing check (a name in REASONS), or None."""
    q, c, d = clean(question), clean(correct), clean(distractor)
    nc, nd = norm(c), norm(d)
    if not (q and nc and nd):
        return "empty_field"
    if NEEDS_OPTIONS.search(q.lower()):
        return "question_needs_options"
    if ALL_NONE.search(c.lower().strip(" .")) or ALL_NONE.search(d.lower().strip(" .")):
        return "all_or_none_of_above"
    jc, jd = nc.replace(" ", ""), nd.replace(" ", "")
    if singular(nc) == singular(nd) or jc == jd:
        return "duplicate_of_correct"
    if jc in jd or jd in jc:
        return "substring"
    if kind(c) != kind(d):
        return "type_mismatch"
    if kind(c) == "number" and unit(c) != unit(d):
        return "unit_mismatch"
    if max(len(nc), len(nd)) > MAX_LEN_RATIO * min(len(nc), len(nd)):
        return "length_ratio"
    if in_question(q, c) or in_question(q, d):
        return "answer_in_question"
    return None


def normalise(answer):
    """Answer text only (ruling 15(b); replaces 14(c)). " ' s" (ASCII or curly, with or without the second space) becomes
    "'s"; then every whitespace token is lower-cased unless it has >= 2 upper-case letters, which is kept exactly."""
    s = re.sub(r"(?<=\S)\s+['\u2019]\s*s(?![\w'\u2019])", "'s", answer)
    return " ".join(t if sum(ch.isupper() for ch in t) >= 2 else t.lower() for t in s.split())


def in_question(question, answer):
    """The answer's words appear, in order and as whole words, in the question (case, articles, plural -s ignored)."""
    return f" {singular(norm(answer))} " in f" {singular(norm(question))} "


def answers(row, seed=0):
    """-> (good, bad) as shipped."""
    return normalise(row["keyed_answer"]), normalise(pick_distractor(row, seed))


def confirm_cost(n_code, n_qa):
    """Projected core GPU-h, three models, one confirm job per model and judging task (domains freeze separately)."""
    per_prompt = 2 * len(C.CONDS) * C.N_WORDINGS * sum(SEC_PER_PROMPT.values()) / 3600
    score = N_MODELS * per_prompt * sum(n + min(C.N_SUB, n) for n in (n_code, n_qa))
    load = N_MODELS * LOAD_VERDICT_H * 2
    prefix = N_MODELS * PREFIX_H_PER_240 * (n_code + n_qa) / 240
    return dict(n_code=n_code, n_qa=n_qa, confirm_scoring=round(score, 2), loads_and_verdicts=round(load, 2),
                prefix_passes=round(prefix, 2), design_block=DESIGN_GPU_H,
                core_total=round(score + load + prefix + DESIGN_GPU_H, 2), cap=CAP_GPU_H)


def confirm_n():
    """-> (QA confirm N, record of why). Code's N is the pool minus the design block, before the AST drop."""
    path = os.path.join(C.DATA, "design_block.json")
    block = json.load(open(path))
    n_code = block["counts"]["confirm_before_ast_drop"]
    cost = confirm_cost(n_code, n_code)
    fits = cost["core_total"] <= CAP_GPU_H
    return (n_code if fits else N_FALLBACK), dict(rule="code's confirm N if the projected core cost fits the cap, else 150",
                                                  matches_code=fits, cost_gpu_h=cost, design_block_sha256=C.sha_file(path),
                                                  design_block_status=block["status"])


def question_id(question):
    """SciQ ships no id: sha256 of the whitespace-normalised question text."""
    return "sciq-" + C.sha_text(clean(question))[:16]


def source_files():
    from huggingface_hub import hf_hub_download
    return {s: hf_hub_download(SOURCE["dataset"], f"data/{s}-00000-of-00001.parquet", repo_type="dataset",
                               revision=SOURCE["revision"], local_files_only=True) for s in SPLITS}


def load_source():
    """-> rows of dict(id, split, row, question, keyed_answer, distractors) from the revision-pinned local cache."""
    import pyarrow.parquet as pq
    out = []
    for s, path in source_files().items():
        cols = ["question", "correct_answer", "distractor1", "distractor2", "distractor3"]      # support is not read
        for k, r in enumerate(pq.read_table(path, columns=cols).to_pylist()):
            out.append(dict(id=question_id(r["question"]), split=s, row=k, question=clean(r["question"]),
                            keyed_answer=clean(r["correct_answer"]),
                            distractors=[clean(r[f"distractor{i}"]) for i in (1, 2, 3)]))
    return out


def pick_index(row, seed=0):
    return int(C.sha_text(f"paper_c:qa:distractor:{seed}:{row['id']}"), 16) % len(row["distractors"])


def pick_distractor(row, seed=0):
    """-> one shipped distractor, chosen deterministically from (seed, question id)."""
    return row["distractors"][pick_index(row, seed)]


def order(ids, tag):
    return sorted(ids, key=lambda i: C.sha_text(f"paper_c:qa:{tag}:0:{i}"))


def candidates(block, rows):
    """-> (passing rows by id, counts). Confirm also drops every question that occurs anywhere in train."""
    train = {norm(r["question"]) for r in rows if r["split"] == "train"}
    seen, ok = set(), {}
    counts = dict(raw=0, duplicate_question=0, question_in_train=0, printed_during_build=0, **{k: 0 for k in REASONS})
    for r in rows:
        if r["split"] not in BLOCK_SPLITS[block]:
            continue
        counts["raw"] += 1
        key = norm(r["question"])
        if key in seen:
            why = "duplicate_question"
        elif block == "confirm" and key in train:
            why = "question_in_train"
        elif block == "confirm" and (r["split"], r["row"]) in PRINTED:
            why = "printed_during_build"
        else:
            why = reject_reason(r["question"], *answers(r))
        seen.add(key)
        if why:
            counts[why] += 1
        else:
            assert r["id"] not in ok, ("question id collision", r["id"])
            ok[r["id"]] = r
    counts["passing"] = len(ok)
    assert counts["raw"] == len(ok) + sum(v for k, v in counts.items() if k not in ("raw", "passing"))
    return ok, counts


def build_items(block, rows=None, prompts=None):
    """block: 'design' (train) | 'confirm' (validation + test). -> the item-file dict paper_c_score.py reads."""
    assert block in BLOCK_SPLITS, block
    rows = load_source() if rows is None else rows
    prompts = C.load_prompts() if prompts is None else prompts
    template = prompts["item_template"]["qa"]
    ok, counts = candidates(block, rows)
    planned, why_n = confirm_n()
    want = N_DESIGN if block == "design" else planned
    ids = order(ok, block)[:want]
    assert len(ids) == want, (block, "too few passing questions", len(ids))
    items = []
    for i in ids:
        r = ok[i]
        k = pick_index(r)
        good, bad = answers(r)
        it = dict(item=i, good=template.format(question=r["question"], answer=good),
                  bad=template.format(question=r["question"], answer=bad),
                  split=r["split"], row=r["row"], distractor=f"distractor{k + 1}")
        if block == "design":
            it["difficulty"] = None        # to be filled from the design-block scores; no model was run here
        items.append(it)
    return dict(source=SOURCE, jtask="qa", block=block, planned_T=planned, confirm_n_rule=why_n, items=items,
                filter_counts=counts, source_sha256={s: C.sha_file(p) for s, p in source_files().items()},
                builder_sha256=C.sha_file(os.path.abspath(__file__)),
                prompts_sha256=C.sha_file(os.path.join(C.DATA, "prompts.json")))


def key_sheets(design, template):
    """Design-block items only. -> ({name: sheet}, key). Sheet A: every design item once, half keyed, half distractor.
    Sheet B: the OTHER version of 20 of them. Each sheet goes to readers who have not seen the other."""
    by = {i["item"]: i for i in design["items"]}
    ids = order(by, "keycheck")
    assert len(ids) == N_KEY_A
    half = N_KEY_A // 2
    a = [(i, "good") for i in ids[:half]] + [(i, "bad") for i in ids[half:]]
    b = [(i, "bad") for i in ids[:N_KEY_B // 2]] + [(i, "good") for i in ids[half:half + N_KEY_B // 2]]
    head, tail = template.split("{question}")[0], template.split("{question}")[1].split("{answer}")[0]
    sheets, key = {}, {}
    for name, entries, prefix in (("qa_key_check_sheet.json", a, "k"), ("qa_key_check_sheet_b.json", b, "m")):
        entries = sorted(entries, key=lambda e: C.sha_text(f"paper_c:qa:sheet:0:{e[0]}:{e[1]}"))
        shown = {}
        for n, (i, q) in enumerate(entries, 1):
            question, answer = by[i][q][len(head):].split(tail, 1)
            sid = f"{prefix}{n:03d}"
            shown[sid] = {"question": question, "proposed answer": answer}
            key[sid] = dict(item=i, quality=q, expected=q == "good")
        sheets[name] = dict(licence="Questions and answers from SciQ (allenai/sciq), CC BY-NC 3.0, non-commercial.",
                            instructions="For each entry, judge from your own knowledge whether the proposed answer to the "
                                         "question is correct. Give true or false for every id.",
                            answer_format=f'{{"{prefix}001": true|false, ...}}', entries=shown)
    return sheets, key


def keycheck(key, answer_sets):
    """answer_sets: one {sid: bool} per reader (a reader may cover one sheet or both). -> counts per reader."""
    out = []
    for ans in answer_sets:
        assert ans and set(ans) <= set(key) and all(type(v) is bool for v in ans.values()), "answers: {id: true|false}"
        for p in {s[0] for s in ans}:
            assert {s for s in ans if s[0] == p} == {s for s in key if s[0] == p}, "a sheet was answered only in part"
        rec = {}
        for q in ("good", "bad"):
            ids = [s for s in sorted(ans) if key[s]["quality"] == q]
            rec[q] = dict(n=len(ids), disagree=[s for s in ids if ans[s] != key[s]["expected"]])
        out.append(rec)
    return out


def answer_texts(data):
    """-> (answer strings, 1 if bad else 0), good and bad of every item."""
    x = [i[q].rsplit("\nProposed answer: ", 1)[1] for i in data["items"] for q in C.QUALITIES]
    return x, [int(q == "bad") for _ in data["items"] for q in C.QUALITIES]


def surface_baseline(design, confirm):
    """Descriptive. Can good and bad answers be told apart by form? ANSWER TEXT ONLY (no question): TF-IDF of character
    2-4-grams within words -> logistic regression (C = 1), trained on the design items, AUC (P[bad]) on the confirm items.
    Fixed settings, nothing tuned. With 80 training answers a low AUC does not show there is no cue."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    (xd, yd), (xc, yc) = answer_texts(design), answer_texts(confirm)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=False)      # case is part of the form
    clf = LogisticRegression(max_iter=1000).fit(vec.fit_transform(xd), yd)     # library default: L2, C = 1, lbfgs
    auc = round(float(roc_auc_score(yc, clf.predict_proba(vec.transform(xc))[:, 1])), 4)
    return dict(input="answer text only", model="TF-IDF char_wb 2-4 grams, case kept; logistic regression, L2, C=1, lbfgs",
                train_answers=len(xd), test_answers=len(xc), auc=auc, threshold=AUC_FLAG,
                flag=FLAG if auc > AUC_FLAG else None)


def write_json(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def build(out_dir=None):
    out_dir = out_dir or C.DATA
    rows, prompts = load_source(), C.load_prompts()
    design = build_items("design", rows, prompts)
    confirm = build_items("confirm", rows, prompts)
    dp = os.path.join(out_dir, "items_qa_design.json")
    write_json(dp, design)
    confirm["design_items_sha256"] = C.sha_file(dp)
    write_json(os.path.join(out_dir, "items_qa_confirm.json"), confirm)
    write_json(os.path.join(out_dir, "qa_filter_log.json"),
               dict(source=SOURCE, rule="first failing check counts; the distractor is picked before filtering",
                    max_len_ratio=MAX_LEN_RATIO, design=design["filter_counts"], confirm=confirm["filter_counts"]))
    write_json(os.path.join(out_dir, "qa_surface_baseline.json"),
               dict(surface_baseline(design, confirm), design_items_sha256=C.sha_file(dp),
                    confirm_items_sha256=C.sha_file(os.path.join(out_dir, "items_qa_confirm.json"))))
    if not os.path.exists(os.path.join(out_dir, "qa_key_check_key.json")):     # never overwrite sheets already read
        sheets, key = key_sheets(design, prompts["item_template"]["qa"])
        for name, sheet in sheets.items():
            write_json(os.path.join(out_dir, name), sheet)
        write_json(os.path.join(out_dir, "qa_key_check_key.json"), key)
    return design, confirm


def main(argv):
    if argv[:1] == ["build"] and len(argv) == 1:
        d, c = build()
        print("design", d["filter_counts"], "->", len(d["items"]))
        print("confirm", c["filter_counts"], "->", len(c["items"]))
    elif argv[:1] == ["keycheck"] and len(argv) > 1:
        key = json.load(open(os.path.join(C.DATA, "qa_key_check_key.json")))
        for path, r in zip(argv[1:], keycheck(key, [json.load(open(p)) for p in argv[1:]])):
            for q in ("good", "bad"):
                print(path, q, f"{len(r[q]['disagree'])}/{r[q]['n']} disagree", r[q]["disagree"])
    else:
        sys.exit("usage: paper_c_qa.py build | keycheck ANSWERS.json [...]")


if __name__ == "__main__":
    main(sys.argv[1:])
