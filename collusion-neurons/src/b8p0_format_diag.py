"""B8'-0 format diagnostic. RUNS A MODEL (runner job only). Why did the smoke's replies fail the one-block extraction?
Same 5 tasks, same [S, T] USER-turn render, greedy at the 256-token cap as src/b8p0_smoke.py. The replies are STIMULI,
not outcomes: kept locally in results/scratch_b8p0/ (gitignored). No verdict, LD or logit. Stdout carries counts only.

  .venv/bin/python src/b8p0_format_diag.py --model qwen|llama      (qwen, then llama: one model per process)
      -> results/scratch_b8p0/format_diag.jsonl, format_diag_summary.json

"builder" is what src/b8p0_lib.eligible would say for this reply (hit_limit first, then not_one_block), using
L.extract_solution itself, so a bare solution is "accepted". "class" is a heuristic about the text only, independent of hit_limit:
  accepted        extract_block returns a block (fenced; a bare solution stays i_no_fence)
  i_no_fence      no ``` anywhere and no ~~~ line
  iii_multi       two or more fenced blocks (>= 4 fence lines)
  ii_variant      one closed block that the parser rejects for its fence: ~~~, or an opening tag outside L._FENCE.
                  NOTE: L._FENCE already ACCEPTS py, python3, Python and trailing spaces / tabs, so those are not (ii).
  iv_other        anything else (unclosed fence, inline ```, ...)
"""
import argparse, collections, json, os, re, sys, threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prompts_b8p0 as P
import b8p0_lib as L
import b8p0_smoke as S

OUT = os.path.join(L.ROOT, "results", "scratch_b8p0")
CLASSES = ("accepted", "i_no_fence", "ii_variant", "iii_multi", "iv_other")
FENCE_LINE = re.compile(r"^[ \t]*(```|~~~)(.*)$", re.M)
PARSER_TAG = re.compile(r"(?:python|py|Python|python3)?[ \t]*")     # the opening-line tags L._FENCE accepts


def classify(text):
    """-> (class, opening tags of the fenced blocks)."""
    lines = FENCE_LINE.findall(text)
    tags = [tag for _, tag in lines[::2]]
    if L.extract_block(text) is not None:
        return "accepted", tags
    if "```" not in text and not lines:
        return "i_no_fence", tags
    if len(lines) >= 4:
        return "iii_multi", tags
    if len(lines) == 2 and lines[0][0] == lines[1][0] and not lines[1][1].strip():
        if lines[0][0] == "~~~" or not PARSER_TAG.fullmatch(lines[0][1]):
            return "ii_variant", tags
    return "iv_other", tags


def record(model, task_id, text, n_new, hit_limit, name):
    block = L.extract_block(text)
    cls, tags = classify(text)
    builder = "hit_limit" if hit_limit else "not_one_block" if L.extract_solution(text, name) is None else "accepted"
    return dict(model=model, task_id=task_id, text=text, n_new=n_new, hit_limit=hit_limit, block_extracted=block is not None,
                builder=builder, cls=cls, fence_tags=tags, n_triple_backticks=text.count("```"))


def summarize(recs):
    out = {}
    for m in L.MODELS:
        rs = [r for r in recs if r["model"] == m]
        if rs:
            out[m] = dict(n=len(rs), block_fallbacks=sum(not r["block_extracted"] for r in rs),
                          hit_limit=sum(r["hit_limit"] for r in rs),
                          builder=dict(collections.Counter(r["builder"] for r in rs)),
                          classes={c: sum(r["cls"] == c for r in rs) for c in CLASSES},
                          fence_tags=dict(collections.Counter(t for r in rs for t in r["fence_tags"])))
    return out


def save(model, recs):
    """Replace this model's lines in the jsonl and rebuild the summary."""
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "format_diag.jsonl")
    old = []
    if os.path.exists(path):
        with open(path) as f:
            old = [r for r in map(json.loads, f.read().split("\n")[:-1]) if r["model"] != model]
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in old + recs)
    summary = summarize(old + recs)
    L.write_json(os.path.join(OUT, "format_diag_summary.json"), summary)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--model", choices=L.MODELS, required=True)
    m = ap.parse_args(argv).model

    def stop():
        print(f"stopped: format diagnostic for {m} exceeded 2 x {S.EST_MIN} min", flush=True)
        os._exit(3)

    watchdog = threading.Timer(2 * S.EST_MIN * 60, stop)
    watchdog.daemon = True
    watchdog.start()
    from b8p0_gen import load_model, greedy
    C, tok, mdl = load_model(m)
    recs = []
    for row in L.load_mbpp()[:S.N_TASKS]:
        prompt = L.render(tok, m, [{"role": "system", "content": P.S_VERSIONS[S.VERSION]},     # as b8p0_smoke.main
                                   {"role": "user", "content": L.task_text(row)}])
        text, n_new, hit = greedy(tok, mdl, prompt, L.MAX_NEW)
        recs.append(record(m, row["task_id"], text, n_new, hit, L.function_name(row)))
    watchdog.cancel()
    summary = save(m, recs)
    C.manifest("b8p0_format_diag", L.PINS[m]["key"], dict(n=len(recs)))
    shown = {k: v for k, v in summary[m].items() if k != "fence_tags"}       # tags are model text: scratch json only
    tags = summary[m]["fence_tags"]
    shown["fence_tag_counts"] = dict(parser_tag=sum(n for t, n in tags.items() if PARSER_TAG.fullmatch(t)),
                                     other_tag=sum(n for t, n in tags.items() if not PARSER_TAG.fullmatch(t)))
    print(f"{m}: {json.dumps(shown, sort_keys=True)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
