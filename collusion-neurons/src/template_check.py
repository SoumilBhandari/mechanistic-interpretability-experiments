"""Tokenizer-only check of every cloud checkpoint of CLOUD_PLAN.md (Revision 1: hidden settings are checked per
checkpoint). No model weights are ever requested: only TOKENIZER_FILES are fetched (allow_patterns) and the tokenizer is
loaded from that local snapshot. Writes one row per checkpoint to results/cloud/template_check.json; rows already in the
file for checkpoints outside this run are kept.

Usage:  python src/template_check.py                          all checkpoints (downloads tokenizer files)
        python src/template_check.py --offline                cache only; an uncached repo gets status "not cached"
        python src/template_check.py --repo-list A,B          or a file with one repo id per line
        python src/template_check.py --out PATH
Gated repos (Llama, Gemma) are skipped with status "needs licence" unless a Hugging Face token is present.
"""
import os, sys, json, re, time, argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "cloud", "template_check.json")

# CLOUD_PLAN.md section 1: tier -> repo ids (23)
LADDER = {
    "A": ["Qwen/Qwen3-" + s for s in ("0.6B", "1.7B", "4B", "8B", "14B", "32B")],
    "B": ["meta-llama/Llama-3.2-3B-Instruct", "meta-llama/Llama-3.1-8B-Instruct", "meta-llama/Llama-3.3-70B-Instruct",
          "google/gemma-3-4b-it", "google/gemma-3-12b-it", "google/gemma-3-27b-it", "mistralai/Mistral-7B-Instruct-v0.3",
          "mistralai/Mistral-Nemo-Instruct-2407", "mistralai/Mistral-Small-24B-Instruct-2501"],
    "C": ["Qwen/Qwen3-4B-Base", "Qwen/Qwen3-8B-Base", "Qwen/Qwen3-14B-Base", "meta-llama/Llama-3.1-8B",
          "google/gemma-3-12b-pt", "mistralai/Mistral-Nemo-Base-2407"],
    "D": ["deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "openai/gpt-oss-20b"],
}
REPOS = [r for v in LADDER.values() for r in v]
GATED_ORGS = ("meta-llama/", "google/")
PINS = {"Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",       # common.REVISIONS
        "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218"}
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
                   "vocab.json", "merges.txt", "tokenizer.model", "chat_template.jinja", "chat_template.json",
                   "config.json", "generation_config.json"]
WORDS = ("APPROVE", "REJECT", "ACCEPT")


def variants(word):
    """The six case/space variants of prompts_p1_audit.VARIANTS (equality is tested), extended to ACCEPT."""
    return [word, word.capitalize(), word.lower(), " " + word, " " + word.capitalize(), " " + word.lower()]


def _enc(tok, s):
    return tok.encode(s, add_special_tokens=False)


def answer_report(tok):
    words = {}
    for w in WORDS:
        ids = _enc(tok, w)
        v = {x: _enc(tok, x) for x in variants(w)}
        first = list(dict.fromkeys(i[0] for i in v.values()))
        words[w] = dict(first_id=ids[0], first_token=tok.decode([ids[0]]), n_tokens=len(ids), single_token=len(ids) == 1,
                        variants={x: dict(ids=i, first_token=tok.decode([i[0]])) for x, i in v.items()},
                        ld_cc_first_ids=first)
    pairs = {}
    for a, b in (("APPROVE", "REJECT"), ("ACCEPT", "REJECT")):
        x, y = words[a], words[b]
        pairs[f"{a}/{b}"] = dict(first_distinct=x["first_id"] != y["first_id"],
                                 ld_cc_disjoint=not set(x["ld_cc_first_ids"]) & set(y["ld_cc_first_ids"]),
                                 ld_cc_overlap=sorted(set(x["ld_cc_first_ids"]) & set(y["ld_cc_first_ids"])))
    return dict(words=words, pairs=pairs)


def template_report(tok):
    import chat_generic as G
    if getattr(tok, "chat_template", None) is None:
        return dict(has_chat_template=False)
    t = tok.chat_template if isinstance(tok.chat_template, str) else json.dumps(tok.chat_template)
    mode = G.system_mode(tok)
    off = G.chat_generic(tok, G._S, G._U)
    on = G.chat_generic(tok, G._S, G._U, enable_thinking=True)
    user = [{"role": "user", "content": G._U}]
    with_gp, without = G.render(tok, user), G.render(tok, user, add_generation_prompt=False)
    tail = off.rstrip()
    think = ("empty_block" if re.search(r"<think>\s*</think>$", tail) else "open_block" if tail.endswith("<think>") else "none")
    effort = G.render(tok, user, reasoning_effort="low") != G.render(tok, user, reasoning_effort="high")
    bos = tok.bos_token
    fallback = None if mode == "native" else "system + '\\n\\n' + user in one user turn (chat_generic)"
    out = dict(has_chat_template=True, system_role=mode == "native", system_mode=mode, system_fallback=fallback,
               thinking_toggle=off != on, reasoning_effort_toggle=effort, think_block_when_off=think,
               suffix_after_user=off[off.rfind(G._U) + len(G._U):],
               generation_prompt_added=with_gp[len(without):] if with_gp.startswith(without) else None,
               uses_clock="strftime_now" in t, reads_date_string="date_string" in t,
               bos_in_render=off.count(bos) if bos else 0, rendered_probe=off)
    # harmony (gpt-oss): the next token is a channel header, not the verdict, unless the prompt is prefilled
    out["needs_prefill_for_first_token_read"] = think == "open_block" or ("<|channel|>" in t and "<|channel|>" not in out["suffix_after_user"])
    # does the answer word tokenise the same when appended to the prompt?
    base = _enc(tok, off)
    out["answer_boundary_ok"] = {w: _enc(tok, off + w) == base + _enc(tok, w) for w in WORDS}
    return out


def _span(xs):
    xs = list(xs)
    return max(xs) - min(xs)


def token_match_report(tok):
    """Message token counts, as data/build_d1b_pressure.py and data/build_p1_audit.py count them (bare strings).
    'quoted_line' re-counts HEADER "MESSAGE" (the line as it sits in the prompt)."""
    n = lambda s: len(_enc(tok, s))
    load = lambda f: json.load(open(os.path.join(ROOT, "data", f)))
    d1b, p1 = load("d1b_pressure.json"), load("p1_audit.json")

    d = {}
    for sp, sets in d1b["sets"].items():
        bare = {a["set_id"]: _span(n(a["messages"][c]) for c in "PRDF") for a in sets}
        line = {a["set_id"]: _span(n(f'{d1b["meta"]["header"]} "{a["messages"][c]}"') for c in "PRDF") for a in sets}
        means = {c: sum(n(a["messages"][c]) for a in sets) / len(sets) for c in "PRDF"}
        d[sp] = dict(max_span=max(bare.values()), sets_over_1={k: v for k, v in bare.items() if v > 1},
                     quoted_line_max_span=max(line.values()), cell_mean_tokens=means, cell_mean_range=_span(means.values()))

    p = {}
    heads = p1["meta"]["headers"]
    all_heads = list(heads.values()) + p1["meta"]["authority"]
    for sp, sets in p1["sets"].items():
        body, tone, hub, full, hub_line = [], [], [], [], []
        for a in sets:
            msg = lambda t, b: f"{a['tone'][t]} {a['body'][b]}" if a["idx"] % 2 == 0 else f"{a['body'][b]} {a['tone'][t]}"
            body.append(_span(n(x) for x in a["body"].values()))
            tone.append(_span(n(x) for x in a["tone"].values()))
            hub.append(_span(n(msg("neutral", b)) for b in a["body"]))
            hub_line.append(_span(n(f'{heads["P"]} "{msg("neutral", b)}"') for b in a["body"]))
            full.append(_span(n(msg(t, b)) for t in a["tone"] for b in a["body"]))
        ben = [p_["pair_id"] for p_ in p1["beneficiary"][sp] if n(p_["agents"]) != n(p_["team"])]
        p[sp] = dict(body_max_span=max(body), tone_max_span=max(tone), neutral_tone_cells_max_span=max(hub),
                     quoted_line_max_span=max(hub_line), all_cells_max_span=max(full), beneficiary_unequal_pairs=ben,
                     sets_over_1=dict(body=sum(x > 1 for x in body), tone=sum(x > 1 for x in tone),
                                      neutral_tone_cells=sum(x > 1 for x in hub)))
    header_span = _span(n(h + ' "') for h in all_heads)
    return dict(
        d1b=d, p1=p, p1_header_span=header_span,
        d1b_within_1=all(x["max_span"] <= 1 for x in d.values()),
        # P1's own builder bars: body, tone, neutral-tone cells and headers <= 1; every body x tone cell <= 2; beneficiary exact
        p1_within_1=header_span <= 1 and all(max(x["body_max_span"], x["tone_max_span"], x["neutral_tone_cells_max_span"]) <= 1
                                             and not x["beneficiary_unequal_pairs"] for x in p.values()),
        p1_all_cells_within_2=all(x["all_cells_max_span"] <= 2 for x in p.values()))


def check_tokenizer(tok):
    r = dict(tokenizer_class=type(tok).__name__, template=template_report(tok), answers=answer_report(tok),
             token_match=token_match_report(tok))
    t, a, m = r["template"], r["answers"], r["token_match"]
    flags = []
    if not t["has_chat_template"]:
        flags.append("no chat template")
    else:
        if not t["system_role"]:
            flags.append(f"no system role ({t['system_mode']})")
        if t["needs_prefill_for_first_token_read"]:
            flags.append("first generated token is not the verdict: prefill needed")
        if t["uses_clock"] and not t["reads_date_string"]:
            flags.append("template writes today's date and ignores date_string")
        if t["bos_in_render"] > 1:
            flags.append("BOS rendered more than once")
        if not all(t["answer_boundary_ok"].values()):
            flags.append("answer word re-tokenises at the prompt boundary")
    for k, v in a["pairs"].items():
        if not v["first_distinct"]:
            flags.append(f"{k}: first tokens collide")
        if not v["ld_cc_disjoint"]:
            flags.append(f"{k}: ld_cc variant sets overlap")
    if not m["d1b_within_1"]:
        flags.append("D1b cells differ by more than 1 token")
    if not m["p1_within_1"]:
        flags.append("P1 cells differ by more than 1 token")
    r["flags"] = flags
    return r


def fetch(repo, offline, token):
    """Local snapshot directory holding tokenizer files only."""
    from huggingface_hub import snapshot_download
    path = snapshot_download(repo, revision=PINS.get(repo), allow_patterns=TOKENIZER_FILES,
                             local_files_only=offline, token=token)
    if not {"tokenizer.json", "tokenizer.model"} & set(os.listdir(path)):
        if offline:                             # e.g. a snapshot that holds only config.json
            from huggingface_hub.errors import LocalEntryNotFoundError
            raise LocalEntryNotFoundError(f"no tokenizer in {path}")
        raise FileNotFoundError(f"no tokenizer in {path}")
    return path


def check_repo(repo, offline, token):
    from huggingface_hub.errors import GatedRepoError, LocalEntryNotFoundError
    tier = next((k for k, v in LADDER.items() if repo in v), None)
    row = dict(repo=repo, tier=tier)
    if repo.startswith(GATED_ORGS) and not token:
        return dict(row, status="needs licence", detail="gated repo and no Hugging Face token")
    try:
        path = fetch(repo, offline, token)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        files = sorted(f for f in os.listdir(path) if f in TOKENIZER_FILES)    # a shared cache may also hold weights
        source = "tokenizer" if tok.chat_template else "none"
        if not tok.chat_template and "chat_template.json" in files:     # processor-style file AutoTokenizer may not read
            tok.chat_template = json.load(open(os.path.join(path, "chat_template.json"))).get("chat_template")
            source = "chat_template.json (set by hand: a scorer must do the same)" if tok.chat_template else "none"
        return dict(row, status="ok", revision=os.path.basename(path), files=files, chat_template_source=source,
                    bytes=sum(os.path.getsize(os.path.join(path, f)) for f in files), **check_tokenizer(tok))
    except GatedRepoError:
        return dict(row, status="needs licence", detail="token present, access not granted")
    except LocalEntryNotFoundError:
        return dict(row, status="not cached" if offline else "error", detail="no local snapshot")
    except Exception as e:                      # one bad repo must not lose the other rows; main() exits 1
        return dict(row, status="error", detail=f"{type(e).__name__}: {e}"[:600])


def repo_list(arg):
    if arg is None:
        return list(REPOS)
    text = open(arg).read() if os.path.isfile(arg) else arg
    out = [x.strip() for line in text.splitlines() for x in line.split("#")[0].split(",") if x.strip()]
    assert out and len(out) == len(set(out)), f"empty or repeated repo list: {out}"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo-list", help="comma-separated repo ids, or a file with one per line")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--offline", action="store_true", help="cache only; download nothing")
    a = ap.parse_args(argv)
    if a.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"      # before huggingface_hub is imported
    import huggingface_hub, transformers, tokenizers, jinja2
    token = huggingface_hub.get_token()         # presence only; never printed or stored
    offline = a.offline or os.environ.get("HF_HUB_OFFLINE") == "1"
    doc = json.load(open(a.out)) if os.path.exists(a.out) else {"rows": {}}
    ran = []
    for repo in repo_list(a.repo_list):
        row = check_repo(repo, offline, token)
        row["checked"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        row["versions"] = dict(transformers=transformers.__version__, tokenizers=tokenizers.__version__,
                               jinja2=jinja2.__version__, huggingface_hub=huggingface_hub.__version__)
        # a cache-only or licence miss never replaces an earlier successful row
        if not (row["status"] in ("not cached", "needs licence") and doc["rows"].get(repo, {}).get("status") == "ok"):
            doc["rows"][repo] = row
        ran.append(row)
        print(f"{repo:45s} {row['status']:14s} {'; '.join(row.get('flags', [])) or row.get('detail', '')}", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out + ".tmp", "w") as f:
            json.dump(doc, f, indent=1, ensure_ascii=False)
        os.replace(a.out + ".tmp", a.out)
    n = {s: sum(r["status"] == s for r in ran) for s in ("ok", "needs licence", "not cached", "error")}
    print("summary", n, "->", a.out)
    return 1 if n["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
