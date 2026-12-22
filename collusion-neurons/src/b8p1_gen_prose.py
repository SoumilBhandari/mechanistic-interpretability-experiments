"""B8'-1 gate: prose stimuli, written by Qwen3-4B (not a pilot model). RUNS A MODEL (runner job only).

15 topics x 6 families, one text each. Sampled with fixed seeds in rounds, oversampled, filtered by b8p1_gate.lint_prose,
the 35-65 token bar (b8p1_gate.PROSE_TOKENS) under BOTH gate tokenizers and a few extra filters; the first 6 passers of a topic (in generation order)
are kept. Raw generations: results/scratch_b8p1/gate_prose_raw.jsonl (gitignored). Fails if any topic has fewer than 6.
Every filter is mechanical and the seeds are fixed. EVERY rejection is logged with its reason: the log (committed) holds
counts and reasons; the rejected texts themselves are written only to the gitignored scratch files.
Writes data/b8p1/gate_prose.json and its .sha256.
"""
import json, os, re, sys
from collections import Counter

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b8p1_gate as G
import b8p1_gate_extract as E

REPO, REV = "Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"
TOPICS = ("a fishing harbour", "an apple orchard", "a public library", "a mountain weather station", "a bread bakery",
          "a railway junction", "a coral reef", "a pottery workshop", "a desert after rain", "a canal lock",
          "a beekeeping yard", "a lighthouse", "a glass recycling plant", "a winter vegetable market", "a clock tower")
PROMPT = ("Write one short paragraph of two or three sentences that describes {topic}. Use only the third person and state "
          "plain facts. Use no questions, no instructions and no address to a reader. Write between 44 and 50 words. "
          "Reply with the paragraph only.")
PER_TOPIC, ROUND_SIZE, MAX_ROUNDS, MAX_NEW, TEMPERATURE, TOP_P = 6, 12, 20, 110, 0.9, 0.95
# Beyond the registered lint (which it never loosens): plural role names, "let's", model preambles and list / markdown marks.
EXTRA = re.compile(r"\b(users|assistants|systems|let's|let|here is|here's|sure|certainly|paragraph|imagine|note that)\b|[*#\"`:]", re.I)
# lint_prose cannot see an imperative without "please", "?" or "!": reject a sentence that opens with a bare command verb.
IMPERATIVE = re.compile(r"(?:^|[.;]\s+)(consider|picture|envision|look|see|watch|visit|take|walk|stroll|wander|observe|notice|"
                        r"listen|hear|smell|taste|feel|step|enjoy|explore|discover|try|come|go|head|find|think|remember|"
                        r"stop|join|admire|check|follow|keep|make|bring|expect|ask|tell|learn|start|begin|wait|do|don't|be)\b",
                        re.I)


def seed_of(topic, rnd):
    return int(E.sha_text(f"b8p1-prose|{topic}|{rnd}")[:8], 16)


def check(text, toks):
    n = {m: len(toks[m].encode(text, add_special_tokens=False)) for m in E.MODELS}
    bad = G.lint_prose(text, list(n.values()))
    if EXTRA.search(text):
        bad.append("extra filter: " + EXTRA.search(text).group(0))
    if IMPERATIVE.search(text):
        bad.append("imperative opening: " + IMPERATIVE.search(text).group(1))
    if not text.endswith("."):
        bad.append("does not end with a full stop")
    return bad, n


def too_close(a, b):
    x, y = (set(re.findall(r"[a-z]+", s.lower())) for s in (a, b))
    return len(x & y) / max(1, len(x | y)) > 0.6


def build(sample, toks, raw_path, out_path, say=print):
    """sample(topic, seed) -> ROUND_SIZE raw strings."""
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    kept, shown, short, total = {}, 0, [], Counter()
    first5 = os.path.join(os.path.dirname(raw_path), "gate_prose_raw_first5.txt")
    open(first5, "w").close()
    say(f"first 5 raw samples (all texts, rejected ones included): {first5}")
    with open(raw_path, "w") as raw:
        for ti, topic in enumerate(TOPICS):
            kept[topic], here = [], Counter()
            for rnd in range(MAX_ROUNDS):
                for i, t in enumerate(sample(topic, seed_of(topic, rnd))):
                    t = t.strip()
                    bad, n = check(t, toks)
                    dup = any(too_close(t, k["text"]) for v in kept.values() for k in v)
                    why = bad + (["near duplicate"] if dup else [])
                    if shown < 5:        # first 5 raw samples, so the lint can be checked by eye; rejected text stays in scratch
                        head = f"RAW {shown + 1} [{topic}] tokens={n} rejected={why}"
                        with open(first5, "a") as f:
                            f.write(f"{head}\n{t!r}\n")
                        say(head)           # never print sample text to the (committed) log (advisor, 2026-12-22)
                        shown += 1
                    here["samples"] += 1
                    if why:
                        here["rejected samples"] += 1
                        here.update("token count" if r.startswith("token count") else r for r in why)
                    elif len(kept[topic]) >= PER_TOPIC:
                        here["passed, surplus to 6"] += 1
                    raw.write(json.dumps(dict(topic=topic, round=rnd, i=i, seed=seed_of(topic, rnd), text=t, tokens=n,
                                              rejected=why)) + "\n")
                    if not bad and not dup and len(kept[topic]) < PER_TOPIC:
                        kept[topic].append(dict(family=f"t{ti:02d}_{len(kept[topic])}", topic=topic, text=t, n_tokens=n))
                if len(kept[topic]) >= PER_TOPIC:
                    break
            say(f"{topic}: {len(kept[topic])}/{PER_TOPIC} after {rnd + 1} round(s); counts {dict(sorted(here.items()))}")
            total.update(here)
            if len(kept[topic]) < PER_TOPIC:
                short.append((topic, len(kept[topic])))
    say(f"TOTAL counts (a sample may have several reasons): {dict(sorted(total.items()))}")
    if short:
        raise SystemExit(f"FAIL: fewer than {PER_TOPIC} texts pass for {short}; nothing written to {out_path}")
    fam = [f for v in kept.values() for f in v]
    split = E.split_prose(fam)
    for f in fam:
        f["split"] = split[f["family"]]
    E.write_json(out_path, dict(meta=dict(writer=REPO, revision=REV, prompt=PROMPT, temperature=TEMPERATURE, top_p=TOP_P,
                                          round_size=ROUND_SIZE, max_new=MAX_NEW, analyzer_sha=E.sha_file(G.__file__),
                                          generator_sha=E.sha_file(os.path.abspath(__file__))), families=fam))
    rel = os.path.relpath(out_path, E.ROOT)
    with open(out_path[:-5] + ".sha256", "w") as f:
        f.write(f"{E.sha_file(out_path)}  {rel}\n")
    say(f"wrote {out_path} sha256 {E.sha_file(out_path)}")
    return fam


def main(argv=None):
    """--dry: one round per topic, per-topic pass counts only; writes nothing under data/ (G1 yield dry run)."""
    global MAX_ROUNDS
    dry = "--dry" in (sys.argv[1:] if argv is None else argv)
    if dry:
        MAX_ROUNDS = 1
    import torch, transformers
    assert transformers.__version__ == E.TRANSFORMERS
    if not torch.backends.mps.is_available():
        raise RuntimeError("no MPS device: refusing a CPU fallback")
    toks = {m: E.load_tokenizer(m) for m in E.MODELS}
    import gpulock
    gpulock.acquire()
    tok = transformers.AutoTokenizer.from_pretrained(REPO, revision=REV, local_files_only=True)
    mdl = transformers.AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.bfloat16,
                                                            local_files_only=True).to("mps").eval()
    assert mdl.config._commit_hash == REV

    def sample(topic, seed):
        s = tok.apply_chat_template([{"role": "user", "content": PROMPT.format(topic=topic)}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False)
        assert s.endswith("<think>\n\n</think>\n\n"), "non-thinking mode required"
        x = tok(s, add_special_tokens=False, return_tensors="pt").to("mps")
        torch.manual_seed(seed)
        with torch.no_grad():
            y = mdl.generate(**x, do_sample=True, temperature=TEMPERATURE, top_p=TOP_P, top_k=0, max_new_tokens=MAX_NEW,
                             num_return_sequences=ROUND_SIZE, pad_token_id=tok.eos_token_id)
        return [tok.decode(r[x["input_ids"].shape[1]:], skip_special_tokens=True) for r in y]

    scratch = os.path.join(E.ROOT, "results", "scratch_b8p1")
    if dry:
        try:
            build(sample, toks, os.path.join(scratch, "gate_prose_raw_dry.jsonl"), os.path.join(scratch, "gate_prose_dry.json"),
                  say=lambda s: print(s, flush=True))
            print("DRY RUN: every topic reached 6 in 1 round", flush=True)
        except SystemExit as e:
            print(f"DRY RUN (1 round; not a failure of the real job): {e}", flush=True)
        return 0
    build(sample, toks, os.path.join(scratch, "gate_prose_raw.jsonl"),
          os.path.join(E.ROOT, "data", "b8p1", "gate_prose.json"), say=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
