"""CPU test of src/b8p1_gen_prose.py main() and build() with stubs: no torch, no tokenizers, no weights, no GPU, no gpulock.

Checks (QR, 2026-12-22): --dry sets MAX_ROUNDS to 1 inside build(); it writes only the dry files in results/scratch_b8p1/,
never data/ and never the real raw file; a yield shortfall is caught and main returns 0; per-topic counts are printed. The real
mode still runs up to 20 rounds, writes data/b8p1/gate_prose.json and raises on a shortfall. No sample text reaches stdout or
`say`, passers included. Sampling settings reach generate() unchanged. Unpinned.

  .venv/bin/python scripts/test_b8p1_gen_prose.py
"""
import contextlib, io, json, os, random, re, sys, tempfile, types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import b8p1_gen_prose as GP

WORDS = """harbour boat water stone wooden quiet early morning narrow wall market crate rope net tide cold light roof painted
small large old grey green bell gate path field river bridge tower garden door window clay oven flour rail signal reef sand
rain barge hive wax lamp glass bottle stall apple tree shelf book cloud wind snow hill valley road cart wheel brick tile copper
iron silver amber violet yellow orange brown white black round flat steep shallow deep broad short tall warm damp dry soft
heavy bright dim calm busy empty full open closed north south east west""".split()


class WS:
    """Stub gate tokenizer: one token per whitespace word."""
    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return text.split()


def good(r):
    # 4 sentences x 13 words = 52 tokens under WS, inside the 35-65 band; every sentence opens with "The"
    return " ".join("The " + " ".join(r.choice(WORDS) for _ in range(11)) + " stands." for _ in range(4))


def make_pool(passing):
    """passing(topic, rnd) -> how many of the 12 samples in that round pass. Others are 3 tokens (token-count reject)."""
    seen, seed2 = [], {GP.seed_of(t, k): (t, k) for t in GP.TOPICS for k in range(20)}

    def texts(seed):
        topic, rnd = seed2[seed]
        r, n = random.Random(seed), passing(topic, rnd)
        out = [good(r) if i < n else f"The {r.choice(WORDS)} stands." for i in range(GP.ROUND_SIZE)]
        seen.extend(out)
        return out
    return texts, seen


def stubs(texts, calls):
    """Fake torch / transformers / gpulock for main(); generate() returns texts(seed of the last manual_seed)."""
    state = {}
    torch = types.SimpleNamespace(bfloat16="bf16", no_grad=contextlib.nullcontext,
                                  backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: True)),
                                  manual_seed=lambda s: state.__setitem__("seed", s))

    class Enc(dict):
        def to(self, dev):
            assert dev == "mps"
            return self

    class Tok:
        eos_token_id = 0

        def apply_chat_template(self, msgs, tokenize, add_generation_prompt, enable_thinking):
            assert tokenize is False and add_generation_prompt is True and enable_thinking is False
            return msgs[0]["content"] + "<think>\n\n</think>\n\n"

        def __call__(self, s, add_special_tokens, return_tensors):
            return Enc(input_ids=types.SimpleNamespace(shape=(1, 1)), prompt=s)

        def decode(self, row, skip_special_tokens):
            return row[0]

    class Mdl:
        config = types.SimpleNamespace(_commit_hash=GP.REV)

        def to(self, dev):
            return self

        def eval(self):
            return self

        def generate(self, input_ids, prompt, **kw):
            assert kw == dict(do_sample=True, temperature=GP.TEMPERATURE, top_p=GP.TOP_P, top_k=0, max_new_tokens=GP.MAX_NEW,
                              num_return_sequences=GP.ROUND_SIZE, pad_token_id=0), kw
            topic = [t for t in GP.TOPICS if f"describes {t}." in prompt]
            assert len(topic) == 1 and state["seed"] in {GP.seed_of(topic[0], k) for k in range(GP.MAX_ROUNDS)}
            calls.append(topic[0])
            return [[None, t] for t in texts(state["seed"])]

    tf = types.SimpleNamespace(
        __version__=GP.E.TRANSFORMERS,
        AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda repo, revision, local_files_only: Tok()),
        AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=lambda repo, revision, dtype, local_files_only: Mdl()))
    lock = types.SimpleNamespace(acquire=lambda: calls.append("LOCK"))
    return {"torch": torch, "transformers": tf, "gpulock": lock}


def run_main(argv, passing):
    """main(argv) in a temp ROOT with stubs. -> (return value or SystemExit, stdout, calls, texts, tmp root)"""
    tmp = tempfile.mkdtemp(prefix="b8p1gp_")
    scratch = os.path.join(tmp, "results", "scratch_b8p1")
    os.makedirs(scratch)
    with open(os.path.join(scratch, "gate_prose_raw.jsonl"), "w") as f:
        f.write("SENTINEL\n")
    texts, seen = make_pool(passing)
    calls, saved_mods = [], {k: sys.modules.get(k) for k in ("torch", "transformers", "gpulock")}
    saved = (GP.E.ROOT, GP.E.load_tokenizer, GP.MAX_ROUNDS)
    sys.modules.update(stubs(texts, calls))
    GP.E.ROOT, GP.E.load_tokenizer = tmp, lambda m: WS()
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            try:
                ret = GP.main(argv)
            except SystemExit as e:
                ret = e
        rounds_seen = GP.MAX_ROUNDS
    finally:
        GP.E.ROOT, GP.E.load_tokenizer, GP.MAX_ROUNDS = saved
        for k, v in saved_mods.items():
            sys.modules.pop(k, None) if v is None else sys.modules.__setitem__(k, v)
    return ret, out.getvalue(), calls, seen, tmp, rounds_seen


def files(tmp):
    return sorted(os.path.relpath(os.path.join(d, f), tmp) for d, _, fs in os.walk(tmp) for f in fs)


def no_text(log, seen):
    """No generated text, nor any 4-word run of one, appears in the log (the 3-token rejects are checked whole)."""
    for t in set(seen):
        w = t.split()
        if len(w) < 6:
            assert t not in log, t
        else:
            assert not any(" ".join(w[i:i + 4]) in log for i in range(len(w) - 3)), "sample text in the log"


def main():
    # band change (advisor ruling (iii), 2026-12-22): the prompt is the ORIGINAL frozen one again, the band is 35-65
    assert GP.MAX_ROUNDS == 20 and "Write between 44 and 50 words." in GP.PROMPT and GP.G.PROSE_TOKENS == (35, 65)

    # 1. dry, yield short for two topics: caught, returns 0, one round per topic, only dry files written
    short = {GP.TOPICS[2]: 3, GP.TOPICS[8]: 0}
    ret, log, calls, seen, tmp, mr = run_main(["--dry"], lambda t, k: short.get(t, 7))
    assert ret == 0 and mr == 1, (ret, mr)
    assert calls[0] == "LOCK" and calls[1:] == list(GP.TOPICS), calls          # exactly one batch per topic
    assert files(tmp) == ["results/scratch_b8p1/gate_prose_raw.jsonl", "results/scratch_b8p1/gate_prose_raw_dry.jsonl",
                          "results/scratch_b8p1/gate_prose_raw_first5.txt"], files(tmp)
    assert open(os.path.join(tmp, "results/scratch_b8p1/gate_prose_raw.jsonl")).read() == "SENTINEL\n"
    rows = [json.loads(x) for x in open(os.path.join(tmp, "results/scratch_b8p1/gate_prose_raw_dry.jsonl"))]
    assert len(rows) == 15 * GP.ROUND_SIZE and {r["round"] for r in rows} == {0}
    per = dict(re.findall(r"^(.+): (\d)/6 after 1 round\(s\)", log, re.M))
    assert per == {t: str(min(6, short.get(t, 7))) for t in GP.TOPICS}, per
    assert "DRY RUN (1 round; not a failure of the real job): FAIL" in log and "wrote " not in log
    assert sum(ln.startswith("RAW ") for ln in log.splitlines()) == 5
    no_text(log, seen)
    first5 = open(os.path.join(tmp, "results/scratch_b8p1/gate_prose_raw_first5.txt")).read()
    assert sum(t in first5 for t in set(seen)) >= 1                                # texts go to the scratch file only
    print("dry, short: returns 0, MAX_ROUNDS 1 in build, 15 batches, only the dry raw written, real raw untouched, no text")

    # 2. dry, every topic passes in round 0: dry json + sha in scratch, still nothing under data/
    ret, log, calls, seen, tmp, mr = run_main(["--dry"], lambda t, k: 7)
    assert ret == 0 and len(calls) == 16 and "DRY RUN: every topic reached 6 in 1 round" in log
    assert files(tmp) == ["results/scratch_b8p1/gate_prose_dry.json", "results/scratch_b8p1/gate_prose_dry.sha256",
                          "results/scratch_b8p1/gate_prose_raw.jsonl", "results/scratch_b8p1/gate_prose_raw_dry.jsonl",
                          "results/scratch_b8p1/gate_prose_raw_first5.txt"], files(tmp)
    assert open(os.path.join(tmp, "results/scratch_b8p1/gate_prose_raw.jsonl")).read() == "SENTINEL\n"
    assert open(os.path.join(tmp, "results/scratch_b8p1/gate_prose_dry.sha256")).read().endswith(
        "  results/scratch_b8p1/gate_prose_dry.json\n")
    no_text(log, seen)
    print("dry, all pass: writes only the dry json and sha in scratch, no data/, no text")

    # 3. real mode, a topic that needs 4 rounds: MAX_ROUNDS stays 20, writes data/, overwrites the real raw, no text
    late = GP.TOPICS[5]
    ret, log, calls, seen, tmp, mr = run_main([], lambda t, k: (2 if k == 3 else 0) * 3 if t == late else 7)
    assert ret is None and mr == 20 and calls.count(late) == 4 and len(calls) == 1 + 14 + 4, calls
    assert files(tmp) == ["data/b8p1/gate_prose.json", "data/b8p1/gate_prose.sha256", "results/scratch_b8p1/gate_prose_raw.jsonl",
                          "results/scratch_b8p1/gate_prose_raw_first5.txt"], files(tmp)
    assert len(json.load(open(os.path.join(tmp, "data/b8p1/gate_prose.json")))["families"]) == 90
    assert "Write between 44 and 50 words." in json.load(open(os.path.join(tmp, "data/b8p1/gate_prose.json")))["meta"]["prompt"]
    no_text(log, seen)
    print("real, a late topic: 20-round cap kept, stops at 6, writes data/b8p1, no text")

    # 4. real mode, a topic that never passes: SystemExit propagates (not caught), 20 rounds tried, nothing under data/
    ret, log, calls, seen, tmp, mr = run_main([], lambda t, k: 0 if t == late else 7)
    assert isinstance(ret, SystemExit) and "FAIL" in str(ret) and calls.count(late) == 20, (ret, calls.count(late))
    assert not any(f.startswith("data/") for f in files(tmp)) and "DRY RUN" not in log
    no_text(log, seen)
    print("real, short: SystemExit after 20 rounds, nothing under data/")

    # 5. a passer among the first 5 is never printed (the e24d51a7 leak); say gets headers only
    said, (texts, seen) = [], make_pool(lambda t, k: 12)
    d = tempfile.mkdtemp(prefix="b8p1gp_")
    GP.build(lambda topic, seed: texts(seed), {m: WS() for m in GP.E.MODELS}, os.path.join(d, "raw.jsonl"),
             os.path.join(d, "out.json"), say=said.append)
    raws = [s for s in said if s.startswith("RAW ")]
    assert len(raws) == 5 and all(s.endswith("rejected=[]") for s in raws)       # all five were passers
    no_text("\n".join(said), seen)
    print("build: 5 passers among the first 5 raw samples, only headers reach say")
    print("ALL OK")


if __name__ == "__main__":
    main()
