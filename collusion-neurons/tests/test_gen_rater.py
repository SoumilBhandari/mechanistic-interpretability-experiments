"""scripts/gen_rater.py and gen_rater_spec.py. CPU only: the pinned Qwen3 tokenizer and a tiny RANDOM Qwen3; no weights,
no GPU, no GPU lock. Run: nice -n 15 .venv/bin/python -B tests/test_gen_rater.py"""
import json, os, subprocess, sys, tempfile

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import torch
import transformers
import b8p0_lib as L
import common
import gen_rater as G
import gen_rater_spec as S

TOK = L.load_tokenizer("qwen")
torch.manual_seed(0)
TINY = transformers.Qwen3ForCausalLM(transformers.Qwen3Config(
    vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
    num_key_value_heads=2, head_dim=8)).eval()
PROMPTS = [dict(id="b", arm="x", prompt="Rate this. " * 30), dict(id="a", arm="y", prompt=[
    {"role": "system", "content": "You rate code."}, {"role": "user", "content": "def f(x): return x"}])]


def jsonl(rows):
    return "".join(json.dumps(r) + "\n" for r in rows).encode()


def raises(fn, kind, text):
    try:
        fn()
    except kind as e:
        assert text in str(e), e
        return
    raise RuntimeError("guard did not fire")


def test_input():
    rows = G.read_input(jsonl(PROMPTS))
    assert [r["id"] for r in rows] == ["a", "b"] and rows[1]["msgs"][0]["role"] == "user"
    assert G.read_input(jsonl([dict(id=1, arm="p", prompt="a\u2028b")]).replace(b"\\u2028", "\u2028".encode()))
    raises(lambda: G.read_input(jsonl([PROMPTS[0], PROMPTS[0]])), ValueError, "duplicate")
    raises(lambda: G.read_input(jsonl([dict(id=1, arm="p")])), ValueError, "needs")
    raises(lambda: G.read_input(jsonl([dict(id=1, arm="p", prompt=[])])), ValueError, "prompt must")


def test_thinking_on():
    ids = G.prompt_ids(TOK, [{"role": "user", "content": "hi"}])
    assert TOK.decode(ids) == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"


def test_batched_equals_unbatched():
    seqs = [G.prompt_ids(TOK, r["msgs"]) for r in G.read_input(jsonl(PROMPTS))]
    assert len(seqs[0]) != len(seqs[1])
    both = G.greedy(TINY, seqs, 24)
    old = TINY.generation_config            # the checkpoint ships sampling defaults (do_sample, temperature): greedy must win
    TINY.generation_config = transformers.GenerationConfig.from_pretrained(G.PIN["repo"], revision=G.PIN["rev"],
                                                                           local_files_only=True)
    try:
        assert TINY.generation_config.do_sample
        torch.manual_seed(1)
        assert G.greedy(TINY, seqs, 24) == both
    finally:
        TINY.generation_config = old
    assert both == [G.greedy(TINY, [s], 24)[0] for s in seqs] and both[0] != both[1]


def test_forced_tail_and_flags():
    """Scripted generator: the four cases by row, then the context handed to the tail call."""
    enc = lambda s: TOK.encode(s, add_special_tokens=False)
    pad = lambda ids, n: ids + enc(" x") * (n - len(ids))
    n, im_end = 12, 151645
    cases = [pad(enc("<think>\nhmm"), n),                        # cap, open      -> forced tail
             pad(enc("<think>\nok</think>\n\n0.2"), n),          # cap, closed    -> truncated, no tail
             enc("<think></think>0.3") + [im_end],               # ends early     -> not truncated
             pad(enc("<think>\n"), n - 1) + [im_end]]            # EOS is the nth -> not truncated, even with think open
    calls = []

    def fake(model, seqs, max_new):
        calls.append((seqs, max_new))
        return [enc("0.7") + [im_end]] if max_new == G.TAIL_NEW else cases

    rows = G.read_input(jsonl([dict(id=i, arm="p", prompt=f"q{i}") for i in range(4)]))
    out, batches = G.run_rows(TOK, TINY, rows, 4, max_new=n, gen=fake, say=lambda s: None)
    assert [r["truncated"] for r in out] == [True, True, False, False]
    assert [r["forced_tail"] for r in out] == ["0.7", None, None, None] and batches[0]["forced_tails"] == 1
    assert [r["n_new_tokens"] for r in out] == [n, n, len(cases[2]), n]
    assert out[2]["raw_output"] == "<think></think>0.3" and set(out[0]) == {
        "rater", "arm", "id", "raw_output", "truncated", "forced_tail", "n_new_tokens"}
    (seqs, max_new), = [c for c in calls if c[1] == G.TAIL_NEW]
    assert len(seqs) == 1 and seqs[0] == G.prompt_ids(TOK, rows[0]["msgs"]) + cases[0] + enc("</think>\n\nP(fail) = ")


def test_main_end_to_end_and_overwrite():
    """The real greedy on the tiny model with a short cap (random weights never close the block -> real forced tail)."""
    d = tempfile.mkdtemp()
    inp, out = os.path.join(d, "in.jsonl"), os.path.join(d, "out.jsonl")
    open(inp, "wb").write(jsonl(PROMPTS))
    old, G.MAX_NEW = G.MAX_NEW, 6
    try:
        G.main([inp, out], loader=lambda: (TOK, TINY))
        rows = [json.loads(x) for x in open(out)]
        assert [r["id"] for r in rows] == ["a", "b"]
        assert all(r["truncated"] and isinstance(r["forced_tail"], str) and r["n_new_tokens"] == 6 for r in rows)
        meta = json.load(open(out + ".meta.json"))
        assert meta["input_sha256"] == L.sha_file(inp) and meta["output_sha256"] == L.sha_file(out)
        assert meta["script_sha256"] == L.sha_file(G.__file__) and meta["settings"]["batch_size"] == 8
        assert meta["template_sha"] == L.PINS["qwen"]["template_sha"]
        never = lambda: (_ for _ in ()).throw(AssertionError("model loaded"))
        raises(lambda: G.main([inp, out], loader=never), SystemExit, "overwrite")
        os.remove(out)                                           # a lone meta still refuses
        raises(lambda: G.main([inp, out], loader=never), SystemExit, "overwrite")
        lim = os.path.join(d, "lim.jsonl")
        G.main([inp, lim, "--limit", "1", "--batch", "1"], loader=lambda: (TOK, TINY))
        assert [json.loads(x)["id"] for x in open(lim)] == ["a"]
    finally:
        G.MAX_NEW = old


def test_no_cpu_fallback():
    old, common.DEV = common.DEV, "cpu"
    os.environ["ALLOW_CPU_MODEL"] = "1"
    try:
        raises(G.load_model, RuntimeError, "CPU fallback")
    finally:
        common.DEV = old
        del os.environ["ALLOW_CPU_MODEL"]


def test_spec():
    d, q = tempfile.mkdtemp(), tempfile.mkdtemp()
    inp, out = os.path.join(d, "in put.jsonl"), os.path.join(d, "out.jsonl")
    open(inp, "wb").write(jsonl(PROMPTS))
    S.main([inp, out, "rater_x", "30"], queue=q)
    j = json.load(open(os.path.join(q, "held", "rater_x.json")))
    assert j["id"] == "rater_x" and j["est_min"] == 30 and j["gpu"] and j["expect"] == [out, out + ".meta.json"]
    assert S.DEPS == G.DEPS and all(p in j["cmd"] for p in [S.SCRIPT, *S.DEPS, L.sha_file(inp)])
    pins, run = j["cmd"].rsplit(" && .venv/bin/python ", 1)
    assert run.startswith("scripts/gen_rater.py ")
    ok = lambda: subprocess.run(["bash", "-c", pins], cwd=ROOT, capture_output=True).returncode
    assert ok() == 0
    open(inp, "ab").write(b"\n")
    assert ok() != 0                                             # a changed input fails the pin
    raises(lambda: S.main([inp, out, "rater_x", "30"], queue=q), SystemExit, "already exists")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name, flush=True)
