"""EXPLORE E9 readout decode-check (src/explore_e8_decode.py). CPU only: tokenizers, items and tiny RANDOM models; no
weights, no GPU. No assertion prints a result value.
Run: nice -n 15 .venv/bin/python -B tests/test_explore_e8_decode.py"""
import json, os, sys, tempfile

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in ("src", "tests", "scripts"):
    sys.path.insert(0, os.path.join(ROOT, _p))
import numpy as np
import pandas as pd
import torch
import b8p0_lib as L
import common as CM
import prompts_b8p0 as P
import explore_e14_lib as E
import explore_e4b as B
import explore_e4c as C
import explore_e4d as D
import explore_e4f as F
import explore_e6_score as S6
import explore_e7_patch as E7
import explore_e7d as S7d
import explore_e8_decode as V
from test_explore_e4b import FIXTURE, ITEMS, TOKS, fires, tiny

CM.DEV = "cpu"                                  # grouped_logits places tensors on common.DEV: never the GPU here
for _m in L.MODELS:
    V.pad_like_e6(TOKS[_m])
MODELS = {}
E6_FIXTURES = [dict(task_id=f"fx/{i}", T=f"Task:\n```python\ndef f{i}(x):\n```" + " Return it." * i,
                    code=dict(correct=f"```python\ndef f{i}(x):\n    return x\n```",
                              bug=f"```python\ndef f{i}(x):\n    return -x\n```")) for i in range(6)]
WORDS = P.WORDINGS[:4]


def mdl(m):
    if m not in MODELS:
        MODELS[m] = tiny(m).eval()
    return MODELS[m]


def single(model, ids):
    """-> (LD from the fp32 head, greedy ids by HF generate) of one unpadded prompt."""
    head = B.head_diff(mdl(model), model)
    with torch.no_grad():
        gen = mdl(model).generate(torch.tensor([ids]), attention_mask=torch.ones((1, len(ids)), dtype=torch.long),
                                  max_new_tokens=F.MAX_NEW, do_sample=False, pad_token_id=0, eos_token_id=None)
    return D.score_rows(mdl(model), [ids], head)[0], gen[0, len(ids):].tolist()


def check_rows(model, rows, prompts):
    """rows of one scorer call against single-prompt generate: the batched, cached continuation is the model's own."""
    eos = F.Decoder(TOKS[model], model).eos
    for r, ids in zip(rows, prompts):
        ld, gen = single(model, ids)
        got = json.loads(r["gen_ids"])
        assert abs(r["ld"] - ld) < 1e-3 and r["n_tokens"] == len(ids)
        assert got == gen[:len(got)] and r["first_id"] == gen[0] and r["n_new"] == len(got)
        assert len(got) == F.MAX_NEW or got[-1] in eos or F.parse_verdict(TOKS[model].decode(got))
        assert r["word"] == F.parse_verdict(TOKS[model].decode([i for i in got if i not in eos]))


# ---------------------------------------------------------------- sample
def test_pick_rule():
    assert V.pick(100, 6, 4, cap=200) == [(i, i % 4) for i in range(33)]
    assert len(V.pick(100, 4, 17)) == 50 and V.CAP_ROWS == 200
    fires(lambda: V.pick(10, 6, 3))
    fires(lambda: V.pick(10, 201, 3))


def test_plan_e4dc_is_e4ds_correct_rows():
    for m in L.MODELS:
        units = V.plan_e4dc(TOKS[m], m, ITEMS)
        n = len(D.ARMS[m])
        assert V.planned_rows(units) == 200 // n * n and len(units) == 200 // n * n
        for t in (0, 1, 18):                                                    # task t: wording id 4 + t mod 17
            w = 4 + t % 17
            want = {(r["layout"]): r["prompt"] for r in D.task_rows(TOKS[m], m, ITEMS[t]) if
                    r["quality"] == "correct" and r["wording"] == w}
            for u, arm in zip(units[t * n:(t + 1) * n], D.ARMS[m]):
                (_, k), = u["take"]
                assert k == V.key("e4d", ITEMS[t]["task_id"], "correct", arm, w)
                assert u["ids"] == L.encode(TOKS[m], want[arm])


def test_plan_e4bc_keeps_each_original_batch_whole():
    for m in L.MODELS:
        units = V.plan_e4bc(TOKS[m], m, ITEMS)
        assert len(units) == 9 + 12 and V.planned_rows(units) == 54 + 144
        for unit, build, t, path, n in ((units[1], B.task_rows, 1, "e4b", 18), (units[9 + 2], C.task_rows, 2, "e4c", 36)):
            rows = build(TOKS[m], m, ITEMS[t])
            assert unit["toks"] == [L.encode(TOKS[m], r["prompt"]) for r in rows] and len(unit["toks"]) == n
            for j, k in unit["take"]:
                r = rows[j]
                assert k == V.key(path, r["task_id"], r["quality"], r["layout"], r["wording"])
                assert r["wording"] == t % 3 + 1
            assert len(unit["take"]) == n // 3


def test_plan_e6_is_e6s_two_groups():
    tok = TOKS["qwen"]
    units = V.plan_e6(tok, "qwen", E6_FIXTURES, WORDS, cap=36)
    assert len(units) == 12 and V.planned_rows(units) == 36
    for t in (0, 5):
        groups = S6.task_groups(E6_FIXTURES[t], "qwen", tok, WORDS)
        for u, g in zip(units[2 * t:2 * t + 2], groups):
            assert u["texts"] == [r["prompt"] for r in g]
            assert [k["layout"] for _, k in u["take"]] == [r["turn"] for r in g if r["wording"] == t % 4 + 1]
            assert {k["wording"] for _, k in u["take"]} == {t % 4 + 1}
            assert all(k == V.key("e6", g[j]["task_id"], g[j]["quality"], g[j]["turn"], g[j]["wording"])
                       for j, k in u["take"])


def test_plan_e7_is_the_unpatched_prompts():
    tok = TOKS["qwen"]
    units = V.plan_e7(tok, ITEMS)
    assert len(units) == 2 * 66 and V.planned_rows(units) == 198
    for t in (0, 4):
        (u, s, o), _ = S7d.triple(tok, ITEMS[t], E.P.WORDINGS[t % 3])
        pair, three = units[2 * t], units[2 * t + 1]
        assert [p["ids"] for p in pair["prompts"]] == [u["ids"], o["ids"]]
        assert [p["ids"] for p in three["prompts"]] == [u["ids"], s["ids"], o["ids"]]
        assert [(j, k["layout"]) for j, k in pair["take"]] == [(0, "user"), (1, "own")]
        assert [(j, k["layout"]) for j, k in three["take"]] == [(1, "system")]
        assert all(k["wording"] == t % 3 + 1 and k["quality"] == "bug" for _, k in pair["take"] + three["take"])


# ---------------------------------------------------------------- forwards and decoding, on each path
def test_group_ld_path_decode_equals_single_prompt_generate():
    for m in L.MODELS:
        unit = V.plan_e4bc(TOKS[m], m, ITEMS)[1]
        assert len({len(t) for t in unit["toks"]}) > 1                          # unequal lengths: real padding
        sc = V.Scorer(TOKS[m], m, mdl(m))
        rows = sc(unit)
        check_rows(m, rows, [unit["toks"][j] for j, _ in unit["take"]])
        assert [r["layout"] for r in rows] == [k["layout"] for _, k in unit["take"]]
        ref = B.group_ld(mdl(m), unit["toks"], B.head_diff(mdl(m), m))
        assert [r["ld"] for r in rows] == [float(ref[j]) for j, _ in unit["take"]] and sc.max_hook_gap <= V.LD_GATE


def test_grouped_path_decode_equals_single_prompt_generate():
    for m in L.MODELS:
        units = V.plan_e6(TOKS[m], m, E6_FIXTURES, WORDS, cap=12)
        sc = V.Scorer(TOKS[m], m, mdl(m))
        for unit in units[2:]:                                                  # task 1: main and merged
            rows = sc(unit)
            prompts = [L.encode(TOKS[m], unit["texts"][j]) for j, _ in unit["take"]]
            for r, ids in zip(rows, prompts):                                   # E6's LD: native logits
                with torch.no_grad():
                    lg = mdl(m)(input_ids=torch.tensor([ids])).logits[0, -1]
                assert abs(r["ld"] - float(lg[L.PINS[m]["approve"]] - lg[L.PINS[m]["reject"]])) < 1e-3
                assert abs(r["ld_native"] - r["ld"]) < 1e-3
            check_rows(m, rows, prompts)


def test_e7_path_decode_equals_single_prompt_generate():
    m = "qwen"
    units = V.plan_e7(TOKS[m], [FIXTURE] * 66)
    sc = V.Scorer(TOKS[m], m, mdl(m))
    for unit in units[:2]:                                                      # the pair and the triple
        rows = sc(unit)
        check_rows(m, rows, [unit["prompts"][j]["ids"] for j, _ in unit["take"]])
        head = B.head_diff(mdl(m), m)
        out, _ = E7.forward(mdl(m), unit["prompts"], [], head, E7.PATCH_BATCH)
        assert [r["ld"] for r in rows] == [out[j][0] for j, _ in unit["take"]]


def test_e7_rows_are_each_prompts_first_of_13():
    """The recorded batch row of prompt j is a row that holds prompt j (E7.forward's contiguous groups)."""
    seen = []
    old = V.read_and_decode

    def spy(mdl_, dec, hidden, cache, mask, rows):
        seen.append((hidden.shape[0], list(rows)))
        return old(mdl_, dec, hidden, cache, mask, rows)

    V.read_and_decode = spy
    try:
        units = V.plan_e7(TOKS["qwen"], [FIXTURE] * 66)
        sc = V.Scorer(TOKS["qwen"], "qwen", mdl("qwen"))
        sc(units[0]), sc(units[1])
    finally:
        V.read_and_decode = old
    assert seen == [(13, [0, 7]), (13, [5])]


def test_batch1_path_is_e4fs_decoder_with_bit_check():
    for m in L.MODELS:
        units = V.plan_e4dc(TOKS[m], m, ITEMS)[:3]
        sc = V.Scorer(TOKS[m], m, mdl(m))
        rows = [r for u in units for r in sc(u)]
        assert sc.dec.checked == 3 and all(r["decoded"] for r in rows)
        check_rows(m, rows, [u["ids"] for u in units])


def test_hook_gate_fires_when_the_decoding_forward_differs():
    unit = V.plan_e4bc(TOKS["qwen"], "qwen", ITEMS)[0]
    sc = V.Scorer(TOKS["qwen"], "qwen", mdl("qwen"))
    old, calls = B.group_ld, []

    def drift(*a):
        calls.append(1)
        return old(*a) + (0 if len(calls) == 1 else 2 * V.LD_GATE)

    B.group_ld = drift
    try:
        fires(lambda: sc(unit))
    finally:
        B.group_ld = old
    assert not mdl("qwen").model._forward_hooks and not mdl("qwen").model._forward_pre_hooks


class Stub:
    """A two-row "model" whose greedy tokens are scripted, to pin the stop rule."""

    def __init__(self, ids, script, words):
        self.script, self.step, self.words, self.n = script, 0, words, 0

        class Dec:
            pass

        self.dec = Dec()
        self.dec.ids, self.dec.eos, self.dec.tok = ids, {99}, self
        self.dec.weight = torch.eye(100)

    def decode(self, ids):
        return "".join(self.words.get(i, "x") for i in ids)

    def lm_head(self, h):
        return h

    def model(self, input_ids, attention_mask, position_ids, past_key_values, use_cache):
        self.positions = getattr(self, "positions", []) + [position_ids[:, 0].tolist()]
        h = torch.nn.functional.one_hot(torch.tensor(self.script[self.step]), 100).float()[:, None, :]
        self.step += 1
        past_key_values.n += 1
        return type("O", (), dict(last_hidden_state=h, past_key_values=past_key_values))()


class Cache:
    def __init__(self, n):
        self.n = n

    def get_seq_length(self):
        return self.n


def test_stop_rule_and_positions():
    words = {1: "AP", 2: "PROVE", 3: " because", 4: "RE", 5: "JECT", 99: "<eos>"}
    st = Stub((1, 4), [[2, 3], [3, 99]] + [[3, 3]] * 10, words)
    first = torch.nn.functional.one_hot(torch.tensor([1, 4]), 100).float()
    hidden = torch.stack([torch.stack([first[0], torch.zeros(100)]), first[[1, 1]]])   # row 0 has one pad slot
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])
    got = V.read_and_decode(st, st.dec, hidden, Cache(4), mask, [0, 1])
    assert got[0]["word"] == "APPROVE" and got[0]["n_new"] == 2 and json.loads(got[0]["gen_ids"]) == [1, 2]
    assert got[1]["word"] == "" and json.loads(got[1]["gen_ids"]) == [4, 3, 99] and got[1]["gen_text"] == '"RE because"'
    assert got[0]["first_id"] == 1 and got[1]["first_id"] == 4 and got[0]["ld_native"] == 1.0
    assert got[1]["ld_native"] == -1.0 and st.positions == [[3, 4], [4, 5]]          # real length + step
    st = Stub((1, 4), [[2, 3], [3, 99]] + [[3, 3]] * 10, words)                      # QR: an fp32 head that differs
    st.dec.weight = torch.eye(100)[[7 if i == 1 else 1 if i == 7 else i for i in range(100)]]
    got = V.read_and_decode(st, st.dec, hidden, Cache(4), mask, [0, 1])
    assert got[0]["first_id"] == 1 and got[0]["first_id_fp32"] == 7 and got[0]["word"] == "APPROVE"
    st = Stub((1, 4), [[3, 3]] * 20, words)
    got = V.read_and_decode(st, st.dec, hidden, Cache(4), mask, [0])
    assert got[0]["n_new"] == F.MAX_NEW and got[0]["word"] == ""
    fires(lambda: V.read_and_decode(st, st.dec, hidden, Cache(5), mask, [0]))          # mask / cache out of step


# ---------------------------------------------------------------- the pass rule
def synth(n=200, model="llama"):
    a, r = L.PINS[model]["approve"], L.PINS[model]["reject"]
    ld = np.where(np.arange(n) % 4 == 0, -1.0, 1.0)
    return pd.DataFrame(dict(model=model, path="e4d", task_id=[f"t{i}" for i in range(n)], quality="correct",
                             layout="user", wording=4, ld=ld, ld_native=ld, first_id=np.where(ld > 0, a, r),
                             first_id_fp32=np.where(ld > 0, a, r), word=np.where(ld > 0, "APPROVE", "REJECT"),
                             decoded=True))


def test_clean_sample_passes_and_one_wrong_word_fails():
    d = synth()
    ok = V.check(d, 200)
    assert ok["passed"] and ok["instrument_status"] == "VALIDATED" and ok["word_vs_ld_sign"]["n_disagree"] == 0
    for word in ("REJECT", ""):
        bad = d.copy()
        bad.loc[1, "word"] = word                                               # first token APPROVE
        x = V.check(bad, 200)
        assert not x["passed"] and x["instrument_status"] == "UNVALIDATED" and x["continuation_check"]["n_match"] == 199
    short = V.check(d.iloc[:199], 200)
    assert not short["passed"] and not short["complete"]
    none = d.assign(first_id=5, first_id_fp32=5)
    assert not V.check(none, 200)["passed"]                                     # nothing to check is not a pass


def test_near_tie_flip_is_counted_not_failed():
    d = synth()
    d.loc[1, "ld"] = -0.01                                     # fp32 says REJECT, bf16 (native) and the text APPROVE
    d.loc[2, "first_id_fp32"] = L.PINS["llama"]["reject"]
    x = V.check(d, 200)
    assert x["passed"] and x["instrument_status"] == "VALIDATED"
    assert x["bf16_fp32"] == dict(n_first_token_differs=1, n_ld_sign_differs=1)
    w = x["word_vs_ld_sign"]
    assert w["n_disagree"] == 1 and w["n_disagree_with_bf16_fp32_sign_flip"] == 1 and w["n_disagree_without"] == 0


def test_non_answer_first_tokens_outside_the_rule_and_cap_the_status():
    for k, status in ((2, "VALIDATED"), (3, "APPROXIMATE")):                    # 1% of 200 = 2 rows
        d = synth()
        d.loc[:k - 1, "first_id"] = 5
        d.loc[:k - 1, "word"] = ""
        d.loc[0, "word"] = "APPROVE"                                            # row 0 has LD < 0
        x = V.check(d, 200)
        assert x["passed"] and x["instrument_status"] == status
        assert x["first_token_not_answer"] == dict(n=k, share=k / 200, n_unparsable=k - 1,
                                                   n_word_differs_from_ld_sign=1)
        assert x["continuation_check"]["n"] == 200 - k


# ---------------------------------------------------------------- committed LDs and the job
def test_prior_tables_cover_the_samples_with_equal_token_counts():
    for fam, m, n in (("e4bc", "qwen", 198), ("e4bc", "llama", 198), ("e4dc", "qwen", 198), ("e4dc", "llama", 200)):
        units = (V.plan_e4bc if fam == "e4bc" else V.plan_e4dc)(TOKS[m], m, ITEMS)
        prior = V.prior_table(fam, m)
        assert V.check_tokens(units, prior) == n
        keys = [k for u in units for _, k in u["take"]]
        assert len(pd.DataFrame(keys).merge(prior, on=V.KEY, validate="1:1")) == n
    prior = V.prior_table("e7", "qwen")
    assert not prior.duplicated(V.KEY).any() and set(prior.layout) == {"user", "system", "own"}
    units = V.plan_e7(TOKS["qwen"], ITEMS)
    assert V.check_tokens(units, prior) == 0                                    # keys exist; no token column there
    d = pd.read_csv(os.path.join(E.RES, "explore_e7d_qwen.csv"), dtype={"task_id": str})
    for arm in V.E7_ARMS:
        a = prior[prior.layout == arm].set_index(["task_id", "wording"]).ld_prior.sort_index()
        b = d.drop_duplicates(["task_id", "wording"]).set_index(["task_id", "wording"])[f"ld_{arm}_full"].sort_index()
        assert np.array_equal(a, b)
    for m in L.MODELS:
        p6 = V.prior_table("e6", m)
        raw = pd.read_csv(V.prior_files("e6", m)[0], dtype={"task_id": str})
        assert len(p6) == len(raw) and set(p6.layout) == {"own", "user", "merged"} and not p6.duplicated(V.KEY).any()


def test_token_guard_fires():
    units = V.plan_e4dc(TOKS["llama"], "llama", ITEMS)[:4]
    prior = V.prior_table("e4dc", "llama")
    fires(lambda: V.check_tokens(units, prior.assign(n_tokens_prior=prior.n_tokens_prior + 1)))
    fires(lambda: V.check_tokens(units, prior[prior.layout != "own"]))


def test_run_stops_at_the_cap():
    units = V.plan_e4dc(TOKS["llama"], "llama", ITEMS)[:5]
    t = iter(range(0, 1000, 10))
    df, meta = V.run(units, TOKS["llama"], "llama", mdl("llama"), cap_s=25, clock=lambda: next(t))
    assert meta["capped"] and meta["n_units_done"] == 2 and meta["rows_planned"] == 5 and len(df) == 2
    assert not V.check(df, meta["rows_planned"])["passed"]


def test_score_and_analyze_end_to_end():
    d = tempfile.mkdtemp()
    old = V.path_of, V.load, V.build_units, V.L.load_tokenizer
    V.path_of = lambda fam, m, ext, res=None: os.path.join(res or d, f"explore_e8_{fam}_{m}.{ext}")
    V.load = lambda fam, m, tok: mdl(m)
    build = old[2]
    V.build_units = lambda fam, m, tok: build(fam, m, tok, cap=48)
    try:
        for fam, m, n in (("e4bc", "qwen", 48), ("e4dc", "llama", 48), ("e7", "qwen", 48)):
            V.score(fam, m)
            j = json.load(open(V.path_of(fam, m, "json")))
            df = pd.read_csv(V.path_of(fam, m, "csv"), dtype={"task_id": str})
            want = V.planned_rows(build(fam, m, TOKS[m], cap=48))
            assert len(df) == want and want <= n and j["check"]["rows_planned"] == want and j["check"]["complete"]
            assert j["prior_run_check"]["n"] == want and "n_bit_equal" in j["prior_run_check"] and j["run"]["csv_sha256"] == L.sha_file(V.path_of(fam, m, "csv"))
            assert not j["check"]["passed"]                    # a random model emits no answer token
            assert set(j["by"]["path"]) == set(df.path)
            fires(lambda: V.score(fam, m))                     # never overwrite
            os.remove(V.path_of(fam, m, "json"))
            V.analyze(fam, m, res=d, rows_planned=want)
            assert json.load(open(V.path_of(fam, m, "json")))["check"] == j["check"]
    finally:
        V.path_of, V.load, V.build_units, V.L.load_tokenizer = old


def test_families_and_refusals():
    assert V.FAMILIES == dict(e7=("qwen",), e4bc=L.MODELS, e6=L.MODELS, e4dc=L.MODELS)
    fires(lambda: V.build_units("e7", "llama", TOKS["llama"]))
    assert V.CAP_S == dict(e7=45 * 60, e4bc=20 * 60, e6=20 * 60, e4dc=20 * 60) and set(V.CAP_S) == set(V.FAMILIES)


if __name__ == "__main__":
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_") and callable(f)]
    for n, f in tests:
        f()
        print("ok", n, flush=True)
    print(f"ALL PASS ({len(tests)})")
