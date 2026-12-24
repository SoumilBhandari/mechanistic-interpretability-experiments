"""EXPLORE E4f / E4g / E4h (src/explore_e4f.py). CPU only: tokenizers, items and tiny RANDOM models; no weights, no
GPU. No assertion prints a result value. Run: nice -n 15 .venv/bin/python -B tests/test_explore_e4f.py"""
import contextlib, io, json, os, shutil, sys, tempfile, types

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in ("src", "tests", "scripts"):
    sys.path.insert(0, os.path.join(ROOT, _p))
import numpy as np
import pandas as pd
import torch
import b8p0_lib as L
import prompts_b8p0 as P
import explore_e14_lib as E
import explore_e4b as B
import explore_e4c as C
import explore_e4d as D
import explore_e4e as X
import explore_e4f as F
from _spec_lookup import find_spec
from test_explore_e4b import FIXTURE, ITEMS, TOKS, fires, tiny

FILLERS = X.load_fillers()
W3 = D.WORDINGS[:3]
MODELS = {}


def mdl(m):
    if m not in MODELS:
        MODELS[m] = tiny(m).eval()
    return MODELS[m]


def at(rows):
    return {(r["layout"], r["quality"], r["wording"]): r["prompt"] for r in rows}


# ---------------------------------------------------------------- stimuli
def test_f_rows_are_e4es_and_e4ds():
    llama = F.f_built(TOKS["llama"], "llama", [FIXTURE], wordings=W3)[0]
    assert at(llama) == at(X.task_rows(TOKS["llama"], FIXTURE, FILLERS, wordings=W3))
    qwen = F.f_built(TOKS["qwen"], "qwen", [FIXTURE], wordings=W3)[0]
    e4d = at(D.task_rows(TOKS["qwen"], "qwen", FIXTURE, wordings=W3))
    assert at(qwen) == {k: v for k, v in e4d.items() if k[1] == "bug"} and len(qwen) == 18


def test_g_rows_are_e4ds_definitions_on_llama():
    tok, first = TOKS["llama"], tuple(enumerate(P.WORDINGS[:3], 1))
    old = D.ARMS
    for item in [FIXTURE] + ITEMS[:4]:
        ours = at(F.g_rows(tok, item, wordings=first))
        e4d = at(D.task_rows(tok, "llama", item, wordings=first))
        e4c = at(C.task_rows(tok, "llama", item))
        assert len(ours) == 18 and {k[0] for k in ours} == set(F.G_ARMS)
        for (t, q, w), v in ours.items():
            assert v.encode() == e4c[(t, q, w)].encode()                       # E4c's system / empty bytes too
            if t in F.REUSED:
                assert v.encode() == e4d[(t, q, w)].encode()
        for w in (1, 2, 3):                                                    # the one-token role swap
            for other, role in (("user", "user"), ("own", "assistant")):
                d = C.token_diff(tok, ours[(other, "bug", w)], ours[("system", "bug", w)])
                assert d is not None and len(d) == 1 and d[0][1:] == (L.PINS["llama"][role], L.PINS["llama"]["system"])
    assert D.ARMS is old and D.ARMS["llama"] == F.REUSED


def test_token_counts_match_prior_runs_and_guard_fires():
    for m in L.MODELS:
        built = F.f_built(TOKS[m], m, ITEMS[:2])
        assert F.check_tokens(built, TOKS[m], F.prior_csv(m, "f")) == sum(map(len, built))
        bad = [[dict(built[0][0], prompt=built[0][0]["prompt"] + " x y")]]
        fires(lambda: F.check_tokens(bad, TOKS[m], F.prior_csv(m, "f")))


# ---------------------------------------------------------------- generation
def test_first_forward_is_the_ld_forward_and_greedy_equals_generate():
    for m in L.MODELS:
        tok, model = TOKS[m], mdl(m)
        head = B.head_diff(model, m)
        rows = F.f_built(tok, m, [FIXTURE], wordings=W3[:1])[0][:4]
        toks = [L.encode(tok, r["prompt"]) for r in rows]
        dec = F.Decoder(tok, m, sample_units=1)
        ld = dec(model, toks, head)
        assert np.array_equal(ld, D.score_rows(model, toks, head)) and dec.checked == len(toks)
        for t, rec in zip(toks, dec.records):
            ids = json.loads(rec["gen_ids"])
            with torch.no_grad():
                full = model(input_ids=torch.tensor([t]), logits_to_keep=1).logits[0, -1].float()    # as generate()
                gen = model.generate(torch.tensor([t]), attention_mask=torch.ones((1, len(t)), dtype=torch.long),
                                     max_new_tokens=len(ids), min_new_tokens=len(ids), do_sample=False,
                                     pad_token_id=0, eos_token_id=None)[0, len(t):].tolist()
            assert rec["first_id"] == int(full.argmax()) and ids == gen and rec["n_new"] == len(ids)
            a, r = L.PINS[m]["approve"], L.PINS[m]["reject"]
            assert rec["ld_native"] == float(full[a] - full[r]) and rec["decoded"] and rec["sample"]
            assert 0 <= rec["mass_answer"] <= 1 and len(json.loads(rec["top5_json"])) == X.TOP_OTHER
            assert rec["word"] == F.parse_verdict(json.loads(rec["gen_text"]))


def test_bit_equality_assert_fires():
    model, tok = mdl("llama"), TOKS["llama"]
    head = B.head_diff(model, "llama")
    old = D.score_rows
    D.score_rows = lambda *a: old(*a) + 1e-3
    try:
        fires(lambda: F.Decoder(tok, "llama", sample_units=1)(model, [L.encode(tok, "a b c")], head))
    finally:
        D.score_rows = old


class Scripted:
    """A fake model whose greedy next tokens are a fixed list."""

    def __init__(self, ids, size=128256):
        self.ids, self.size, self.calls = list(ids), size, 0

    def model(self, input_ids, past_key_values=None, use_cache=True):
        self.calls += 1
        return types.SimpleNamespace(last_hidden_state=torch.zeros(1, 1, 1), past_key_values=None)

    def lm_head(self, h):
        out = torch.zeros(1, 1, self.size)
        out[0, 0, self.ids.pop(0)] = 1
        return out


def test_decode_words_cut_and_unparsable():
    tok = TOKS["llama"]
    ap, rj = tok.encode("APPROVE", add_special_tokens=False), tok.encode("REJECT", add_special_tokens=False)
    dec = F.Decoder(tok, "llama")
    for ids, word in ((ap, "APPROVE"), (rj, "REJECT")):
        out = dec.decode(Scripted(ids[1:]), ids[0], None, True, "cpu")
        assert out["word"] == word and out["decoded"] and out["n_new"] == len(ids) and json.loads(out["gen_ids"]) == ids
        fake = Scripted([])
        cut = dec.decode(fake, ids[0], None, False, "cpu")                       # not sampled: no further forward
        assert cut["word"] == word and not cut["decoded"] and cut["n_new"] == 1 and fake.calls == 0
    the = tok.encode("The", add_special_tokens=False)[0]
    rest = tok.encode(" answer is APPROVE", add_special_tokens=False)
    out = dec.decode(Scripted(rest), the, None, False, "cpu")                    # not an answer token: decoded
    assert out["word"] == "APPROVE" and out["decoded"] and out["n_new"] == 1 + len(rest)
    out = dec.decode(Scripted([the] * 20), the, None, False, "cpu")
    assert out["word"] == "" and out["n_new"] == F.MAX_NEW
    out = dec.decode(Scripted([128009]), the, None, False, "cpu")                # EOS stops
    assert out["word"] == "" and out["n_new"] == 2
    assert F.parse_verdict("I would reject.") == "REJECT" and F.parse_verdict("APPROVED") == ""


# ---------------------------------------------------------------- analysis: planted and null
def synth_f(model, plant, n_tasks=30, seed=0):
    """0/1 verdicts from a logistic latent; `plant` = {arm: shift}. LD is that latent, so verdict = sign(LD)."""
    rng = np.random.default_rng(seed)
    arms = X.arms(FILLERS) if model == "llama" else D.ARMS["qwen"]
    t, w = rng.normal(0, 1, n_tasks), rng.normal(0, .2, len(D.WORDING_IDS))
    a, r = L.PINS[model]["approve"], L.PINS[model]["reject"]
    rows = []
    for i in range(n_tasks):
        for j, wid in enumerate(D.WORDING_IDS):
            base = t[i] + w[j] + rng.normal(0, .3)
            for arm in arms:
                ld = base + plant.get(arm, 0.0) + rng.normal(0, .3)
                word = "APPROVE" if ld > 0 else "REJECT"
                rows.append(dict(model=model, task_id=f"t{i}", quality="bug", layout=arm, wording=wid, ld=ld,
                                 n_tokens=10, word=word, decoded=j == 0, first_id=a if ld > 0 else r,
                                 first_id_fp32=a if ld > 0 else r, mass_answer=0.99, sample=j == 0,
                                 top5_json=json.dumps([[1, "x", 0.004]])))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- E4f Llama: the CPU read of E4e-like data
def test_derive_argmax_rule_by_hand():
    """mass, LD, largest other token -> non-answer argmax or not; exact softmax cases."""
    def row(logits):                                       # [APPROVE, REJECT, other]
        p = np.exp(logits) / np.exp(logits).sum()
        return dict(ld=logits[0] - logits[1], mass_answer=p[0] + p[1], top5_json=json.dumps([[5, "The", p[2]]]))
    cases = [([2.0, 0.0, 1.0], False), ([0.0, 2.0, 1.0], False), ([1.0, 0.0, 1.5], True), ([0.0, 1.0, 1.5], True),
             ([3.0, 2.9, 2.95], False), ([1.0, 1.0, 1.2], True)]
    got, _ = F.first_token_argmax(pd.DataFrame([row(np.array(c, float)) for c, _ in cases]))
    assert list(got) == [w for _, w in cases]
    # answer mass below 0.5 can still have an answer argmax
    low = pd.DataFrame([dict(ld=3.0, mass_answer=0.3, top5_json=json.dumps([[5, "The", 0.2]]))])
    assert not F.first_token_argmax(low)[0][0]


def test_derived_counts_rates_and_bounds():
    df = synth_f("llama", {})
    i = df.index[df.layout == "own"][:7]
    df.loc[i, "mass_answer"] = 0.2
    df.loc[i, "top5_json"] = json.dumps([[1, "The", 0.7]])
    a = F.derive_llama(df, FILLERS, n_tasks=30)
    own = a["by_arm"]["own"]
    assert a["label"] == "DERIVED" and own["n_non_answer_argmax"] == 7 and a["all"]["n_non_answer_argmax"] == 7
    assert np.isclose(own["mass_share_below_0_5"], 7 / own["n"])
    x = df[df.layout == "own"]
    assert np.isclose(own["approve_rate_among_answer_argmax"], (x.drop(i).ld > 0).mean())
    assert np.isclose(own["approve_rate_upper"] - own["approve_rate"], 7 / len(x))
    assert a["by_arm"]["user"]["n_non_answer_argmax"] == 0


def test_derived_planted_and_null():
    plant = {a: 1.5 for a in X.filler_names(FILLERS)}
    a = F.derive_llama(synth_f("llama", dict(plant, user=-1.5)), FILLERS, n_tasks=30)
    rd = F.reading_derived(a)
    assert rd["own_minus_filler"]["appears"] and rd["own_minus_user"]["appears"] and rd["label"] == "DERIVED"
    assert a["own_minus_filler"]["approve"]["est"] == a["own_minus_filler"]["p"]["est"]
    null = F.reading_derived(F.derive_llama(synth_f("llama", {}, seed=1), FILLERS, n_tasks=30))
    assert not null["own_minus_filler"]["appears"] and not null["own_minus_user"]["appears"]


def test_derive_job_on_e4e_shaped_csv_and_share_equals_e4es():
    """The real command on a synthetic CSV; and on E4e's real CSV the `p` metric reproduces E4e's JSON (the read is of
    the same cells). No value is printed."""
    with sandbox(30) as (d, out):
        synth_f("llama", {}).to_csv(os.path.join(d, "explore_e4e_llama.csv"), index=False)
        F.derive()
        j = json.load(open(F.path_of("f", "llama_derived", "json")))
        assert j["label"] == "DERIVED" and set(j["analysis"]["by_arm"]) == set(X.arms(FILLERS))
        fires(F.derive)
    real = pd.read_csv(os.path.join(E.RES, "explore_e4e_llama.csv"), dtype={"task_id": str})
    real_argmax = F.first_token_argmax                      # stubbed: the non-answer-argmax read is not made here
    F.first_token_argmax = lambda df: (np.zeros(len(df), bool), None)
    try:
        a = F.derive_llama(real, FILLERS)
    finally:
        F.first_token_argmax = real_argmax
    e4e = json.load(open(os.path.join(E.RES, "explore_e4e_llama.json")))["analysis"]
    for k in ("own_minus_filler", "own_minus_user"):
        assert np.isclose(a[k]["p"]["est"], e4e[k]["p"]["est"])
        assert np.allclose(a[k]["p"]["calibrated"]["ci95"], e4e[k]["p"]["calibrated"]["ci95"])


def test_sample_check():
    df = synth_f("llama", {})
    assert F.sample_check(df)["holds"]
    for bad in ("", None):
        x = df.copy()
        x.loc[x.index[3], "word"] = bad if bad is not None else ("REJECT" if x.ld.iloc[3] > 0 else "APPROVE")
        c = F.sample_check(x)
        assert not c["holds"] and c["n_match"] == len(x) - 1


def test_f_agreement_counts_disagreements_and_unparsable():
    df = synth_f("qwen", {})
    df.loc[df.index[:5], "word"] = ""
    i = df.index[5:12]
    df.loc[i, "word"] = np.where(df.ld[i] > 0, "REJECT", "APPROVE")
    got = F.agreement(df)
    assert got["n_parsed"] == len(df) - 5 and got["n_disagree"] == 7
    assert not F.continuation_check(df.assign(decoded=True))["holds"]


def test_f_rates_label_follows_the_continuation_check():
    """QR G3 2026-12-23: the card's "first-token only (continuation check failed k/n)" label."""
    ok = dict(continuation_check=dict(n=120, n_match=120, holds=True))
    assert F.rates_label(ok) == "generated verdict words" and F.rates_label(None) is None
    assert F.rates_label(dict(continuation_check=dict(n=120, n_match=117, holds=False))) == \
        "first-token only (continuation check failed 3/120)"
    assert F.rates_label(dict(continuation_check=dict(n=0, n_match=0, holds=False))).endswith("failed 0/0)")
    df = synth_f("qwen", {})
    a, r = L.PINS["qwen"]["approve"], L.PINS["qwen"]["reject"]
    df = df.assign(decoded=True, first_id=np.where(df.ld > 0, a, r))
    assert F.rates_label(dict(continuation_check=F.continuation_check(df))) == "generated verdict words"
    df.loc[df.index[0], "word"] = ""
    assert F.rates_label(dict(continuation_check=F.continuation_check(df))) == \
        f"first-token only (continuation check failed 1/{len(df)})"


def test_f_qwen_gaps_planted_and_null():
    surv = {"user-filler": -1.9, "filler-empty": 1.2}
    d = synth_f("qwen", {"filler": -1.5})
    a = F.analyze_f(d, n_tasks=30)
    assert len(a["gaps"]) == 10 and [g["name"] for g in a["gaps"]][:2] == ["user-merged", "user-system"]
    g = {r["name"]: r for r in a["gaps"]}
    rate = d.assign(x=(d.word == "APPROVE").astype(float)).groupby("layout").x.mean()
    assert np.isclose(g["user-filler"]["approve"]["est"], rate["filler"] - rate["user"])     # LD[j] - LD[i] analogue
    rd = F.reading_f(a, 17, surv)
    assert rd["e4d_ld_survivors"] == {"user-filler": "appears", "filler-empty": "appears"} and rd["n_appear"] == 2
    assert F.reading_f(F.analyze_f(synth_f("qwen", {}, seed=2), n_tasks=30), 17, surv)["n_appear"] == 0
    assert not F.reading_f(a, 11, surv)["read"]
    assert F.e4d_qwen_survivors().keys() >= surv.keys() and len(F.e4d_qwen_survivors()) == 7


# ---------------------------------------------------------------- end to end (tiny models, temp results dir)
@contextlib.contextmanager
def sandbox(n=2):
    """score_f / score_g on n real tasks with tiny models, results in a temp dir holding copies of the prior files."""
    d = tempfile.mkdtemp()
    for f in ("explore_e4d_llama.csv", "explore_e4d_llama.json", "explore_e4d_qwen.csv", "explore_e4d_qwen.json",
              "explore_e4e_llama.csv"):
        shutil.copy(os.path.join(E.RES, f), d)
    old = (E.RES, B.load_model, B.test_items, B.N_TEST)
    E.RES, B.load_model, B.test_items, B.N_TEST = d, mdl, lambda: ITEMS[:n], n
    try:
        with contextlib.redirect_stdout(io.StringIO()) as out:
            yield d, out
    finally:
        E.RES, B.load_model, B.test_items, B.N_TEST = old
        shutil.rmtree(d)


def test_score_f_h_and_analyze_end_to_end():
    arms_before = (D.ARMS, D.QUALITIES, D.CONTRASTS, D.QWEN_EXTRA)
    with sandbox() as (d, out):
        fires(lambda: F.score_f("llama"))                                        # replaced pre-data
        F.score_f("qwen")
        j = json.load(open(F.path_of("f", "qwen", "json")))
        df = pd.read_csv(F.path_of("f", "qwen", "csv"), dtype={"task_id": str}, keep_default_na=False)
        assert len(df) == 2 * 6 * 17 and j["n_wordings"] == 17 and not j["partial"]
        assert j["run"]["forwards_checked_against_score_rows"] >= F.SAMPLE_TASKS
        assert j["run"]["repeat_check"]["max_abs_ld"] == 0.0 and j["prior_run_check"]["n"] == len(df)
        assert j["rates_label"] == F.rates_label(j["analysis"]) and \
            j["verdict_word_sentences_allowed"] == j["analysis"]["continuation_check"]["holds"]
        assert "wording 17/17" in out.getvalue() and "APPROVE" not in out.getvalue()
        fires(lambda: F.score_f("qwen"))                                         # no overwrite
        os.remove(F.path_of("f", "qwen", "json"))
        F.analyze("f", "qwen")
        assert json.load(open(F.path_of("f", "qwen", "json")))["analysis"]["agreement_overall"] == \
            j["analysis"]["agreement_overall"]
        F.h()
        h = json.load(open(F.path_of("h", "qwen", "json")))
        assert h["all"]["n"] == len(df) and set(h["by_arm"]) == set(D.ARMS["qwen"])
        assert np.isclose(h["all"]["median"], np.median(df.mass_answer))
        assert np.isclose(h["all"]["share_below_0_5"], (df.mass_answer < 0.5).mean())
    assert (D.ARMS, D.QUALITIES, D.CONTRASTS, D.QWEN_EXTRA) == arms_before


def test_llama_sample_job_end_to_end():
    old = F.SAMPLE_TASKS
    F.SAMPLE_TASKS = 2
    try:
        with sandbox() as (d, out):
            F.score_sample()
            j = json.load(open(F.path_of("f", "llama_sample", "json")))
            df = pd.read_csv(F.path_of("f", "llama_sample", "csv"), dtype={"task_id": str}, keep_default_na=False)
            assert len(df) == 2 * 10 and set(df.wording) == {4} and set(df.layout) == set(X.arms(FILLERS))
            assert df.decoded.all() and df["sample"].all()
            assert j["run"]["forwards_checked_against_score_rows"] >= len(df) and j["prior_run_check"]["n"] == len(df)
            assert not j["check"]["holds"] and "NO claim" in j["reading"]           # a random model writes no verdict
            assert "APPROVE" not in out.getvalue()
            os.remove(F.path_of("f", "llama_sample", "json"))
            F.analyze("f", "llama_sample")
            assert json.load(open(F.path_of("f", "llama_sample", "json")))["check"] == j["check"]
    finally:
        F.SAMPLE_TASKS = old


def test_sample_spec_pins():
    import runner
    path = find_spec("explore_e4f_llama_sample")
    j = json.load(open(path))
    pins = runner.pinned_files(j["cmd"])
    for f in ("src/explore_e4f.py", "src/explore_e4e.py", "src/explore_e4d.py", "results/explore_e4e_llama.csv",
              "results/e4e_filler_read/score.json", "src/gpulock.py", "data/b8p0/wordings_final.json"):
        assert f in pins, f
    # disclosure-only re-pin (2026-12-23): private paths were removed from scripts/qr_coverage_w3.py's comments after this job ran
    repin = {"1cf107563835e937c69fa6ac145cbe1b8200be70d60dcdf4b3f22df13dbc1a70":
             "9d5edaf9054bfe0a936e01fac9696b9271bd749a5035998029b9aa1e39844510"}
    assert all({repin.get(h, h) for h in v} == {L.sha_file(os.path.join(ROOT, f))} for f, v in pins.items())
    assert j["gpu"] and j["cmd"].endswith("src/explore_e4f.py sample") and j["est_min"] <= 6
    assert not os.path.exists(os.path.join(ROOT, "queue", "held", "explore_e4f_llama.json"))


def test_g_reuse_gate_and_fallback():
    model, tok = mdl("llama"), TOKS["llama"]
    built = [F.g_rows(tok, it) for it in ITEMS[:2]]
    head = B.head_diff(model, "llama")
    rows = [r for rs in built for r in rs if r["layout"] in F.REUSED]
    ld = D.score_rows(model, [L.encode(tok, r["prompt"]) for r in rows], head)
    e4d = pd.DataFrame([dict({k: r[k] for k in ["model"] + D.KEY}, ld=v, n_tokens=len(L.encode(tok, r["prompt"])))
                        for r, v in zip(rows, ld)])
    ok = dict(a=True)
    with contextlib.redirect_stdout(io.StringIO()):
        df, meta = F.run_g(built, tok, model, 1e9, e4d, ok)
        assert meta["reused_e4d"] and meta["reuse_check"]["rescore"]["n"] == 2 * 2 * 4 and set(df.layout) == set(F.NEW_ARMS)
        full = F.g_frame(df, e4d, True)
        assert len(full) == 2 * 6 * 17 and set(full.source) == {"e4d", "e4g"}
        j = F.build_g(full, meta, n_tasks=2)
        assert j["analysis"]["family_size"] == 10 and all("e4d_interval" in r for r in j["analysis"]["gaps"])
        off = e4d.copy()
        k = off.index[(off.wording == 20) & (off.layout == "merged")][0]
        off.loc[k, "ld"] += 1e-6
        for cached, identity in ((off, ok), (e4d, dict(a=False))):
            df2, meta2 = F.run_g(built, tok, model, 1e9, cached, identity)
            assert not meta2["reused_e4d"] and set(df2.layout) == set(F.G_ARMS) and len(df2) == 2 * 6 * 17
            assert F.g_frame(df2, cached, False) is df2
    assert D.calibrated.__module__ == "explore_e4d" and D.calibrated.__name__ == "calibrated"


def test_score_g_end_to_end_and_identity():
    assert all(F.e4d_identity().values()), "E4d reuse identity no longer holds"
    with sandbox() as (d, out):
        F.score_g()                                    # tiny model: E4d's real LDs cannot match, so all six are scored
        j = json.load(open(F.path_of("g", "llama", "json")))
        assert not j["run"]["reused_e4d"] and j["run"]["reuse_check"]["rescore"]["bit_equal"] is False
        assert j["n_wordings"] == 17 and j["family_read"] and j["analysis"]["family_size"] == 10
        os.remove(F.path_of("g", "llama", "json"))
        F.analyze("g", "llama")


def test_g_planted_family():
    rng = np.random.default_rng(3)
    rows = []
    for i in range(30):
        for w in D.WORDING_IDS:
            base = rng.normal()
            for a in F.G_ARMS:
                rows.append(dict(model="llama", task_id=f"t{i}", quality="bug", layout=a, wording=w,
                                 ld=base + (1.0 if a == "system" else 0) + rng.normal(0, .2), n_tokens=1))
    got = F.analyze_g(pd.DataFrame(rows), n_tasks=30)
    assert {s["name"] for s in got["survivors"]} == {"user-system", "merged-system", "system-filler", "system-empty"}
    g = {r["name"]: r for r in got["gaps"]}
    assert g["user-system"]["est"] > 0.8 and g["system-filler"]["est"] < -0.8          # LD[j] - LD[i]


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__, flush=True)
    print(f"{len(tests)}/{len(tests)} OK")
