"""E4f Llama gen4 (src/explore_e4f_gen4.py). CPU only: tokenizer, items and a tiny RANDOM model; no weights, no GPU.
Run: nice -n 15 .venv/bin/python -B tests/test_explore_e4f_gen4.py"""
import contextlib, io, json, os, sys

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in ("src", "tests", "scripts"):
    sys.path.insert(0, os.path.join(ROOT, _p))
import numpy as np
import pandas as pd
import explore_e4f as F
import explore_e4f_gen4 as G
from _spec_lookup import find_spec
from explore_e4f import B, D, E, L, X
from test_explore_e4b import FIXTURE, ITEMS, TOKS, fires
from test_explore_e4f import Scripted, at, sandbox, synth_f

TOK = TOKS["llama"]


def test_cells_are_e4ds_four_llama_arms():
    assert G.ARMS == ("user", "own", "merged", "filler")
    for item in [FIXTURE] + ITEMS[:3]:
        ours = at(G.built_rows(TOK, [item])[0])
        e4d = at(D.task_rows(TOK, "llama", item))
        assert ours == {k: v for k, v in e4d.items() if k[1] == "bug"} and len(ours) == 4 * 17
    built = G.built_rows(TOK, ITEMS)
    assert F.check_tokens(built, TOK, os.path.join(E.RES, G.PRIOR)) == 5508


def test_every_row_is_decoded_to_the_word():
    ap, rj = TOK.encode("APPROVE", add_special_tokens=False), TOK.encode("REJECT", add_special_tokens=False)
    assert (len(ap), len(rj)) == (3, 2)                                  # the projection's verdict lengths
    dec = G.FullDecoder(TOK, "llama")
    for ids, word in ((ap, "APPROVE"), (rj, "REJECT")):
        fake = Scripted(ids[1:])
        out = dec.decode(fake, ids[0], None, False, "cpu")               # not sampled, answer first token
        assert out["decoded"] and out["word"] == word and out["n_new"] == len(ids) and fake.calls == len(ids) - 1


def synth4(plant, seed=0):
    rows = synth_f("llama", {}, seed=seed)
    d = rows[rows.layout.isin(["user", "own", "filler_1", "filler_2"])].copy()
    d["layout"] = d.layout.replace({"filler_1": "merged", "filler_2": "filler"})
    d["ld"] = d.ld + d.layout.map(plant).fillna(0.0)
    d["word"] = np.where(d.ld > 0, "APPROVE", "REJECT")
    a, r = L.PINS["llama"]["approve"], L.PINS["llama"]["reject"]
    d["first_id"] = d["first_id_fp32"] = np.where(d.ld > 0, a, r)
    return d.assign(decoded=True, n_new=np.where(d.ld > 0, 3, 2))


def test_planted_and_null():
    a = G.analyze_frame(synth4(dict(user=-1.5, merged=-1.5, filler=1.5)), n_tasks=30)
    rd = G.reading(a, 17)
    assert rd["ld_pattern_appears"] == dict(own_minus_user=True, own_minus_merged=True, own_minus_noted=True)
    assert a["agreement_overall"]["agreement"] == 1.0 and a["first_token_to_word_check"]["holds"]
    null = G.reading(G.analyze_frame(synth4({}, seed=1), n_tasks=30), 17)
    assert not any(null["ld_pattern_appears"].values())
    assert not G.reading(a, 11)["read"]


def test_score_end_to_end_tiny():
    with sandbox() as (d, out):
        G.score()
        j = json.load(open(F.path_of("f", G.NAME, "json")))
        df = pd.read_csv(F.path_of("f", G.NAME, "csv"), dtype={"task_id": str}, keep_default_na=False)
        assert len(df) == 2 * 4 * 17 and df.decoded.all() and j["n_wordings"] == 17 and not j["partial"]
        assert j["run"]["forwards_checked_against_score_rows"] >= int(df["sample"].sum()) > 0
        assert (df.n_new > 1).any() and j["prior_run_check"]["n"] == len(df)
        assert "APPROVE" not in out.getvalue() and "wording 17/17" in out.getvalue()
        fires(G.score)
        os.remove(F.path_of("f", G.NAME, "json"))
        G.analyze()
        assert json.load(open(F.path_of("f", G.NAME, "json")))["analysis"]["agreement_overall"] == \
            j["analysis"]["agreement_overall"]


def test_spec_pins():
    import runner
    j = json.load(open(find_spec("explore_e4f_llama_gen4")))
    pins = runner.pinned_files(j["cmd"])
    for f in ("src/explore_e4f_gen4.py", "src/explore_e4f.py", "src/explore_e4d.py", "results/explore_e4d_llama.csv",
              "scripts/tci_fixed.py", "src/gpulock.py"):
        assert f in pins, f
    # disclosure-only re-pin (2026-12-23): private paths were removed from scripts/qr_coverage_w3.py's comments after this job ran
    repin = {"1cf107563835e937c69fa6ac145cbe1b8200be70d60dcdf4b3f22df13dbc1a70":
             "9d5edaf9054bfe0a936e01fac9696b9271bd749a5035998029b9aa1e39844510"}
    assert all({repin.get(h, h) for h in v} == {L.sha_file(os.path.join(ROOT, f))} for f, v in pins.items())
    assert j["gpu"] and j["cmd"].endswith("src/explore_e4f_gen4.py score") and j["est_min"] <= 45


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__, flush=True)
    print(f"{len(tests)}/{len(tests)} OK")
