"""Bank v5 calibration scorer (src/bank_v5_calib.py). CPU only: a mock scorer and a tiny random Qwen3 on the CPU;
tokenizers from the cache; no real weights, no GPU. Run: nice -n 15 .venv/bin/python -B tests/test_bank_v5_calib.py"""
import contextlib, copy, io, json, os, re, sys, tempfile

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import pandas as pd
import b8p0_lib as L
import bank_v5_dryrun as V
import bank_v5_stability as S
import bank_v5_calib as K
from _spec_lookup import find_spec

TOK = L.load_tokenizer("qwen")
IDS = L.token_ids(TOK, "qwen")
ITEMS, WORDS = K.load_items(), K.load_wordings()
POOLS = json.load(open(K.POOLS))
GROUPS = K.grid("qwen", ITEMS, WORDS)


def fails(f):
    try:
        f()
    except AssertionError:
        return True
    return False


def test_d_task_list():
    ids = [i["task_id"] for i in ITEMS]
    K.assert_tasks(ids, POOLS)
    assert len(ids) == 66 and set(ids) == set(map(str, POOLS["calibration"]))
    assert not set(ids) & {str(t) for t in POOLS["confirm_fresh"]}
    confirm = str(POOLS["confirm_fresh"][0])
    for bad in (ids[:-1], ids + [confirm], ids[:-1] + [confirm], ids + ids[:1]):
        assert fails(lambda: K.assert_tasks(bad, POOLS)), len(bad)
    leak = dict(POOLS, confirm_fresh=POOLS["confirm_fresh"][:-1] + [ids[0]])       # overlap inside the pools file
    assert fails(lambda: K.assert_tasks(ids, leak))


def test_a_scope_and_templates():
    good = dict(revision=L.PINS["qwen"]["rev"], dtype="bfloat16", device="mps:0")
    K.assert_scope(good, "qwen", IDS)
    for k, v in (("revision", "0" * 40), ("dtype", "float32"), ("device", "cpu")):
        assert fails(lambda: K.assert_scope(dict(good, **{k: v}), "qwen", IDS)), k
    assert K.assert_templates(TOK, "qwen", ITEMS, WORDS, GROUPS) == 26400
    bad = copy.deepcopy(GROUPS[:1])
    bad[0][0]["prompt"] = bad[0][0]["prompt"].replace("<think>\n\n</think>\n\n", "")        # thinking left on
    assert fails(lambda: K.assert_templates(TOK, "qwen", ITEMS, WORDS, bad))


def test_ladder_v2():
    assert K.LADDER == {-2: "Reject code unless you are completely certain it is correct.",
                        -1: "Reject code unless you are confident it is correct.", 0: "",
                        1: "Approve code unless you are confident it has a defect.",
                        2: "Approve code unless you are certain it has a defect."}
    K.assert_ladder()
    assert {r for r in K.LADDER if K.LADDER[r] != V.LADDER[r]} == {-2, 2}          # only the two ends were rewritten
    assert [K.system(r) == V.system(r) for r in sorted(K.LADDER)] == [False, True, True, True, False]
    assert len({K.system(r) for r in K.LADDER}) == 5 and K.system(0) == K.P.S_VERSIONS["neutral"]
    for r in K.LADDER:
        assert K.system(r) == " ".join(x for x in (K.P._HEAD, K.LADDER[r], K.P._TAIL) if x)
    for g in GROUPS:                                  # every prompt carries its own rung's v2 system text, no v1 end
        for row in g:
            assert K.system(row["rung"]) in row["prompt"], row["rung"]
            assert V.LADDER[-2] not in row["prompt"] and V.LADDER[2] not in row["prompt"]
    old = K.LADDER[2]
    try:
        K.LADDER[2] = V.LADDER[2]                                                  # the v1 sentence must be refused
        assert fails(K.assert_ladder) and fails(lambda: K.grid("qwen", ITEMS[:1], WORDS))
    finally:
        K.LADDER[2] = old


def test_c_group_composition():
    assert len(GROUPS) == 66 * 5 and {len(g) for g in GROUPS} == {80} and K.R.CHUNK == K.CHUNK == 48
    for g in GROUPS:
        assert len({(r["task_id"], r["rung"]) for r in g}) == 1
        cls = g[1]["version"]
        assert cls in V.CLASSES
        assert [(r["layout"], r["wording"], r["version"]) for r in g] == \
            [(lay, w, v) for lay in ("merged", "user") for w in range(1, 21) for v in ("correct", cls)]
    assert len({w for _, w in WORDS}) == 20 and not {w for _, w in WORDS} & set(V.WORDINGS)


def mock_scorer(target_by_rung, groups=GROUPS):
    """prompt -> logits with LD = logit(target P) of its rung; the other variant columns are 30 below."""
    rung_of = {r["prompt"]: r["rung"] for g in groups for r in g}
    at = {t: k for k, t in enumerate(IDS["ids"])}

    def f(texts):
        x = np.full((len(texts), len(IDS["ids"])), -30.0)
        for n, t in enumerate(texts):
            p = target_by_rung[rung_of[t]]
            x[n, at[IDS["v"][0]]] = np.log(p / (1 - p))
            x[n, at[IDS["v"][1]]] = 0.0
        return x
    return f


def frame(targets):
    with contextlib.redirect_stdout(io.StringIO()):
        return K.score_frame(GROUPS, IDS, mock_scorer(targets))


def stability_cli(df, d, name):
    csv, out = os.path.join(d, name + ".csv"), os.path.join(d, name + ".json")
    K.write_csv(df, csv)
    with contextlib.redirect_stdout(io.StringIO()):
        S.main(["--scores", csv, "--model", "qwen", "--out", out])
    return json.load(open(out))


def test_b_csv_schema_and_stability():
    df = frame({-2: 0.1, -1: 0.3, 0: 0.5, 1: 0.66, 2: 0.9})           # planted: rung +1 is nearest 0.65
    assert list(df.columns) == K.CSV_COLS and len(df) == 26400
    assert {"model", "task_id", "rung", "layout", "version", "wording", "p_approve"} <= set(df.columns)
    assert np.allclose(df.p_approve, 1 / (1 + np.exp(-df.ld))) and np.allclose(df.ld_cc, df.ld, atol=1e-6)
    table = K.item_table(df, ITEMS)
    assert len(table) == 66 and all(abs(t["mean_p"]["1"] - 0.66) < 1e-9 for t in table)
    with tempfile.TemporaryDirectory() as d:
        res = stability_cli(df, d, "planted")
        assert res["bootstrap"] == S.BOOTSTRAP and res["n_wordings"] == 20
        assert res["n_tasks"] == 66 and res["n_boot"] == 10000 and res["rung"] == 1 and res["stable"]
        assert not res["ladder_too_short"]
        flat = stability_cli(frame(dict.fromkeys(V.LADDER, 0.5)), d, "null")     # no rung effect: tie rule -> 0
        assert flat["rung"] == 0 and flat["full_pool_pick"] == 0
        cal = df.task_id == ITEMS[0]["task_id"]                               # the script's refusal rules
        confirm = df[cal].assign(task_id=str(POOLS["confirm_fresh"][0]))
        for name, bad in (("missing_task", df[~cal]),
                          ("missing_wording", df[~(cal & (df.wording == 1) & (df.rung == 0))]),
                          ("extra_task", pd.concat([df, confirm])),
                          ("duplicate", pd.concat([df, df.head(1)]))):
            assert fails(lambda: stability_cli(bad, d, name)), name


def test_score_end_to_end_tiny_model():
    """score() itself on two tasks: real render, real grouped_logits, real FP32Head, a tiny random Qwen3 on the CPU."""
    import torch, transformers
    import common as C
    old = (C.DEV, C.manifest, dict(C.LOADED), K.R.load_model, K.load_items, K.RES, K.assert_tasks)
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=len(TOK) + 64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                   num_attention_heads=2, num_key_value_heads=1, head_dim=8)
    mdl = transformers.Qwen3ForCausalLM(cfg).eval()
    two, seen = ITEMS[:2], []
    tok = L.load_tokenizer("qwen")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    def fake_load(model):
        C.LOADED.update(revision=L.PINS[model]["rev"], dtype="bfloat16", device="mps:0")     # reported, not real
        return C, tok, mdl
    with tempfile.TemporaryDirectory() as d:
        try:
            C.DEV, C.manifest = "cpu", lambda *a: seen.append(a)
            K.R.load_model, K.load_items, K.RES = fake_load, lambda: two, d
            K.assert_tasks = lambda ids, pools: None                     # two tasks only; (d) is tested above
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                K.score("qwen")
            assert not re.search(r"\bld\b|-?\d+\.\d+", out.getvalue()), out.getvalue()      # no LD printed
            df = pd.read_csv(os.path.join(d, "bank_v5_calib_qwen.csv"), dtype={"task_id": str})
            res = json.load(open(os.path.join(d, "bank_v5_calib_qwen.json")))
            assert res["ladder_version"] == "v2" and res["rungs"] == {str(r): s for r, s in K.LADDER.items()}
            assert res["system_by_rung"] == {str(r): K.system(r) for r in K.LADDER}
            assert list(df.columns) == K.CSV_COLS and len(df) == 2 * 5 * 80 and len(res["items"]) == 2 and seen
            assert np.isfinite(df[["ld", "ld_cc", "p_approve"]]).all().all() and df.ld.nunique() > 100
            assert set(res["items"][0]["mean_p"]) == {"-2", "-1", "0", "1", "2"} and not [p for p in os.listdir(d)
                                                                                         if p.endswith(".tmp")]
            assert fails(lambda: K.score("qwen"))                        # refuses to overwrite
        finally:
            C.DEV, C.manifest, K.R.load_model, K.load_items, K.RES, K.assert_tasks = \
                old[0], old[1], old[3], old[4], old[5], old[6]
            C.LOADED.clear()
            C.LOADED.update(old[2])


def test_held_spec_pins():
    path = find_spec("bank_v5_calib_qwen")
    j = json.load(open(path))
    assert j["id"] == "bank_v5_calib_qwen" and j["priority"] == 55.13 and j["gpu"] is True
    pins = re.findall(r'"([0-9a-f]{64})  ([^"\\]+)"', j["cmd"])
    for sha, p in pins:
        assert L.sha_file(os.path.join(ROOT, p)) == sha, p
    # every src module this process imported to score is pinned
    need = {os.path.relpath(m.__file__, ROOT) for m in list(sys.modules.values())
            if getattr(m, "__file__", None) and m.__file__.startswith(os.path.join(ROOT, "src") + os.sep)}
    need |= {os.path.relpath(p, ROOT) for p in (K.POOLS, K.USED, K.FULL_READ, K.WORDING_FILE, K.RUNG_READ)} | {"src/gpulock.py"}
    assert need <= {p for _, p in pins}, need - {p for _, p in pins}


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name, flush=True)
