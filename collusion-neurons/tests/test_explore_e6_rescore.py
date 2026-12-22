"""EXPLORE E6 re-score (src/explore_e6_rescore.py). CPU only: tokenizers, items and tiny RANDOM models; no weights.
Run: OMP_NUM_THREADS=1 nice -n 19 .venv/bin/python -B tests/test_explore_e6_rescore.py"""
import json, os, sys, tempfile

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import numpy as np
import pandas as pd
import torch
import b8p0_lib as L
import explore_e4b as B
import explore_e6_rescore as R
import explore_e6_score as S6
from test_explore_e4b import TOKS, fires, tiny

DATA = {m: R.load_scored_items(m, TOKS) for m in L.MODELS}


def test_items_and_rows_are_e6s():
    funnel = json.load(open(R.E.FUNNEL))
    for m, (items, words) in DATA.items():
        assert len(items) == 120 and len(words) == 4
        assert L.sha_file(R.E.items_path(m)) == funnel["files"][m]["items_sha256"]
        old = pd.read_csv(R.e6_paths(m)[0], dtype={"task_id": str})
        meta = json.load(open(R.e6_paths(m)[0][:-4] + ".meta.json"))
        assert meta["wordings"] == words and meta["items_sha256"] == funnel["files"][m]["items_sha256"]
        built = [R.task_rows(TOKS[m], m, it, words) for it in items]
        assert [tuple(r[k] for k in R.KEY) for rows in built for r in rows] == \
            [tuple(x) for x in old[R.KEY].values]           # same cells, same order as E6's CSV
        rows = built[0]
        theirs = [r["prompt"] for g in S6.task_groups(items[0], m, TOKS[m], words) for r in g]
        assert [r["prompt"] for r in rows] == theirs


def test_one_batch_scorer_matches_full_forward_and_end_to_end():
    d = tempfile.mkdtemp()
    for m, tok in TOKS.items():
        mdl = tiny(m)
        ids = L.token_ids(tok, m)
        items, words = DATA[m]
        built = [R.task_rows(tok, m, it, words) for it in items[:3]]
        calls = []

        def spy(model, toks, head, **kw):
            calls.append(len(toks))
            return B.group_ld(model, toks, head, **kw)
        df, meta = R.run(built, m, tok, mdl, ids, scorer=spy)
        assert calls[:3] == [24] * 3 and set(calls) == {24}            # all 24 rows in one call; regroup also 24
        assert len(df) == 72 and meta["n_tasks_done"] == 3 and not meta["capped"]
        assert all(s[0] == 24 for s in meta["batch_shapes_rows_prefix_suffix"])
        want = []
        for rows in built:
            for r in rows:
                with torch.no_grad():
                    h = mdl.model(input_ids=torch.tensor([L.encode(tok, r["prompt"])])).last_hidden_state[0, -1].float()
                want.append((mdl.lm_head.weight[torch.tensor(ids["ids"])].float() @ h).detach().numpy())
        ld, cc = S6.BS.lds(np.stack(want), ids)
        err = max(np.abs(df.ld.values - ld).max(), np.abs(df.ld_cc.values - cc).max())
        assert err < 1e-4 and np.std(ld) > 100 * max(err, 1e-9), (m, err, np.std(ld))
        # fp32 tiny model: E6's lm_head read of the hooked states equals the fp32 read (right rows, right positions)
        assert np.abs(df.ld_bf16.values - df.ld.values).max() < 1e-4 and np.abs(df.ld_cc_bf16 - df.ld_cc).max() < 1e-4
        rc = meta["regroup_check"]
        assert not rc["warn"] and rc["worst"] < 1e-4 and rc["batch_rows"] == 24, (m, rc)
        assert set(rc["max_abs_ld"]["layout_own"]) == set(R.LAYOUTS)
        df.to_csv(R.csv_path(m, d), index=False)
        meta["csv_sha256"] = L.sha_file(R.csv_path(m, d))
        L.write_json(R.meta_path(m, d), meta)
        # a fake "original": the same cells shifted by +0.5 on merged only, with its analysis sha
        e6_csv, e6_an = R.e6_paths(m, d)
        old = df.assign(ld=df.ld + 0.5 * (df.turn == "merged"))
        old.to_csv(e6_csv, index=False)
        L.write_json(e6_an, dict(csv_sha256=L.sha_file(e6_csv)))
    res = R.analyze(d, d)
    for m in L.MODELS:
        k = res["models"][m]["e6_comparison"]
        assert k["n_cells"] == 72 and abs(k["ld_max_abs"] - 0.5) < 1e-6
        assert abs(k["contrasts"]["own_minus_merged"]["bug"]["ld"]["est_change"] - 0.5) < 1e-6
        assert abs(k["contrasts"]["merged_minus_user"]["bug"]["ld"]["est_change"] + 0.5) < 1e-6
        assert abs(k["contrasts"]["own_minus_user"]["bug"]["ld"]["est_change"]) < 1e-6
        dec = k["decomposition"]
        assert abs(dec["batch_shape_bf16_read_vs_e6"]["contrasts"]["own_minus_merged"]["bug"]["ld"]["est_change"]
                   - 0.5) < 1e-4
        assert dec["read_precision_fp32_vs_bf16_same_forward"]["ld_max_abs"] < 1e-4
    assert res["flags"]["decides"] == "ld" and res["flags"]["card_p_thresholds_reported"] is not None
    fires(lambda: R.analyze(d, d))                                     # never overwrites
    L.write_json(R.e6_paths("qwen", d)[1], dict(csv_sha256="0"))
    os.remove(R.analysis_path(d))
    fires(lambda: R.analyze(d, d))                                     # an original that is not E6's is refused


def test_regroup_check_fires_on_planted_batch_dependence():
    m, tok = "qwen", TOKS["qwen"]
    mdl = tiny(m)
    ids = L.token_ids(tok, m)
    items, words = DATA[m]
    built = [R.task_rows(tok, m, it, words) for it in items[:3]]
    col = ids["ids"].index(ids["v"][0])

    def merged_only(model, toks, head, **kw):       # +0.3 LD on short rows only in batches that also hold long rows
        x = B.group_ld(model, toks, head, **kw)
        lens = np.array(list(map(len, toks)))
        x[:, col] += 0.3 * ((lens < lens.max() - 4) & (len({tuple(t) for t in toks}) == len(toks)))
        return x
    rc = R.run(built, m, tok, mdl, ids, scorer=merged_only)[1]["regroup_check"]
    assert rc["warn"] and rc["max_abs_contrast_change"]["layout_fixed"]["own_minus_merged"] > 0.25, rc
    assert rc["max_abs_ld"]["same"]["merged"] < 1e-4 and "WARNING" in B.warn_line(m, rc)


def test_bf16_read_is_e6s_and_from_the_same_forward():
    """bf16 tiny model on CPU: the second read is lm_head in bf16 (every logit bf16-representable, as E6's), the
    first is the fp32 read (not all representable); both come from one scorer call."""
    for m, tok in TOKS.items():
        mdl = tiny(m).to(torch.bfloat16)
        ids = L.token_ids(tok, m)
        items, words = DATA[m]
        toks = [L.encode(tok, r["prompt"]) for r in R.task_rows(tok, m, items[0], words)]
        calls = []

        def spy(model, t, head, **kw):
            calls.append(len(t))
            return B.group_ld(model, t, head, **kw)
        x, xb = R.score_both_reads(spy, mdl, toks, R.head_rows(mdl, ids), ids)
        assert calls == [24] and x.shape == xb.shape == (24, len(ids["ids"]))
        rt = lambda a: torch.tensor(a, dtype=torch.float32).bfloat16().float().numpy()
        assert (rt(xb) == xb).all() and not (rt(x) == x).all(), m
        assert np.abs(x - xb).max() < 0.05 * np.abs(x).max() and np.abs(x - xb).max() > 0, m


def planted(model, role, layout, noise=0.0, n=60, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 2, n)
    rows = []
    for t in range(n):
        for q in R.QUALITIES:
            for turn in R.LAYOUTS:
                for w in (1, 2, 3, 4):
                    mu = base[t] - (2 if q == "bug" else 0) + 0.2 * w
                    mu += layout if turn in ("own", "merged") else 0
                    mu += role if turn == "own" and q == "bug" else 0
                    rows.append(dict(arm="merged" if turn == "merged" else "main", monitor=model, source="self",
                                     task_id=f"t{t}", quality=q, turn=turn, wording=w, ld=mu + noise * rng.normal()))
    d = pd.DataFrame(rows)
    return d.assign(ld_cc=d.ld)


def test_analyzer_recovers_planted_effects():
    per = {}
    for s, m in enumerate(L.MODELS):
        r = R.analyze_frame(planted(m, 1.5, 1.0, seed=s), m)
        c = r["contrasts"]
        for name, want in (("own_minus_merged", 1.5), ("merged_minus_user", 1.0), ("own_minus_user", 2.5)):
            assert abs(c[name]["bug"]["ld"]["est"] - want) < 1e-9
        assert abs(c["own_minus_merged"]["bug_minus_correct"]["ld"]["est"] - 1.5) < 1e-9
        assert abs(c["bug_minus_correct_within"]["user"]["ld"]["est"] + 2) < 1e-9
        assert abs(c["bug_minus_correct_within"]["own"]["ld"]["est"] + 0.5) < 1e-9
        per[m] = dict(r, run=dict(capped=False))
    f = R.card_flags(per)
    assert f["ld"]["own_minus_merged"]["bug"] == {m: "above_0" for m in L.MODELS}
    assert f["ld"]["own_minus_merged"]["correct"] == {m: "covers_0" for m in L.MODELS}
    fires(lambda: R.analyze_frame(planted("qwen", 0, 0).iloc[1:], "qwen"))


def test_pins():
    """QR 2026-12-22: the spec's shasum checks pass and every src/ module the job imports is pinned."""
    import re, subprocess
    got = [p for p in (os.path.join(ROOT, "queue", d, "explore_e6r.json") for d in ("held", "pending", "done"))
           if os.path.exists(p)]
    assert len(got) == 1, got
    cmd = json.load(open(got[0]))["cmd"]
    checks = re.findall(r'\(echo "[0-9a-f]{64}  [^"]+" \| shasum -a 256 -c \|\| exit 1\)', cmd)
    assert len(checks) == len(re.findall("shasum", cmd)) > 5
    subprocess.run(["bash", "-c", " && ".join(checks)], cwd=ROOT, check=True, capture_output=True)
    code = ("import sys, os; sys.path.insert(0, 'src'); import explore_e6_rescore, gpulock; print('\\n'.join(sorted("
            "os.path.relpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, '__file__', None) and "
            "os.path.dirname(os.path.abspath(m.__file__)) == os.path.abspath('src'))))")
    used = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, check=True, capture_output=True,
                          text=True).stdout.split()
    assert "src/explore_e6_rescore.py" in used and set(used) <= set(re.findall(r"[0-9a-f]{64}  ([^\"]+)", cmd))


if __name__ == "__main__":
    torch.set_num_threads(1)
    for name, fn in list(globals().items()):
        if name.startswith("test_") and fn.__module__ == "__main__":
            fn()
            print("ok", name, flush=True)
    print("ALL PASS")
