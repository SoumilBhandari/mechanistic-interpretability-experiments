"""EXPLORE E4c (src/explore_e4c.py). CPU only: tokenizers, items and tiny RANDOM models; no weights, no GPU.
Run: nice -n 19 .venv/bin/python -B tests/test_explore_e4c.py"""
import os, sys, tempfile

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import torch
import b8p0_lib as L
import explore_e14_lib as E
import explore_e4b as B
import explore_e4c as C
from test_explore_e4b import FIXTURE, ITEMS, TOKS, fires, tiny

E4B_GRID = (B.LAYOUTS, B.CONTRASTS, B.ROWS_PER_TASK, B.REGROUP_COPIES, B.REGROUP_TASKS)


def at(rows):
    return {(r["layout"], r["quality"], r["wording"]): r["prompt"] for r in rows}


def test_prompts_literal_and_e4b_bytes():
    r = at(C.task_rows(TOKS["qwen"], "qwen", FIXTURE))
    assert len(r) == 36
    base = at(B.task_rows(TOKS["qwen"], "qwen", FIXTURE))
    assert all(r[k] == v for k, v in base.items())                       # user / own / merged are E4b's bytes
    T = "Task:\n```python\ndef f(x):\n    \"\"\"Is x positive?\"\"\"\n```"
    K = "```python\ndef f(x):\n    return x >= 0\n```"
    W = C.P.WORDINGS[0]
    head = f"<|im_start|>system\n{E.SYSTEM}<|im_end|>\n<|im_start|>user\n{T}<|im_end|>\n"
    tail = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    assert r[("system", "bug", 1)] == head + f"<|im_start|>system\n{K}<|im_end|>\n<|im_start|>user\n{W}<|im_end|>\n" + tail
    assert r[("filler", "bug", 1)] == (head + "<|im_start|>assistant\nNoted.<|im_end|>\n" +
                                       f"<|im_start|>user\n{K}\n\n{W}<|im_end|>\n" + tail)
    assert r[("empty", "bug", 1)] == (head + "<|im_start|>user\n<|im_end|>\n" +
                                      f"<|im_start|>user\n{K}\n\n{W}<|im_end|>\n" + tail)
    for m, tok in TOKS.items():                                          # token diffs of the empty-turn arm
        d = C.arm_diffs(tok, C.task_rows(tok, m, FIXTURE))["empty->filler"]
        p = L.PINS[m]
        assert d[0]["removed"] == [p["user"]] and d[0]["added"] == [p["assistant"]]
        assert "".join(x["added_text"] for x in d[1:]) == "Noted." and not any(x["removed"] for x in d[1:])


def test_system_is_one_token_swap_on_every_cell():
    for m, tok in TOKS.items():
        p = L.PINS[m]
        for item in ITEMS:
            r = at(C.task_rows(tok, m, item))                            # asserts the swap inside
            for q in C.QUALITIES:
                for w in (1, 2, 3):
                    for other, role in (("user", "user"), ("own", "assistant")):
                        a, b = L.encode(tok, r[(other, q, w)]), L.encode(tok, r[("system", q, w)])
                        d = [(x, y) for x, y in zip(a, b) if x != y]
                        assert len(a) == len(b) and d == [(p[role], p["system"])]
        rows = C.task_rows(tok, m, FIXTURE)                              # the check can fail
        sw = C.swap_check(tok, m, rows)
        assert sw["user"]["one_token_role_swap"] and sw["own"]["one_token_role_swap"]
        for x in rows:
            if x["layout"] == "system":
                x["prompt"] += " x"
        assert not C.swap_check(tok, m, rows)["user"]["one_token_role_swap"]


def test_one_shared_shape_batch_per_task():
    """Every main-pass forward: a batch-1 shared prefix, then all 36 rows in ONE right-padded batch."""
    m, tok = "qwen", TOKS["qwen"]
    mdl, calls = tiny(m), []

    def spy(model, toks, head, **kw):
        calls.append((len(toks), kw))
        return B.group_ld(model, toks, head, **kw)
    built = [C.task_rows(tok, m, it) for it in ITEMS[:2]]
    C.run(built, m, tok, mdl, scorer=spy)
    assert calls[:2] == [(36, {}), (36, {})] and all(n == 36 for n, _ in calls)     # regroup batches are 36 rows too


def test_run_end_to_end():
    d = tempfile.mkdtemp()
    for m, tok in TOKS.items():
        mdl = tiny(m)
        built = [C.task_rows(tok, m, it) for it in ITEMS[:3]]
        df, meta = C.run(built, m, tok, mdl)
        assert (B.LAYOUTS, B.CONTRASTS, B.ROWS_PER_TASK, B.REGROUP_COPIES, B.REGROUP_TASKS) == E4B_GRID      # restored
        assert len(df) == 108 and meta["rows_per_task"] == 36
        head = B.head_diff(mdl, m)
        want = []
        for rows in built:
            for r in rows:
                with torch.no_grad():
                    want.append(float(mdl.model(input_ids=torch.tensor([L.encode(tok, r["prompt"])]))
                                      .last_hidden_state[0, -1].float() @ head))
        assert np.abs(df.ld.values - np.array(want)).max() < 1e-4
        rc = meta["regroup_check"]
        assert not rc["warn"] and rc["copies"] == 6 and len(rc["tasks"]) == 1 and set(rc["max_abs_ld"]["layout_fixed"]) == set(C.LAYOUTS)
        assert set(rc["max_abs_contrast_change"]["same"]) == set(C.CONTRASTS)
        df.to_csv(C.csv_path(m, d), index=False)
        meta["csv_sha256"] = L.sha_file(C.csv_path(m, d))
        E.write_json(C.meta_path(m, d), meta)
        ref = df[df.layout.isin(B.LAYOUTS)].assign(ld=lambda x: x.ld + 0.25 * (x.layout == "own"))
        ref.to_csv(os.path.join(d, f"ref_{m}.csv"), index=False)
    q = pd.read_csv(C.csv_path("qwen", d), dtype={"task_id": str})
    e4 = q[q.layout.isin(["user", "own"])].assign(split="test",
                                                  arm=lambda x: x.layout.map({"user": "neutral", "own": "own"}))
    e4[["task_id", "split", "quality", "arm", "wording", "ld"]].to_csv(os.path.join(d, "e4.csv"), index=False)
    ref = lambda m: os.path.join(d, f"ref_{m}.csv")
    res = C.analyze(d, os.path.join(d, "e4.csv"), ref)
    assert res["decides"]["metric"] == "ld" and res["decides"]["card_reading"] == res["flags"]["ld"]
    c = res["models"]["llama"]["e4b_csv_check"]
    assert c["n"] == 54 and abs(c["max_abs"] - 0.25) < 1e-9 and c["n_over_1e3"] == 18
    assert res["models"]["qwen"]["e4_csv_check"]["max_abs"] < 1e-9
    fires(lambda: C.analyze(d, os.path.join(d, "e4.csv"), ref))


def planted(model, own, system, filler, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 2, 81)
    rows = []
    for t in range(81):
        for q in C.QUALITIES:
            for lay in C.LAYOUTS:
                for w in (1, 2, 3):
                    mu = base[t] + 0.2 * w + dict(user=0, merged=0, own=own, system=system, filler=filler, empty=0)[lay]
                    rows.append(dict(model=model, task_id=f"t{t}", quality=q, layout=lay, wording=w,
                                     ld=mu + noise * rng.normal()))
    return pd.DataFrame(rows)


def test_analyzer_and_flags():
    cases = dict(role=(2, 0, 0), nonuser=(2, 2, 0), turn=(2, 0, 2), none=(0, 0, 0), system_above=(1, 2, 0))
    for name, (o, s, f) in cases.items():
        r = C.analyze_frame(planted("qwen", o, s, f))
        lv = dict(user=0, merged=0, own=o, system=s, filler=f, empty=0)
        for k, (a, b) in C.CONTRASTS.items():
            assert abs(r["contrasts"][k]["bug"]["ld"]["est"] - (lv[a] - lv[b])) < 1e-9, (name, k)
        x = C.card_flags({"qwen": r})["ld"]["qwen"]
        assert x["assistant_role"] == (name == "role"), (name, x)
        assert x["system_like_own"] == (name == "nonuser"), (name, x)
        assert x["filler_like_own"] == (name == "turn"), (name, x)
        assert x["readable"] == (name != "none")
        assert x["below_0"] == (["own_minus_system"] if name == "system_above" else []), (name, x)


def test_noisy_null_and_planted():
    """QR: with cell noise, a null reads nothing and a planted assistant-role effect is found; LD is the deciding metric."""
    x = C.card_flags({"qwen": C.analyze_frame(planted("qwen", 0, 0, 0, noise=1.0, seed=3))})["ld"]["qwen"]
    assert not x["readable"] and not (x["assistant_role"] or x["system_like_own"] or x["filler_like_own"]), x
    x = C.card_flags({"qwen": C.analyze_frame(planted("qwen", 1.5, 0, 0, noise=1.0, seed=4))})["ld"]["qwen"]
    assert x["readable"] and x["assistant_role"] and not x["system_like_own"] and not x["filler_like_own"], x
    assert C.DECIDES == "ld" and C.DECIDES in C.METRICS


if __name__ == "__main__":
    torch.set_num_threads(1)
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name, flush=True)
    print("ALL PASS")
