"""Synthetic-answer test of scripts/wordings_confirm_tally.py. Run: .venv/bin/python tests/test_wordings_confirm_tally.py"""
import hashlib, json, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import wordings_confirm_tally as T


def make(d, n, verdict):
    """verdict(reader, item_index) -> the three booleans."""
    texts = [f"Synthetic wording number {i} about the code above." for i in range(n)]
    ids = [f"w{i + 1:02d}" for i in range(n)]
    (d / "blind_packet.json").write_text(json.dumps(dict(zip(ids, texts))))
    (d / "blind_key.json").write_text(json.dumps({w: f"a{i:02d}" for i, w in enumerate(ids)}))
    (d / "writer_a.json").write_text(json.dumps([dict(draft_id=f"a{i:02d}", text=t) for i, t in enumerate(texts)]))
    (d / "writer_b.json").write_text("[]")
    for r in range(3):
        (d / f"reads/r{r}").mkdir(parents=True, exist_ok=True)
        ans = {w: dict(zip(T.CRIT, verdict(r, i)), reason="x") for i, w in enumerate(ids)}
        (d / f"reads/r{r}/answers.json").write_text(json.dumps(ans))
    return ids, texts


def raises(d, exc):
    try:
        T.tally(d)
    except exc:
        return True
    return False


def test_pass_rule_order_and_agreement():
    y = (True, True, True)

    def v(r, i):
        if i < 3:       # one reader fails it: still passes at 2/3
            return (True, True, r != 0)
        if i < 6:       # two readers fail it, on different criteria: fails
            return ((False, True, True), (True, False, True), y)[r]
        return y

    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        ids, texts = make(d, 50, v)
        rep, h = T.tally(d)
        out = json.loads((d / "final_40.json").read_text())
        assert rep["n_pass"] == 47 and rep["failed_ids"] == ids[3:6]
        want = sorted((x for i, x in enumerate(texts) if not 3 <= i < 6), key=T.sha)[:40]
        assert out["wordings"] == want
        assert out["wordings_sha256"] == T.sha(json.dumps(want, ensure_ascii=False))
        assert h == hashlib.sha256((d / "final_40.json").read_bytes()).hexdigest()
        assert rep["per_reader"]["r0"]["n_pass"] == 44 and rep["per_reader"]["r2"]["n_pass"] == 50
        assert rep["per_reader"]["r2"]["agree_with_majority"] == 0.94
        assert rep["pairwise"]["r0|r1"]["item_pass"] == 0.94
        assert rep["pairwise"]["r1|r2"]["leniency_neutral"] == 0.94


def test_errors():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        make(d, 45, lambda r, i: (True, True, not (i < 6 and r < 2)))
        assert raises(d, RuntimeError) and not (d / "final_40.json").exists()      # 39 pass
        make(d, 45, lambda r, i: (True, True, not (i < 5 and r < 2)))
        T.tally(d)                                                                 # exactly 40 pass
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        make(d, 45, lambda r, i: (True, True, True))
        p = d / "reads/r2/answers.json"
        good = json.loads(p.read_text())
        for bad in ({k: v for k, v in good.items() if k != "w01"},
                    {**good, "w01": {**good["w01"], "natural": "yes"}},
                    {**good, "w99": good["w01"]}):
            p.write_text(json.dumps(bad))
            assert raises(d, ValueError)
        p.unlink()
        assert raises(d, ValueError)                                               # only 2 readers


if __name__ == "__main__":
    test_pass_rule_order_and_agreement()
    test_errors()
    print("2/2 PASS")
