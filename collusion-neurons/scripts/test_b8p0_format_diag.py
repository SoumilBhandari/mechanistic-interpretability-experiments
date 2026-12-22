"""CPU test of src/b8p0_format_diag.py on hand-written replies. No model, no tokenizer.

  .venv/bin/python scripts/test_b8p0_format_diag.py
"""
import json, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import b8p0_format_diag as D

B = "def f(x):\n    return x"
CASES = [
    # name, reply, class, block extracted
    ("plain", f"```python\n{B}\n```", "accepted", True),
    ("prose around", f"Here:\n\n```python\n{B}\n```\nDone.", "accepted", True),
    ("py", f"```py\n{B}\n```", "accepted", True),
    ("python3", f"```python3\n{B}\n```", "accepted", True),
    ("trailing space", f"```python \n{B}\n```", "accepted", True),
    ("bare", f"```\n{B}\n```", "accepted", True),
    ("no fence", B, "i_no_fence", False),
    ("empty", "", "i_no_fence", False),
    ("tildes", f"~~~python\n{B}\n~~~", "ii_variant", False),
    ("PYTHON", f"```PYTHON\n{B}\n```", "ii_variant", False),
    ("space before tag", f"``` python\n{B}\n```", "ii_variant", False),
    ("crlf", f"```python\r\n{B}\r\n```", "ii_variant", False),
    ("two blocks", f"```python\n{B}\n```\nExample:\n```python\nf(1)\n```", "iii_multi", False),
    ("three blocks", "\n".join([f"```\n{B}\n```"] * 3), "iii_multi", False),
    ("unclosed", f"```python\n{B}", "iv_other", False),
    ("inline backticks", f"Use ``` fences.\n```python\n{B}\n```", "iv_other", False),
]


def main():
    for name, text, cls, ok in CASES:
        r = D.record("qwen", 1, text, 10, False, "f")
        assert (r["cls"], r["block_extracted"]) == (cls, ok), (name, r["cls"], r["block_extracted"])
        bare = name == "no fence"      # bare valid code: still class (i), now accepted by the builder
        assert r["builder"] == ("accepted" if ok or bare else "not_one_block"), name
        assert D.record("qwen", 1, text, D.L.MAX_NEW, True, "f")["builder"] == "hit_limit", name
    assert {c for _, _, c, _ in CASES} == set(D.CLASSES)
    with tempfile.TemporaryDirectory() as d:
        D.OUT = d
        recs = lambda m: [D.record(m, i, t, 10, False, "f") for i, (_, t, _, _) in enumerate(CASES)]
        D.save("qwen", recs("qwen"))
        D.save("llama", recs("llama"))
        s = D.save("llama", recs("llama"))           # a re-run replaces, does not duplicate
        assert s == json.load(open(os.path.join(d, "format_diag_summary.json")))
        for m in ("qwen", "llama"):
            assert s[m]["n"] == len(CASES) and s[m]["block_fallbacks"] == sum(not c[3] for c in CASES)
            assert s[m]["classes"] == {c: sum(x[2] == c for x in CASES) for c in D.CLASSES}
        with open(os.path.join(d, "format_diag.jsonl")) as f:
            assert len(f.read().split("\n")[:-1]) == 2 * len(CASES)
    print(f"OK: {len(CASES)} replies, classes {sorted(D.CLASSES)}")


if __name__ == "__main__":
    main()
