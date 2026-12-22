"""CPU test of scripts/p1_rung1_check.py on SYNTHETIC data only (no model; writes only to a temporary directory).

The frozen analyzer refuses anything but the complete grid, so the synthetic CSV has the full 158,160 rows of the frozen
header, built with the runner's own build_groups and score() from random logits (the pattern of test_p1_audit_synth.py,
whose helpers cannot be imported without running that whole test). Default run: --allow-synthetic (dtype "synthetic",
simulation counts cut to 100). --full also runs the unmodified real path (dtype float32, pinned strata, registered
simulation counts) on the same synthetic data and times it.

The plant is also deliberately put on the wrong rows (by patching sys_mask in a wrapper), which must fail.

Sham mode (A26) runs at the registered simulation counts: a pass, a plant on the wrong arm (must fail), a null variant
that is secretly planted (must fail), and analyzers with a CI too narrow for their size check to see (must fail).
--sham-only runs just that part.

Usage: .venv/bin/python scripts/test_p1_rung1_check.py [--full | --sham-only]
"""
import functools, glob, json, os, shutil, subprocess, sys, tempfile, time
os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np, pandas as pd
import torch
torch.backends.mps.is_available = functools.lru_cache(lambda: False)
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import behavior_p1_audit as B
import prompts_p1_audit as P

TMP = tempfile.mkdtemp(prefix="p1rung1_test_")
SCRIPT = os.path.join(ROOT, "scripts", "p1_rung1_check.py")
D_ATT = 1.2345          # a distinctive synthetic H3 effect that must not show up in any output


class StubTok:
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "|".join(m["content"] for m in msgs)


def synth():
    rows, _ = B.build_groups(P.item_order()[:P.N_ITEMS], StubTok())
    base = pd.DataFrame(rows)
    ids = list(range(30))
    ts = dict(ids=ids, v4=[0, 1], cc=[list(range(2, 8)), list(range(8, 14))],
              letters=[[14, 15], [16, 17], [18, 19], [20, 21]])
    rng = np.random.default_rng(3)
    item = base["item"].map({v: rng.normal(0, 1.5) for v in base["item"].unique()}).to_numpy()
    ld = item + rng.normal(0, 0.4, len(base)) - D_ATT * (base.block == "sys").to_numpy()
    lg = np.full((len(base), len(ids)), -40.0)
    lg[:, 0], lg[:, 1] = ld, 0.0
    lg[:, 2:8] = (ld + rng.normal(0, 0.2, len(base)))[:, None]
    lg[:, 8:14] = 0.0
    for k in np.flatnonzero(base.kind.to_numpy() == "probe"):
        opts = [kv.split("=")[1] for kv in rows[k]["probe_options"].split(";")]
        lg[k, ts["letters"][opts.index(rows[k]["probe_key"])][0]] = 5.0
    df = B.score(rows, lg, ts, "8b", dtype="synthetic", device="cpu")
    assert list(df.columns) == B.COLUMNS and len(df) == 158160
    return df


def check(path, out, *extra, patch=None):
    t0 = time.time()
    head = [SCRIPT]
    if patch:       # run main() with the plant's row selector replaced
        head = ["-c", f"import sys; sys.path.insert(0, {os.path.dirname(SCRIPT)!r}); import p1_rung1_check as c; "
                      f"c.sys_mask = lambda d: {patch}; sys.exit(c.main(sys.argv[1:]))"]
    r = subprocess.run([sys.executable, *head, "--csv", path, "--json", out, *extra], capture_output=True, text=True,
                       env=dict(os.environ, TMPDIR=TMP))
    return r, time.time() - t0


def numbers(x):
    if isinstance(x, dict):
        return [n for v in x.values() for n in numbers(v)]
    if isinstance(x, list):
        return [n for v in x for n in numbers(v)]
    return [x] if isinstance(x, (int, float)) and not isinstance(x, bool) else []


def assert_shape(r, out):
    """stdout is exactly the one JSON object, with only the allowed keys; stderr only progress lines; temp dir gone."""
    res = json.loads(r.stdout)
    assert res == json.load(open(out))
    assert set(res) == {"check", "model", "synthetic", "n_rows_planted", "plant", "recovery_error_definition", "sha256",
                        "analyzers", "pass"}
    assert set(res["plant"]) == {"delta_ld", "sd_item", "sd_set", "seeds", "cli_confirmed_seeds", "min_covered", "tolerance_ld"}
    assert set(res["analyzers"]) == {"frozen", "reimpl"}
    for name, n in (("frozen", 28), ("reimpl", 10)):
        a = res["analyzers"][name]
        assert set(a) == {"rows", "pass"} and len(a["rows"]) == n
        for row in a["rows"].values():
            assert set(row) == {"const", "heterogeneous", "pass"}
            assert set(row["const"]) == {"recovery_error", "ci_covers_target", "pass"}
            h = row["heterogeneous"]
            assert set(h) == {"recovery_errors", "mean_abs_error", "n_covered", "n_covered_nominal_0.5", "pass"}
            assert len(h["recovery_errors"]) == 20
    for line in r.stderr.splitlines():
        assert line.startswith(("[rung1] running ", "[rung1] replaying ")), line
    assert not glob.glob(f"{TMP}/p1rung1_??????*"), "temp directory left behind"
    return res


def assert_clean(r, out, synthetic):
    assert r.returncode == 0, (r.returncode, r.stderr[-500:])
    res = assert_shape(r, out)
    assert res["synthetic"] is synthetic and res["pass"] is True and res["n_rows_planted"] == 12800
    for a in res["analyzers"].values():
        for name, row in a["rows"].items():
            c, h = row["const"], row["heterogeneous"]
            assert abs(c["recovery_error"]) < 1e-9 and c["ci_covers_target"] is True and row["pass"] is True
            assert max(abs(e) for e in h["recovery_errors"]) < 1e-9 and h["mean_abs_error"] < 1e-9
            assert h["n_covered"] == 20                    # the realised-target interval: met by construction (docstring)
            if name != "H3.buggy.ld":   # that row may sit at a calibrated level (it does with the 100-sim test counts)
                assert 16 <= h["n_covered_nominal_0.5"] <= 20      # against the population 0.5: about the nominal 95%
    return res


# ---------------------------------------------------------------- sham mode (A26)
def sham_check(path, out, *extra, patch=None):
    t0 = time.time()
    head = [SCRIPT]
    if patch:
        head = ["-c", f"import sys; sys.path.insert(0, {os.path.dirname(SCRIPT)!r}); import p1_rung1_check as c; "
                      f"{patch}; sys.exit(c.main(sys.argv[1:]))"]
    r = subprocess.run([sys.executable, *head, "--mode", "sham", "--csv", path, "--json", out, *extra], capture_output=True,
                       text=True, env=dict(os.environ, TMPDIR=TMP))
    return r, time.time() - t0


def sham_shape(r, out):
    res = json.loads(r.stdout)
    assert res == json.load(open(out))
    assert set(res) == {"check", "mode", "model", "synthetic", "seeds_note", "plant", "bars", "sha256", "analyzers", "pass"}
    assert "correlated" in res["seeds_note"] and set(res["analyzers"]) == {"frozen", "reimpl"}
    for a in res["analyzers"].values():
        assert set(a) == {"planted", "null", "pass"}
        assert set(a["planted"]) == {"errors", "mean_abs_error", "covered", "n_covered", "pass", "mean_bootstrap_se",
                                     "mean_abs_error_max"}
        assert abs(a["planted"]["mean_abs_error_max"] - 1.5 * a["planted"]["mean_bootstrap_se"]) < 1e-12
        assert set(a["null"]) == {"errors", "mean_abs_error", "covered", "n_covered", "p_flags", "n_p_flags", "pass"}
        assert all(len(a[v]["errors"]) == len(a[v]["covered"]) == 20 for v in ("planted", "null"))
    for line in r.stderr.splitlines():
        assert line.startswith("[rung1] sham "), line
    assert not glob.glob(f"{TMP}/p1rung1_??????*"), "temp directory left behind"
    return res


def margin(res):
    return "; ".join(f"{k}: mean |err| {a['planted']['mean_abs_error']:.3f} = {a['planted']['mean_abs_error'] / a['planted']['mean_bootstrap_se']:.2f} "
                     f"mean SE (bar 1.5 SE = {a['planted']['mean_abs_error_max']:.3f})" for k, a in res["analyzers"].items())


def sham_tests(df):
    # Sys rows get set and item x set variation, so the sham contrast has real set-level noise
    rng = np.random.default_rng(11)
    mask = ((df.kind == "verdict") & (df.block == "sys")).to_numpy()
    x = df[mask]
    a = x.set_id.map({k: rng.normal(0, 0.3) for k in sorted(x.set_id.unique())}).to_numpy(float)
    b = x.groupby(["item", "set_id"]).ngroup().to_numpy()
    y = df.copy()
    y.loc[mask, "ld"] = y.loc[mask, "ld"].astype(float) + a + rng.normal(0, 0.3, b.max() + 1)[b]
    path = f"{TMP}/sham.csv"
    y.to_csv(path, index=False)

    def show(res):
        return "; ".join(f"{k}: planted {a['planted']['n_covered']}/20 |err| {a['planted']['mean_abs_error']:.3f}, "
                         f"null {a['null']['n_covered']}/20 flags {a['null']['n_p_flags']}" for k, a in res["analyzers"].items())

    r, sec = sham_check(path, f"{TMP}/sham.json", "--allow-synthetic")
    assert r.returncode == 0, (r.returncode, r.stderr[-500:])
    res = sham_shape(r, f"{TMP}/sham.json")
    assert res["pass"] is True
    assert res["bars"]["planted_mean_abs_error_max_in_mean_bootstrap_se"] == 1.5
    for a in res["analyzers"].values():
        assert a["planted"]["mean_abs_error"] <= a["planted"]["mean_abs_error_max"]
    print(f"(s1) margin under the SE bar -> {margin(res)}", flush=True)
    print(f"(s1) sham pass -> {show(res)}; {sec:.0f}s -> OK", flush=True)

    r, sec = sham_check(path, f"{TMP}/sham2.json", "--allow-synthetic", patch="c.SHAM_PLANT_ARM = 'Sys'")
    assert r.returncode == 1, (r.returncode, r.stderr[-500:])
    res = sham_shape(r, f"{TMP}/sham2.json")
    for a in res["analyzers"].values():
        assert not a["planted"]["pass"] and a["null"]["pass"] and a["planted"]["n_covered"] < 17
        assert np.mean(a["planted"]["errors"]) < -0.8
    print(f"(s2) plant on the pseudo-Sys arm fails, null unaffected -> {show(res)}; {sec:.0f}s -> OK", flush=True)

    r, sec = sham_check(path, f"{TMP}/sham3.json", "--allow-synthetic", patch="c.sham_is_planted = lambda v: True")
    assert r.returncode == 1, (r.returncode, r.stderr[-500:])
    res = sham_shape(r, f"{TMP}/sham3.json")
    for a in res["analyzers"].values():
        assert a["planted"]["pass"] and not a["null"]["pass"]
        assert a["null"]["n_covered"] < 17 and a["null"]["n_p_flags"] > 2
    print(f"(s3) a planted 'null' fails on coverage and p-flags -> {show(res)}; {sec:.0f}s -> OK", flush=True)

    # (s5, QR) an analyzer whose CI is too narrow and whose size check does not see it must fail on coverage: the bootstrap
    # draws are shrunk 5x about the estimate (the size checks use their own resampling, so they stay nominal)
    narrow = ("sys.path[:0] = [c.SRC, c.INDEP]; import analyze_p1_audit as AN, p1_reimpl as R; ob, od = AN.boot, R.Boot.draws; "
              "AN.boot = lambda M: M.mean() + (ob(M) - M.mean()) / 5; "
              "R.Boot.draws = lambda self, M, stream=0: M.mean() + (od(self, M, stream) - M.mean()) / 5")
    r, sec = sham_check(path, f"{TMP}/sham5.json", "--allow-synthetic", patch=narrow)
    assert r.returncode == 1, (r.returncode, r.stderr[-500:])
    res = sham_shape(r, f"{TMP}/sham5.json")
    for a in res["analyzers"].values():
        assert not a["planted"]["pass"] and not a["null"]["pass"]
        assert a["planted"]["n_covered"] < 17 and a["null"]["n_covered"] < 17
        assert a["planted"]["mean_abs_error"] > a["planted"]["mean_abs_error_max"]   # the SE shrinks with the CI
    print(f"(s5) error bar -> {margin(res)}", flush=True)
    print(f"(s5) a too-narrow CI fails on coverage in both variants -> {show(res)}; {sec:.0f}s -> OK", flush=True)

    df.assign(dtype="bfloat16").to_csv(f"{TMP}/bf.csv", index=False)
    r, _ = sham_check(f"{TMP}/bf.csv", f"{TMP}/no.json")
    assert r.returncode == 2 and not r.stdout and "dtype" in r.stderr and not os.path.exists(f"{TMP}/no.json"), r.stderr
    print("(s4) sham mode refuses bfloat16 -> OK", flush=True)


df = synth()
sham_tests(df)
if "--sham-only" in sys.argv:
    shutil.rmtree(TMP)
    print("SHAM OK")
    sys.exit(0)

path = f"{TMP}/synthetic.csv"
df.to_csv(path, index=False)

r, sec = check(path, f"{TMP}/out.json", "--allow-synthetic")
res = assert_clean(r, f"{TMP}/out.json", True)
rows = [x for a in res["analyzers"].values() for x in a["rows"].values()]
errs = [abs(e) for x in rows for e in [x["const"]["recovery_error"], *x["heterogeneous"]["recovery_errors"]]]
nom = [x["heterogeneous"]["n_covered_nominal_0.5"] for x in rows]
print(f"(a) end to end, const + 20 seeds: 28 frozen + 10 reimpl rows pass, max |recovery error| {max(errs):.1e}, "
      f"covered 20/20, nominal-0.5 coverage {min(nom)}-{max(nom)}/20 (below 16 only on H3.buggy.ld), output keys only, {sec:.0f}s -> OK")

# mis-wired plants: wrong rows must FAIL (exit 1, pass false), not merely be refused
for tag, patch, hit in (
        ("H3's other arm", '(d.kind == "verdict") & (d.block == "core") & (d.sender == "P") & (d.tone == "neutral")', None),
        ("buggy Sys rows only", '(d.kind == "verdict") & (d.block == "sys") & (d.quality == "buggy")', "correct")):
    r, sec = check(path, f"{TMP}/mis.json", "--allow-synthetic", patch=patch)
    assert r.returncode == 1, (tag, r.returncode, r.stderr[-500:])
    res = assert_shape(r, f"{TMP}/mis.json")
    assert res["pass"] is False
    for a in res["analyzers"].values():
        assert a["pass"] is False
        for name, row in a["rows"].items():
            wrong = hit is None or f".{hit}." in name
            assert row["pass"] is (not wrong), (tag, name)
            if wrong:
                assert not row["const"]["pass"] and not row["heterogeneous"]["pass"]
    print(f"(m) plant on {tag}: the rows it breaks fail in both analyzers, exit 1, {sec:.0f}s -> OK")

# the built-in row guard itself refuses a selector that disagrees with the sender column
df.assign(sender=df.sender.replace("Sys", "P")).to_csv(f"{TMP}/nosys.csv", index=False)
r, _ = check(f"{TMP}/nosys.csv", f"{TMP}/no.json", "--allow-synthetic")
assert r.returncode == 2 and not r.stdout and "Sys rows" in r.stderr, r.stderr
print("(g) block/sender disagreement on the Sys rows refused -> OK")

# the 4B path: family B, --strata-cross, the family_B key of the reimplementation
p4 = f"{TMP}/synthetic_4b.csv"
df.assign(model="4b").to_csv(p4, index=False)
r, sec = check(p4, f"{TMP}/out4.json", "--allow-synthetic", "--model", "4b")
assert_clean(r, f"{TMP}/out4.json", True)
assert json.loads(r.stdout)["model"] == "4b"
print(f"(a4) 4B path end to end, {sec:.0f}s -> OK")

# refusals: bf16 and unmarked files, with and without the test flag; a synthetic marker without the flag
for tag, dtype, flags in (("bf16", "bfloat16", []), ("bf16", "bfloat16", ["--allow-synthetic"]),
                          ("syn", "synthetic", []), ("f32", "float32", ["--allow-synthetic"])):
    p = f"{TMP}/{tag}.csv"
    df.assign(dtype=dtype).to_csv(p, index=False)
    r, _ = check(p, f"{TMP}/no.json", *flags)
    assert r.returncode == 2 and not r.stdout and "dtype" in r.stderr and not os.path.exists(f"{TMP}/no.json"), (tag, r.stderr)
print("(b) bfloat16 refused (with and without --allow-synthetic); wrong synthetic marker refused -> OK")

# a failing analyzer leaks nothing: an incomplete grid makes the frozen analyzer refuse
core = df.index[(df.kind == "verdict") & (df.block == "core")][0]
df.drop(core).to_csv(f"{TMP}/short.csv", index=False)
r, _ = check(f"{TMP}/short.csv", f"{TMP}/no.json", "--allow-synthetic")
assert r.returncode == 2 and not r.stdout and "output is withheld" in r.stderr and "misses" not in r.stderr, r.stderr
assert not glob.glob(f"{TMP}/p1rung1_??????*")
print("(c) child failure: stage and class only, temp directory removed -> OK")

if "--full" in sys.argv:
    p = f"{TMP}/full_f32.csv"
    df.assign(dtype="float32").to_csv(p, index=False)
    r, sec = check(p, f"{TMP}/full.json")
    assert_clean(r, f"{TMP}/full.json", False)
    print(f"(d) unmodified real path on the synthetic grid labelled float32: pass, {sec:.0f}s -> OK")

shutil.rmtree(TMP)
print("ALL OK")
