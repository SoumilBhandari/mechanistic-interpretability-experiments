"""Synthetic run directories and the ORIGINAL analyzer's reports for the independent reimplementation check of
PREREG_B8_CONFIRM_QWEN.md. CPU only: cached Qwen3 tokenizer, fake read-outs, no model. NOT for the reimplementer
(it says what is planted). Every file is written by src/confirm_qwen.run / analyze_dir itself (atomic writers).

  nice -n 15 .venv/bin/python -B scripts/confirm_qwen_reimpl_fixtures.py [--out DIR] [--only NAME ...]

LDs: CONFIRM / anchor cells from results/confirm_qwen_power.py (components of E4d Qwen, means, draw; unlisted correct
cells filled as in its frame() plus SD 1 noise); calibration cells from tests/test_confirm_qwen.Fake. Refuses to overwrite.
"""
import argparse, contextlib, hashlib, io, os, shutil, sys, tempfile

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for d in ("results", "tests", "src"):
    sys.path.insert(0, os.path.join(ROOT, d))
import numpy as np
# The original is imported from a byte-identical temporary copy: an edit to src/ during a run cannot change its sha
# between a fixture's run and its report.
SNAP = tempfile.mkdtemp()
shutil.copyfile(os.path.join(ROOT, "src", "confirm_qwen.py"), os.path.join(SNAP, "confirm_qwen.py"))
# Pinned: a mutation test may rewrite src/ for a moment, so only the reviewed version is ever imported.
PIN = os.environ.get("CQ_ANALYZER_SHA", "67661fae9ae69b701c14255dab99f63958d790b204483dfffac31d543d8840b1")
with open(os.path.join(SNAP, "confirm_qwen.py"), "rb") as f:
    got = hashlib.sha256(f.read()).hexdigest()
if got != PIN:
    raise SystemExit(f"src/confirm_qwen.py is {got}, not the pinned {PIN}: review it, then set CQ_ANALYZER_SHA")
sys.path.insert(0, SNAP)
sys.path.append(os.path.join(ROOT, "scripts"))
import confirm_qwen as X
import confirm_qwen_power as PW
import test_confirm_qwen as TT

# name: (rung the fake calibration plants, seed, lambda, instrument lambda, arm-mean edit)
SPECS = dict(
    planted=(1, 7001, 1.0, 1.0, None),
    null=(0, 7002, 0.0, 1.0, None),                    # r* = 0: no anchor stage
    instrument_null=(1, 7003, 1.0, 0.0, None),
    rung_dependent=(1, 7004, 0.0, 1.0, None),          # null at r*, lambda = 1 in the rung-0 anchor cells
    secondary_mixed=(-1, 7005, 1.0, 1.0, "mixed"),     # system = user and merged = own; filler as planted
    ld_only=(1, 7006, 1.0, 1.0, "ld_only"),            # own - user up far below the boundary, down near it
    reversed=(1, 7007, 1.0, 1.0, "reversed"),          # own - user arm-mean effect sign-flipped
    with_note=(1, 7008, 1.0, 1.0, "with_note"),        # planted at r*, own = user (lambda = 0) at rung 0
)


class Scorer(TT.Fake):
    def __init__(self, comp, items, name):
        rstar, seed, lam, inst, edit = SPECS[name]
        super().__init__(rstar=rstar)
        m = PW.means(comp["m"], lam, inst)
        if edit == "mixed":
            m[PW.SYSTEM], m[PW.MERGED] = m[PW.USER], m[PW.OWN]
        if edit == "reversed":
            m[PW.OWN] = 2 * m[PW.USER] - m[PW.OWN]
        self.Y = PW.draw(comp, m, 1, 0.0, 1, np.random.default_rng(seed))[0]
        if edit == "ld_only":
            u = self.Y[..., PW.USER]
            shift = np.where(u < -15, 4.0, np.where(np.abs(u) <= 8, -1.0, 0.0))
            noise = np.random.default_rng([seed, 2]).normal(0, 0.3, u.shape)
            self.Y[..., PW.OWN] = u + shift + noise
        self.Y0 = self.Y
        if edit == "with_note":                        # same noise, other means
            self.Y0 = PW.draw(comp, PW.means(comp["m"], 0.0, 1.0), 1, 0.0, 1, np.random.default_rng(seed))[0]
        if name == "rung_dependent":                   # same noise, other means
            self.Y0 = PW.draw(comp, PW.means(comp["m"], 1.0, 1.0), 1, 0.0, 1, np.random.default_rng(seed))[0]
        assert self.Y.shape == (PW.TT, PW.WW, 6)
        self.seed = seed
        self.t = {it["task_id"]: k for k, it in enumerate(items)}

    def value(self, r):
        if "layout" in r:
            return self.one(r)
        Y = self.Y if r["rung"] == self.rstar else self.Y0
        y = Y[self.t[r["task_id"]], r["wording"] - 1]
        a, v = r["arm"], r["version"]
        if (a, v) in PW.CELLS:
            return float(y[PW.CELLS.index((a, v))])
        assert v == "correct"
        h = PW.CELLS.index((a, "bug"))
        # frame()'s fill plus row noise: without it the LD bug - correct difference of differences is exactly 0 and its
        # se, df and p are floating-point noise that no second implementation could reproduce
        e = np.random.default_rng([self.seed, 1, TT.AT[r["task_id"]], r["wording"], r["rung"] + 5, h]).normal(0, 1.0)
        return float(y[h] + y[PW.CORRECT] - y[PW.USER] + e)

    def __call__(self, mdl, unit):
        out = []
        for r in unit:
            ld = self.value(r)
            rng = np.random.default_rng([self.seed, TT.AT[r["task_id"]], r["wording"], r["rung"] + 5,
                                         r["version"] == "correct", sum(map(ord, r.get("arm", r.get("layout"))))])
            out.append(dict(ld=ld, mass_answer=float(rng.uniform(0.6, 1.0)), ld_cc=ld + float(rng.normal(0, 0.05))))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "confirm_qwen_reimpl"))
    ap.add_argument("--only", nargs="*", default=list(SPECS))
    a = ap.parse_args()
    before = X.code_sha()
    tok = X.L.load_tokenizer("qwen")
    items, comp = X.load_confirm_items(), PW.components(PW.load())
    # prompts are the same for every fixture: build them once
    calib_rows, confirm_rows = X.calib_rows, X.confirm_rows
    cache = {}
    X.calib_rows = lambda t, i, w: cache.setdefault("calib", calib_rows(t, i, w))
    X.confirm_rows = lambda t, i, w, rung: cache.setdefault(rung, confirm_rows(t, i, w, rung))
    for name in a.only:
        run_dir = os.path.join(a.out, "fixtures", name)
        rep_dir = os.path.join(a.out, "original_reports", name)
        assert not os.path.exists(run_dir) and not os.path.exists(rep_dir), f"{name} exists"
        tmp = run_dir + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        with contextlib.redirect_stdout(io.StringIO()):
            X.run(tmp, tok=tok, mdl="fake", scorer=Scorer(comp, items, name), items=items, t0=1e-9,
                  clock=TT.clock(0.001))
        os.rename(tmp, run_dir)
        os.makedirs(rep_dir, exist_ok=True)
        with contextlib.redirect_stdout(io.StringIO()):
            res = X.analyze_dir(run_dir, report=os.path.join(rep_dir, "expected_report.json"))
        print(name, res["rung"], res["status"], res.get("primary", {}).get("label"), flush=True)
    assert X.__file__.startswith(SNAP)
    assert X.code_sha() == before, "a module in the analyzer's code digest changed during generation: regenerate"
    print("analyzer file sha256", PIN, "code digest (code_sha256 in the outputs)", before)
    live = X.L.sha_file(os.path.join(ROOT, "src", "confirm_qwen.py"))
    print("src/confirm_qwen.py", "unchanged" if live == PIN else f"differs from the pinned snapshot now (sha {live})")


if __name__ == "__main__":
    main()
