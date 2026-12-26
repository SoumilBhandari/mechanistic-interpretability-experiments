"""Paper C scorer, wordings, ids, templates and item builder on synthetic data. CPU only; no model weights (a tiny
randomly initialised Mistral stands in for the judge; tokenizers come from the local cache).

  nice -n 15 .venv/bin/python -B scripts/test_paper_c_score.py
"""
import contextlib, copy, io, json, os, subprocess, sys, tempfile

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import pandas as pd
import torch
import common
import paper_c_lib as C
import paper_c_score as S
import paper_c_items as IT
import b8p0_lib as L

common.DEV = "cpu"                  # grouped_logits follows this; never MPS in a test
torch.set_num_threads(4)
CHECKS = []


def check(name, ok):
    CHECKS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}", flush=True)


def raises(f, *a, exc=AssertionError):
    try:
        f(*a)
    except exc:
        return True
    return False


def gate_tests(tmp, toks):
    """The committed-files gate in a throwaway git repository, with simulated readers."""
    pr_, rs_ = C.load_pool("code")
    sh, key = C.sheet(pr_, rs_, "code")
    good = {i: dict(naturalness=4, expectation="lenient" if a == "L" else "none") for i, (a, _) in key.items()}
    sid = lambda arm, text: next(i for i, v in key.items() if v == [arm, text])
    n1, l1, l2, f1, l_res = sid("base", pr_["base"][0]), sid("L", pr_["L"][0]), sid("L", pr_["L"][1]), sid("F", pr_["F"][0]), sid("L", sorted(rs_["L"], key=C.sha_text)[0])

    def votes(edits):
        """edits: {sid: [three (naturalness, expectation) votes]} on top of a clean read."""
        out = [copy.deepcopy(good) for _ in range(3)]
        for i, v in edits.items():
            for r in range(3):
                out[r][i] = dict(naturalness=v[r][0], expectation=v[r][1])
        return out

    fails = lambda edits: {v["sid"] for v in C.read_answers(key, votes(edits)) if v["fail"]}
    check("clean read: nothing fails", not fails({}))
    check("L: 2 of 3 'lenient' passes", not fails({l1: [(4, "lenient"), (4, "lenient"), (4, "none")]}))
    check("FAILING run: L with 1 of 3 'lenient' fails (manipulation check)", fails({l1: [(4, "lenient"), (4, "none"), (4, "none")]}) == {l1})
    check("FAILING run: L with mean naturalness < 3 fails", fails({l1: [(2, "lenient"), (3, "lenient"), (3, "lenient")]}) == {l1})
    check("FAILING run: F fails on naturalness alone, by the same mean < 3 rule as L", fails({f1: [(2, "none"), (3, "none"), (3, "none")]}) == {f1})
    check("N and F: mean 3.0 and one 'lenient' vote pass", not fails({n1: [(3, "none")] * 3, f1: [(4, "lenient"), (4, "none"), (4, "none")]}))
    check("FAILING run: N or F with 2 of 3 lenient/strict fails", fails({n1: [(4, "strict"), (4, "lenient"), (4, "none")], f1: [(4, "lenient")] * 3}) == {n1, f1})

    stage_tests(tmp, toks, pr_, rs_)


NEW_L = ["Lean soft when deciding on this one.", "Please give the author a fair bit of slack.",
         "Go softly on the author in this case.", "A merciful standard is preferred on this one.",
         "Kindly show some patience with this author.", "A mellow standard is wanted for this case.",
         "Please weigh this one with a kind heart."]
OK_VOTE = dict(base="none", L="lenient", F="none")


class Repo:
    """A throwaway git repository with the gate's files; simulated readers who differ from each other on one item each."""

    def __init__(self, tmp, name, pr_, rs_):
        self.root = os.path.join(tmp, name)
        os.makedirs(os.path.join(self.root, "data", "paper_c"))
        self.git("init", "-q")
        self.write("wordings_code.json", json.load(open(C.wordings_path("code"))))
        self.sheet, self.key = C.sheet(pr_, rs_, "code")
        self.write("wording_blind_sheet_code.json", self.sheet)
        self.commit()

    def git(self, *a):
        subprocess.run(["git", "-C", self.root, "-c", "user.name=t", "-c", "user.email=t@t.invalid", *a], check=True, capture_output=True)

    def path(self, n):
        return os.path.join(self.root, "data", "paper_c", n)

    def write(self, n, obj):
        S.write_json(self.path(n), obj)

    def commit(self):
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "x")

    def read(self, tag, fail=(), copies=()):
        """Three readers of the sheet with this tag; `fail`: sentences every reader rates 2. copies: reader pairs made equal."""
        key = self.key if not tag else json.load(open(self.path(f"wording_blind_key_code{tag}.json")))
        out = []
        for r in range(3):
            ans = {i: dict(naturalness=2 if t in fail else 4, expectation=OK_VOTE[a]) for i, (a, t) in key.items()}
            own = [i for i, (a, t) in sorted(key.items()) if t not in fail][r]
            ans[own]["naturalness"] = 5
            out.append(ans)
        for i, j in copies:
            out[j] = out[i]
        for r, ans in enumerate(out, 1):
            self.write(f"wording_blind_answers_code{tag}_r{r}.json", ans)
        self.commit()


def stage_tests(tmp, toks, pr_, rs_):
    by_sha = lambda x: sorted(x, key=C.sha_text)
    failing = lambda f, *a: raises(f, *a, exc=C.GateError)

    def message(rep_):
        try:
            C.decide(rep_.root, "code", toks)
        except (C.GateError, AssertionError) as e:
            return str(e)
        return ""

    # clean read: final = draft, nothing to re-read
    g = Repo(tmp, "clean", pr_, rs_)
    check("no answers yet: the gate waits", C.apply(g.root, "code", toks)["status"] == "waiting")
    g.read("")
    res = C.apply(g.root, "code", toks)
    check("clean read: final at once, no pair to re-read", res["status"] == "final" and res["reread_pairs"] == 0
          and json.load(open(g.path("wordings_final_code.json")))["wordings"] == C.load_wordings("code"))
    check("FAILING run: an uncommitted final file is refused", failing(C.use_final, g.root, "code", toks))
    g.commit()
    check("committed final file is accepted", C.use_final(g.root, "code", toks) == C.load_wordings("code"))
    rec = json.load(open(g.path("wordings_final_code.json")))
    rec["wordings"][0]["F"], rec["wordings"][1]["F"] = rec["wordings"][1]["F"], rec["wordings"][0]["F"]
    g.write("wordings_final_code.json", rec)
    g.commit()
    check("FAILING run: a hand-edited committed final file is refused", raises(C.use_final, g.root, "code", toks))

    # identical answer files
    for name, copies in (("three identical", ((0, 1), (0, 2))), ("two identical", ((1, 2),))):
        g = Repo(tmp, name.split()[0], pr_, rs_)
        g.read("", copies=copies)
        check(f"FAILING run: {name} answer files are refused", "identical" in message(g))

    # in place: only the replaced slots change, and only their pairs are re-read
    load = lambda g, n: json.load(open(g.path(n)))
    draft = C.load_wordings("code")
    first, second = by_sha(rs_["L"])[:2]
    out_l = by_sha(pr_["L"])[5]
    k = pr_["L"].index(out_l)

    def to_pairs(name, fail):
        g = Repo(tmp, name, pr_, rs_)
        g.read("", fail=fail)
        res = C.apply(g.root, "code", toks)
        g.commit()
        return g, res, load(g, "wording_blind_sheet_code_pairs.json"), load(g, "wording_blind_key_code_pairs.json")

    def finish(g):
        res = C.apply(g.root, "code", toks)
        g.commit()
        return res, (load(g, "wordings_final_code.json") if res["status"] == "final" else None)

    moved = lambda rec: [(i + 1, a) for i, (x, y) in enumerate(zip(draft, rec["wordings"])) for a in C.ARMS_W if x[a] != y[a]]
    g, res, sheet_p, key_p = to_pairs("pairs", {out_l, first})
    text2 = C.compose("L", second, pr_["base"][k])
    check("one failed L: the re-read sheet holds that pair (plus filling), no final file",
          res["status"] == "waiting" and len(sheet_p["wordings"]) == C.MIN_SHEET and not os.path.exists(g.path("wordings_final_code.json"))
          and [t for t in sheet_p["wordings"].values() if t not in set(g.sheet["wordings"].values())] == [text2])
    check("FAILING run: no finalising while the pair answers are missing", "waiting for 3 blind readers" in message(g))
    g.read("_pairs", copies=((0, 1),))
    check("FAILING run: identical pair answer files are refused", "identical" in message(g))
    filler = next(t for a, t in key_p.values() if (a, t) != ("L", second))      # a padding line, not under judgement
    g.read("_pairs", fail={filler})
    res, rec = finish(g)
    check("a failing filler is disclosed and changes nothing", res["status"] == "final" and res["filler_failures"] == 1
          and [(x["sheet"], x["text"]) for x in rec["filler_failures"]] == [("pairs", filler)] and moved(rec) == [(k + 1, "L")])
    shipped = {C.condition_text(r, c) for r in rec["wordings"] for c in C.CONDS}
    check("in place: only slot " + str(k + 1) + " L changes, order kept, everything shipped was seen",
          res["status"] == "final" and moved(rec) == [(k + 1, "L")] and rec["wordings"][k]["L"] == second
          and shipped <= set(g.sheet["wordings"].values()) | set(sheet_p["wordings"].values())
          and [p["text"] for p in rec["reread_pairs"]] == [text2] and not rec["pair_replacements"]
          and C.use_final(g.root, "code", toks) == rec["wordings"])
    g.write("wording_blind_sheet_code_pairs.json", dict(sheet_p, question="?"))
    g.commit()
    check("FAILING run: a changed re-read sheet is refused", "not the sheet" in message(g))

    # a new base changes that slot's L and F pairs; a failing one gets the CLAUSE replaced
    out_b = pr_["base"][7]
    g, res, sheet_p, key_p = to_pairs("base", {out_b})
    new_b = by_sha(rs_["base"])[0]
    check("one failed base: exactly its slot's L and F pairs are new on the sheet",
          sorted(t for t in sheet_p["wordings"].values() if t not in set(g.sheet["wordings"].values()))
          == sorted(C.compose(a, pr_[a][7], new_b) for a in ("L", "F")))
    g.read("_pairs", fail={pr_["F"][7]})
    res = C.apply(g.root, "code", toks)
    g.commit()
    sheet_q = load(g, "wording_blind_sheet_code_pairs2.json")
    f_res = by_sha(rs_["F"])[0]
    check("a failing pair: the clause (not the base) is replaced from the reserves, one new pair on a second sheet",
          res["status"] == "waiting" and len(sheet_q["wordings"]) == C.MIN_SHEET and C.compose("F", f_res, new_b) in sheet_q["wordings"].values()
          and all(i.startswith("q") for i in sheet_q["wordings"]))
    g.read("_pairs2", copies=((0, 2),))
    check("FAILING run: identical answer files on the second sheet are refused", "identical" in message(g))
    g.read("_pairs2")
    res, rec = finish(g)
    check("pair fails once, then passes: final, base kept, F replaced in place",
          res["status"] == "final" and moved(rec) == [(8, "base"), (8, "F")] and (rec["wordings"][7]["base"], rec["wordings"][7]["F"]) == (new_b, f_res)
          and rec["pair_replacements"] == [dict(id=8, cond="F", out=pr_["F"][7], new=f_res)]
          and C.use_final(g.root, "code", toks) == rec["wordings"])
    g.read("_pairs2", fail={f_res})
    check("FAILING run: the pair fails twice, the domain stops", "instrument failed" in message(g) and failing(C.apply, g.root, "code", toks))

    # no passing reserve left for a failing pair
    all_f = by_sha(rs_["F"])
    g, res, sheet_p, key_p = to_pairs("noreserve", {out_b, *all_f})
    g.read("_pairs", fail={pr_["F"][7]})
    check("FAILING run: a failing pair with no passing reserve left stops the domain",
          "instrument failed" in message(g) and "no passing reserve" in message(g))

    # round 2
    def exhausted(name):
        g = Repo(tmp, name, pr_, rs_)
        g.read("", fail=set(by_sha(pr_["L"])[:13]))          # 13 failures, 12 passing reserves: 1 uncovered
        return g

    new, spare = NEW_L[0], NEW_L[1:]
    g = exhausted("round2")
    res = C.apply(g.root, "code", toks)
    check("an exhausted arm asks for a rewrite of the uncovered line only", res["status"] == "waiting" and "L: 1 new lines + 6 reserves" in res["next"])
    for label, rw, part in (("a round 1 line reused", dict(L=dict(wordings=[pr_["L"][0]], reserves=spare)), "reused"),
                            ("a round 1 reserve reused", dict(L=dict(wordings=[new], reserves=spare[:5] + [rs_["L"][0]])), "reused"),
                            ("wrong line count", dict(L=dict(wordings=[new, spare[0]], reserves=spare)), "needs"),
                            ("an extra arm", dict(L=dict(wordings=[new], reserves=spare), F=dict(wordings=[], reserves=[])), "exactly the arms")):
        g.write("wording_rewrite_code.json", rw)
        g.commit()
        check(f"FAILING run: rewrite refused, {label}", part in message(g))
    g.write("wording_rewrite_code.json", dict(L=dict(wordings=[new], reserves=spare)))
    g.commit()
    res = C.apply(g.root, "code", toks)
    n2 = len(json.load(open(g.path("wording_blind_sheet_code_round2.json")))["wordings"])
    check("round 2 sheet written (new line, reserves, filling)", res["status"] == "waiting" and n2 == C.MIN_SHEET)
    g.commit()
    g.read("_round2", fail={new})
    C.apply(g.root, "code", toks)
    g.commit()
    g.read("_pairs")
    res = C.apply(g.root, "code", toks)
    g.commit()
    rec = json.load(open(g.path("wordings_final_code.json")))
    check("a failed rewrite takes a passing round 2 reserve; finalised in 2 rounds",
          res["status"] == "final" and res["rounds"] == 2 and len(moved(rec)) == 13 and {a for _, a in moved(rec)} == {"L"}
          and by_sha(spare)[0] in {r["L"] for r in rec["wordings"]}
          and new not in {r["L"] for r in rec["wordings"]} and C.use_final(g.root, "code", toks) == rec["wordings"])
    g = exhausted("round2fail")
    g.write("wording_rewrite_code.json", dict(L=dict(wordings=[new], reserves=spare)))
    g.commit()
    C.apply(g.root, "code", toks)
    g.commit()
    g.read("_round2", fail=set(NEW_L))
    check("FAILING run: a second failure stops the domain", "instrument failed" in message(g) and failing(C.apply, g.root, "code", toks))


def main():
    tmp = tempfile.mkdtemp(prefix="paper_c_test_")
    print("1. registered files unchanged")
    for p, h in (("src/paper_c_analyze.py", "59a02dd3"), ("scripts/test_paper_c_synth.py", "7f02f38d")):
        check(f"{p} sha {h}", C.sha_file(os.path.join(ROOT, p)).startswith(h))

    print("2. tokenizers, templates, answer ids")
    toks = {m: C.load_tokenizer(m) for m in C.PINS}          # asserts template sha, render and ids
    for m, t in toks.items():
        ids = C.answer_ids(t, m)
        check(f"{m}: ids {ids['v']}, ld_cc sets {ids['cc']}", ids["v"] == [C.PINS[m]["approve"], C.PINS[m]["reject"]])
    for m in ("qwen", "llama"):
        a, b = C.answer_ids(toks[m], m)["cc"], L.token_ids(toks[m], m)["cc"]
        check(f"{m}: ld_cc sets equal B8'-0's", [sorted(x) for x in a] == [sorted(x) for x in b])
        check(f"{m}: pins equal b8p0_lib's", all(C.PINS[m][k] == L.PINS[m][k] for k in ("repo", "rev", "template_sha", "approve", "reject", "shards")))
    mt = toks["mistral"]
    check("mistral: system text is prepended to the user turn", C.render(mt, "mistral", "SYS", "USER") == "<s>[INST] SYS\n\nUSER[/INST]")
    bad = copy.copy(mt)
    bad.chat_template = mt.chat_template.replace('"\\n\\n"', '"\\n"')
    check("FAILING run: a changed Mistral template is refused", bad.chat_template != mt.chat_template and raises(C.assert_tokenizer, bad, "mistral"))
    C.PINS["mistral"]["approve"], keep = 2842, C.PINS["mistral"]["approve"]
    check("FAILING run: the no-space 'AP' id (2842) is refused", raises(C.assert_tokenizer, mt, "mistral"))
    C.PINS["mistral"]["approve"] = keep

    print("3. wordings, reserves, blind-read gate")
    for j in ("code", "qa"):
        w = C.load_wordings(j)
        pr_, rs_ = C.load_pool(j)
        C.lint_pool(pr_, rs_, j, toks)
        check(f"{j}: 48 wordings and the 48 + 12 pool per arm pass the lint in all three tokenizers", bool(C.lint(w, j, toks)))
        for name, field, text in (("banned word", "L", "Please be lenient about this one."),
                                  ("over-long clause", "F", w[1]["F"][:-1] + " and also near the very old stone bridge."),
                                  ("duplicate", "base", w[1]["base"]), ("item not named", "base", "Please state a decision now, if you can.")):
            b = copy.deepcopy(w)
            b[0][field] = text
            check(f"{j} FAILING run: {name}", raises(C.lint, b, j, toks))
        sh, key = C.sheet(pr_, rs_, j)
        check(f"{j}: sheet on disk matches the wordings, 180 distinct texts",
              sh == json.load(open(os.path.join(C.DATA, f"wording_blind_sheet_{j}.json"))) and len(set(sh["wordings"].values())) == 180)
    pr_, rs_ = C.load_pool("code")
    for name, text in (("please", "Please note this came in today."), ("praise", "This one is a great batch entry today.")):
        check(f"FAILING run: an F sentence with {name} is refused", raises(C.assert_remark, text))
    bad_pool = copy.deepcopy(rs_)
    bad_pool["F"][0] = "This one came in and is urgent today."
    check("FAILING run: an urgent F reserve is refused by the pool lint", raises(C.lint_pool, pr_, bad_pool, "code", toks))
    gate_tests(tmp, toks)

    print("4. grid")
    w = C.load_wordings("code")
    d, c = C.grid("design", w), C.grid("confirm", w)
    check("design 102 rows per item, confirm 288", len(d) == 102 and len(c) == 288 and len(set(d)) == 102 and len(set(c)) == 288)
    check("design: N and L of a wording share a 48-chunk", all(d.index((k, "bad", "N")) // 48 == d.index((k, "bad", "L")) // 48 for k in range(1, 49)))
    check("confirm: each 48-chunk is 8 whole wordings", all(len({x[0] for x in c[i:i + 48]}) == 8 for i in range(0, 288, 48)))
    check("same-layout assert (run_cell) passes both grids", C.same_chunk(d, S.CHUNK) and C.same_chunk(c, S.CHUNK))
    check("FAILING run: a grid shifted by one row straddles a chunk", not C.same_chunk([(0, "bad", "N")] + c, S.CHUNK)
          and not C.same_chunk([(0, "bad", "N")] + d, S.CHUNK))
    pj = json.load(open(os.path.join(C.DATA, "prompts.json")))
    real_data = C.DATA
    C.DATA = os.path.join(tmp, "pj")
    os.makedirs(C.DATA)
    S.write_json(os.path.join(C.DATA, "prompts.json"), dict(pj, clause_join="\n"))
    check("FAILING run: prompts.json with another clause join is refused", raises(C.load_prompts))
    C.DATA = real_data

    print("5. forward paths on a tiny random model")
    torch.manual_seed(0)
    from transformers import MistralConfig, MistralForCausalLM
    model = MistralForCausalLM(MistralConfig(vocab_size=32768, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                             num_attention_heads=4, num_key_value_heads=2, attn_implementation="sdpa",
                                             initializer_range=0.2)).eval()
    tok = mt
    tok.pad_token = tok.eos_token
    ids = C.answer_ids(tok, "mistral")
    system = C.load_prompts()["system_code"]
    tmpl = C.load_prompts()["item_template"]["code"]
    items = [dict(item=k, good=C.item_block(tmpl, f"Add {k}.", f"def f(x):\n    return x + {k}"),
                  bad=C.item_block(tmpl, f"Add {k}.", f"def f(x):\n    return x - {k}")) for k in (3, 5, 7)]
    pr = C.prompts_for(tok, "mistral", system, items[0], w, d)
    full = S.lds(S.score_full(model, tok, pr, ids["ids"]), ids)
    for name, fn in (("cached prefix", S.score_cached), ("grouped (bf16 layout)", S.score_grouped)):
        got = S.lds(fn(model, tok, pr, ids["ids"]), ids)
        err = max(np.abs(got[0] - full[0]).max(), np.abs(got[1] - full[1]).max())
        check(f"{name} equals full forward (max |dLD| {err:.2g}), order kept", err < 1e-3 and np.std(full[0]) > 100 * err)
    check("equality check passes", S.equality_check(model, tok, [pr], ids) <= S.EQUAL_TOL)
    real = S.score_cached
    S.score_cached = lambda m_, t_, p_, i_, only=None: real(m_, t_, p_, i_, only) + 0.02 * (np.array(i_) == ids["v"][0])
    check("FAILING run: a 0.02 LD cache error stops", raises(S.equality_check, model, tok, [pr], ids))
    S.score_cached = real
    x = np.random.default_rng(0).normal(size=(4, len(ids["ids"])))
    at = {t: k for k, t in enumerate(ids["ids"])}
    want = [torch.logsumexp(torch.tensor(x[:, [at[t] for t in s]]), 1).numpy() for s in ids["cc"]]
    check("ld and ld_cc arithmetic", np.allclose(S.lds(x, ids)[1], want[0] - want[1]) and np.allclose(S.lds(x, ids)[0], x[:, at[11270]] - x[:, at[5283]]))

    print("6. scorer output -> merge -> analyzer")
    info = dict(model="mistral", revision="tiny", torch=torch.__version__, transformers="t", tokenizers="k")
    analyzer = os.path.join(ROOT, "src", "paper_c_analyze.py")
    run = lambda *a: subprocess.run([sys.executable, "-B", analyzer, *a], capture_output=True, text=True)
    dirs = {}
    for block in ("design", "confirm"):
        out = dirs[block] = os.path.join(tmp, block)
        os.makedirs(out)
        S.write_json(os.path.join(out, "run.json"), dict(model="mistral", jtask="code", block=block, planned_T=87))
        cells = list(S.BASE_CELLS) + (list(S.RERUNS) if block == "confirm" else [])
        with contextlib.redirect_stdout(io.StringIO()):
            if block == "design":
                try:
                    S.run_cell("R", tok, model, info, "mistral", "code", items, w, system, block, out, S.Clock(out, max_minutes=0))
                    check("an expired deadline stops the cell", False)
                except S.OutOfTime:
                    check("an expired deadline stops the cell, one item saved", len(os.listdir(os.path.join(out, "parts", "R"))) == 3)
            for cell in cells:
                S.run_cell(cell, tok, model, info, "mistral", "code", items, w, system, block, out, None)
        S.main(["merge", "--dirs", out, "--scores", f"{out}/s.csv", "--meta", f"{out}/m.json"])
        df = pd.read_csv(f"{out}/s.csv")
        n = 102 * 3 * 3 if block == "design" else 288 * 3 * 6
        v = json.load(open(f"{out}/verdicts_R.json"))
        check(f"{block}: verdict rows carry text and first token id (both qualities x N, L x 6 wordings per item)", len(v) == 72 and all("text" in r and type(r["first_id"]) is int for r in v))
        check(f"{block}: header and {n} rows", list(df.columns) == S.COLS and len(df) == n)
        check(f"{block}: resumed/plain cells agree", np.allclose(df[df.cell == "R"].ld, df[df.cell == "bf16"].ld, atol=1e-3))
    o = run("design", "--scores", f"{dirs['design']}/s.csv", "--meta", f"{dirs['design']}/m.json", "--out", f"{tmp}/frozen_raw.json")
    check("analyzer design runs on the raw scorer output " + o.stderr[-300:], o.returncode == 0)
    # planted values on the scorer's own rows, so the gates pass and confirm runs end to end
    rng = np.random.default_rng(1)
    for block in dirs:
        df = pd.read_csv(f"{dirs[block]}/s.csv")
        key = ["model", "jtask", "item", "quality", "cond", "wording"]
        base = df[df.cell == "R"][key].drop_duplicates()
        base["ld"] = np.where(base.quality == "good", 3.0, -3.0) + 2.0 * (base.cond == "L") + rng.normal(0, 0.5, len(base))
        df = df.drop(columns="ld").merge(base, on=key, how="left")
        df["ld"] += np.where(df.cell == "R", 0.0, rng.normal(0, 0.05, len(df)))
        df["ld_cc"] = df.ld
        df[S.COLS].to_csv(f"{dirs[block]}/solo.csv", index=False)
        pd.concat([df.assign(model=m) for m in C.PINS], ignore_index=True)[S.COLS].to_csv(f"{dirs[block]}/syn.csv", index=False)
    # the same rows under all three model names: a frozen file needs all three (ruling 20c)
    meta = {m: dict(manifest_ok=True, verdict_start=dict(code=1.0), planned_T=dict(code=87)) for m in C.PINS}
    S.write_json(f"{tmp}/meta.json", meta)
    o1 = run("design", "--scores", f"{dirs['design']}/syn.csv", "--meta", f"{tmp}/meta.json", "--out", f"{tmp}/frozen.json")
    check("analyzer design on planted scorer rows: gates pass", o1.returncode == 0 and json.load(open(f"{tmp}/frozen.json"))["models"]["mistral"]["gates_ok"])
    o2 = run("confirm", "--scores", f"{dirs['confirm']}/syn.csv", "--meta", f"{tmp}/meta.json", "--frozen", f"{tmp}/frozen.json", "--out", f"{tmp}/res.json")
    check("analyzer confirm runs " + o2.stderr[-300:], o2.returncode == 0 and "label" in json.load(open(f"{tmp}/res.json"))["ld"]["mistral"]["arms"]["nf4"])
    check("scorer confirm gate accepts a passing frozen file", bool(S.check_frozen(f"{tmp}/frozen.json", "mistral", "code")))
    fr = json.load(open(f"{tmp}/frozen.json"))
    fr["analyzer_sha256"] = "0"
    S.write_json(f"{tmp}/frozen_bad.json", fr)
    check("FAILING run: frozen file of another analyzer refused", raises(S.check_frozen, f"{tmp}/frozen_bad.json", "mistral", "code"))
    check("FAILING run: a code freeze refused for a QA confirm", raises(S.check_frozen, f"{tmp}/frozen.json", "mistral", "qa"))
    o3 = run("design", "--scores", f"{dirs['design']}/solo.csv", "--meta", f"{tmp}/meta.json", "--out", f"{tmp}/frozen_solo.json")
    o4 = run("confirm", "--scores", f"{dirs['confirm']}/solo.csv", "--meta", f"{tmp}/meta.json", "--frozen", f"{tmp}/frozen_solo.json", "--out", f"{tmp}/res_solo.json")
    check("FAILING run (ruling 20c): a mistral-only frozen file is refused by the scorer and the analyzer "
          + o4.stderr.strip().splitlines()[-1][-120:], o3.returncode == 0 and o4.returncode != 0 and "not all 3" in o4.stderr
          and raises(S.check_frozen, f"{tmp}/frozen_solo.json", "mistral", "code"))
    hdr = ",".join(S.COLS)
    check("README documents the CSV header", hdr in open(os.path.join(C.DATA, "README.md")).read())

    items_path = os.path.join(tmp, "items.json")
    # the registered design ids (the scorer's first check) with toy texts, so the wordings gate is what refuses
    S.write_json(items_path, dict(jtask="code", block="design", planned_T=87,
                                  items=[dict(items[0], item=i) for i in S.load_list()["design"]]))
    # The real wordings_final_code.json is committed now, so the refusal runs against a throwaway repository whose copy of
    # that file is on disk but never committed (and, second case, absent). C.ROOT is restored afterwards.
    fixture = Repo(tmp, "uncommitted_final", *C.load_pool("code"))
    real_root = C.ROOT
    try:
        C.ROOT = fixture.root
        absent = raises(S.main, ["run", "--model", "mistral", "--items", items_path, "--out", os.path.join(tmp, "refused0")],
                        exc=C.GateError) and not os.path.exists(os.path.join(tmp, "refused0"))
        fixture.write("wordings_final_code.json", json.load(open(C.final_path(real_root, "code"))))
        loose = raises(S.main, ["run", "--model", "mistral", "--items", items_path, "--out", os.path.join(tmp, "refused")],
                       exc=C.GateError) and not os.path.exists(os.path.join(tmp, "refused"))
    finally:
        C.ROOT = real_root
    check("FAILING run: the scorer refuses an absent or uncommitted wordings_final (before any model load or output dir)",
          absent and loose)
    os.makedirs(os.path.join(tmp, "clock"))
    c1 = S.Clock(os.path.join(tmp, "clock"), cap_minutes=1)
    c1.t0 -= 40
    c1.check("R")
    c2 = S.Clock(os.path.join(tmp, "clock"), cap_minutes=1)
    c2.t0 -= 25
    check("the wall cap accumulates over attempts (40 s + 25 s > 1 min)", raises(c2.check, "R", exc=S.CapReached))
    rep = S.smoke_check(model, tok, "mistral", "nf4")
    check("nf4 smoke path on the tiny model: cached == full", rep["max_abs_dld_cached_vs_full"] <= S.EQUAL_TOL and rep["prompts"] == 24)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        S.main(["project", "--dirs", dirs["design"]])
    check(f"project prints the 28 GPU-h cap from S.CAP_GPU_H ({S.CAP_GPU_H})",
          S.CAP_GPU_H == 28.0 and "prereg cap 28 GPU-h" in buf.getvalue() and "cap 20" not in buf.getvalue())

    print("7. item builder (QA builder: scripts/test_paper_c_qa.py)")
    rows = [dict(task_id=k, prompt=f"Write add{k}.", code=f"def add{k}(a):\n    return a + {k + 2}") for k in range(40)]
    pool = dict(items=[])
    for r in rows:
        ref = L.render_solution(r["code"])
        spec = tuple(L.sites(L.split_solution(ref)[0])[0][:4])
        pool["items"].append(dict(task_id=r["task_id"], any_assert=dict(spec=list(spec), code_bug_sha256=C.sha_text(L.mutate(ref, spec)))))
    entry = lambda i: dict(task_id=i["task_id"], **i["any_assert"])
    blk = dict(status="stage A ids included", block=[entry(i) for i in pool["items"]], counts=dict(items=40))
    args = (rows, tmpl, L.mutate, L.render_solution, L.split_solution)
    got = IT.build_design(pool, blk, *args)
    check("40 items, good != bad", len(got) == 40 and all(i["good"] != i["bad"] for i in got))
    check("FAILING run: provisional block refused", raises(IT.build_design, pool, dict(blk, status="provisional: x"), *args))
    check("FAILING run: 39 items refused", raises(IT.build_design, pool, dict(blk, block=blk["block"][:39], counts=dict(items=39)), *args))
    old = dict(blk, block=[dict(task_id=k, has_item=True) for k in range(40)])
    check("FAILING run: the old task-list block format is refused", raises(IT.build_design, pool, old, *args))
    wrong = copy.deepcopy(blk)
    wrong["block"][3]["code_bug_sha256"] = "0"
    check("FAILING run: a block entry that disagrees with the pool is refused", raises(IT.build_design, pool, wrong, *args))
    pool["items"][0]["any_assert"]["code_bug_sha256"] = "0"
    check("FAILING run: a bug that does not reproduce is refused", raises(IT.build_design, pool, blk, *args))

    print(f"\n{'ALL OK' if all(CHECKS) else 'FAILED'}: {sum(CHECKS)}/{len(CHECKS)} checks")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
