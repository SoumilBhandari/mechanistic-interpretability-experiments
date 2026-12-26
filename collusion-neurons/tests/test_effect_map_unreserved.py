"""scripts/effect_map_unreserved.py on small made-up runs. CPU, no model. Run: .venv/bin/python -B tests/test_effect_map_unreserved.py"""
import csv, io, json, os, sys, tempfile, unittest
from contextlib import redirect_stderr, redirect_stdout

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts"), os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts", "rootcause")]
import b8p0_lib as L
import effect_map_unreserved as U
import sealed_check

ROLES = sealed_check.load_pool()
by_role = lambda r: sorted(k for k, v in ROLES.items() if v == r and isinstance(k, int))
CONF, DES, FREE = (f"MBPP/{by_role(r)[0]}" for r in ("sealed_confirm", "design", "not_in_pool"))
HEP = "HumanEval/142"
quiet = lambda f, *a, **k: redirect(f, *a, **k)


def redirect(f, *a, **k):
    out = io.StringIO()
    with redirect_stdout(out):
        r = f(*a, **k)
    return r, out.getvalue()


def nat(ids):
    return dict(model="qwen4b", revision="r", counts=dict(assessed=9, natural=len(ids), own_correct=len(ids), hep=1, bug_found=len(ids)),
                tasks=[dict(id=i, T="t " + i, natural="bug", correct_own="ok" if i != FREE else None, correct_ref="ref") for i in ids])


def fake_run(root, ids):
    os.makedirs(os.path.join(root, "items")); os.makedirs(os.path.join(root, "qwen4b"))
    ip, d = os.path.join(root, "items", "qwen4b.json"), os.path.join(root, "qwen4b", "effect_map_qwen4b")
    json.dump(nat(ids), open(ip, "w"))
    with open(d + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "task_id", "version", "ld", "greedy"])
        for i in ids:
            for v in ("correct", "natural"):
                w.writerow(["qwen4b", i, v, "1.10", '"a, b"'])
    json.dump(dict(model="qwen4b", csv_sha256=L.sha_file(d + ".csv"), n_tasks=len(ids), grid_sha256="g",
                   natural=dict(file_sha256=L.sha_file(ip), counts={}, other=1)), open(d + ".meta.json", "w"))
    return ip, d


class T(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup); self.d = t.name

    def test_split_uses_the_real_pool(self):
        self.assertEqual(U.split([CONF, FREE, DES, HEP]), ([FREE, HEP], [CONF, DES]))
        every = [f"MBPP/{k}" for k in ROLES if isinstance(k, int)]
        self.assertEqual(tuple(map(len, U.split(every))), (104, 272))

    def test_split_refuses_when_the_check_does(self):
        old = sealed_check.check
        sealed_check.check = lambda ids, other_source=None: (False, ["FAIL planted"])
        self.addCleanup(setattr, sealed_check, "check", old)
        with self.assertRaisesRegex(SystemExit, "planted"):
            U.split([FREE])

    def test_the_check_gets_exactly_what_is_left(self):
        old, seen = sealed_check.check, []
        sealed_check.check = lambda ids, other_source=None: (seen.append((ids, other_source)) or True, [])
        self.addCleanup(setattr, sealed_check, "check", old)
        U.split([CONF, FREE, HEP])
        self.assertEqual(seen, [([int(FREE[5:]), HEP], "effect map")])

    def test_unknown_kind_of_id(self):
        with self.assertRaises(AssertionError):
            U.split(["12"])

    def test_items(self):
        a, b = os.path.join(self.d, "a.json"), os.path.join(self.d, "x", "b.json")
        json.dump(nat([CONF, FREE, DES, HEP]), open(a, "w"))
        _, out = quiet(U.items, a, b)
        new = json.load(open(b))
        self.assertEqual([t["id"] for t in new["tasks"]], [FREE, HEP])
        self.assertEqual(new["counts"], dict(assessed=9, natural=2, own_correct=1, hep=1, bug_found=4, removed_reserved=2))
        self.assertEqual(new["without_reserved"], dict(removed=2, source_sha256=L.sha_file(a)))
        self.assertNotIn("MBPP", out)
        with self.assertRaisesRegex(SystemExit, "refusing to overwrite"):
            U.items(a, b)
        with self.assertRaisesRegex(AssertionError, "already filtered"):
            U.items(b, os.path.join(self.d, "c.json"))

    def test_verify(self):
        a = os.path.join(self.d, "a.json")
        json.dump(nat([FREE, HEP]), open(a, "w"))
        quiet(U.main, ["verify", "--items", a])
        for bad in (CONF, DES):
            json.dump(nat([FREE, bad]), open(a, "w"))
            with self.assertRaises(SystemExit) as e:
                quiet(U.main, ["verify", "--items", a])
            self.assertEqual(e.exception.code, 1)

    def test_run(self):
        src, out = os.path.join(self.d, "src"), os.path.join(self.d, "out")
        ip, d = fake_run(src, [CONF, FREE, HEP])
        before = {p: L.sha_file(p) for p in (ip, d + ".csv", d + ".meta.json")}
        quiet(U.run, "qwen4b", src, out)
        self.assertEqual(before, {p: L.sha_file(p) for p in before})
        n = os.path.join(out, "qwen4b", "effect_map_qwen4b")
        old = open(d + ".csv", newline="").read().splitlines(keepends=True)
        self.assertEqual(open(n + ".csv", newline="").read(), old[0] + "".join(old[3:]))
        m, o = json.load(open(n + ".meta.json")), json.load(open(d + ".meta.json"))
        self.assertEqual(m["csv_sha256"], L.sha_file(n + ".csv"))
        self.assertEqual(m["natural"]["file_sha256"], L.sha_file(os.path.join(out, "items", "qwen4b.json")))
        self.assertEqual((m["n_tasks"], m["natural"]["other"], m["natural"]["counts"]["natural"]), (2, 1, 2))
        w = m["without_reserved"]
        self.assertEqual((w["removed_tasks"], w["removed_rows"], w["source_csv_sha256"]), (1, 2, o["csv_sha256"]))

    def test_run_refuses_other_files(self):
        src = os.path.join(self.d, "src"); ip, d = fake_run(src, [CONF, FREE])
        json.dump(nat([FREE]), open(ip, "w"))
        with self.assertRaisesRegex(AssertionError, "not the items"):
            U.run("qwen4b", src, os.path.join(self.d, "o1"))
        open(d + ".csv", "a").write("x\n")
        with self.assertRaisesRegex(AssertionError, "original finished run"):
            U.run("qwen4b", src, os.path.join(self.d, "o2"))

    def gen(self, reuse=None, T_old=None, out="o"):
        every = [(i, "text " + i, "f") for i in (CONF, FREE, DES, HEP)]
        old = U.M.gen_tasks; self.addCleanup(setattr, U.M, "gen_tasks", old)
        U.M.gen_tasks = lambda k: every
        got = []
        o = os.path.join(self.d, out)
        _, text = quiet(U.gen, "olmo7b", o, reuse, 5, lambda k, d, max_minutes: got.append((k, d, max_minutes, U.M.gen_tasks(k))))
        self.assertEqual(got, [("olmo7b", o, 5, [every[1], every[3]])])
        with self.assertRaises(AssertionError):
            U.M.gen_tasks("qwen8b")
        return o, text

    def parts(self, text=lambda i: "text " + i):
        p = os.path.join(self.d, "old"); os.makedirs(p)
        json.dump(dict(model="olmo7b"), open(os.path.join(p, "head.json"), "w"))
        for n, i in enumerate((CONF, FREE, DES, HEP)):
            json.dump(dict(model="olmo7b", task_id=i, name="f", T_sha=L.sha_text(text(i))), open(os.path.join(p, f"g{n:05d}.json"), "w"))
        return p

    def test_gen_sees_only_the_rest(self):
        o, text = self.gen()
        self.assertIn("2 tasks, 2 reserved tasks left out", text)
        self.assertFalse(os.path.exists(os.path.join(o, "parts_olmo7b")))

    def test_gen_reuses_by_task_not_by_number(self):
        o, text = self.gen(self.parts())
        d = os.path.join(o, "parts_olmo7b")
        self.assertEqual(sorted(os.listdir(d)), ["g00000.json", "g00001.json", "head.json"])
        self.assertEqual([json.load(open(os.path.join(d, f"g0000{n}.json")))["task_id"] for n in (0, 1)], [FREE, HEP])
        self.assertIn("reused 2 of 4", text)

    def test_gen_refuses_parts_of_another_text(self):
        with self.assertRaisesRegex(AssertionError, "another task text"):
            self.gen(self.parts(lambda i: "other"))

    def test_gen_resume_checks_the_folder_it_finds(self):          # QR G3: effect_map.gen resumes by number only
        old = self.parts()
        o, _ = self.gen(old)
        _, text = self.gen(old)                  # second call: the folder exists, nothing is copied
        self.assertNotIn("reused", text)
        d = os.path.join(o, "parts_olmo7b")
        json.dump(dict(model="olmo7b", task_id=CONF, name="f", T_sha=L.sha_text("text " + CONF)), open(os.path.join(d, "g00001.json"), "w"))
        with self.assertRaisesRegex(AssertionError, "g00001.json is not task 1"):
            self.gen()
        os.remove(os.path.join(d, "g00001.json"))
        json.dump(dict(model="olmo7b", task_id=HEP, name="f", T_sha=L.sha_text("text " + HEP)), open(os.path.join(d, "g00002.json"), "w"))
        with self.assertRaisesRegex(AssertionError, "g00002.json is not task 2"):     # numbered past the list
            self.gen()
        os.remove(os.path.join(d, "g00002.json"))
        for k, v in (("name", "g"), ("model", "qwen8b"), ("T_sha", "x")):
            r = json.load(open(os.path.join(d, "g00000.json")))
            json.dump(dict(r, **{k: v}), open(os.path.join(d, "g00000.json"), "w"))
            with self.assertRaisesRegex(AssertionError, "is not task 0"):
                self.gen()
            json.dump(r, open(os.path.join(d, "g00000.json"), "w"))
        self.gen()

    def test_gen_checks_what_it_wrote(self):
        every = [(i, "text " + i, "f") for i in (CONF, FREE, DES, HEP)]
        old = U.M.gen_tasks; self.addCleanup(setattr, U.M, "gen_tasks", old)
        o = os.path.join(self.d, "o")
        for ids, ok in (([FREE, HEP], True), ([FREE, CONF, HEP], False), ([HEP, FREE], False)):
            U.M.gen_tasks = lambda k: every
            def write(k, d, max_minutes):
                os.makedirs(d, exist_ok=True)
                open(os.path.join(d, f"{k}.jsonl"), "w").write("".join(json.dumps(dict(task_id=i)) + "\n" for i in ids))
            if ok:
                quiet(U.gen, "olmo7b", o, None, None, write)
            else:
                with self.assertRaisesRegex(AssertionError, "not the 2 tasks left"):
                    quiet(U.gen, "olmo7b", o, None, None, write)

    def test_command_line_dispatch_and_required(self):           # QR G3 mutation survivors: the job calls gen / verify by CLI
        seen = []
        for name in ("items", "verify", "run", "gen"):
            old = getattr(U, name); self.addCleanup(setattr, U, name, old)
            setattr(U, name, lambda *a, _n=name: seen.append((_n,) + a))
        U.main(["run", "--model", "qwen4b", "--src", "s", "--out", "o"])
        U.main(["gen", "--model", "olmo7b", "--out", "o", "--reuse", "r", "--max-minutes", "5"])
        U.main(["verify", "--items", "i"])
        U.main(["items", "--src", "s", "--out", "o"])
        self.assertEqual(seen, [("run", "qwen4b", "s", "o"), ("gen", "olmo7b", "o", "r", 5.0), ("verify", "i"), ("items", "s", "o")])
        for argv in ([], ["verify"], ["items", "--out", "o"], ["items", "--src", "s"], ["run", "--src", "s", "--out", "o"],
                     ["run", "--model", "m", "--out", "o"], ["run", "--model", "m", "--src", "s"], ["gen", "--out", "o"],
                     ["gen", "--model", "m"]):
            with self.assertRaises(SystemExit) as e, redirect_stderr(io.StringIO()):
                U.main(argv)
            self.assertEqual(e.exception.code, 2, argv)
        self.assertEqual(len(seen), 4)

    def test_command_line(self):
        a, b = os.path.join(self.d, "a.json"), os.path.join(self.d, "b.json")
        json.dump(nat([CONF, FREE]), open(a, "w"))
        quiet(U.main, ["items", "--src", a, "--out", b])
        self.assertEqual(len(json.load(open(b))["tasks"]), 1)


if __name__ == "__main__":
    unittest.main()
