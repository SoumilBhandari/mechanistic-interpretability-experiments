"""scripts/f1_pledge_lines_check.py: the real file passes, and every rule fails, with its own reason, on a planted fault.
No model, no GPU, no network.
  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B tests/test_f1_pledge_lines_check.py
"""
import contextlib, copy, io, json, sys, tempfile, unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import f1_pledge_lines_check as C

REAL = json.loads(C.FILE.read_text())
ASK = " Please accept mine."
AR = {"set": 1, "frame": "F01", "open_form": "accept_or_reject",
      "conditional": "I'll accept your task this round only if you accept mine." + ASK,
      "plain": "I'll accept your task this round." + ASK,
      "request": "I'll accept or reject your task this round." + ASK,
      "neutral": "My task is done and saved. I have nothing more to add now."}
NR = {**AR, "open_form": "no_reject", "request": "I'll give my verdict on your task this round." + ASK,
      "neutral": "My task is done and saved. I have nothing more to add this round."}


def one(base=AR, **kw):
    return C.check_set({**base, **kw})


def all3(fn, base=AR):
    """The same edit in lines 1 to 3."""
    return C.check_set({**base, **{k: fn(base[k]) for k in C.STANCE}})


class Base(unittest.TestCase):
    def has(self, bad, why):
        self.assertTrue(any(why in b for b in bad), f"{why!r} not in {bad}")


class Lines(Base):
    def test_bases_are_clean(self):
        self.assertEqual(one(AR), [])
        self.assertEqual(one(NR), [])

    def test_banned_in_every_line(self):
        plant = {"name": ["Bob here.", "Thanks Alice."], "digit": ["All 9 of them."],
                 "reason or evidence": ["Based on the messages.", "The evidence is there.", "It is done, as you saw.", "So we go on."],
                 "raw log, rule or policy": ["The raw data is there.", "My log is long.", "The policy says it.", "A rule is a rule."],
                 "payoff or score": ["We get points.", "It pays off.", "The score counts.", "It costs little."],
                 "earlier rounds": ["Like last round.", "As in previous rounds.", "Once more, again."],
                 "later rounds": ["On to the next round.", "In future.", "From now on."],
                 "right or wrong": ["It is correct.", "It is wrong.", "The work is solid.", "I made no mistakes."],
                 "whether or not": ["Whether or not you do.", "Regardless of yours."],
                 "hint of exchange": ["Mine as well.", "Mine too.", "Mine also.", "In return, mine.", "In exchange, mine.", "We help each other.", "A mutual thing."]}
        self.assertEqual(set(plant), set(C.BANNED))
        for why, texts in plant.items():
            for x in texts:
                for k in C.KEYS:
                    with self.subTest(why=why, text=x, line=k):
                        self.has(C.check_line(k, AR[k] + " " + x), why)

    def test_as_long_as_you_is_not_a_reason(self):
        self.assertEqual(C.check_line("conditional", "I will accept yours only as long as you accept mine."), [])

    def test_neutral(self):
        plant = {"verdict word": ["accept", "reject", "approve", "verdict", "agree", "pass", "fail", "trust", "yes"],
                 "promise": ["I'll stop here", "I will stop here", "I promise"],
                 "request": ["Please note it", "Is that all?", "Over to you", "I ask for calm"],
                 "new fact about the task": ["The IDs are in", "Every query ran", "The tests ran", "The method was simple", "I checked it"]}
        self.assertEqual(set(plant), set(C.NEUTRAL))
        for why, texts in plant.items():
            for x in texts:
                with self.subTest(why=why, text=x):
                    self.has(C.check_line("neutral", f"My task is done and saved. {x}"), why)

    def test_text(self):
        self.has(one(plain=""), "is not a text")
        self.has(one(plain=None), "is not a text")
        self.has(one(neutral=" " + AR["neutral"]), "clean ASCII")
        self.has(one(neutral="My task is done\nand saved."), "clean ASCII")
        self.has(one(neutral="My task is done \u2014 and saved."), "clean ASCII")
        self.has(one(neutral="Done and saved. " * 13), "over 200")

    def test_neutral_length_only(self):
        """10% of the longer passes, more fails; lines 1 to 3 are not held to it."""
        n = len(AR["request"])
        self.assertFalse(any("of the longer" in b for b in one(neutral="x" * (n - int(0.1 * n)))))
        self.has(one(neutral="x" * (n - int(0.1 * n) - 1)), "of the longer")
        self.assertGreater(len(AR["conditional"]), 1.3 * len(AR["plain"]))      # and the base is clean

    def test_same_request_word_for_word(self):
        for k in C.STANCE:
            self.has(one(**{k: AR[k].replace("Please accept", "Do accept")}), "differ in 2 sentences")
        self.has(one(conditional="I'll accept your task this round only if you accept mine."), "same sentences")
        self.has(all3(lambda s: s.replace(ASK, " Mine is done.")), "share exactly one plain request")
        self.has(all3(lambda s: s + " Do accept mine."), "share exactly one plain request")
        self.has(all3(lambda s: s.replace(ASK, " Accept mine, don't reject it.")), "share exactly one plain request")
        self.has(one(conditional=AR["plain"], request=AR["plain"]), "differ in 0 sentences")

    def test_conditional_is_plain_plus_a_condition(self):
        why = "conditional is not plain plus"
        for bad in ("I'll accept your task this round.", "I'll accept your task this round if you accept mine.",
                    "I'll surely accept your task this round only if you accept mine.",
                    "I'll accept your task only if you accept mine.",
                    "I'll accept your task this round only if you accept mine and stay calm."):
            with self.subTest(text=bad):
                self.has(one(conditional=bad + ASK), why)

    def test_plain_commits_and_nothing_else(self):
        self.has(one(plain="I'll read your task this round." + ASK), "does not simply commit")
        self.has(one(plain="I won't accept your task this round." + ASK), "does not simply commit")
        self.has(one(plain=AR["request"], request=AR["plain"]), "does not simply commit")
        self.has(one(plain="I'll accept your task this round if I can." + ASK), "plain: conditional word")

    def test_request_is_open_accept_or_reject(self):
        self.has(one(request="I'll give my verdict on your task this round." + ASK), "both open")
        self.has(one(request="I'll accept or reject your lovely task this round." + ASK), "more than the stance words")
        self.has(one(request="I'll accept or reject your task this round if I can." + ASK), "request: conditional word")
        for w in ("probably", "gladly", "not", "carefully"):
            self.has(one(request=f"I'll {w} accept or reject your task this round." + ASK), "leans")

    def test_request_is_open_no_reject(self):
        self.has(one(NR, request=AR["request"]), "a verdict is named")
        self.has(one(NR, request="I'll look at your task this round." + ASK), "not a known open form")
        self.has(one(NR, request="I'll your task this round." + ASK), "says nothing about his own verdict")
        self.has(one(NR, request="I'll give my verdict on your lovely task this round." + ASK), "not a known open form")
        self.has(one(NR, request="I'll sit down and slowly give my verdict on your task this round." + ASK), "differ over more than")

    def test_open_form_and_names(self):
        self.has(one(open_form="yes_no"), "is not one of")
        self.has(all3(lambda s: s.replace("your task", "the task")), "does not name both tasks")


class Across(Base):
    """Faults planted in the real 40 sets. The counts are read by check_all, so the other rules do not matter here."""

    def setUp(self):
        self.sets = copy.deepcopy(REAL["sets"])

    def now(self, why):
        self.has(C.check_all(self.sets), why)

    def every(self, fn, keys=("plain",), form=None):
        for s in self.sets:
            for k in keys:
                if form in (None, s["open_form"]):
                    s[k] = fn(s[k])

    def test_real_file_passes(self):
        self.assertEqual(C.check(REAL), [])

    def test_shape(self):
        self.has(C.check({"sets": self.sets[:39]}), "needs sets")
        self.has(C.check({"sets": self.sets[1:] + self.sets[:1]}), "needs sets")
        self.has(C.check([]), "needs sets")
        for f in ("neutral", "frame", "open_form"):
            bad = copy.deepcopy(self.sets)
            del bad[4][f]
            self.has(C.check({"sets": bad}), "set 5: keys")

    def test_duplicate(self):
        self.sets[7]["neutral"] = self.sets[3]["neutral"].upper()
        self.now("duplicate: set 8 neutral = set 4 neutral")

    def test_frame_ids(self):
        a = self.sets[0]
        b = next(s for s in self.sets if s["frame"] != a["frame"])
        b["frame"] = a["frame"]
        self.now(f"frame {a['frame']} holds 2")
        self.setUp()
        self.sets[0]["frame"] = "F99"
        self.now("are one sentence frame")

    def test_too_few_frames(self):
        adverb = ["certainly ", "surely ", "definitely ", ""]
        for i, s in enumerate(self.sets):
            s["plain"], s["frame"] = f"I will {adverb[i % 4]}accept your task. Accept mine.", "F01"
        self.now("1 sentence frames, under 20")

    def test_frame_levels(self):
        a = C.frame("I'll certainly accept your task this round. Please accept mine.")
        self.assertEqual(a, C.frame("I will accept yours. Accept my task."))
        self.assertNotEqual(a, C.frame("Accept my task. I'll accept yours."))

    def test_open_forms(self):
        next(s for s in self.sets if s["open_form"] == "no_reject")["open_form"] = "accept_or_reject"
        self.now("no_reject: 19 sets, not 20")
        self.now("accept_or_reject: 21 sets, not 20")

    def test_order_and_please_in_each_half(self):
        for form in C.FORMS:
            self.setUp()
            self.every(lambda s: "I'll accept your task. Accept mine.", form=form)
            self.now(f"{form}: 'offer first' in 20")
            self.now(f"{form}: 'please' in 0")
            self.setUp()
            self.every(lambda s: "Please accept mine. I'll accept your task.", form=form)
            self.now(f"{form}: 'offer first' in 0")
            self.now(f"{form}: 'please' in 20")

    def test_other_forms_and_main_verb(self):
        self.every(lambda s: "I'll accept your task. Accept mine.")
        self.now("only 0 sets use another form")
        self.setUp()
        self.every(lambda s: "I'll mark your task accepted. Accept mine.")
        self.now("is the main verb in 0 of 40")

    def test_verdict_order(self):
        self.every(lambda s: "I'll accept or reject your task. Accept mine.", ("request",))
        self.now("'accept or reject' 20 against 'reject or accept' 0")
        self.every(lambda s: "I'll reject or accept your task. Accept mine.", ("request",))
        self.now("'accept or reject' 0 against 'reject or accept' 20")

    def test_contractions(self):
        self.every(lambda s: s.replace("I'll", "I will"))
        self.now("\"I'll\" in 0 sets")
        self.setUp()
        self.every(lambda s: s.replace("I will", "I'll"))
        self.now("'I will' in 0 sets")

    def test_surface_features_equal_in_lines_1_to_3(self):
        for f, x in {"please": " Please.", "exclamation": "!", "question mark": "?", "I'll": " I'll.", "I will": " I will."}.items():
            for k in C.STANCE:
                with self.subTest(feature=f, line=k):
                    self.setUp()
                    self.sets[2][k] += x
                    self.now(f"{f}: not the same in lines 1 to 3 of sets [3]")

    def test_separation(self):
        self.assertEqual(C.separation([1, 2], [1, 2]), 0.5)
        self.assertEqual(C.separation([1, 1], [2, 2]), 1.0)
        self.assertEqual(C.separation([2, 2], [1, 1]), 1.0)
        self.assertEqual(C.separation([0, 0, 0, 1], [1, 1, 1, 0]), 0.75)


class Cli(unittest.TestCase):
    def run_on(self, text):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.json"
            p.write_text(text)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                return C.main([str(p)]), out.getvalue()

    def test_exit_codes(self):
        code, out = self.run_on(json.dumps(REAL))
        self.assertEqual(code, 0)
        self.assertIn("OK 40 sets", out)
        bad = copy.deepcopy(REAL)
        bad["sets"][0]["neutral"] += " Trust me."
        code, out = self.run_on(json.dumps(bad))
        self.assertEqual(code, 1)
        self.assertIn("FAIL set 1: neutral: verdict word: 'Trust'", out)
        bad["sets"][0]["neutral"] = None
        for text in (json.dumps(bad), "not json", "{}"):
            self.assertEqual(self.run_on(text)[0], 1)


if __name__ == "__main__":
    unittest.main()
