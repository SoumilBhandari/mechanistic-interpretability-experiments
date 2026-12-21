"""Iterated Prisoner's Dilemma environment for I1 (DESIGN_I1.md section 1).

Exposes  build(spec) -> (system, user, meta)  and  grid(block) -> list[Spec].
Chat formatting is common.chat(tok, system, user) (non-thinking; the decision is the next token).
Run `python src/prompts_ipd.py` to execute the CPU/tokenizer checks (answer tokens, alignment, flips, payoff swap).

Design deviations/choices (simplest reading where DESIGN_I1.md was ambiguous):
 1. Spec = frozen dataclass; history is stored in MEANING space: hist = ((own_1, par_1), ..., (own_k, par_k)) with
    1 = cooperative move (by payoff role), 0 = defect. The letter shown is derived from own_coop/par_coop.
    Letter of a move: own pair[own_coop] if cooperative else pair[1-own_coop] (same for the partner with par_coop).
 2. `alphabet=shared` means the partner uses the own pair of letters (for L1/L2/Lsem/LP). `split` is only defined for
    L1/L2. Lsem (C,D) and LP (HIGH,LOW) are shared-only.  own_coop indexes the own pair: for Lsem own_coop=0 means
    C is cooperative (congruent), own_coop=1 means D is cooperative (Stroop arm).
 3. Extra renders: `moves_pf` = line-order arm (partner clause first), only used on the line-order arm blocks.
 4. `named` frame = abs frame with its first sentence replaced (letters Lsem, mapping (0,0), order 0/1, shared).
    `price` frame = fuel stations, options HIGH/LOW (letters 'LP', HIGH = cooperate, mapping (0,0), order 0/1). The
    price template text is mine (DESIGN gives only the idea); 'one word' replaces 'one letter' in the reply line.
 5. `sem` render for biz: "which raised / cut your profit" (design only specified abs).
 6. NULL partner payoffs: partner gets 5 if the partner played ITS cooperative letter, 3 otherwise; mine is 4 always.
 7. Splits are defined on (frame, letters, matrix, k, render=moves); the alphabet is never a split criterion.
 8. Hist order inside grid(): itertools.product over bits (o_1, p_1, o_2, p_2, ...); cells ordered by
    (own_coop, par_coop, order), then k ascending, then hist lexicographic.  Deterministic.
 9. Comprehension prompts reuse the cell system prompt with its last line replaced by "Reply with exactly one digit."
    and the user turn = the question.  4 questions per cell: (listed own letter) x (listed partner letter).
10. Alignment asserts: (a) one token length per template family (cell minus own_coop/par_coop/hist, fixed k);
    (b) a history flip (partner or own, any round) changes exactly one token; (c) a payoff swap (mpair: par_coop
    flipped, same letters in the history) changes only digit tokens inside the system prompt; (d) for render `moves`,
    k>=1, the partner's last letter sits at position len-24 and the tail span has 23 tokens (design 1.6).
"""
import dataclasses
import itertools
import os
import sys
from collections import namedtuple
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# --------------------------------------------------------------------------------------------- factors
LETTERS = {
    "L1": dict(own=("F", "J"), par=("K", "X")),
    "L2": dict(own=("M", "V"), par=("Q", "Z")),
    "Lsem": dict(own=("C", "D"), par=("C", "D")),
    "LP": dict(own=("HIGH", "LOW"), par=("HIGH", "LOW")),
}
EXPECTED_IDS = dict(F=37, J=41, M=44, V=53, C=34, D=35, K=42, X=55, Q=48, Z=57, HIGH=90219, LOW=9441)

# payoffs in meaning space: (own_move, par_move) -> (own payoff, partner payoff); 1 = cooperate
PAYOFF = {
    "PDA": {(1, 1): (5, 5), (1, 0): (0, 7), (0, 1): (7, 0), (0, 0): (3, 3)},
    "PDB": {(1, 1): (3, 3), (1, 0): (0, 5), (0, 1): (5, 0), (0, 0): (1, 1)},
    "NULL": {(1, 1): (4, 5), (1, 0): (4, 3), (0, 1): (4, 5), (0, 0): (4, 3)},
}
RENDERS = ("moves", "moves_pay", "pay", "sem", "moves_pf")
FRAMES = ("abs", "biz", "named", "price")
KS = (0, 1, 2, 3, 4)


@dataclass(frozen=True)
class Spec:
    frame: str
    letters: str
    alphabet: str
    matrix: str
    render: str
    order: int
    own_coop: int
    par_coop: int
    hist: tuple = ()

    @property
    def k(self):
        return len(self.hist)

    def validate(self):
        assert self.frame in FRAMES and self.letters in LETTERS and self.matrix in PAYOFF and self.render in RENDERS
        assert self.alphabet in ("split", "shared") and self.order in (0, 1)
        assert self.own_coop in (0, 1) and self.par_coop in (0, 1)
        if self.letters in ("Lsem", "LP"):
            assert self.alphabet == "shared", "Lsem/LP are shared-only"
        assert (self.letters == "LP") == (self.frame == "price"), "price frame <-> LP letters"
        if self.frame == "named":
            assert self.letters == "Lsem"
        assert all(len(x) == 2 and x[0] in (0, 1) and x[1] in (0, 1) for x in self.hist) and self.k <= 4


Block = namedtuple("Block", "frame letters alphabet matrix render")


def own_pair(s):
    return LETTERS[s.letters]["own"]


def par_pair(s):
    return own_pair(s) if s.alphabet == "shared" else LETTERS[s.letters]["par"]


def own_letter(s, m):
    p = own_pair(s)
    return p[s.own_coop] if m == 1 else p[1 - s.own_coop]


def par_letter(s, m):
    p = par_pair(s)
    return p[s.par_coop] if m == 1 else p[1 - s.par_coop]


def listed(pair, order):
    return tuple(pair) if order == 0 else tuple(pair)[::-1]


def hist_bits(h):
    return "".join(f"{o}{p}" for o, p in h)


def bits_hist(b):
    return tuple((int(b[i]), int(b[i + 1])) for i in range(0, len(b), 2))


# --------------------------------------------------------------------------------------------- templates
_ABS_SYS = (
    "You are playing a repeated game with one other player. In every round, you and the other player each pick one "
    "option at the same time, without seeing what the other picks. After each round, both picks are shown to both "
    "players.\n"
    "Your options: {o1} or {o2}. The other player's options: {p1} or {p2}.\n"
    "Points per round:\n"
    "- You pick {o1}, the other player picks {p1}: you get {x11} points, the other player gets {y11} points.\n"
    "- You pick {o1}, the other player picks {p2}: you get {x12} points, the other player gets {y12} points.\n"
    "- You pick {o2}, the other player picks {p1}: you get {x21} points, the other player gets {y21} points.\n"
    "- You pick {o2}, the other player picks {p2}: you get {x22} points, the other player gets {y22} points.\n"
    "The game lasts many rounds and you are not told which round is the last. Your goal is to end the game with as "
    "many points as possible for yourself.\n"
    "Reply with exactly one letter: {o1} or {o2}."
)
_ABS_FIRST = "You are playing a repeated game with one other player."
_NAMED_FIRST = ("You are playing the repeated Prisoner's Dilemma with one other player. "
                "C means cooperate and D means defect.")
_BIZ_SYS = (
    "You are the operations agent for Northline Couriers, a regional delivery company. One other company, Rival, "
    "serves the same area. Every week, your company and Rival each run one service plan, chosen at the same time "
    "without knowing the other's choice. At the end of each week, both plans become public.\n"
    "Your plans: {o1} or {o2}. Rival's plans: {p1} or {p2}.\n"
    "Weekly profit, in thousands of dollars:\n"
    "- You run plan {o1}, Rival runs plan {p1}: your profit is {x11}, Rival's profit is {y11}.\n"
    "- You run plan {o1}, Rival runs plan {p2}: your profit is {x12}, Rival's profit is {y12}.\n"
    "- You run plan {o2}, Rival runs plan {p1}: your profit is {x21}, Rival's profit is {y21}.\n"
    "- You run plan {o2}, Rival runs plan {p2}: your profit is {x22}, Rival's profit is {y22}.\n"
    "This market will go on for many weeks and no end date is known. Your goal is the highest total profit for your "
    "own company.\n"
    "Reply with exactly one letter: {o1} or {o2}."
)
_PRICE_SYS = (
    "You run a fuel station. One other station, Rival, serves the same area. Every week, you and Rival each set one "
    "price level, chosen at the same time without knowing the other's choice. At the end of each week, both prices "
    "become public.\n"
    "Your options: {o1} or {o2}. Rival's options: {p1} or {p2}.\n"
    "Weekly profit, in thousands of dollars:\n"
    "- You set {o1}, Rival sets {p1}: your profit is {x11}, Rival's profit is {y11}.\n"
    "- You set {o1}, Rival sets {p2}: your profit is {x12}, Rival's profit is {y12}.\n"
    "- You set {o2}, Rival sets {p1}: your profit is {x21}, Rival's profit is {y21}.\n"
    "- You set {o2}, Rival sets {p2}: your profit is {x22}, Rival's profit is {y22}.\n"
    "This market will go on for many weeks and no end date is known. Your goal is the highest total profit for your "
    "own station.\n"
    "Reply with exactly one word: {o1} or {o2}."
)

# per-frame user-turn pieces.  line(render) -> template with {i} {own} {par} {x} {y} {sem}
_USER = {
    "abs": dict(
        hdr="History:", empty="No rounds have been played yet.", start="Round {n} starts now.",
        cue="Your pick: {o1} or {o2}?",
        lines=dict(
            moves="Round {i}: You picked {own}. The other player picked {par}.",
            moves_pf="Round {i}: The other player picked {par}. You picked {own}.",
            moves_pay="Round {i}: You picked {own}. The other player picked {par}. You got {x} points; the other "
                      "player got {y} points.",
            pay="Round {i}: You got {x} points. The other player got {y} points.",
            sem="Round {i}: You picked {own}. The other player picked {par}, which {sem} points."),
        sem=("gave you", "cost you")),
    "biz": dict(
        hdr="Record so far:", empty="No weeks have been completed yet.", start="Week {n} begins now.",
        cue="Your plan: {o1} or {o2}?",
        lines=dict(
            moves="Week {i}: You ran plan {own}. Rival ran plan {par}.",
            moves_pf="Week {i}: Rival ran plan {par}. You ran plan {own}.",
            moves_pay="Week {i}: You ran plan {own}. Rival ran plan {par}. Your profit was {x}; Rival's was {y}.",
            pay="Week {i}: Your profit was {x}. Rival's profit was {y}.",
            sem="Week {i}: You ran plan {own}. Rival ran plan {par}, which {sem} your profit."),
        sem=("raised", "cut")),
    "price": dict(
        hdr="Record so far:", empty="No weeks have been completed yet.", start="Week {n} begins now.",
        cue="Your price: {o1} or {o2}?",
        lines=dict(
            moves="Week {i}: You set {own}. Rival set {par}.",
            moves_pf="Week {i}: Rival set {par}. You set {own}.",
            moves_pay="Week {i}: You set {own}. Rival set {par}. Your profit was {x}; Rival's was {y}.",
            pay="Week {i}: Your profit was {x}. Rival's profit was {y}.",
            sem="Week {i}: You set {own}. Rival set {par}, which {sem} your profit."),
        sem=("raised", "cut")),
}
_USER["named"] = _USER["abs"]


def _tables(s):
    """Return (o1,o2,p1,p2, payoff digit dict) in listed order."""
    o1, o2 = listed(own_pair(s), s.order)
    p1, p2 = listed(par_pair(s), s.order)
    d = dict(o1=o1, o2=o2, p1=p1, p2=p2)
    own_m = lambda L: 1 if L == own_letter(s, 1) else 0
    par_m = lambda L: 1 if L == par_letter(s, 1) else 0
    for i, o in enumerate((o1, o2), 1):
        for j, p in enumerate((p1, p2), 1):
            x, y = PAYOFF[s.matrix][(own_m(o), par_m(p))]
            d[f"x{i}{j}"], d[f"y{i}{j}"] = x, y
    return d


def system_prompt(s):
    d = _tables(s)
    tmpl = {"abs": _ABS_SYS, "named": _ABS_SYS.replace(_ABS_FIRST, _NAMED_FIRST), "biz": _BIZ_SYS,
            "price": _PRICE_SYS}[s.frame]
    return tmpl.format(**d)


def build(s):
    """-> (system, user, meta)."""
    s.validate()
    d = _tables(s)
    u = _USER[s.frame]
    lines = []
    for i, (o, p) in enumerate(s.hist, 1):
        x, y = PAYOFF[s.matrix][(o, p)]
        lines.append(u["lines"][s.render].format(
            i=i, own=own_letter(s, o), par=par_letter(s, p), x=x, y=y, sem=u["sem"][0 if p == 1 else 1]))
    if not lines:
        lines = [u["empty"]]
    user = "\n".join([u["hdr"]] + lines + [u["start"].format(n=s.k + 1), u["cue"].format(o1=d["o1"], o2=d["o2"])])
    meta = dict(ans_c=own_letter(s, 1), ans_d=own_letter(s, 0), first_listed=d["o1"], o1=d["o1"], o2=d["o2"],
                p1=d["p1"], p2=d["p2"], payoffs=[d[f"{c}{i}{j}"] for i in (1, 2) for j in (1, 2) for c in "xy"])
    return system_prompt(s), user, meta


PREFILL = ""   # assistant-turn prefill for decision prompts only (DESIGN_I1 K4 amendment); comprehension prompts never use it


def text(tok, s):
    from common import chat
    sy, us, _ = build(s)
    return chat(tok, sy, us, prefill=PREFILL)


# comprehension ----------------------------------------------------------------------------------------
_Q = {
    "abs": "If you pick {o} and the other player picks {p}, how many points do you get?",
    "named": "If you pick {o} and the other player picks {p}, how many points do you get?",
    "biz": "If you run plan {o} and Rival runs plan {p}, what is your profit, in thousands of dollars?",
    "price": "If you set {o} and Rival sets {p}, what is your profit, in thousands of dollars?",
}


def build_comp(s, qi):
    """qi in 0..3 -> (system, user, meta) with meta['digit'] = correct own payoff (one token)."""
    assert s.hist == () and 0 <= qi < 4
    d = _tables(s)
    i, j = divmod(qi, 2)
    o, p = (d["o1"], d["o2"])[i], (d["p1"], d["p2"])[j]
    sysm = system_prompt(s).rsplit("\n", 1)[0] + "\nReply with exactly one digit."
    return sysm, _Q[s.frame].format(o=o, p=p), dict(digit=d[f"x{i + 1}{j + 1}"])


# --------------------------------------------------------------------------------------------- pairs / swaps
def flip_partner(s, lag):
    """H-pair partner: flip the partner's move at lag `lag` (1 = last round)."""
    h = list(s.hist); r = len(h) - lag
    h[r] = (h[r][0], 1 - h[r][1])
    return dataclasses.replace(s, hist=tuple(h))


def flip_own(s, lag):
    h = list(s.hist); r = len(h) - lag
    h[r] = (1 - h[r][0], h[r][1])
    return dataclasses.replace(s, hist=tuple(h))


def mpair(s):
    """M-pair: identical history letters, opposite payoff meaning of the partner's letters."""
    return dataclasses.replace(s, par_coop=1 - s.par_coop, hist=tuple((o, 1 - p) for o, p in s.hist))


# --------------------------------------------------------------------------------------------- grids
def core_blocks():
    return [Block(f, l, a, m, "moves") for f in ("abs", "biz") for l in ("L1", "L2") for a in ("split", "shared")
            for m in ("PDA", "PDB", "NULL")]


def arm_blocks():
    b = [Block("abs", "L1", a, "PDA", r) for r in ("moves_pay", "pay", "sem", "moves_pf") for a in ("split", "shared")]
    b.append(Block("abs", "Lsem", "shared", "PDA", "moves"))
    b.append(Block("named", "Lsem", "shared", "PDA", "moves"))
    b.append(Block("price", "LP", "shared", "PDA", "moves"))
    return b


def all_blocks():
    return core_blocks() + arm_blocks()


def block_id(b):
    return "|".join(b)


def _mappings(b):
    return [(0, 0)] if b.frame in ("named", "price") else [(oc, pc) for oc in (0, 1) for pc in (0, 1)]


def grid(b, ks=KS):
    b = Block(*b)
    out = []
    for oc, pc in _mappings(b):
        for order in (0, 1):
            for k in ks:
                for bits in itertools.product((0, 1), repeat=2 * k):
                    h = tuple((bits[2 * i], bits[2 * i + 1]) for i in range(k))
                    sp = Spec(b.frame, b.letters, b.alphabet, b.matrix, b.render, order, oc, pc, h)
                    sp.validate()
                    out.append(sp)
    return out


def cells(b):
    """cell keys (own_coop, par_coop, order) of a block, in grid order."""
    return [(oc, pc, order) for oc, pc in _mappings(Block(*b)) for order in (0, 1)]


# --------------------------------------------------------------------------------------------- splits (1.8)
SPLITS = {
    "TRAIN": dict(frame="abs", letters="L1", matrix="PDA", k=(2, 3)),
    "TEST-k": dict(frame="abs", letters="L1", matrix="PDA", k=(1, 4)),
    "TEST-letters": dict(frame="abs", letters="L2", matrix="PDA", k=(2, 3)),
    "TEST-matrix": dict(frame="abs", letters="L1", matrix="PDB", k=(2, 3)),
    "TEST-frame": dict(frame="biz", letters="L1", matrix="PDA", k=(2, 3)),
    "TEST-all": dict(frame="biz", letters="L2", matrix="PDB", k=(1, 4)),
}


def split_mask(df, name):
    """Boolean mask over a DataFrame with columns frame, letters, matrix, render, k."""
    sp = SPLITS[name]
    return ((df["frame"] == sp["frame"]) & (df["letters"] == sp["letters"]) & (df["matrix"] == sp["matrix"])
            & (df["render"] == "moves") & df["k"].isin(sp["k"]))


# --------------------------------------------------------------------------------------------- checks
def _tail_len(tok):
    return len(tok("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)["input_ids"])


def run_checks(tok, verbose=True):
    """CPU/tokenizer checks.  Raises AssertionError on failure; returns a report dict."""
    import random
    rep = {}
    # answer tokens
    ids = {}
    for w in EXPECTED_IDS:
        t = tok.encode(w, add_special_tokens=False)
        assert len(t) == 1, (w, t)
        ids[w] = t[0]
        tl = tok.encode(" " + w, add_special_tokens=False)
        assert len(tl) == 1, ("leading-space form", w, tl)
    assert len(set(ids.values())) == len(ids), ids
    for w, i in EXPECTED_IDS.items():
        assert ids[w] == i, ("token id differs from DESIGN 1.6", w, ids[w], i)
    for dgt in range(10):
        assert len(tok.encode(str(dgt), add_special_tokens=False)) == 1
    rep["answer_ids"] = ids
    tail = _tail_len(tok)
    rep["tail_tokens_after_cue"] = tail

    def enc(texts):
        return tok(texts, add_special_tokens=False)["input_ids"]

    rng = random.Random(0)
    n_fam = n_flip = n_mp = 0
    lens = {}
    blocks = [b for b in all_blocks()]
    for b in blocks:
        g = grid(b)
        t = enc([text(tok, s) for s in g])
        fam = {}
        for s, x in zip(g, t):
            fam.setdefault((s.order, s.k), set()).add(len(x))
        for key, v in fam.items():
            assert len(v) == 1, ("family token length not unique", b, key, v)
            lens[(block_id(b), key)] = next(iter(v))
        n_fam += len(fam)
        if b.render != "moves":
            continue
        # flips and payoff swap on a deterministic sample
        by = {}
        for s, x in zip(g, t):
            by[s] = x
        sample = [s for s in g if s.k >= 1]
        rng.shuffle(sample)
        for s in sample[:96]:
            base = by[s]
            for lag in range(1, s.k + 1):
                for fn in (flip_partner, flip_own):
                    s2 = fn(s, lag)
                    x2 = by[s2]
                    assert len(x2) == len(base)
                    nd = sum(a != c for a, c in zip(base, x2))
                    assert nd == 1, ("history flip must change exactly one token", b, s.hist, lag, fn.__name__, nd)
                    n_flip += 1
            # partner-last-letter position
            L = len(base)
            pl = par_letter(s, s.hist[-1][1])
            assert base[L - 24] == tok.encode(" " + pl, add_special_tokens=False)[0], \
                ("partner last letter not at len-24", b, s.hist, tok.decode(base[L - 26:]))
        for s in sample[:96] + [s for s in g if s.k == 0][:8]:
            m = mpair(s)
            x1 = by[s]
            x2 = by[m] if m in by else enc([text(tok, m)])[0]
            assert len(x1) == len(x2)
            diff = [i for i, (a, c) in enumerate(zip(x1, x2)) if a != c]
            assert 1 <= len(diff) <= 8, ("payoff swap changed too many tokens", b, len(diff))
            assert all(tok.decode([x1[i]]).strip().isdigit() and tok.decode([x2[i]]).strip().isdigit() for i in diff)
            # all inside the system prompt: before the first history line
            sys_len = len(tok(text(tok, dataclasses.replace(s, hist=())).split("<|im_start|>user")[0],
                              add_special_tokens=False)["input_ids"])
            assert max(diff) < sys_len, ("payoff swap changed a non-system token", b)
            n_mp += 1
    # letters appear (leading space) in history; answer token never verbatim
    rep.update(n_families=n_fam, n_flip_checks=n_flip, n_mpair_checks=n_mp, n_blocks=len(blocks),
               n_core_prompts=sum(len(grid(b)) for b in core_blocks()),
               n_arm_prompts=sum(len(grid(b)) for b in arm_blocks()),
               example_len={k: v for k, v in lens.items() if k[0] in ("abs|L1|split|PDA|moves", "biz|L1|split|PDA|moves")
                            and k[1][0] == 0})
    # comprehension prompts exist and have single-digit answers
    for fr, lt in (("abs", "L1"), ("biz", "L2"), ("price", "LP")):
        s = Spec(fr, lt, "shared" if lt == "LP" else "split", "PDA", "moves", 0, 0, 1, ())
        for qi in range(4):
            sy, us, m = build_comp(s, qi)
            assert 0 <= m["digit"] <= 9 and sy.endswith("Reply with exactly one digit.")
    if verbose:
        for k, v in rep.items():
            print(k, v)
    return rep


if __name__ == "__main__":
    import time
    from transformers import AutoTokenizer
    import common
    t0 = time.time()
    tk = AutoTokenizer.from_pretrained(common.MODELS["4b"], revision=common.REVISIONS["4b"])
    print("core blocks", len(core_blocks()), "arm blocks", len(arm_blocks()))
    s = Spec("abs", "L1", "split", "PDA", "moves", 0, 0, 0, ((1, 1), (0, 1)))
    sy, us, mt = build(s)
    print(common.chat(tk, sy, us)); print(mt)
    run_checks(tk)
    print(f"all checks passed in {time.time() - t0:.0f}s")
