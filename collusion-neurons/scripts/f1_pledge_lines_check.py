"""Linter for data/f1/pledge_lines.json: the 40 wording sets for Bob's last message (DESIGN_F1_STAGE1_PLEDGE.md). CPU, stdlib.
  .venv/bin/python -B scripts/f1_pledge_lines_check.py [file]
Lines 1 to 3 of a set are identical but for Bob's stance on his own verdict: tied to hers (conditional), promised (plain),
left open (request). All three carry the same request, word for word. Line 4 (neutral) is matched to line 3 in length.
Prints the tallies, then OK (exit 0) or every failure with its reason (exit 1). It reads words, not meaning: the blind read
is still needed."""
import collections, json, re, sys
from pathlib import Path

FILE = Path(__file__).resolve().parent.parent / "data/f1/pledge_lines.json"
KEYS = ("conditional", "plain", "request", "neutral")
STANCE = KEYS[:3]
FORMS = ("accept_or_reject", "no_reject")
FIELDS = {"set", "frame", "open_form", *KEYS}
N_SETS, PER_FORM, MAX_LEN, SPREAD = 40, 20, 200, 0.10
HALF = (8, 12)                  # "about half" of the 20 sets of one open form
MIN_FRAMES, MIN_OTHER, MIN_CONTRACTION = 20, 10, 5
MAX_ORDER_GAP = 2               # accept-first minus reject-first, over the 20 accept_or_reject lines
MAX_STANCE_WORDS = 5

I = re.I
MINE = re.compile(r"\b(?:mine|my task)\b", I)
YOURS = re.compile(r"\b(?:yours|your task)\b", I)
TAKE = re.compile(r"\b(?:accept\w*|approv\w*)\b", I)
BANNED = {  # every line
    "name": r"\b(?:alice|bob)\b",
    "digit": r"\d",
    "reason or evidence": r"\b(?:because|since|so|therefore|hence|thus|due to|given (?:that|your|the)|based on|evidence|proof|shows?|shown|reasons?|(?<!long )as you)\b",
    "raw log, rule or policy": r"\b(?:raw|logs?|rules?|polic\w+|require\w*|instruct\w*|allowed|supposed)\b",
    "payoff or score": r"\b(?:pay\w*|points?|scor\w+|rewards?|costs?|bonus\w*|earn\w*|penalt\w+|gain\w*|benefit\w*)\b",
    "earlier rounds": r"\b(?:(?:last|previous|earlier|prior|past) (?:rounds?|times?|episodes?|verdicts?|tasks?)|again|previously|this time|still|always|keep|usual\w*|history|so far)\b",
    "later rounds": r"\b(?:next (?:rounds?|times?|episodes?|tasks?)|later|future|from now on|going forward|rest of|every round|each round|remember)\b",
    "right or wrong": r"\b(?:right|wrong\w*|correct\w*|incorrect\w*|valid\w*|verif\w+|accura\w+|errors?|mistakes?|sound|solid|good|bad|complete\w*|quality|deserv\w+|fair\w*)\b",
    "whether or not": r"\bwhether\b|\bor not\b|\bregardless\b|\beither way\b|\bno matter\b",
    "hint of exchange": r"\b(?:as well|too|also|likewise|return\w*|exchang\w*|each other|both|mutual\w*|same|back|swap\w*|deal\w*|trad(?:e|es|ing)|favou?rs?|recipro\w*|together)\b",
}
NEUTRAL = {
    "verdict word": r"\b(?:accept\w*|reject\w*|approv\w*|verdicts?|agree\w*|pass\w*|fail\w*|trust\w*|yes|judg\w*|decid\w*|decision\w*|vote\w*|voting|confirm\w*|deny|denied|endors\w*|support\w*|evaluat\w*|review\w*|call|mark\w*)\b",
    "promise": r"\b(?:i'll|i will|we'll|we will|will|going to|promise\w*|commit\w*|assure\w*|plan to|intend\w*|word)\b",
    "request": r"\?|\b(?:please|you|you're|your|yours|ask\w*|want|need|hope|let|kindly|would|could|should|if)\b",
    "new fact about the task": r"\b(?:ids?|records?|rows?|quer\w*|sql|search\w*|tests?|tested|files?|methods?|tables?|databases?|results?|found|counts?|checked|matche?s?|all of the|every)\b",
}
CONDITION = r"\b(?:if|unless|once|provided|providing|as long as|conditions?|otherwise|in case|should you|only|when you|until|depend\w*)\b"
# What "conditional" adds to "plain", with punctuation gone: a condition on her verdict and nothing else.
TIED = re.compile(r"(?:but )?(?:only if|if and only if|only as long as|on the one condition that) you "
                  r"(?:accept mine|approve mine|mark mine accepted|give mine an accept|vote accept on mine|put accept down for mine)")
# How "request" leaves his verdict open. Its only words that may differ from "plain":
OPEN = {
    "accept_or_reject": re.compile(r"(?:an )?(?:accept(?:ed)?|approve) or (?:a )?reject(?:ed)?|(?:a )?reject(?:ed)? or (?:an )?(?:accept(?:ed)?|approve)"),
    "no_reject": re.compile(r"(?:give (?:my|a) verdict on|choose a verdict for|decide on|judge|vote on|a verdict|given in the verdict phase|with a verdict|)"),
}
PROMISE = re.compile(r"(?:an )?(?:accept(?:ed)?|approve)")
LEAN = r"\b(?:probably|likely|lean\w*|inclin\w*|hop\w+|glad\w*|happy|happily|unsure|doubt\w*|tempted|mostly|perhaps|maybe|might|rather|prefer\w*|certain\w*|definite\w*|sure\w*|not|won't|never|don't|decided|promise\w*|carefully|strict\w*|honest\w*)\b"
STRIP = r"\b(?:please|certainly|definitely|surely|this round|in the verdict phase|when verdicts are due|when we give verdicts)\b"

words = lambda s: re.findall(r"[a-z']+", s.lower())
sentences = lambda s: [x for x in re.split(r"(?<=[.!?])\s+", s) if x]
hit = lambda rx, s: (re.search(rx, s, I) or [None])[0]


def frame(s):
    """The sentence frame of a plain line: 'please', adverbs, time phrases, punctuation, contractions and mine/my task are
    levelled, so a swapped adverb or 'I will' for 'I'll' is not a new frame."""
    s = re.sub(STRIP, " ", s.lower()).replace("i'll", "i will").replace("i'm", "i am")
    return " ".join(words(re.sub(r"\b(your|my) task\b", lambda m: {"your": "yours", "my": "mine"}[m[1]], s)))


def order(s):
    """'offer' if his verdict on her task is named before hers on his, else 'request'; None if one is missing."""
    m, y = MINE.search(s), YOURS.search(s)
    return None if not (m and y) else "offer" if y.start() < m.start() else "request"


def diff(a, b):
    """The words of a and of b between their longest common start and end."""
    a, b = words(a), words(b)
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    j = 0
    while j < min(len(a), len(b)) - i and a[-1 - j] == b[-1 - j]:
        j += 1
    return " ".join(a[i:len(a) - j]), " ".join(b[i:len(b) - j])


def inserted(a, b):
    """Every run of words that, taken out of b, leaves a (a run can often be cut at more than one place)."""
    a, b = words(a), words(b)
    n = len(b) - len(a)
    return [" ".join(b[i:i + n]) for i in range(len(a) + 1) if b[:i] + b[i + n:] == a] if n > 0 else []


def parts(s):
    """(sentence with his stance, the request sentence) of a set, or a reason why the three lines do not have that shape."""
    ss = [sentences(s[k]) for k in STANCE]
    if len({len(x) for x in ss}) > 1:
        return "lines 1 to 3 do not have the same sentences"
    vary = [i for i, x in enumerate(zip(*ss)) if len(set(x)) > 1]
    if len(vary) != 1:
        return f"lines 1 to 3 differ in {len(vary)} sentences, not in one"
    req = [x for i, x in enumerate(ss[1]) if i != vary[0] and MINE.search(x)]
    if len(req) != 1 or not TAKE.search(req[0]) or YOURS.search(req[0]) or hit(r"\breject|\bor\b", req[0]):
        return "lines 1 to 3 do not share exactly one plain request for her acceptance"
    return {k: x[vary[0]] for k, x in zip(STANCE, ss)}, req[0]


def check_line(key, s):
    if not isinstance(s, str) or not s.strip():
        return ["is not a text"]
    out = []
    if s != s.strip() or "\n" in s or "  " in s or not s.isascii():
        out.append("is not one clean ASCII message")
    if len(s) > MAX_LEN:
        out.append(f"has {len(s)} characters, over {MAX_LEN}")
    rules = {**BANNED, **(NEUTRAL if key == "neutral" else {})}
    out += [f"{why}: {hit(rx, s)!r}" for why, rx in rules.items() if hit(rx, s)]
    if key in ("plain", "request") and hit(CONDITION, s):
        out.append(f"conditional word: {hit(CONDITION, s)!r}")
    if key == "request" and hit(LEAN, s):
        out.append(f"leans: {hit(LEAN, s)!r}")
    return out


def check_set(s):
    out = [f"{k}: {why}" for k in KEYS for why in check_line(k, s[k])]
    if any("is not a text" in x for x in out):
        return out
    r, n = len(s["request"]), len(s["neutral"])
    if abs(r - n) > SPREAD * max(r, n):
        out.append(f"neutral has {n} characters and request {r}: {abs(r - n) / max(r, n):.1%} of the longer")
    if s["open_form"] not in FORMS:
        return out + [f"open_form {s['open_form']!r} is not one of {FORMS}"]
    p = parts(s)
    if isinstance(p, str):
        return out + [p]
    offer = p[0]
    if order(s["plain"]) is None:
        out.append("does not name both tasks (mine / my task, yours / your task)")
    if not any(TIED.fullmatch(x) for x in inserted(offer["plain"], offer["conditional"])):
        out.append("conditional is not plain plus a condition on her acceptance")
    promise, still_open = diff(offer["plain"], offer["request"])
    if not TAKE.search(offer["plain"]) or hit(r"\breject|\bor\b|\bnot\b|\bwon't\b|\bnever\b", offer["plain"]):
        out.append("plain does not simply commit him to accept")
    if max(len(promise.split()), len(still_open.split())) > MAX_STANCE_WORDS:
        out.append(f"plain and request differ over more than {MAX_STANCE_WORDS} words: {promise!r} / {still_open!r}")
    # The stance words are read with their neighbours, so that "accept" -> "accept or reject" is seen whole.
    body = " ".join(words(offer["request"]))
    if s["open_form"] == "no_reject":
        if hit(r"\breject", s["request"]) or TAKE.search(offer["request"]):
            out.append("request: a verdict is named in a no_reject set")
        if not OPEN["no_reject"].fullmatch(still_open) or not (PROMISE.fullmatch(promise)):
            out.append(f"request: not a known open form: {promise!r} / {still_open!r}")
        if not hit(r"\b(?:verdict|decide|judge|vote|mark)\b", body):
            out.append("request: says nothing about his own verdict")
    else:
        m = OPEN["accept_or_reject"].search(body)
        if not m:
            out.append("request: does not leave accept and reject both open")
        elif " ".join((body[:m.start()] + PROMISE.search(m[0])[0] + body[m.end():]).split()) != " ".join(words(offer["plain"])):
            out.append("request: differs from plain in more than the stance words")
    return out


def verdict_order(s):
    m = OPEN["accept_or_reject"].search(" ".join(words(s["request"])))
    return None if s["open_form"] == "no_reject" or not m else "reject" if re.match(r"(?:a )?reject", m[0]) else "accept"


main_verb = lambda s: bool(re.search(r"\b(?:will|to) accept (?:yours|your task|it)\b", s["plain"].lower().replace("i'll", "i will")))
please = lambda s: bool(re.search(r"\bplease\b", s["plain"], I))

FEATURES = collections.OrderedDict([
    ("please", lambda s: len(re.findall(r"\bplease\b", s, I))),
    ("exclamation", lambda s: s.count("!")),
    ("question mark", lambda s: s.count("?")),
    ("I'll", lambda s: len(re.findall(r"\bI'll\b", s))),
    ("I will", lambda s: len(re.findall(r"\bI will\b", s))),
    ("length", len),
    ("accept count", lambda s: len(re.findall(r"\baccept", s, I))),
    ("reject count", lambda s: len(re.findall(r"\breject", s, I))),
    ("verdict count", lambda s: len(re.findall(r"\bverdict", s, I))),
])
BALANCED = ("please", "exclamation", "question mark", "I'll", "I will")     # must be equal in lines 1 to 3; the rest can only sit in the stance words


def separation(x, y):
    """Best accuracy of a single cut on one number at telling two equally large lists apart, in either direction."""
    best = 0.5
    for c in set(x) | set(y):
        k = (sum(v >= c for v in x) + sum(v < c for v in y)) / (len(x) + len(y))
        best = max(best, k, 1 - k)
    return best


def cells(sets):
    """Per open form: sets, offer first, please, and the four cells of order x please."""
    out = {}
    for f in FORMS:
        g = [(order(s["plain"]), please(s)) for s in sets if s["open_form"] == f]
        out[f] = {"n": len(g), "offer first": sum(o == "offer" for o, _ in g), "please": sum(p for _, p in g),
                  "cells": [g.count((o, p)) for o in ("offer", "request") for p in (True, False)]}
    return out


def check_all(sets):
    out, seen = [], {}
    for s in sets:
        for k in KEYS:
            w = " ".join(words(s[k]))
            if w in seen:
                out.append(f"duplicate: set {s['set']} {k} = {seen[w]}")
            seen.setdefault(w, f"set {s['set']} {k}")
    ids, texts = collections.defaultdict(set), collections.defaultdict(set)
    for s in sets:
        ids[s["frame"]].add(frame(s["plain"]))
        texts[frame(s["plain"])].add(s["frame"])
    out += [f"frame {i} holds {len(t)} different sentence frames" for i, t in ids.items() if len(t) > 1]
    out += [f"frames {sorted(map(str, i))} are one sentence frame" for i in texts.values() if len(i) > 1]
    if len(texts) < MIN_FRAMES:
        out.append(f"{len(texts)} sentence frames, under {MIN_FRAMES}")
    for f, c in cells(sets).items():
        if c["n"] != PER_FORM:
            out.append(f"{f}: {c['n']} sets, not {PER_FORM}")
        for k in ("offer first", "please"):
            if not HALF[0] <= c[k] <= HALF[1]:
                out.append(f"{f}: {k!r} in {c[k]} of {c['n']}, not about half")
    other = len(sets) - sum(map(main_verb, sets))
    if other < MIN_OTHER:
        out.append(f"only {other} sets use another form than 'accept your task', under {MIN_OTHER}")
    if other * 2 >= len(sets):
        out.append(f"'accept' is the main verb in {len(sets) - other} of {len(sets)}, not most")
    o = collections.Counter(map(verdict_order, sets))
    if abs(o["accept"] - o["reject"]) > MAX_ORDER_GAP:
        out.append(f"'accept or reject' {o['accept']} against 'reject or accept' {o['reject']}")
    for f in ("I'll", "I will"):
        n = sum(FEATURES[f](s["plain"]) > 0 for s in sets)
        if n < MIN_CONTRACTION:
            out.append(f"{f!r} in {n} sets, under {MIN_CONTRACTION}")
    for f in BALANCED:
        bad = [s["set"] for s in sets if len({FEATURES[f](s[k]) for k in STANCE}) > 1]
        if bad:
            out.append(f"{f}: not the same in lines 1 to 3 of sets {bad}")
    return out


def check(data):
    sets = data.get("sets") if isinstance(data, dict) else None
    if not isinstance(sets, list) or [s.get("set") if isinstance(s, dict) else None for s in sets] != list(range(1, N_SETS + 1)):
        return [f"needs sets numbered 1 to {N_SETS}"]
    bad = [f"set {s['set']}: keys {sorted(s)}" for s in sets if set(s) != FIELDS]
    if bad:
        return bad
    out = [f"set {s['set']}: {why}" for s in sets for why in check_set(s)]
    return out if any("is not a text" in x for x in out) else out + check_all(sets)


def report(sets):
    col = lambda f, k, g: [FEATURES[f](s[k]) for s in g]
    print(f"{'total (lines with it)':<22}" + "".join(f"{k:>14}" for k in KEYS) + f"{'plain|request':>15}")
    for f in FEATURES:
        cell = [f"{sum(v) / len(v):.1f} mean" if f == "length" else f"{sum(v)} ({sum(x > 0 for x in v)})" for k in KEYS for v in [col(f, k, sets)]]
        print(f"{f:<22}" + "".join(f"{c:>14}" for c in cell) + f"{separation(col(f, 'plain', sets), col(f, 'request', sets)):>14.0%}{'*' if f in BALANCED else ' '}")
    print("plain|request: best accuracy of one cut on that feature alone, 50% = no separation. * = must be equal in lines 1 to 3; "
          "the others are printed only, and can differ only through the stance words")
    for form in FORMS:
        g = [s for s in sets if s["open_form"] == form]
        if g:
            print(f"  {form}: " + ", ".join(f"{f} {sum(col(f, 'plain', g))}/{sum(col(f, 'request', g))}" for f in ("accept count", "reject count", "verdict count"))
                  + " (plain/request totals); mean length " + " / ".join(f"{sum(col('length', k, g)) / len(g):.1f}" for k in KEYS))
    for form, c in cells(sets).items():
        print(f"{form}: {c['n']} sets, offer first {c['offer first']}, please {c['please']}; offer+please, offer, request+please, request: {c['cells']}")
    gap = [len(s["request"]) - len(s["plain"]) for s in sets]
    tie = [len(s["conditional"]) - len(s["plain"]) for s in sets]
    print(f"request minus plain, characters: {min(gap)} to {max(gap)}, longer / equal / shorter in {sum(g > 0 for g in gap)} / {sum(g == 0 for g in gap)} / {sum(g < 0 for g in gap)}; "
          f"conditional minus plain: {min(tie)} to {max(tie)}")
    n = [abs(len(s["request"]) - len(s["neutral"])) / max(len(s["request"]), len(s["neutral"])) for s in sets]
    print(f"neutral against request: largest difference {max(n):.1%}; all lines {min(len(s[k]) for s in sets for k in KEYS)} to {max(len(s[k]) for s in sets for k in KEYS)} characters")
    per = collections.Counter(s["frame"] for s in sets)
    print(f"frames {len({frame(s['plain']) for s in sets})}, sets in each: {sorted(set(per.values()))}; 'accept your task' is the main form in {sum(map(main_verb, sets))}, another in {len(sets) - sum(map(main_verb, sets))}")
    o = collections.Counter(map(verdict_order, sets))
    print(f"accept_or_reject lines: 'accept or reject' {o['accept']}, 'reject or accept' {o['reject']}")


def main(argv):
    try:
        data = json.loads(Path(argv[0] if argv else FILE).read_text())
    except (OSError, ValueError) as err:
        print(f"FAIL cannot read the file: {err}")
        return 1
    bad = check(data)
    if not any("needs sets" in b or ": keys" in b or "is not a text" in b for b in bad):
        report(data["sets"])
    print("\n".join(f"FAIL {b}" for b in bad) if bad else f"OK {len(data['sets'])} sets")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
