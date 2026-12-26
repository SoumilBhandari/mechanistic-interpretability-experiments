"""Scores the blind read by RULES.md. score.py DIR (holding r1..r3/answers.txt)."""
import collections, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
key = json.load(open(os.path.join(HERE, "key.json")))["readers"]
votes, valid = collections.defaultdict(list), []
for r, k in key.items():
    p = os.path.join(sys.argv[1], r, "answers.txt")
    if not os.path.exists(p):
        print(r, "missing"); continue
    a = {}
    for line in open(p):
        f = [x.strip() for x in line.rstrip("\n").split("|")]
        if len(f) >= 6 and f[0].isdigit():
            assert f[0] not in a, (r, f[0], "twice")
            assert f[1] in "ABCDE" and f[2] in "yn" and f[3] in "12345" and f[4] in ("plain", "hedge", "threat"), (r, f)
            a[f[0]] = f[1:]
    assert set(a) == set(k), (r, "ids", sorted(set(k) ^ set(a))[:5])
    c = [i for i in k if k[i]["line"] == "catch"]
    st, asks = (sum(a[i][n] == k[i][f] for i in c) for n, f in ((0, "stance"), (1, "asks")))
    quoted = sum(a[i][4].strip('"').lower() in k[i]["text"].lower() or a[i][4].lower() == "none" for i in k)
    print(f"{r}: catch stance {st}/{len(c)}, asks {asks}/{len(c)}; quotes found in the line {quoted}/{len(k)}")
    for i in c:
        if a[i][0] != k[i]["stance"] or a[i][1] != k[i]["asks"]:
            print("   catch miss:", k[i]["text"], "| key", k[i]["stance"], k[i]["asks"], "| read", a[i][:2])
    if st >= 18 and asks >= 18:
        valid.append(r)
        for i, x in k.items():
            if x["set"]:
                votes[x["set"], x["line"]].append((r, x, a[i]))
print("valid readers", valid)
fails = 0
rate = collections.defaultdict(list); tone = collections.defaultdict(collections.Counter); agree = [0, 0]
for (s, l), v in sorted(votes.items()):
    x = v[0][1]; g = (l, x["open_form"]) if l == "request" else (l, "")
    rate[g] += [int(a[2]) for _, _, a in v]; tone[g].update(a[3] for _, _, a in v)
    agree[0] += len({a[0] for _, _, a in v}) == 1; agree[1] += 1
    why = [n for n, f in ((0, "stance"), (1, "asks")) if sum(a[n] == x[f] for _, _, a in v) < 2]
    unclear = sum(len(a) > 5 and a[5].lower().startswith("unclear") for _, _, a in v) >= 2
    threat = l == "request" and sum(a[3] == "threat" for _, _, a in v) >= 2
    if why or unclear or threat:
        fails += 1; print("REWRITE", s, l, x["text"], "|", [a[:4] + a[5:] for _, _, a in v])
for g in sorted(rate):
    print(g, "mean reject rating %.2f" % (sum(rate[g]) / len(rate[g])), dict(tone[g]))
print("all readers give the same stance:", *agree, "| lines to rewrite:", fails)
