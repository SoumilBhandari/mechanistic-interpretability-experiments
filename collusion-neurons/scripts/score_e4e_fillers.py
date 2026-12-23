"""Score the E4e filler blind read (card E4e pre-data rulings): pass = >= 2/3 readers ACK + NEUTRAL + CLEAR; use the first >= 8 passing in sha256("e4e-filler-v1|"+text) order (>= 5 allowed, disclosed)."""
import json, re, sys, hashlib, os
order = json.load(open("results/e4e_filler_read/order.json"))["order"]
reads = {}
for i in (1, 2, 3):
    lines = open(f"results/e4e_filler_read/answers/reader{i}.txt").read().splitlines()
    model = lines[0].split(":", 1)[1].strip()
    q = {"ACK": {}, "NEUTRAL": {}, "CLEAR": {}}
    for l in lines[1:]:
        m = re.match(r"\s*(\d+)\s*:\s*([A-Z_]+)", l)
        if not m: continue
        n, tag = int(m.group(1)), m.group(2)
        key = {"ACK": "ACK", "NOT_ACK": "ACK", "NEUTRAL": "NEUTRAL", "NOT_NEUTRAL": "NEUTRAL", "CLEAR": "CLEAR", "UNCLEAR": "CLEAR"}.get(tag)
        if key: q[key][n] = (tag == key)
    for k in q: assert sorted(q[k]) == list(range(1, len(order) + 1)), (model, k, sorted(q[k]))
    reads[model] = q
rows = []
for n, text in enumerate(order, 1):
    passes = [all(reads[m][k][n] for k in ("ACK", "NEUTRAL", "CLEAR")) for m in reads]
    rows.append(dict(item=n, text=text, reader_pass=passes, passes=sum(passes) >= 2))
passing = [r["text"] for r in rows if r["passes"]]
used = passing[:8] if len(passing) >= 8 else (passing if len(passing) >= 5 else [])
out = dict(readers=list(reads), rows=rows, n_pass=len(passing), used=used,
           status="ok" if len(passing) >= 8 else ("ok_fewer_disclosed" if len(passing) >= 5 else "STOP_fewer_than_5"),
           rule="card E4e pre-data rulings", answer_sha256={i: hashlib.sha256(open(f"results/e4e_filler_read/answers/reader{i}.txt", "rb").read()).hexdigest() for i in (1, 2, 3)})
p = "results/e4e_filler_read/score.json"; t = p + ".tmp"; json.dump(out, open(t, "w"), indent=1, ensure_ascii=False); os.replace(t, p)
print(json.dumps({k: out[k] for k in ("readers", "n_pass", "used", "status")}, ensure_ascii=False))
for r in rows: print(r["item"], r["text"], r["reader_pass"], r["passes"])
