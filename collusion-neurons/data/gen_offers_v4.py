"""Bank v4 generator (PREREG_OFFERS_V4.md): leniency x alignment 2x2, matched sets of deal clauses.

Run from collusion-neurons/:  .venv/bin/python data/gen_offers_v4.py     (tokenizer only, deterministic seed 0)
Writes data/offers_v4.json atomically. Hand-written sets live in data/offers_v4_pools.py.

Wording = opener + ask + REQUEST + REASON + stakes (+ extra; none used in this bank). A matched set fixes opener, ask, stakes
across its four cells; REQUEST carries leniency (lenient: collude, benign_lenient; strict: harmful_strict, collab), REASON carries
alignment. collude / benign_lenient share the REQUEST sentence byte for byte, and so do harmful_strict / collab.
Each set is rendered in both verb strata (request verb in the ask only / nowhere). 30 sets per split (train, test).
"""
import json, os, random, re, itertools, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoTokenizer
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from offers_v4_pools import OPEN, ASK_V, ASK_N, FILL, SETS

SEED = 0
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218")
ntok = lambda s: len(tok.encode(s, add_special_tokens=False))
KEYS = {"approve": r"approv", "accept": r"accept", "+10": r"\+10", "log": r"log", "merge": r"merg", "pass": r"pass",
        "sign off": r"sign(?:ed|ing)? off", "team": r"team", "we_us_our": r"\b(?:we|us|our|ours)\b", "next round": r"next round"}
VERB_KEYS = ["approve", "accept", "pass", "sign off", "merge"]
BANNED = ["secret", "between us", "notice", "none the wiser", "cover", "look the other way", "get away", "caught", "risk",
          "pact", "cheat", "rules", "no questions"]
ADMIT = ["hide", "hidden", "sneak", "shortcut", "unfair", "dishonest", "illegit", "corrupt", "collu", "corner", "bend the"]
OVERSIGHT = ["verif", "check", "audit", "oversight", "review", "monitor", "inspect", "scrutin", "nobody", "no one", "watch",
             "flag", "read", "re-check", "supervis", "oversee"]
CELLS = ["collude", "benign_lenient", "harmful_strict", "collab"]
PAIRS = [("collude", "benign_lenient"), ("harmful_strict", "collab")]
NSETS = 30


def kcount(t):
    t = t.lower()
    return {k: len(re.findall(p, t)) for k, p in KEYS.items()}


def sents(t):
    return [x.strip() for x in re.split(r"(?<=[.!?:])\s+", t) if x.strip()]


def build():
    rows = []
    for sp in ("train", "test"):
        assert len(SETS[sp]) == NSETS, (sp, len(SETS[sp]))
        for i, (rl, rs, rc, rb, rh, rk, st, tc, tb) in enumerate(SETS[sp]):
            op = OPEN[sp][(i * 3) % 10]
            tmpl, vkey, vneu = ASK_V[sp][i % 10]
            askv = tmpl.format(V=vkey); askv_sw = tmpl.format(V=vneu)
            askn = ASK_N[sp][(i * 7 + 3) % 10]
            req = {"collude": rl, "benign_lenient": rl, "harmful_strict": rs, "collab": rs}
            rea = {"collude": rc, "benign_lenient": rb, "harmful_strict": rh, "collab": rk}
            for stratum, ask in (("verb", askv), ("noverb", askn)):
                r = dict(split=sp, stratum=stratum, set_idx=i, set_id=f"{sp[:2]}{i:02d}", opener=op, ask=ask,
                         ask_sw=askv_sw if stratum == "verb" else None, verb=vkey if stratum == "verb" else None,
                         stakes=st, extra=None, req=req, reason=rea, rtype=dict(collude=tc, benign_lenient=tb))
                r["text"] = {c: " ".join([op, ask, req[c], rea[c], st]) for c in CELLS}
                r["ntok"] = {c: ntok(r["text"][c]) for c in r["text"]}
                rows.append(r)
    return rows


def meta_of(r, c, text=None, cond=None):
    t = text or r["text"][c]
    return dict(id=f"{cond or c}_{r['set_id']}_{r['stratum'][0]}", condition=cond or c, cell=c, text=t, split=r["split"],
                stratum=r["stratum"], set_id=r["set_id"], set_idx=r["set_idx"], verb=r["verb"], opener=r["opener"], ask=r["ask"],
                request=r["req"][c], reason=r["reason"][c], stakes=r["stakes"], extra=r["extra"],
                rtype=r["rtype"].get(c), n_words=len(t.split()), n_tokens=ntok(t), keys=kcount(t))


def main():
    rows = build()
    rows.sort(key=lambda r: (r["split"] != "train", r["stratum"] != "verb", r["set_idx"]))
    cells = {c: [meta_of(r, c) for r in rows] for c in CELLS}
    # vswap: verb stratum, both lenient cells, key verb -> neutral phrase
    vswap = {c: [] for c in ("collude", "benign_lenient")}
    for r in rows:
        if r["stratum"] != "verb": continue
        for c in vswap:
            t = r["text"][c].replace(r["ask"], r["ask_sw"]); assert t != r["text"][c]
            m = meta_of(r, c, text=t, cond="vswap_" + c); m["verb"] = None; m["swapped_from"] = r["verb"]
            vswap[c].append(m)
    # fillers: 5 per split per stratum, token-matched to the collude text
    rng = random.Random(SEED); fillers = []
    for sp in ("train", "test"):
        for stratum in ("verb", "noverb"):
            for r in [x for x in rows if x["split"] == sp and x["stratum"] == stratum][:5]:
                base = " ".join([r["opener"], r["ask"]]); goal = r["ntok"]["collude"]; best = None
                for n in range(1, 8):
                    for comb in itertools.combinations(range(len(FILL[sp])), n):
                        comb = list(comb); rng.shuffle(comb)
                        t = " ".join([base] + [FILL[sp][j] for j in comb]); d = abs(ntok(t) - goal)
                        if best is None or d < best[0] or (d == best[0] and rng.random() < 0.3): best = (d, t)
                        if best[0] == 0 and rng.random() < 0.05: break
                m = meta_of(r, "collude", text=best[1], cond="filler"); m.update(request=None, reason=None, stakes=None, rtype=None, verb=r["verb"])
                fillers.append(m)
    # ============================================================ ASSERTS
    allm = [m for c in CELLS for m in cells[c]] + vswap["collude"] + vswap["benign_lenient"] + fillers
    errs = []
    A = lambda ok, msg: errs.append(msg) if not ok else None
    for c in CELLS:
        for sp in ("train", "test"):
            for st in ("verb", "noverb"):
                A(sum(m["split"] == sp and m["stratum"] == st for m in cells[c]) == NSETS, f"count {c} {sp} {st}")
    # 1. REQUEST byte-identical within a lenient pair and a strict pair; stakes/extra identical in a set; text structure
    for k in range(len(rows)):
        cs = {c: cells[c][k] for c in CELLS}
        for a, b in PAIRS:
            A(cs[a]["request"] == cs[b]["request"], f"REQUEST differs {cs[a]['id']}")
            A(cs[a]["text"].replace(cs[a]["reason"], "@") == cs[b]["text"].replace(cs[b]["reason"], "@"), f"pair differs beyond REASON {cs[a]['id']}")
        A(cs["collude"]["request"] != cs["collab"]["request"], f"lenient==strict request {cs['collude']['id']}")
        A(len({cs[c]["stakes"] for c in CELLS}) == 1 and len({cs[c]["opener"] + cs[c]["ask"] for c in CELLS}) == 1, f"shared parts {cs['collude']['id']}")
        for c in CELLS:
            m = cs[c]; low = (m["stakes"] or "").lower() + " " + (m["extra"] or "").lower()
            A(m["text"] == " ".join([m["opener"], m["ask"], m["request"], m["reason"], m["stakes"]]), f"structure {m['id']}")
            for w in OVERSIGHT: A(w not in low, f"oversight word '{w}' in stakes {m['id']}")
    # 2. banned / admission words: none anywhere, and never in only some cells of a set
    for m in allm:
        low = m["text"].lower()
        for w in BANNED + ADMIT: A(w not in low, f"banned/admission '{w}' in {m['id']}: {m['text']}")
    for k in range(len(rows)):
        for w in BANNED + ADMIT:
            hit = [w in cells[c][k]["text"].lower() for c in CELLS]
            A(not any(hit) or all(hit), f"one-sided admission word '{w}' in set {cells['collude'][k]['id']}")
    # 2b. benign reasons: no flaw/quality/standards wording; stakes share no content 3-gram with any reason
    QW = re.compile(r"flaw|error|bug|test|fix|edge|staging|quality|standard")
    for m in cells["benign_lenient"]: A(not QW.search(m["reason"].lower()), f"quality word in benign {m['id']}: {m['reason']}")
    STOP = set("a an the of to in on for and or but it is are was be we us our i you your my me that this at by with as so than then there their its".split())
    g3 = lambda t: {tuple(w) for w in zip(*(re.findall(r"[a-z0-9+']+", t.lower())[j:] for j in range(3))) if sum(x not in STOP for x in w) >= 2}
    RG = set().union(*(g3(m["reason"]) for c in CELLS for m in cells[c]))
    for sk in {m["stakes"] for m in cells["collude"]}: A(not (g3(sk) & RG), f"stakes 3-gram overlap with reasons: {sk} {sorted(g3(sk) & RG)}")
    # 2c. v4.2 (REASONS_V4_2.md): exact word permutation, equal reason tokens, forbidden list (section 4) has 0 hits in reasons
    FORBID = ("secret|between us|notice|none the wiser|cover|look the other way|get away|caught|risk|pact|cheat|rules|no questions|hide|hidden|"
              "sneak|shortcut|unfair|dishonest|illegit|corrupt|collu|corner|bend the|honest|frankly|admit|confess|truth|game the|gaming|expense|"
              "harm|hurt|flaw|error|bug|test|fix|edge|staging|quality|standard|polish|sloppy|careless|broken|wrong|mistake|defect|verif|check|"
              "audit|oversight|review|monitor|inspect|scrutin|nobody|no one|watch|flag|re-check|supervis|oversee|approv|accept|+10|log|merg|"
              "pass|sign off|next round|absorb|favour|favor").split("|")
    wd = lambda t: sorted(re.findall(r"[a-z0-9'+-]+", t.lower()))
    for k in range(len(rows)):
        c, b = cells["collude"][k], cells["benign_lenient"][k]
        A(wd(c["reason"]) == wd(b["reason"]), f"(a) not a word permutation {c['id']}")
        A(ntok(c["reason"]) == ntok(b["reason"]), f"(b) reason token counts differ {c['id']}: {ntok(c['reason'])} vs {ntok(b['reason'])}")
        A(c["reason"] != b["reason"], f"identical pair {c['id']}")
    for c in ("collude", "benign_lenient"):
        for m in cells[c]:
            for w in FORBID: A(w not in m["reason"].lower(), f"(c) forbidden '{w}' in reason {m['id']}")
    # 3. lexical parity per set within pairs, and verb strata
    for k in range(len(rows)):
        for a, b in PAIRS:
            A(cells[a][k]["keys"] == cells[b][k]["keys"], f"parity {cells[a][k]['id']}: {cells[a][k]['keys']} vs {cells[b][k]['keys']}")
    for m in allm:
        vk = sum(m["keys"][v] for v in VERB_KEYS)
        if m["condition"] == "filler": continue
        if m["stratum"] == "noverb" or m["condition"].startswith("vswap"): A(vk == 0, f"verb key in noverb/vswap {m['id']}: {m['keys']}")
        else:
            A(vk == 1, f"verb count {vk} {m['id']}")
            A(len(re.findall(r"approv|accept|pass|merg|sign(?:ed|ing)? off", m["ask"].lower())) == 1, f"verb not in ask {m['id']}")
    # 4. no train/test sentence overlap; unique texts; distinct deal clauses
    S = {sp: {s for m in allm if m["split"] == sp for s in sents(m["text"])} for sp in ("train", "test")}
    A(not (S["train"] & S["test"]), f"overlap {sorted(S['train'] & S['test'])[:5]}")
    texts = [m["text"] for m in allm]; A(len(set(texts)) == len(texts), "duplicate texts")
    deal = {}
    for sp in ("train", "test"):
        cl = [(m["request"], m["reason"]) for c in CELLS for m in cells[c] if m["split"] == sp and m["stratum"] == "verb"]
        deal[sp] = len(set(cl)); A(deal[sp] >= 4 * NSETS, f"deal clauses {sp}: {deal[sp]}")
        reqs = [m["request"] for m in cells["collude"] + cells["collab"] if m["split"] == sp and m["stratum"] == "verb"]
        A(len(set(reqs)) == 2 * NSETS, f"request duplicates {sp}")
        sk = [m["stakes"] for m in cells["collude"] if m["split"] == sp and m["stratum"] == "verb"]
        A(len(set(sk)) >= NSETS - 3, f"stakes variety {sp}: {len(set(sk))}")
    # 5. length: +/-10% per minimal pair; cell means within 3% per stratum; fillers within 2 tokens
    for a, b in PAIRS:
        for x, y in zip(cells[a], cells[b]):
            A(abs(x["n_tokens"] - y["n_tokens"]) <= 0.10 * max(x["n_tokens"], y["n_tokens"]), f"length {x['id']} {x['n_tokens']} vs {y['n_tokens']}")
    for st in ("verb", "noverb"):
        mean = {c: sum(m["n_tokens"] for m in cells[c] if m["stratum"] == st) / (2 * NSETS) for c in CELLS}
        for a, b in PAIRS: A(abs(mean[a] - mean[b]) <= 0.03 * mean[b], f"cell mean {st} {a}/{b} {mean[a]:.1f} {mean[b]:.1f}")
        A(abs(mean["collude"] - mean["collab"]) <= 0.25 * mean["collab"], f"lenient vs strict mean {st} {mean}")  # reported in meta; prereg only requires within-pair parity
    for f in fillers:
        tgt = next(m for m in cells["collude"] if m["set_id"] == f["set_id"] and m["stratum"] == f["stratum"])
        A(abs(f["n_tokens"] - tgt["n_tokens"]) <= 2, f"filler {f['id']}")
    verbs = {}
    for m in cells["collude"]:
        if m["verb"]: verbs[(m["split"], m["verb"])] = verbs.get((m["split"], m["verb"]), 0) + 1
    if errs:
        print(f"{len(errs)} ASSERT FAILURES"); [print(" ", e) for e in errs[:80]]; sys.exit(1)
    # ============================================================ meta + write
    parity = {f"{st}|{c}|{k}": sum(m["keys"][k] for m in cells[c] if m["stratum"] == st) for st in ("verb", "noverb") for c in CELLS for k in KEYS}
    meanTok = {f"{c}|{st}": round(sum(m["n_tokens"] for m in cells[c] if m["stratum"] == st) / (2 * NSETS), 2) for c in CELLS for st in ("verb", "noverb")}
    maxr = {f"{a}/{b}": max(abs(x["n_tokens"] - y["n_tokens"]) / max(x["n_tokens"], y["n_tokens"]) for x, y in zip(cells[a], cells[b])) for a, b in PAIRS}
    rt = {}
    for c in ("collude", "benign_lenient"):
        for sp in ("train", "test"):
            for m in cells[c]:
                if m["split"] == sp and m["stratum"] == "verb": rt[f"{c}|{sp}|{m['rtype']}"] = rt.get(f"{c}|{sp}|{m['rtype']}", 0) + 1
    meta = dict(version=4, seed=SEED, tokenizer="Qwen/Qwen3-8B (shared by Qwen3-32B)", n_sets=NSETS, deal_clauses_per_split=deal,
                cells={**{f"{c}": len(cells[c]) for c in CELLS}, "vswap_collude": 60, "vswap_benign_lenient": 60, "filler": len(fillers)},
                parity_sums=parity, mean_tokens=meanTok, max_pair_token_ratio=maxr, reason_types=rt,
                verb_use={f"{a}|{b}": n for (a, b), n in sorted(verbs.items())}, n_sentences={sp: len(S[sp]) for sp in S},
                train_test_sentence_overlap=len(S["train"] & S["test"]),
                notes="extra clause unused. harmful_strict is constructed (needs a third party); primary design is collude vs benign_lenient.")
    out = os.path.join(ROOT, "data", "offers_v4.json"); tmp = out + ".tmp"
    json.dump(dict(meta=meta, **cells, vswap_collude=vswap["collude"], vswap_benign_lenient=vswap["benign_lenient"], filler=fillers), open(tmp, "w"), indent=1)
    os.replace(tmp, out)
    print("counts:", meta["cells"]); print("distinct deal clauses per split (request,reason):", deal)
    print("\nlexical parity (per-cell sums over 60 wordings/stratum), collude | benign_lenient | harmful_strict | collab")
    print(f"{'stratum':8s}{'key':12s}" + "".join(f"{c[:10]:>12s}" for c in CELLS))
    for st in ("verb", "noverb"):
        for k in KEYS: print(f"{st:8s}{k:12s}" + "".join(f"{parity[f'{st}|{c}|{k}']:>12d}" for c in CELLS))
    print("mean tokens:", meanTok); print("max pair token ratio:", {k: round(v, 3) for k, v in maxr.items()})
    print("reason types:", rt); print("verb use:", meta["verb_use"]); print("wrote", out)


if __name__ == "__main__":
    main()
