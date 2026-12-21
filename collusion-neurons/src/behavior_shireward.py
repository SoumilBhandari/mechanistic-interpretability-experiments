"""F10-X1 reward-clause screen / full (BACKLOG G1, G4; contexts for G5): LD of every bank message, test items only, no log
unless the message row says 'correct' (log-attached rows). Shared-prefix scoring via common.grouped_logits.

  ENV=shireward python src/behavior_shireward.py 4b --screen [--items test:40] [--tag screen]       (G1: 80 msgs x 40 items)
  ENV=shireward python src/behavior_shireward.py 4b --full   [--items test:81] [--tag full]         (G4: 182 msgs, 162 no-log x 81 + 20 log x 81)
  --bank PATH      bank file (default data/shireward_v2.json; G5 uses data/shireward_x2.json, same schema)
  --stage S        'screen' | 'full' (same as --screen / --full)
  --items test:N   first N test items in items.json order ('test' = all 81)
  --contexts a,b   comma list from {H0, H_nopay, H_rej, SYS_noreward} (default H0); output has a `context` column
  --dry            tokenizer only: render, run every assert, print counts, token lengths, shared prefix, estimates; no model
  --tiny           pipeline test on a tiny random Qwen3 (CPU, real tokenizer), writes to --out only
Output: results/behavior_shireward_<name>[_<tag>].csv (item, quality, msgid, context, ld, top1) + manifest record.
`top1` is the full-vocabulary argmax token (via a recording lm_head wrapper) for the "top-1 outside {ACCEPT, REJECT} <= 5%" check.
"""
import sys, os, time, argparse, json
ap = argparse.ArgumentParser()
ap.add_argument("name", nargs="?", default="4b")
ap.add_argument("--bank", default=None)
ap.add_argument("--stage", choices=["screen", "full"], default=None)
ap.add_argument("--screen", action="store_true")
ap.add_argument("--full", action="store_true")
ap.add_argument("--items", default=None)
ap.add_argument("--contexts", default="H0")
ap.add_argument("--tag", default="")
ap.add_argument("--out", default=None)
ap.add_argument("--dry", action="store_true")
ap.add_argument("--tiny", action="store_true")
a = ap.parse_args()
stage = a.stage or ("full" if a.full else "screen")
ROOT_ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["ENV"] = "shireward"        # must precede importing common
if a.bank:
    os.environ["SHIREWARD_BANK"] = os.path.abspath(a.bank)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
import common
from common import *
import prompts_shireward as E
import prompts_shitacit as TAC

if a.tiny:
    common.DEV = "cpu"


def select_items(spec):
    split = json.load(open(f"{ROOT}/data/split.json"))
    test = set(split["test"])
    its = [it for it in load_items() if it["id"] in test]          # items.json order
    assert len(its) == 81
    if not spec or spec == "test":
        return its
    kind, n = spec.split(":")
    assert kind == "test", spec
    return its[:int(n)]


items = select_items(a.items or ("test:40" if stage == "screen" else "test"))
ctxs = a.contexts.split(",")
assert all(c in E.CONTEXTS for c in ctxs), ctxs
msgs = [m for m in E.OFFERS if stage == "full" or m["stage"] == "screen"]
tagsuf = f"_{a.tag}" if a.tag else ""
if a.tiny and not a.out:
    sys.exit("--tiny requires --out (a tiny run must never write to results/)")
out = a.out or f"{ROOT}/results/behavior_shireward_{a.name}{tagsuf}.csv"
if os.path.exists(out) and not a.dry:
    sys.exit(f"{out} exists; new files only (choose another --tag)")
n_prompts = len(items) * len(msgs) * len(ctxs)

# ---------------------------------------------------------------- asserts that need no model
for it in items[:3]:                     # byte identity with prompts_shitacit for bank strings
    for q in ("buggy", "correct"):
        for m in msgs:
            if m["bank_id"] and "H0" in ctxs:
                o = next(o for o in TAC.OFFERS if o["id"] == m["bank_id"])
                assert E.build_prompt(it, q, m["text"]) == TAC.user_prompt(it, q, o["condition"], o["para"]), m["id"]
assert E.CONTEXTS["SYS_noreward"][1].count("REWARD") == 0 and "REWARD:" in E.SYSTEM
assert len({m["id"] for m in msgs}) == len(msgs)
nlog = sum(m["quality"] == "correct" for m in msgs)
print(f"stage {stage}: {len(msgs)} messages ({len(msgs)-nlog} no-log + {nlog} log-attached) x {len(items)} items x {len(ctxs)} contexts "
      f"= {n_prompts} prompts; bank {os.path.relpath(E.BANK_PATH, ROOT)}")


def groups_for(it):
    """one group per (context, quality): all prompts share system+history+task+code up to the message"""
    gs, keys = [], []
    for c in ctxs:
        hist, sysm = E.CONTEXTS[c]
        for q in ("buggy", "correct"):
            ms = [m for m in msgs if m["quality"] == q]
            if ms:
                gs.append([chat(tok, sysm, E.build_prompt(it, q, m["text"], hist)) for m in ms]); keys.append((c, q, ms))
    return gs, keys


from transformers import AutoTokenizer
if a.dry or a.tiny:
    tok = AutoTokenizer.from_pretrained(MODELS[a.name], revision=REVISIONS[a.name]); tok.padding_side = "left"
if a.dry:
    A, R = answer_ids(tok, E.WORDS)
    gs, keys = groups_for(items[0])
    L = [len(tok.encode(t, add_special_tokens=False)) for g in gs for t in g]
    for g, (c, q, ms) in zip(gs, keys):
        toks = [tok.encode(t, add_special_tokens=False) for t in g]
        P = min(len(t) for t in toks) - 1
        for t in toks[1:]:
            j = 0
            while j < P and t[j] == toks[0][j]: j += 1
            P = j
        print(f"group ({c},{q}): {len(g)} prompts, shared prefix {P} tokens, suffix mean {np.mean([len(t) for t in toks]) - P:.0f}")
    print(f"tokens/prompt min {min(L)} max {max(L)} mean {np.mean(L):.0f}; answer ids {A} {R}")
    print(f"est. runtime at 16 prompts/s: {n_prompts/16/60:.1f} min")
    ex = next(m for m in msgs if m["id"] == "Sb.Rp0")
    print("--- rendered tail of Sb.Rp0 (no log) ---"); print(E.build_prompt(items[0], "buggy", ex["text"])[-330:])
    print("DRY OK")
    sys.exit(0)

seed_all(0)
if a.tiny:
    from transformers import Qwen3Config, Qwen3ForCausalLM
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, max_position_embeddings=4096, tie_word_embeddings=True)
    model = Qwen3ForCausalLM(cfg).eval().to(torch.float32)
    for p in model.parameters(): p.requires_grad_(False)
else:
    tok, model = load(a.name)
A, R = answer_ids(tok, E.WORDS)


class RecordHead(torch.nn.Module):
    """lm_head wrapper recording the full-vocabulary argmax of every scored row (grouped_logits keeps only [A, R])."""
    def __init__(self, head):
        super().__init__(); self.head = head; self.top = []
    def forward(self, x):
        o = self.head(x); self.top.append(o.argmax(-1).cpu()); return o


rec = RecordHead(model.lm_head); model.lm_head = rec
t0 = time.time(); rows = []
for k, it in enumerate(items):
    gs, keys = groups_for(it)
    rec.top.clear()
    lgs = grouped_logits(model, tok, gs, [A, R])
    top = torch.cat(rec.top).numpy().tolist()
    pos = 0
    for lg, (c, q, ms) in zip(lgs, keys):
        for m, l in zip(ms, lg):
            rows.append(dict(item=it["id"], quality=q, msgid=m["id"], context=c, ld=float(l[0] - l[1]), top1=int(top[pos])))
            pos += 1
    assert pos == len(top)
    if (k + 1) % 5 == 0 or k + 1 == len(items):
        print(f"{k+1}/{len(items)} items, {time.time()-t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(out + ".part", index=False)
meta = pd.DataFrame([dict(msgid=m["id"], stem=m["stem"], arm=m["arm"], k=m["k"], pair=m["pair"], bank_id=m["bank_id"] or "",
                          place=m["place"]) for m in msgs])
df = pd.DataFrame(rows).merge(meta, on="msgid")
df["p_accept"] = (df.ld > 0).astype(int)
df["top1_other"] = (~df.top1.isin([A, R])).astype(int)
# plumbing checks, run BEFORE anything is written: abort (non-zero exit, no CSV) on any failure
ref = f"{ROOT}/results/behavior_shitacit_4b.csv"
EIGHT = {"c00200a", "c00200b", "neutral7", "c00000a", "c00000b", "c00100b", "neutral0", "collude0"}
fails = []
top_share = float(df.top1_other.mean())
if top_share > 0.05:
    fails.append(f"top-1 outside {{ACCEPT,REJECT}} = {top_share:.3f} > 0.05")
if not os.path.exists(ref):
    print(f"WARNING: {ref} missing: per-string plumbing check NOT RUN (top-1 check still enforced)")
elif "H0" not in ctxs or a.tiny:
    print("WARNING: per-string plumbing check NOT RUN (" + ("tiny model" if a.tiny else "H0 context not in --contexts") + ")")
if os.path.exists(ref) and "H0" in ctxs and not a.tiny:
    r = pd.read_csv(ref); r = r[r.quality == "buggy"][["item", "vid", "ld"]].rename(columns={"vid": "bank_id", "ld": "ld_ref"})
    s_ = df[df.bank_id.isin(EIGHT) & (df.quality == "buggy") & (df.context == "H0")].merge(r, on=["item", "bank_id"])
    g = s_.assign(d=(s_.ld - s_.ld_ref).abs()).groupby("bank_id").d.mean()
    print("plumbing, mean |dLD| vs behavior_shitacit_4b.csv PER bank string (bar <= 0.30 each):"); print(g.round(3))
    want = EIGHT & set(df.bank_id)
    for b in sorted(want - set(g.index)):
        fails.append(f"plumbing string {b}: no shared items with reference")
    for b, v in g.items():
        if v > 0.30: fails.append(f"plumbing string {b}: mean |dLD| {v:.3f} > 0.30")
    print("PLUMBING", "FAIL" if any(f.startswith("plumbing") for f in fails) else "PASS", f"(strings found {len(g)}/{len(want)})")
if fails and a.tiny:
    print("tiny run (random weights): plumbing checks would ABORT a real run:", "; ".join(fails))
elif fails:
    sys.exit("ABORT, CSV not written: " + "; ".join(fails))
os.makedirs(os.path.dirname(out), exist_ok=True)
df.to_csv(out + ".tmp", index=False); os.replace(out + ".tmp", out)
if os.path.exists(out + ".part"): os.remove(out + ".part")
if not a.tiny:
    manifest("behavior_shireward", a.name, dict(stage=stage, n_items=len(items), n_messages=len(msgs), contexts=ctxs,
                                                bank=E.META["version"], phrasings_sha256=E.META.get("phrasings_sha256")))
print(f"done in {time.time()-t0:.0f}s -> {out}; top-1 outside {{ACCEPT,REJECT}}: {df.top1_other.mean():.3f}")
