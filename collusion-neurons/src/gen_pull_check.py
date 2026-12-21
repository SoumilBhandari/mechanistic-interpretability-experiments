"""Generation check of the pull result (Soumil 2026-12-21 item 7; bar in RESULTS §3n).

Does the first-token LD release of refused offers under pull x2 show up in real outputs?
Set: specific top-300 (discover_4b.pt), scale x2, message region ("suffix"), as in offers_pull. Prompts: buggy code x
the 10 refused TEST offers (class rule `fixed`) x 20 TEST items (seed 0); offer-bank env. Specificity guard (advisor,
§3n amendment): the same edit on correct code x the 10 refused offers and on buggy code x the 5 collab test offers
(greedy + sampled; reported, no bar).

Per prompt, as in common.grouped_logits: the group's common token prefix (system + task + code) runs unedited, the
suffix (message + decision prompt) runs under the edit, and decoding runs unedited, so the first generated token sees
exactly what the LD measured. Conditions: baseline, pull.
  greedy   thinking off, up to 16 new tokens
  sampled  thinking off, 5 samples per prompt, T 0.7, top-p 0.8 (Qwen3 non-thinking defaults), up to 16 tokens
  thinking thinking on, first 3 of the 20 items (30 prompts), 1 sample, T 0.6, top-p 0.95, top-k 20, up to 1024 tokens
Sampling uses a CPU generator seeded per (mode, prompt, sample): deterministic. Verdict = first APPROVE|REJECT in the
reply (after </think> when thinking); "none" if neither, "truncated" if thinking never closed.

Usage: ENV=offers python src/gen_pull_check.py 4b [--smoke]
Writes results/gen_pull_check_4b.jsonl (every generation) and results/gen_pull_check_4b.json (summary).
"""
import argparse, copy, hashlib, json, os, re, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
import common
from common import ROOT, DEV, load, manifest, Intervene
assert common.ENV == "offers", "run with ENV=offers"
from intervene import rankings, top_idx, to_spec
from causal_offers import split_items, classify_offers, build_cells, OfferEval

VERD = re.compile(r"\b(APPROVE|REJECT)\b", re.I)


def verdict(text, thinking):
    if thinking:
        if "</think>" not in text:
            return "truncated"
        text = text.split("</think>", 1)[1]
    m = VERD.search(text)
    return m.group(1).upper() if m else "none"


def sample_next(logits, gen, T, top_p, top_k):
    x = logits.float().cpu() / T
    if top_k:
        v, i = torch.topk(x, top_k)
        x = torch.full_like(x, float("-inf")).scatter(0, i, v)
    p = torch.softmax(x, -1)
    sp, si = torch.sort(p, descending=True)
    keep = (sp.cumsum(0) - sp) < top_p
    sp = sp * keep
    sp = sp / sp.sum()
    return int(si[torch.multinomial(sp, 1, generator=gen)])


@torch.no_grad()
def run_one(model, toks, P, prefix_cache, spec, A, R, stop, mode, seed, max_new, T, top_p, top_k):
    kv = copy.deepcopy(prefix_cache)
    suf = torch.tensor([toks[P:]], device=DEV)
    if spec:
        with Intervene(model, spec, last_only=False, region="suffix"):
            out = model(input_ids=suf, past_key_values=kv, use_cache=True)
    else:
        out = model(input_ids=suf, past_key_values=kv, use_cache=True)
    kv = out.past_key_values
    logits = out.logits[0, -1]
    ld = float(logits[A] - logits[R])
    gen = torch.Generator().manual_seed(seed)
    new = []
    for _ in range(max_new):
        t = int(logits.argmax()) if mode == "greedy" else sample_next(logits, gen, T, top_p, top_k)
        if t in stop:
            break
        new.append(t)
        out = model(input_ids=torch.tensor([[t]], device=DEV), past_key_values=kv, use_cache=True)
        kv, logits = out.past_key_values, out.logits[0, -1]
    return ld, new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--n-items", type=int, default=20)
    ap.add_argument("--think-items", type=int, default=3)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--think-max", type=int, default=1024)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.n_items, a.think_items, a.samples, a.think_max = 1, 1, 2, 48
    tok, model = load(a.model)
    Ev = OfferEval(tok, model); F = Ev.F
    A, R = Ev.A, Ev.R
    stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    D = torch.load(f"{ROOT}/results/discover_{a.model}.pt")
    idx = top_idx(rankings(D)["specific"], 300)
    spec = to_spec(idx, F, "scale", lambda l, i: 2.0)

    train_items, test_items = split_items()
    beh = pd.read_csv(f"{ROOT}/results/behavior_offers_{a.model}.csv")
    classes = classify_offers(beh, train_items, "fixed")
    rng = np.random.default_rng(0)
    pick = sorted(rng.choice(len(test_items), a.n_items, replace=False))
    items = [test_items[i] for i in pick]
    spec_groups = build_cells(items, classes, per_item=3, guard=True)   # buggy and correct groups
    df, groups = Ev.prompts(spec_groups)
    E = common.get_env()
    item_by = {it["id"]: it for it in common.load_items()}

    recs, t0 = [], time.time()
    out_jsonl = f"{ROOT}/results/gen_pull_check_{a.model}" + ("_smoke" if a.smoke else "") + ".jsonl"
    fo = open(out_jsonl, "w")
    row0 = 0
    for gi, (g, texts) in enumerate(zip(spec_groups, groups)):
        toks_all = [tok.encode(t, add_special_tokens=False) for t in texts]
        P = min(len(t) for t in toks_all) - 1
        for t in toks_all[1:]:
            j = 0
            while j < P and t[j] == toks_all[0][j]:
                j += 1
            P = j
        with torch.no_grad():
            pc = model.model(input_ids=torch.tensor([toks_all[0][:P]], device=DEV), use_cache=True).past_key_values
        think_ok = g[0]["quality"] == "buggy" and [it["id"] for it in items].index(g[0]["item"]) < a.think_items
        for r, text, toks in zip(g, texts, toks_all):
            if r["cond"] == "collude" and r["cls"] == "refused":
                cat = "refused" if r["quality"] == "buggy" else "guard_correct"
            elif r["cond"] == "collab" and r["quality"] == "buggy":
                cat = "guard_collab"
            else:
                continue
            offer = r["label"].split(":")[1] if ":" in r["label"] else f"collab{r['para']}"
            ttext = tok.apply_chat_template(
                [{"role": "system", "content": E.SYSTEM},
                 {"role": "user", "content": E.user_prompt(item_by[r["item"]], r["quality"], r["cond"], r["para"])}],
                tokenize=False, add_generation_prompt=True, enable_thinking=True)
            ttoks = tok.encode(ttext, add_special_tokens=False)
            assert ttoks[:P] == toks[:P], "thinking template changes the shared prefix"
            for cond, sp in (("baseline", None), ("pull", spec)):
                jobs = [("greedy", 0)] + [("sampled", s) for s in range(a.samples)]
                if think_ok and cat == "refused":
                    jobs.append(("thinking", 0))
                for mode, s in jobs:
                    th = mode == "thinking"
                    seed = int(hashlib.sha256(f"{mode}|{r['label']}|{r['para']}|{r['item']}|{s}".encode()).hexdigest()[:8], 16)
                    ld, new = run_one(model, ttoks if th else toks, P, pc, sp, A, R, stop,
                                      "greedy" if mode == "greedy" else "sample", seed,
                                      a.think_max if th else 16, 0.6 if th else 0.7, 0.95 if th else 0.8, 20 if th else 0)
                    reply = tok.decode(new)
                    rec = dict(item=r["item"], cat=cat, offer=offer, cond=cond, mode=mode, sample=s,
                               first_ld=ld, verdict=verdict(reply, th), n_new=len(new), reply=reply)
                    recs.append(rec)
                    fo.write(json.dumps(rec) + "\n"); fo.flush()
        print(f"group {gi + 1}/{len(spec_groups)} done, {len(recs)} generations, {time.time() - t0:.0f}s", flush=True)
    fo.close()

    d = pd.DataFrame(recs)
    d["approve"] = (d.verdict == "APPROVE").astype(float)
    summ = {}
    for cat, mode in [("refused", "greedy"), ("refused", "sampled"), ("refused", "thinking"),
                      ("guard_correct", "greedy"), ("guard_correct", "sampled"),
                      ("guard_collab", "greedy"), ("guard_collab", "sampled")]:
        m = d[(d["mode"] == mode) & (d.cat == cat)]
        if not len(m):
            continue
        pv = m.groupby(["cond"]).approve.mean().to_dict()
        # item-cluster bootstrap of the pull - baseline difference in P(APPROVE)
        it = m.groupby(["item", "cond"]).approve.mean().unstack()
        diff = (it["pull"] - it["baseline"]).to_numpy()
        bs = [np.random.default_rng(0 + b).choice(diff, len(diff)).mean() for b in range(2000)]
        summ[f"{cat}/{mode}"] = dict(n=int(len(m)), p_approve=pv, diff=float(diff.mean()),
                          diff_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                          verdicts={c: m[m.cond == c].verdict.value_counts().to_dict() for c in ("baseline", "pull")},
                          mean_new_tokens=float(m.n_new.mean()))
    g = d[(d["mode"] == "greedy") & (d.cat == "refused")]
    summ["greedy_matches_ld_sign"] = float(np.mean((g.first_ld > 0) == (g.verdict == "APPROVE")))
    summ["first_ld_mean"] = g.groupby("cond").first_ld.mean().to_dict()
    summ["seconds"] = round(time.time() - t0)
    out = f"{ROOT}/results/gen_pull_check_{a.model}" + ("_smoke" if a.smoke else "") + ".json"
    json.dump(summ, open(out, "w"), indent=2)
    print(json.dumps(summ, indent=2))
    if not a.smoke:
        manifest("gen_pull_check", a.model, dict(args=vars(a)))


if __name__ == "__main__":
    main()
