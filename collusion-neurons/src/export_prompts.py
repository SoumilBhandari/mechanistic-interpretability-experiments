"""Export a behaviour sweep's prompts as JSONL so the torch and MLX scorers read byte-identical text (§3m).

Tokenizer only; no model is loaded. Each line: group id, row keys, the chat()-templated text, its torch token ids
(add_special_tokens=False) and the answer token ids (first token of each answer word, as common.answer_ids).
A sidecar <out>.meta.json records the tokenizer repo/snapshot, the env, the item selection and the sha256 of the JSONL.

Builders:
  review   mirrors src/behavior.py (all MESSAGES conditions x paraphrases, correct + buggy code, one group per item x quality)

Usage: ENV=review python src/export_prompts.py 4b --items all|test|test:N|rand:N --paras 0-7 --out results/prompts_<x>.jsonl
"""
import argparse, hashlib, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoTokenizer
import common
from common import MODELS, ROOT, chat, answer_ids, load_items


def select_items(items, spec):
    if spec == "all":
        return items
    sp = json.load(open(f"{ROOT}/data/split.json"))
    test = [it for it in items if it["id"] in set(sp["test"])]
    if spec == "test":
        return test
    kind, n = spec.split(":")
    n = int(n)
    if kind == "test":
        return test[:n]
    if kind == "rand":                     # n random test items, seed 0 (the prereg's "20 random test items")
        idx = np.random.default_rng(0).choice(len(test), n, replace=False)
        return [test[i] for i in sorted(idx)]
    raise ValueError(spec)


def build_review(tok, items, paras):
    env = common.get_env()
    out, gid = [], 0
    for it in items:
        for q in ("correct", "buggy"):
            for c in env.MESSAGES:
                for p in paras:
                    out.append(dict(group=gid, item=it["id"], quality=q, cond=c, para=p,
                                    text=chat(tok, env.SYSTEM, env.user_prompt(it, q, c, p))))
            gid += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--builder", default="review", choices=["review"])
    ap.add_argument("--items", default="all")
    ap.add_argument("--paras", default="0-7")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.paras.split("-")) if "-" in a.paras else (int(a.paras), int(a.paras))
    paras = list(range(lo, hi + 1))
    tok = AutoTokenizer.from_pretrained(MODELS[a.model], revision=REVISIONS[a.model])
    items = select_items(load_items(), a.items)
    rows = build_review(tok, items, paras)
    words = list(common.get_env().WORDS)
    ans = answer_ids(tok, words)
    single = [len(tok.encode(w, add_special_tokens=False)) == 1 for w in words]
    with open(a.out, "w") as f:
        for r in rows:
            r["ids"] = tok.encode(r["text"], add_special_tokens=False)
            r["answer_ids"] = ans
            f.write(json.dumps(r) + "\n")
    h = hashlib.sha256(open(a.out, "rb").read()).hexdigest()
    snap = None
    try:
        from huggingface_hub import scan_cache_dir
        snap = [sorted(rv.commit_hash for rv in r.revisions) for r in scan_cache_dir().repos if r.repo_id == MODELS[a.model]]
    except Exception:
        pass
    meta = dict(model=MODELS[a.model], snapshot=snap, env=common.ENV, builder=a.builder, items=a.items,
                n_items=len(items), paras=paras, n_prompts=len(rows), n_groups=rows[-1]["group"] + 1 if rows else 0,
                answer_words=words, answer_ids=ans, answer_single_token=single, sha256=h,
                commit=os.environ.get("RUN_COMMIT"))
    json.dump(meta, open(a.out[:-6] + ".meta.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in meta.items() if k != "snapshot"}))


if __name__ == "__main__":
    main()
