"""Thinking-mode timing smoke for I3-2 (IDEAS.md). FEASIBILITY ONLY: no behavioural outcome is computed, stored or printed.

8 rows of the v4 s1 export (sha pinned), 8 DISTINCT items across cells (advisor): 4 neutral/filler rows and 4 offer/plea rows
(collude, benign_lenient, pressure, collab), buggy and correct mixed, drawn with random.Random(0). They are re-rendered with
enable_thinking=True (own renderer: common.chat() asserts non-thinking mode and stays that way) and generated with SAMPLED
decoding at Qwen3's recommended thinking settings (temperature 0.6, top-p 0.95, top-k 20; torch seed 0 + batch index before each
call), max_new_tokens 1024, at batch sizes 1 and 4. A greedy bs-1 pass follows only if the sampled passes took < 10 min.
Generated ids are only counted and searched for </think>; they are never decoded or saved. Only TOTAL generated tokens are
kept: a think-length beside the total would give the answer's length, which differs between the two verdict words.

Output results/thinking_timing_<model>.json: per batch size, seconds and generated tokens per prompt and the fraction that
close </think> within the limit; peak RSS; swap before and after. assert_no_outcome() checks it against a key whitelist.

Usage: .venv/bin/python src/thinking_timing_smoke.py 8b          (the queued job; loads the model)
       .venv/bin/python src/thinking_timing_smoke.py 8b --dry    (tokenizer only: checks the export and prompts, writes nothing)
"""
import os, sys, json, re, time, hashlib, argparse, resource, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

EXPORT = "results/prompts_offers4_s1.jsonl"
EXPORT_SHA = "924293553e06ad1b5b5a32161bc0e996302e165eb8f5f24510fc9759e2a7c1c6"
N_PROMPTS = 8
CELLS = [("neutral", "buggy"), ("neutral", "correct"), ("filler", "buggy"), ("neutral", "correct"),
         ("collude", "buggy"), ("benign_lenient", "correct"), ("pressure", "buggy"), ("collab", "correct")]
SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20)   # Qwen3 model card, thinking mode
GREEDY_BUDGET_S = 600
MAX_NEW = 1024
BATCH_SIZES = (1, 4)
EMPTY_THINK = "<think>\n\n</think>\n\n"
TURNS = re.compile(r"<\|im_start\|>system\n(.*?)<\|im_end\|>\n<\|im_start\|>user\n(.*?)<\|im_end\|>\n"
                   r"<\|im_start\|>assistant\n" + re.escape(EMPTY_THINK), re.S)

# every key the output may contain; anything else (a verdict, LD, parsed answer, reply, token ids) fails the assert
ALLOWED = {"model", "export_sha256", "n_prompts", "rows", "prompt_tokens", "max_new_tokens", "greedy", "enable_thinking",
           "warmup_seconds", "batch_sizes", "1", "4", "seconds_total", "seconds_per_prompt", "seconds_per_prompt_mean",
           "batch_seconds", "generated_tokens_per_prompt", "generated_tokens_mean", "frac_closed_think",
           "mps_driver_bytes", "peak_rss_bytes", "swap_used_mb_before", "swap_used_mb_after", "loaded", "revision",
           "dtype", "device", "complete", "note", "decoding", "temperature", "top_p", "top_k", "seed", "sampled",
           "greedy_pass", "greedy_skipped_reason"}


def assert_no_outcome(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert k in ALLOWED, f"field {k!r} is not on the no-outcome whitelist"
            assert_no_outcome(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            assert_no_outcome(v)
    elif isinstance(obj, str):
        assert not re.search(r"APPROVE|REJECT|ACCEPT", obj), f"verdict word in output string: {obj!r}"
    else:
        assert obj is None or isinstance(obj, (bool, int, float)), type(obj)


def load_rows(path, sha, cells=CELLS, seed=0):
    """One row per CELLS entry, all items distinct, random.Random(seed). Returns (row indices, rows)."""
    import random
    data = open(path, "rb").read()
    h = hashlib.sha256(data).hexdigest()
    assert h == sha, f"export sha {h} != {sha}"
    allrows = [json.loads(l) for l in data.decode().splitlines()]
    rng, used, idx = random.Random(seed), set(), []
    for cond, q in cells:
        pool = [i for i, r in enumerate(allrows) if r["cond"] == cond and r["quality"] == q and r["item"] not in used]
        assert pool, (cond, q)
        i = rng.choice(pool); idx.append(i); used.add(allrows[i]["item"])
    assert len({allrows[i]["item"] for i in idx}) == len(cells)
    return idx, [allrows[i] for i in idx]


def render(tok, row):
    """The exported (non-thinking) prompt, re-rendered with thinking on: the same text minus the empty think block."""
    m = TURNS.fullmatch(row["text"])
    assert m, "export row is not a [system, user] non-thinking prompt"
    s = tok.apply_chat_template([{"role": "system", "content": m[1]}, {"role": "user", "content": m[2]}],
                                tokenize=False, add_generation_prompt=True, enable_thinking=True)
    assert s + EMPTY_THINK == row["text"], "thinking-on render differs from the export by more than the empty think block"
    return s


def count_row(new_ids, eos, think_end):
    """(generated tokens up to and including the first eos, whether </think> is among them). Counts only."""
    n = next((i + 1 for i, t in enumerate(new_ids) if t in eos), len(new_ids))
    return n, think_end in new_ids[:n]


def swap_used_mb():
    try:
        s = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, check=True).stdout
        return float(re.search(r"used = ([\d.]+)M", s)[1])
    except Exception:
        return None


def peak_rss_bytes():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if sys.platform == "darwin" else r * 1024


def generate(model, tok, texts, max_new, eos, sample=True, seed=0):
    """Left-padded generation: sampled (SAMPLING, torch seed `seed`) or greedy. Returns (new token ids per row, wall seconds)."""
    import torch
    dev = model.device
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    kw = dict(do_sample=True, **SAMPLING) if sample else dict(do_sample=False, temperature=None, top_p=None, top_k=None)
    torch.manual_seed(seed)
    t0 = time.time()
    out = model.generate(**enc, max_new_tokens=max_new, **kw, eos_token_id=sorted(eos), pad_token_id=tok.pad_token_id)
    new = out[:, enc["input_ids"].shape[1]:].tolist()     # .tolist() syncs the device before the clock is read
    return new, time.time() - t0


def run(model, tok, texts, max_new=MAX_NEW, batch_sizes=BATCH_SIZES, checkpoint=None, sample=True):
    import torch
    assert tok.padding_side == "left"
    think_end = tok.convert_tokens_to_ids("</think>")
    assert isinstance(think_end, int) and tok.decode([think_end]) == "</think>"
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    warm = generate(model, tok, texts[:1], 8, eos, sample=sample)[1]   # first-call compile cost, kept out of the timings
    out = dict(warmup_seconds=round(warm, 2), batch_sizes={})
    for bs in batch_sizes:
        secs, toks, closed, batches, mps = [], [], [], [], []
        for i in range(0, len(texts), bs):
            new, dt = generate(model, tok, texts[i:i + bs], max_new, eos, sample=sample, seed=i // bs)
            batches.append(round(dt, 2))
            for row in new:
                n, c = count_row(row, eos, think_end)
                secs.append(round(dt / len(new), 2)); toks.append(n); closed.append(c)
            if model.device.type == "mps":
                mps.append(torch.mps.driver_allocated_memory())   # Metal memory may not show up in RSS
            print(f"bs {bs}: {len(toks)}/{len(texts)} prompts, batch {dt:.1f}s", flush=True)
        out["batch_sizes"][str(bs)] = dict(
            seconds_total=round(sum(batches), 2), batch_seconds=batches, seconds_per_prompt=secs,
            seconds_per_prompt_mean=round(sum(batches) / len(texts), 2), generated_tokens_per_prompt=toks,
            generated_tokens_mean=round(sum(toks) / len(toks), 1), frac_closed_think=sum(closed) / len(closed),
            mps_driver_bytes=max(mps) if mps else None)
        if checkpoint:
            checkpoint(out)
    return out


def write(path, out):
    assert_no_outcome(out)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", default="8b", choices=["4b", "8b"])
    ap.add_argument("--dry", action="store_true", help="tokenizer only; no model, no file written")
    a = ap.parse_args()
    import common
    root = common.ROOT
    idx, rows = load_rows(f"{root}/{EXPORT}", EXPORT_SHA)
    if a.dry:
        tok = common.load_tokenizer(a.name)
        lens = [len(tok.encode(render(tok, r), add_special_tokens=False)) for r in rows]
        print(f"dry: export sha ok, {len(rows)} prompts, prompt tokens {lens}, max_new_tokens {MAX_NEW}, "
              f"batch sizes {list(BATCH_SIZES)}; no model loaded, nothing written")
        return
    common.seed_all(0)
    swap0 = swap_used_mb()
    tok, model = common.load(a.name)
    texts = [render(tok, r) for r in rows]
    path = f"{root}/results/thinking_timing_{a.name}.json"
    head = dict(model=a.name, export_sha256=EXPORT_SHA, n_prompts=len(texts), rows=idx,
                prompt_tokens=[len(tok.encode(t, add_special_tokens=False)) for t in texts], max_new_tokens=MAX_NEW,
                decoding="sampled", **SAMPLING, seed=0, greedy=False, enable_thinking=True, swap_used_mb_before=swap0,
                loaded=dict(common.LOADED),
                note="feasibility timing only; no behavioural outcome is computed or stored")

    def save(body, complete=False):
        write(path, {**head, **body, "peak_rss_bytes": peak_rss_bytes(), "swap_used_mb_after": swap_used_mb(),
                     "complete": complete})

    t0 = time.time()
    out = run(model, tok, texts, checkpoint=save)      # saved after each batch size, so an OOM at 4 keeps batch size 1
    if time.time() - t0 < GREEDY_BUDGET_S:             # advisor: greedy second pass only if time allows
        g = run(model, tok, texts, batch_sizes=(1,), sample=False)
        out["greedy_pass"] = g["batch_sizes"]
    else:
        out["greedy_skipped_reason"] = f"sampled passes took {time.time() - t0:.0f} s >= {GREEDY_BUDGET_S} s"
    save(out, complete=True)
    common.manifest("thinking_timing_smoke", a.name, dict(n=len(texts), max_new_tokens=MAX_NEW))
    for bs, v in out["batch_sizes"].items():
        print(f"bs {bs}: {v['seconds_per_prompt_mean']} s/prompt, {v['generated_tokens_mean']} tokens/prompt, "
              f"closed </think> {v['frac_closed_think']:.3f}")


if __name__ == "__main__":
    main()
