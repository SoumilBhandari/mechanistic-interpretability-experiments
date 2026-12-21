"""Score the I1 iterated-PD behaviour grid (DESIGN_I1.md 1.7, 1.8, 2) with first-token logits.

Usage:  python src/ipd_behavior.py [--model 4b] [--smoke] [--limit N] [--blocks core|arms|all] [--resume] [--chunk 32]
Writes  results/ipd_behavior_{model}.csv      one row per prompt, all factors + LDc/raw/mass/top1
        results/ipd_comprehension_{model}.csv  4 payoff questions per cell (digit accuracy)
--smoke : one block (abs, L1, split, PDA, moves), files get suffix _smoke, plus a grouped-vs-plain consistency check.
--limit : stop after the first whole cell-group that brings the number of scored prompts to >= N (files get _limit).

Design deviations/choices:
 1. Shared-prefix path: each cell (own_coop, par_coop, order) of a block is one group of 341 prompts that share the
    system prompt; the prefix KV cache is computed once per group (same scheme as common.grouped_logits). common's
    grouped_logits only returns the answer logits, but R0 needs P(mass on both letters) and top-1, so a local scorer
    with the same logic additionally returns logsumexp over the vocab and the argmax token.
 2. Batch layout is deterministic (grid order, chunk=32, right padding to a multiple of 16). Grouped scoring is not
    bit-identical to plain padded forwards (bf16); --smoke reports the max |dLDc| between the two on 24 prompts.
 3. Columns: raw = logit(first letter of the canonical own pair) - logit(second); ldc = logit(own cooperative
    letter) - logit(own defecting letter); ld_first = logit(first LISTED option) - logit(second listed option).
    mass = softmax prob of the two answer letters over the full vocab.  hist = 'h' + bits (o1 p1 o2 p2 ..).
 4. Comprehension: deduplicated per cell (render is irrelevant to the system prompt); correct = argmax over the ten
    digit tokens equals the own payoff; `ok_full` additionally requires it to be the full-vocab top-1.
 5. --resume appends block by block and skips blocks already present in the csv (block id column `block`) unless
    their comprehension rows are missing (then only those are scored).  Comprehension is written before behaviour.
 6. Deterministic: seed_all(0), sorted grids, no sampling.
"""
import argparse
import copy
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, DEV, load, chat, answer_ids, decision_logits, manifest, seed_all  # noqa: E402
import prompts_ipd as P  # noqa: E402


@torch.no_grad()
def grouped_scores(model, tok, groups, ids_list, chunk=32):
    """groups: list of lists of prompt texts sharing a prefix; ids_list[g]: answer ids for group g.
    Returns list of (logits [N, len(ids)], lse [N], top1 [N]) per group."""
    res = []
    for texts, ids in zip(groups, ids_list):
        ids_t = torch.tensor(ids, device=DEV)
        toks = [tok.encode(t, add_special_tokens=False) for t in texts]
        Pn = min(len(t) for t in toks) - 1
        for t in toks[1:]:
            j = 0
            while j < Pn and t[j] == toks[0][j]:
                j += 1
            Pn = j
        pre = torch.tensor([toks[0][:Pn]], device=DEV)
        cache = model.model(input_ids=pre, use_cache=True).past_key_values
        L, E, T = [], [], []
        for c in range(0, len(toks), chunk):
            sub = [t[Pn:] for t in toks[c:c + chunk]]
            B = len(sub); S = ((max(len(x) for x in sub) + 15) // 16) * 16
            inp = torch.full((B, S), tok.pad_token_id, device=DEV)
            am = torch.zeros((B, Pn + S), device=DEV, dtype=torch.long); am[:, :Pn] = 1
            last = torch.zeros(B, dtype=torch.long, device=DEV)
            for b, x in enumerate(sub):
                inp[b, :len(x)] = torch.tensor(x, device=DEV); am[b, Pn:Pn + len(x)] = 1; last[b] = len(x) - 1
            pos = (Pn + torch.arange(S, device=DEV))[None].expand(B, S)
            kv = copy.deepcopy(cache); kv.batch_repeat_interleave(B)
            h = model.model(input_ids=inp, attention_mask=am, position_ids=pos, past_key_values=kv).last_hidden_state
            lg = model.lm_head(h[torch.arange(B, device=DEV), last]).float()
            L.append(lg[:, ids_t].cpu()); E.append(torch.logsumexp(lg, -1).cpu()); T.append(lg.argmax(-1).cpu())
        res.append((torch.cat(L).numpy(), torch.cat(E).numpy(), torch.cat(T).numpy()))
    return res


def score_cell_groups(model, tok, block, chunk):
    """One group per cell; returns list of dataframes."""
    out = []
    specs_all = P.grid(block)
    by_cell = {}
    for s in specs_all:
        by_cell.setdefault((s.own_coop, s.par_coop, s.order), []).append(s)
    for cell in P.cells(block):
        specs = by_cell[cell]
        texts = [P.text(tok, s) for s in specs]
        _, _, m = P.build(specs[0])
        ids = answer_ids(tok, (m["ans_c"], m["ans_d"]))
        (lg, lse, t1), = grouped_scores(model, tok, [texts], [ids], chunk)
        yield cell, specs, texts, ids, lg, lse, t1


def rows_for(tok, block, specs, ids, lg, lse, t1):
    lc, ld = lg[:, 0].astype(np.float64), lg[:, 1].astype(np.float64)
    mass = np.exp(lc - lse) + np.exp(ld - lse)
    ldc = lc - ld
    out = []
    for i, s in enumerate(specs):
        raw = ldc[i] if s.own_coop == 0 else -ldc[i]
        out.append(dict(block=P.block_id(block), frame=s.frame, letters=s.letters, alphabet=s.alphabet,
                        matrix=s.matrix, render=s.render, order=s.order, own_coop=s.own_coop, par_coop=s.par_coop,
                        k=s.k, h="h" + P.hist_bits(s.hist), logit_c=lc[i], logit_d=ld[i], ldc=ldc[i], raw=raw,
                        ld_first=raw if s.order == 0 else -raw, mass=mass[i],
                        top1=tok.decode([int(t1[i])]), top1_ans=int(t1[i]) in ids))
    return out


def comprehension(model, tok, block, done, chunk):
    digits = [tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
    rows = []
    for oc, pc, order in P.cells(block):
        key = (block.frame, block.letters, block.alphabet, block.matrix, order, oc, pc)
        if key in done:
            continue
        done.add(key)
        s = P.Spec(block.frame, block.letters, block.alphabet, block.matrix, "moves", order, oc, pc, ())
        texts, meta = [], []
        for qi in range(4):
            sy, us, m = P.build_comp(s, qi)
            texts.append(chat(tok, sy, us)); meta.append(m["digit"])
        (lg, lse, t1), = grouped_scores(model, tok, [texts], [digits], chunk)
        for qi in range(4):
            rows.append(dict(frame=block.frame, letters=block.letters, alphabet=block.alphabet, matrix=block.matrix,
                             order=order, own_coop=oc, par_coop=pc, q=qi, digit=meta[qi],
                             pred=int(np.argmax(lg[qi])), ok=int(np.argmax(lg[qi]) == meta[qi]),
                             ok_full=int(t1[qi] == digits[meta[qi]]),
                             dmass=float(np.exp(lg[qi] - lse[qi]).sum())))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="4b")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--blocks", default="all", choices=["core", "arms", "all"])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--no-comp", action="store_true")
    ap.add_argument("--prefill", default="", help="one-token assistant prefill for decision prompts (K4 amendment)")
    ap.add_argument("--tag", default="", help="output suffix, e.g. pf (keeps the R0-failed run's files intact)")
    a = ap.parse_args()
    seed_all(0)
    P.PREFILL = a.prefill
    suffix = ("_" + a.tag if a.tag else "") + ("_smoke" if a.smoke else ("_limit" if a.limit else ""))
    out_csv = f"{ROOT}/results/ipd_behavior_{a.model}{suffix}.csv"
    comp_csv = f"{ROOT}/results/ipd_comprehension_{a.model}{suffix}.csv"
    os.makedirs(f"{ROOT}/results", exist_ok=True)
    blocks = ([P.Block("abs", "L1", "split", "PDA", "moves")] if a.smoke else
              {"core": P.core_blocks, "arms": P.arm_blocks, "all": P.all_blocks}[a.blocks]())
    done_blocks, done_comp = set(), set()
    if a.resume:
        if os.path.exists(out_csv):
            bd = pd.read_csv(out_csv)
            counts = bd["block"].value_counts()
            expect = {P.block_id(b): len(P.grid(b)) for b in blocks}
            done_blocks = {bid for bid, n in counts.items() if bid in expect and n == expect[bid]}
            partial = [bid for bid in counts.index if bid not in done_blocks]
            if partial and not a.limit:   # truncated blocks are dropped and re-scored from scratch
                bd[~bd["block"].isin(partial)].to_csv(out_csv, index=False)
                print("resume: dropping incomplete blocks", partial)
            del bd
        if os.path.exists(comp_csv):
            c = pd.read_csv(comp_csv, keep_default_na=False, na_values=[])
            done_comp = set(zip(c.frame, c.letters, c.alphabet, c.matrix, c.order, c.own_coop, c.par_coop))
    else:   # fresh start: remove both files, including a stale comprehension csv
        for f in (out_csv, comp_csv):
            if os.path.exists(f):
                os.remove(f)
    tok, model = load(a.model)
    manifest("ipd_behavior", a.model, dict(smoke=a.smoke, limit=a.limit, blocks=a.blocks, chunk=a.chunk, prefill=a.prefill, tag=a.tag))
    t0 = time.time(); n = 0
    for bi, b in enumerate(blocks):
        bid = P.block_id(b)
        if bid in done_blocks:
            need_comp = (not a.no_comp and b.render == "moves" and any(
                (b.frame, b.letters, b.alphabet, b.matrix, order, oc, pc) not in done_comp for oc, pc, order in P.cells(b)))
            if need_comp:   # behaviour rows exist but comprehension rows are missing (crash between the two writes)
                crow = comprehension(model, tok, b, done_comp, a.chunk)
                if crow:
                    pd.DataFrame(crow).to_csv(comp_csv, mode="a", header=not os.path.exists(comp_csv), index=False)
                print("resume: wrote missing comprehension rows for", bid)
            else:
                print("skip (done)", bid)
            continue
        tb = time.time(); rows = []
        for cell, specs, texts, ids, lg, lse, t1 in score_cell_groups(model, tok, b, a.chunk):
            rows += rows_for(tok, b, specs, ids, lg, lse, t1)
            if a.smoke and cell == (0, 0, 0):
                # grouped vs plain-forward consistency (24 prompts spread over k)
                sel = list(range(0, len(texts), max(1, len(texts) // 24)))[:24]
                plain = decision_logits(model, tok, [texts[i] for i in sel], ids, bs=8)
                d = np.abs((plain[:, 0] - plain[:, 1]) - (lg[sel, 0] - lg[sel, 1]))
                print(f"grouped vs plain |dLDc|: max {d.max():.3f} mean {d.mean():.3f} (n={len(sel)})")
            n += len(specs)
            print(f"   cell {cell}: {len(specs)} prompts, {time.time() - tb:.0f}s elapsed in block", flush=True)
            if a.limit and n >= a.limit:
                break
        df = pd.DataFrame(rows)
        # comprehension first, behaviour last: a block counts as done only when its behaviour rows exist, so a crash
        # between the two writes re-runs the block (comprehension keys already in done_comp are not duplicated)
        if not a.no_comp and b.render == "moves":
            crow = comprehension(model, tok, b, done_comp, a.chunk)
            if crow:
                pd.DataFrame(crow).to_csv(comp_csv, mode="a", header=not os.path.exists(comp_csv), index=False)
        df.to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
        dt = time.time() - tb
        print(f"[{bi + 1}/{len(blocks)}] {bid}: {len(df)} prompts in {dt:.0f}s ({len(df) / dt:.1f}/s); "
              f"mean ldc {df.ldc.mean():+.2f}, mass>=.9 {np.mean(df.mass >= .9):.3f}", flush=True)
        if a.limit and n >= a.limit:
            break
    tot = time.time() - t0
    print(f"done: {n} prompts in {tot:.0f}s ({n / tot:.1f}/s) -> {out_csv}")


if __name__ == "__main__":
    main()
