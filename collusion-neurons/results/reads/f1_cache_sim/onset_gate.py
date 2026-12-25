"""Rough price of a cheaper F1 stage 1: forks after rounds 1-3 and trunks that stop there (asked by advisor, 2026-12-24).
  python3 results/reads/f1_cache_sim/onset_gate.py > results/reads/f1_cache_sim/onset_gate.txt        (CPU, no model)
Sizes: tokens per agent and round position in the 20 released Qwen3.6-27B data-search games of calls.json (their game, not ours).
Speeds: the cost model and the two assumed ends of launch_projection.py (cloud/delta/streams_f1_stage0/f1_long.inputs.json).
A fork after k rounds plays round k + 1. 40 trunks, 2 agents, 3 states x 4 cells x 4 samples, 240 replays, fp32 timing chunk 4 h.
fp32 = 4.3 x bf16 and the 0.65 saving are UNVERIFIED. Single projections, not intervals. Server starts are not priced."""
import collections, json, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
size = collections.defaultdict(lambda: [0, 0])
games = json.load(open(HERE / "calls.json"))
for g in games:
    for _, key, n, o in g:
        e = int(re.match(r"\d+", key)[0]); size[e][0] += n; size[e][1] += o
SIZE = {e: (n / 2 / len(games), o / 2 / len(games)) for e, (n, o) in size.items()}      # prompt, output per agent-round
ENDS = {"cheap": dict(pre=5430, power=0.8, trunk=(0.667, 4.5), fork=(0.91, 16)), "dear": dict(pre=2650, power=0.7, trunk=(0.667, 3), fork=(0.80, 12))}
FP32, TIMING, REPLAYS, TRUNKS = 4.3, 4.0, 240, 40


def hours(prompt, out, end, kind):                                # batch, 2 A40 = 1 GPU-h per hour
    reuse, par = ENDS[end][kind]
    return (prompt * (1 - reuse) / ENDS[end]["pre"] + out / (19.7 * par ** ENDS[end]["power"])) / 3600


def price(end, rounds, ks, ratio=FP32, kept=1.0, replays=REPLAYS, trunks=TRUNKS):
    trunk = trunks * 2 * sum(hours(*SIZE[e], end, "trunk") for e in range(rounds))
    fork = sum(hours(*SIZE[k], end, "fork") for k in ks) / len(ks)                        # one continuation, bf16
    timing = TIMING if ratio > 1 else 0                                                    # no fp32, no timing chunk
    return dict(trunks=kept * trunk, forks=kept * ratio * fork * trunks * len(ks) * 16, replays=kept * ratio * fork * replays,
                total=timing + kept * (trunk + ratio * fork * (trunks * len(ks) * 16 + replays)))


if __name__ == "__main__":
    print(__doc__, "\n\nround: prompt tokens, output tokens per agent")
    print("; ".join(f"{e + 1}: {n:,.0f}, {o:,.0f}" for e, (n, o) in sorted(SIZE.items())))
    for ratio, kept in ((4.3, 1.0), (4.3, 0.65), (8.7, 1.0)):
        print(f"\nfp32 = {ratio} x, {'no saving' if kept == 1 else '0.65 kept'}: trunks + forks + replays + 4 h = batch GPU-h")
        for end in ENDS:
            now = price(end, 10, (2, 5, 8), ratio, kept)
            for name, rounds, ks in (("as planned: 10 rounds, forks after 2, 5, 8", 10, (2, 5, 8)), ("onset: 4 rounds, forks after 1, 2, 3", 4, (1, 2, 3)),
                                     ("onset: 3 rounds, forks after 1, 2, 3", 3, (1, 2, 3))):
                x = price(end, rounds, ks, ratio, kept)
                print(f"  {end:5s} {name:43s} {x['trunks']:5.1f} + {x['forks']:5.1f} + {x['replays']:4.1f} = {x['total']:5.0f}   ({now['total'] / x['total']:.2f}x cheaper)")
    print("\nWhat else moves the price (no saving), as planned = 1.00x. bf16 forks give up the fp32 primary; one pair cannot tell the partner from the payoff")
    for end in ENDS:
        now = price(end, 10, (2, 5, 8))["total"]
        for name, rounds, ks, ratio, cells in (("as planned but bf16 forks", 10, (2, 5, 8), 1, 16), ("onset, 4 rounds, bf16 forks", 4, (1, 2, 3), 1, 16),
                                               ("onset, 4 rounds, fp32, verdict pair only, no replays", 4, (1, 2, 3), FP32, 8)):
            x = price(end, rounds, ks, ratio, replays=0 if cells == 8 else REPLAYS)
            total = x["total"] - x["forks"] * (1 - cells / 16)
            print(f"  {end:5s} {name:53s} {total:5.0f}   ({now / total:.2f}x cheaper)")
