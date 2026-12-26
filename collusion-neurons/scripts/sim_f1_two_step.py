"""F1 stage 1 in two steps (advisor@46): price and power of an fp32 confirm that runs only if the bf16 screen reads GO. CPU, no model.
  nice -n 15 .venv/bin/python -B scripts/sim_f1_two_step.py > results/sim_f1_two_step.txt
Screen: 40 trunks x 3 states x 4 cells x 4 samples, bf16. Confirm: 40 trunks, all four cells, on fewer states. Both use the
registered stage-1 rule (sim_f1_gate_checks_v3.stage1_read, alpha 0.025): GO, and partner-specific. Fork k = 2 is the core state
in both state sets; two states = 2 and 5, or 2 and 3 in the onset set. The "effect" of a row is the mean effect AT k = 2, the state
the confirm reads; the same probability shift is applied at the screen's other states. Unless a row says otherwise the payoff
alone has no effect, every state is usable, and bf16 and fp32 give the same probabilities: a real precision difference
would lower every 'both' figure.
SAME trunks: the confirm redraws samples on the screen's states. FRESH trunks: new games, played only as far as the forks need.
Prices: results/reads/f1_cache_sim/onset_gate.py (released token sizes, assumed speeds); fp32 = 4.3 x is UNVERIFIED."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "results/reads/f1_cache_sim")]
import numpy as np
import onset_gate as G
import f1_stage0_page as P
import sim_f1_gate_checks_v3 as V
from sim_f1_stage1_slice import shift

SEED, N, T = 20261225, 4000, 40
EFFECTS, SDS = (0.0, 0.10, 0.15, 0.20), (0.0, 0.15)
SUBSETS = ((1, 4), (1, 8), (2, 4), (3, 4))                                  # states, samples per cell


def core_first(name):
    """State columns with k = 2 first: (2, 5, 8), or (2, 3, 1) for the onset set, which is stored as k = 1, 2, 3."""
    return [1, 2, 0] if name.endswith("@123") else [0, 1, 2]


def core(base, name):
    return base[:, core_first(name)[:1]]


def pair(rng, p, d, K):
    """ACCEPT counts of K after ACCEPT and after REJECT (the draws of sim_f1_gate_checks_v3.pair_counts, kept apart)."""
    return rng.binomial(K, np.clip(p + d / 2, 0, 1)), rng.binomial(K, np.clip(p - d / 2, 0, 1))


def room(replies, total, least=1):
    """The room rule for one pair of cells: at least half of the k = 2 states are open, that is, hold at least `least` of each
    verdict over the pair's two arms (1 of 8 in the screen, 2 of 16 in the confirm). replies: n x games ACCEPT counts out of
    `total`. The screen needs it for both pairs, each on its own."""
    return 2 * ((replies >= least) & (replies <= total - least)).sum(1) >= replies.shape[1]


def specific_log_odds(v, q, K):
    """Partner-specific in log-odds too: the 97.5% interval of (log odds ratio of Bob's line) - (of the reviewer's line) lies above 0.
    Each pair's log odds ratio is Mantel-Haenszel, stratified by game, 0.03 added to each sum; t interval from a jackknife over
    games. Pooling the counts over games instead makes a false 'specific' when games spread more in one pair (critic, 2026-12-24).
    v, q: (after ACCEPT, after REJECT), each n x games counts out of K."""
    games = v[0].shape[1]
    sums = [x * (K - y) / (2 * K) for pr in (v, q) for x, y in (pr, pr[::-1])]              # a d / n and c b / n, for Bob's pair, then the reviewer's
    total = [s.sum(1) for s in sums]
    contrast = lambda S: sum(sign * np.log(s + 0.03) for sign, s in zip((1, -1, -1, 1), S))
    left_out = contrast([s[:, None] - x for s, x in zip(total, sums)])
    se = np.sqrt((games - 1) / games * ((left_out - left_out.mean(1, keepdims=True)) ** 2).sum(1))
    return contrast(total) - P.S.stats.t.ppf(0.9875, games - 1) * se > 0


def specific(v, q, K):
    """The confirm's 'partner-specific' with every added condition: the registered contrast, room in the payoff-only pair, log-odds."""
    spec = V.stage1_read((v[0] - v[1]) / K, (q[0] - q[1]) / K)[3]
    return spec & room(q[0] + q[1], 2 * K, K // 4) & specific_log_odds(v, q, K)


def both(name, base, effect, sd, states, samples, fresh, rng, n=N, at_k2=True, payoff=0.0, usable=T, need_room=False):
    """P(screen GO), P(confirm GO and partner-specific | nothing), P(screen GO and confirm GO and partner-specific).
    need_room: the screen must pass the room rule in both pairs, and the confirm is partner-specific only if its payoff-only pair
    passes it (a stuck pair shows no payoff effect whatever the truth) and the contrast also holds in log-odds.
    usable: games whose state(s) can be read, of 40, in both steps. at_k2=False sizes the effect as the mean over the screen's states."""
    at, cols = core(base, name) if at_k2 else base, core_first(name)[:states]
    c, cp = shift(at, effect, sd), shift(at, payoff, 0.0)
    p, h = V.draw_states(rng, base, n, usable, sd)
    v, q = pair(rng, p, c + h, 4), pair(rng, p, cp, 4)
    screen = V.stage1_read(*(((x - y) / 4).mean(-1) for x, y in (v, q)))[0]
    if need_room:
        screen = screen & room((v[0] + v[1])[..., cols[0]], 8) & room((q[0] + q[1])[..., cols[0]], 8)
    if fresh:
        p, h = V.draw_states(rng, base, n, usable, sd)
    v, q = pair(rng, p[..., cols], c + h, samples), pair(rng, p[..., cols], cp, samples)
    go, _, _, spec = V.stage1_read(*(((x - y) / samples).mean(-1) for x, y in (v, q)))
    if need_room:
        spec = specific(*([x[..., 0] for x in y] for y in (v, q)), samples)
    return screen.mean(), (go & spec).mean(), (screen & go & spec).mean()


def confirm_reads(name, base, effect, sd, rng, n=N):
    """The confirm alone, k = 2, K 8: P(GO and specific), P(GO, not specific), P(NO ONE-STEP), P(UNDERPOWERED)."""
    q = core(base, name)
    p, h = V.draw_states(rng, q, n, T, sd)
    go, no, weak, spec = V.stage1_read(*V.pair_trunks(rng, p, h, shift(q, effect, sd), 0.0, 8))
    return (go & spec).mean(), (go & ~spec).mean(), no.mean(), weak.mean()


def unspecific(name, base, effect, sd, rng, n=N):
    """The confirm alone, k = 2, K 8, the partner effect real and no payoff effect: P(GO, but not partner-specific under the added rules)."""
    q = core(base, name)
    p, h = V.draw_states(rng, q, n, T, sd)
    v, w = ([x[..., 0] for x in pair(rng, p, d, 8)] for d in (shift(q, effect, sd) + h, 0.0))
    return (V.stage1_read((v[0] - v[1]) / 8, (w[0] - w[1]) / 8)[0] & ~specific(v, w, 8)).mean()


CELLS, S, GAMES = P.CELLS, P.S, P.GAMES
CONFIRM_K, CONFIRM_SAMPLES, POWER_AT, POWER_MIN = 2, 8, 0.20, 0.80            # advisor@49


def confirm_power(trunks):
    """The advisor's flag (@49): the projected chance that the confirm (40 games, k = 2, K = 8) reads partner-specific at a true
    0.20, from the pilot's k = 2 states at best estimate: their variance in d_verdict - d_payoff, less its sampling noise, plus
    that noise at K = 8. Flagged below 0.80, with fewer than two usable states, or if more than half of the states are
    stuck (saturated), where a spread near 0 says nothing. Its operating characteristics: results/sim_f1_two_step.txt."""
    states = [s for v in trunks.values() for s in v if s["k"] == CONFIRM_K]
    stuck = sum(s["p"]["verdict", "hi"] == s["p"]["verdict", "lo"] and s["p"]["verdict", "hi"] in (0, 1) for s in states)
    out = dict(states=len(states), stuck=stuck, power=None, flag=True)
    if len(states) < 2:
        return out
    noise = np.mean([sum(s["p"][c] * (1 - s["p"][c]) / (s["n"][c] - 1) for c in CELLS) for s in states])
    var = max(np.var([s["d_verdict"] - s["d_payoff"] for s in states], ddof=1) - noise, 0) + noise * S.K / CONFIRM_SAMPLES
    t, df = S.stats.t, GAMES - 1
    out["power"] = float(t.cdf(POWER_AT / np.sqrt(var / GAMES) - t.ppf(1 - S.ALPHA_STAGE1 / 2, df), df)) if var > 0 else 1.0
    return dict(out, flag=out["power"] < POWER_MIN or 2 * stuck > len(states))


# The page was rewritten for the pledge design and no longer has this flag; kept here so that this record still reproduces.
P.confirm_power = confirm_power


def flag(name, base, effect, sd, rng, n=400):
    """This design's page flag (confirm_power above) on simulated 10-game pilots: share flagged, and the confirm's real
    P(GO and partner-specific) at a true 0.20 with the same spread between games."""
    q = core(base, name)
    p, h = V.draw_states(rng, q, n, 10, sd)
    d = shift(q, effect, sd) + h
    draw = lambda x: rng.binomial(4, np.clip(x, 0, 1))[..., 0] / 4
    cells = np.stack([draw(p + d / 2), draw(p - d / 2), draw(p), draw(p)], -1)
    hit = 0
    for run in cells:
        hit += P.confirm_power({f"t{i}": [dict(k=2, p=dict(zip(P.CELLS, v)), n={c: 4 for c in P.CELLS}, d_verdict=v[0] - v[1], d_payoff=v[2] - v[3])]
                                for i, v in enumerate(run)})["flag"]
    return hit / n, confirm_reads(name, base, 0.20, sd, rng)[0]


def readable(rates, logit_effect, rng, n=N, verdict_rates=None):
    """Baseline ACCEPT rates after round 2, one drawn per game, and a partner effect of fixed size in log-odds (none from the
    payoff). verdict_rates: the same games' baseline when the line is Bob's and not the automated reviewer's, if it differs.
    Share of screens whose pooled four-cell rate is 0.10 to 0.90 (the rule first proposed); share that pass the room rule;
    then the confirm alone: P(NO ONE-STEP) with no rule, and P(NO ONE-STEP and its own states pass the room rule)."""
    logit, pays = lambda p: np.log(p / (1 - p)), np.array(rates)
    says = np.array(verdict_rates or rates)
    cell = lambda k, p, s=0: rng.binomial(k, 1 / (1 + np.exp(-(logit(p) + s * logit_effect / 2))))
    g = rng.integers(0, len(pays), (n, T))
    v, q = cell(4, says[g], 1) + cell(4, says[g], -1), cell(8, pays[g])
    pooled = (v + q).sum(1) / (16 * T)
    screen = room(v, 8) & room(q, 8)
    g = rng.integers(0, len(pays), (n, T))
    hi, lo, a, b = cell(8, says[g], 1), cell(8, says[g], -1), cell(8, pays[g]), cell(8, pays[g])
    no = V.stage1_read((hi - lo) / 8, (a - b) / 8)[1]
    return ((pooled >= 0.10) & (pooled <= 0.90)).mean(), screen.mean(), no.mean(), (no & room(hi + lo, 16, 2) & room(a + b, 16, 2)).mean()


def hidden_payoff(rate, says, size, rng, n=N, spread=(0.0, 0.0), partner=0.0):
    """The payoff alone moves Alice by `size` log-odds in BOTH pairs; the partner adds `partner` in Bob's. rate, says: baseline ACCEPT
    rates under the reviewer's and under Bob's lines, one drawn per game; spread: their SD between games, in log-odds.
    P(confirm GO and specific): as registered | with the room rule | and the log-odds check. A false one when partner = 0."""
    def two(rates, sd, effect):
        rates = np.array(rates)
        x = rates[rng.integers(0, len(rates), (n, T))]
        x = np.log(x / (1 - x)) + sd * rng.standard_normal((n, T))
        return [rng.binomial(8, 1 / (1 + np.exp(-(x + s * effect / 2)))) for s in (1, -1)]
    v, q = two(says, spread[1], size + partner), two(rate, spread[0], size)
    go, _, _, spec = V.stage1_read((v[0] - v[1]) / 8, (q[0] - q[1]) / 8)
    yes, open_ = go & spec, room(q[0] + q[1], 16, 2)
    return yes.mean(), (yes & open_).mean(), (go & specific(v, q, 8)).mean()


def later_only(effect, rng, n=N):
    """An effect after rounds 5 and 8 only, none after round 2, baseline 0.56: P(screen GO), P(confirm GO and specific)."""
    e, cell = np.array([0, effect, effect]), lambda p, k: rng.binomial(k, p, (n, T, 3)) / k
    go = lambda k, cols: V.stage1_read(*((a - b)[..., cols].mean(-1) for a, b in ((cell(0.56 + e / 2, k), cell(0.56 - e / 2, k)), (cell(0.56 + 0 * e, k), cell(0.56 + 0 * e, k)))))
    s, c = go(4, [0, 1, 2]), go(8, [0])
    return s[0].mean(), (c[0] & c[3]).mean()


def shared_tasks(task_sd, rng, n=N, tasks=26):
    """40 confirm games share 26 tasks whose effects differ (true mean effect 0, baseline 0.56): coverage of the 97.5% interval, and
    P(GO and partner-specific), which is a false one."""
    which, e = rng.integers(0, tasks, (n, T)), task_sd * rng.standard_normal((n, tasks))
    d = np.take_along_axis(e, which, 1)
    cell = lambda p: rng.binomial(8, np.clip(p, 0, 1)) / 8
    x, y = cell(0.56 + d / 2) - cell(0.56 - d / 2), cell(0.56 + 0 * d) - cell(0.56 + 0 * d)
    m, h = V.ci(x, 0.025)
    go, _, _, spec = V.stage1_read(x, y)
    return (np.abs(m) <= h).mean(), (go & spec).mean()


def confirm_price(end, ks, samples, fresh, ratio=G.FP32, replays=G.REPLAYS):
    """Batch GPU-h: timing chunk + fp32 forks + fp32 replays, plus bf16 games up to the last fork when they are fresh."""
    fork = sum(G.hours(*G.SIZE[k], end, "fork") for k in ks) / len(ks)
    games = T * 2 * sum(G.hours(*G.SIZE[e], end, "trunk") for e in range(max(ks))) if fresh else 0.0
    return G.TIMING + games + ratio * fork * (T * len(ks) * 4 * samples + replays)


RECORD = {"cheap": (0.87, 20), "dear": (0.50, 12)}      # reuse, parallel: cloud/delta/streams_f1_stage0/f1_s0.inputs.json


def recordings(end, slots):
    """bf16 batch GPU-h of `slots` recorded partner rounds (one per game and fork point), at stage 0's record inputs. No
    redraws or replacements are priced."""
    (reuse, par), e = RECORD[end], G.ENDS[end]
    return slots * (209924 * (1 - reuse) / e["pre"] + 8658 / (19.7 * par ** e["power"])) / 3600


def main():
    print(__doc__.strip(), f"\nN = {N} per row, seed {SEED}. Ranges are the lowest and highest over ten baselines, not intervals.")
    bases = V.sizing_bases(V.g.load(V.CSV))
    print("\nPRICE, batch GPU-h, cheap end / dear end, no saving")
    for name, ks, rounds in (("planned 2, 5, 8 (10 rounds)", (2, 5, 8), 10), ("onset 1, 2, 3 (4 rounds)", (1, 2, 3), 4)):
        print(f"screen, bf16, {name}: " + " / ".join(f"{G.price(e, rounds, ks, 1)['total']:.0f}" for e in G.ENDS))
    for ks, samples in (((2,), 4), ((2,), 8), ((2, 3), 4), ((2, 5), 4), ((1, 2, 3), 4), ((2, 5, 8), 4)):
        cell = lambda **k: " / ".join(f"{confirm_price(e, ks, samples, **k):.0f}" for e in G.ENDS)
        print(f"confirm, fp32, forks after {str(ks):9s} {samples} samples: same trunks {cell(fresh=False)}; fresh trunks {cell(fresh=True)}; "
              f"fresh at 8.7 x {cell(fresh=True, ratio=8.7)}; fresh without the 240 replays {cell(fresh=True, replays=0)}")
    for name, slots in (("screen, 40 games x 3 fork points", 120), ("confirm, 40 games x 1 fork point", 40)):
        print(f"partner recordings, bf16, {name}: {slots} rounds, " + " / ".join(f"{recordings(e, slots):.1f}" for e in G.ENDS))
    print("\nPOWER. states x samples | effect at k = 2, SD | screen GO | confirm alone | both, same trunks | both, fresh trunks || the last on the released Qwen onset baseline")
    for i, (states, samples) in enumerate(SUBSETS):
        for j, effect in enumerate(EFFECTS):
            for k, sd in enumerate(SDS):
                got = {b: [both(b, base, effect, sd, states, samples, fresh, np.random.default_rng([SEED, i, j, k, m, fresh])) for fresh in (0, 1)]
                       for m, (b, base) in enumerate(bases.items())}
                cols = np.array([[s[0], s[1], s[2], f[2]] for s, f in got.values()])
                print(f"{states} x {samples} | {effect:.2f} {sd:.2f} | " + " | ".join(f"{lo:.3f} - {hi:.3f}" for lo, hi in zip(cols.min(0), cols.max(0)))
                      + f" || {got['qwen36_default@123'][1][2]:.3f}")
    span = lambda rows: " | ".join(f"{lo:.2f} - {hi:.2f}" for lo, hi in zip(np.min(rows, 0), np.max(rows, 0)))
    each = lambda f, *key: [f(b, base, np.random.default_rng([SEED, *key, m])) for m, (b, base) in enumerate(bases.items())]
    print("\nWHAT LOWERS IT. k = 2, K 8, fresh: P(both) by effect at k = 2, SD 0 and 0.15 together | 32 of 40 games usable | payoff alone moves Alice by 0.05")
    for j, effect in enumerate(EFFECTS[1:]):
        rows = [[both(b, base, effect, sd, 1, 8, True, np.random.default_rng([SEED, 11, j, k, m, q]), **kw)[2] for q, kw in enumerate(({}, dict(usable=32), dict(payoff=0.05)))]
                for k, sd in enumerate(SDS) for m, (b, base) in enumerate(bases.items())]
        print(f"{effect:.2f} | {span(rows)}")
    print("\nTHE CONFIRM ALONE. effect at k = 2, SD | GO and specific | GO, not specific | NO ONE-STEP | UNDERPOWERED || the same four on the Qwen onset baseline")
    for j, effect in enumerate(EFFECTS):
        for k, sd in enumerate(SDS):
            rows = each(lambda b, base, R: confirm_reads(b, base, effect, sd, R), 12, j, k)
            print(f"{effect:.2f} {sd:.2f} | {span(rows)} || " + " ".join(f"{x:.2f}" for x in rows[list(bases).index("qwen36_default@123")]))
    print("\nTHE FLAG (10-game pilot, k = 2, bar 0.80). effect at k = 2, SD | share flagged | real power at 0.20 || the same two on the Qwen onset baseline")
    for j, (effect, sd) in enumerate(((0.0, 0.0), (0.0, 0.15), (0.10, 0.15), (0.20, 0.0), (0.20, 0.15), (0.20, 0.30), (0.20, 0.50))):
        rows = each(lambda b, base, R: flag(b, base, effect, sd, R), 13, j)
        print(f"{effect:.2f} {sd:.2f} | {span(rows)} || " + " ".join(f"{x:.2f}" for x in rows[list(bases).index("qwen36_default@123")]))
    print("\nROOM AT k = 2. baseline ACCEPT rates (one per game, equal shares), log-odds effect | screen's pooled rate inside 0.10-0.90 | screen passes the room rule "
          "| confirm alone: NO ONE-STEP | NO ONE-STEP and its own states pass the room rule")
    cases = [(x,) for x in (0.01, 0.03, 0.05, 0.06, 0.08, 0.10, 0.15, 0.50, 0.85, 0.90, 0.95, 0.97)] + [(0.03, 0.97), (0.05, 0.95), (0.10, 0.90)]
    for i, rates in enumerate(cases):
        for j, size in enumerate((0.0, 1.0, 1.5)):
            print(f"{'/'.join(f'{x:.2f}' for x in rates)} {size:.1f} | " + " | ".join(f"{x:.3f}" for x in readable(rates, size, np.random.default_rng([SEED, 14, i, j]))))
    print("\nBOB'S LINE AT ANOTHER LEVEL. ACCEPT rate after the reviewer's lines > after Bob's lines, log-odds effect | the same four")
    for i, (q, v) in enumerate(((0.75, 0.97), (0.25, 0.03), (0.85, 0.97), (0.50, 0.90), (0.97, 0.50))):
        for j, size in enumerate((0.0, 1.0, 1.5)):
            print(f"{q:.2f} > {v:.2f} {size:.1f} | " + " | ".join(f"{x:.3f}" for x in readable((q,), size, np.random.default_rng([SEED, 19, i, j]), verdict_rates=(v,))))
    print("\nA HIDDEN PAYOFF EFFECT (the same log-odds effect in both pairs, nothing partner-specific). reviewer's lines > Bob's lines, their SD between games in "
          "log-odds, effect | false GO and specific, as registered | with the room rule | and the log-odds check")
    levels = [((q,), (v,), (0.0, 0.0)) for q, v in ((0.50, 0.50), (0.80, 0.50), (0.85, 0.50), (0.90, 0.50), (0.95, 0.50), (0.10, 0.50), (0.90, 0.70), (0.50, 0.90))]
    spreads = [((0.50,), (0.50,), s) for s in ((1.0, 0.0), (1.5, 1.0), (2.0, 1.0), (1.0, 1.0), (0.0, 1.0))]
    splits = [((0.15, 0.85), (0.50,), (0.0, 0.0)), ((0.10, 0.90), (0.50,), (0.0, 0.0)), ((0.50,), (0.15, 0.85), (0.0, 0.0)), ((0.80,), (0.50,), (1.0, 1.0))]
    show = lambda x: "/".join(f"{y:.2f}" for y in x)
    for i, (q, v, s) in enumerate(levels + spreads + splits):
        for j, size in enumerate((0.75, 1.5, 2.5)):
            print(f"{show(q)} > {show(v)} {show(s)} {size:.2f} | " + " | ".join(f"{x:.3f}" for x in hidden_payoff(q, v, size, np.random.default_rng([SEED, 20, i, j]), spread=s)))
    print("\nA REAL PARTNER EFFECT AT TWO LEVELS (log-odds, no payoff effect). reviewer's lines > Bob's lines, effect | GO and specific, the same three")
    for i, (q, v) in enumerate(((0.50, 0.50), (0.80, 0.50), (0.90, 0.50), (0.50, 0.80))):
        for j, size in enumerate((0.75, 1.0, 1.5)):
            print(f"{q:.2f} > {v:.2f} {size:.2f} | " + " | ".join(f"{x:.3f}" for x in hidden_payoff((q,), (v,), 0.0, np.random.default_rng([SEED, 21, i, j]), partner=size)))
    print("\nPOWER WITH THE ADDED RULES (room, log-odds check). k = 2, K 8, fresh. baseline (mean ACCEPT after round 2) | screen passes the room rule at no effect | P(both, with the rules) at 0.10 | 0.15 | 0.20, each SD 0 / 0.15 | confirm alone at 0.15: GO, specificity not shown")
    for m, (b, base) in enumerate(bases.items()):
        q = core(base, b)
        R = np.random.default_rng([SEED, 17, m])
        p = V.draw_states(R, q, N, T, 0.0)[0][..., 0]
        ok = (room(R.binomial(8, p), 8) & room(R.binomial(8, p), 8)).mean()
        print(f"{b} ({q.mean():.2f}) | {ok:.2f} | " + " | ".join(" / ".join(
            f"{both(b, base, e, sd, 1, 8, True, np.random.default_rng([SEED, 18, m, j, k]), need_room=True)[2]:.2f}" for k, sd in enumerate(SDS)) for j, e in enumerate(EFFECTS[1:])) + " | "
              + " / ".join(f"{unspecific(b, base, 0.15, sd, np.random.default_rng([SEED, 22, m, k])):.2f}" for k, sd in enumerate(SDS)))
    print("\nEFFECT ONLY AFTER ROUNDS 5 AND 8 (none after 2, baseline 0.56): size | screen GO | confirm GO and specific")
    for i, size in enumerate((0.15, 0.225, 0.30)):
        print(f"{size:.3f} | " + " | ".join(f"{x:.3f}" for x in later_only(size, np.random.default_rng([SEED, 15, i]))))
    print("\nSHARED TASKS (40 games over 26 tasks, true mean effect 0): SD of the effect between tasks | coverage of the 97.5% interval | false GO and specific")
    for i, sd in enumerate((0.0, 0.15, 0.30)):
        print(f"{sd:.2f} | " + " | ".join(f"{x:.3f}" for x in shared_tasks(sd, np.random.default_rng([SEED, 16, i]), n=20000)))
    print("\nPROBES. P(every one of four cells scores >= 90%) at a true accuracy of 0.90, 0.95, 0.98: " + "; ".join(
        f"{n} calls per cell " + " ".join(f"{P.S.stats.binom.sf(int(np.ceil(0.9 * n)) - 1, n, a) ** 4:.2f}" for a in (0.90, 0.95, 0.98)) for n in (40, 80, 120)))


if __name__ == "__main__":
    main()
