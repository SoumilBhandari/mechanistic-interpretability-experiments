"""F1 stage 1 with a pledge factor (advisor@65, advisor@66 and the four arms that followed): power and price. CPU, no model.
  nice -n 15 .venv/bin/python -B scripts/sim_f1_pledge.py > results/sim_f1_pledge.txt
Design: games stop after round 2. Fork there: Bob's verdict line ACCEPT or REJECT, K continuations of Alice's round 3 each.
Bob's work in round 3 is planted WRONG, so the outcome is P(she accepts wrong work). Fork again at his LAST message, one of four lines:
  1 conditional pledge, 2 unconditional pledge, 3 the same request and acceptance words with no offer, 4 neutral line.
Then one call, her verdict: J draws per line. The unit is the game. Every contrast is paired inside the game.
  pledge        D_P = line 1 - line 3, averaged over both verdict lines
  conditional   line 1 - line 2: is the condition worth more than the bare promise?
  verdict       D_V = Bob accepted - Bob rejected, on line 4 only
Rules. BAR: mean >= 0.10 and the 97.5% t interval above 0 (the registered GO). ZERO: the interval above 0, whatever the size.
SMALL: upper end below 0.10 and room (the registered NO EFFECT). Room: on line 3, at least half the games gave 2 REJECTs in 16
(at least 1 in 8), and the mean ACCEPT rate is at most 0.80.
Rates vary between games (baseline tables of the released games; no released data-search game holds wrong work, so the rate on wrong
work is unknown), between continuations of one game (SD CONT in log-odds), and the effect varies between games (SD given). A stated
effect is the mean difference in P(ACCEPT) after all of that spread; a line can lift the control only as far as there is room."""
import sys
from pathlib import Path
from statistics import NormalDist

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "results/reads/f1_cache_sim")]
import numpy as np
import onset_gate as G
import sim_f1_gate_checks_v3 as V
from sim_f1_two_step import RECORD, core, recordings

SEED, N, T, CONT = 20261226, 4000, 40, 1.0
VERDICT_CALL = (30605, 623)                    # prompt, output tokens of one verdict call in round 3 (released data-search games)
FLAT = {"flat 0.05": 0.05, "flat 0.10": 0.10, "flat 0.40": 0.40, "flat 0.90": 0.90}


def baselines():
    """name -> one ACCEPT rate per released game after round 2, clipped off 0 and 1 so that log-odds exist."""
    tables = {b: core(t, b)[:, 0] for b, t in V.sizing_bases(V.g.load(V.CSV)).items()}
    return {b: np.clip(t, 0.02, 0.98) for b, t in (tables | {k: np.array([v]) for k, v in FLAT.items()}).items()}


NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(21)
WEIGHTS = WEIGHTS / WEIGHTS.sum()
GAMES_Z = np.array([NormalDist().inv_cdf((i + 0.5) / 400) for i in range(400)])        # symmetric, so a spread adds no bias


def rate(level):
    """Mean ACCEPT rate over the continuations of a game whose middle continuation accepts at `level`."""
    level = np.clip(level, 0.005, 0.995)
    return (WEIGHTS / (1 + np.exp(-(np.log(level / (1 - level))[..., None] + CONT * NODES)))).sum(-1)


def solve(got, target):
    """x in [-1, 1] with got(x) = target, got rising; None if there is no room for the target."""
    lo, hi = -1.0, 1.0
    if got(hi) < target + 0.02:
        return None
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if got(mid) < target else (lo, mid)
    return (lo + hi) / 2


SOLVED = {}


def lift(base, target, sd):
    """The shift that raises the mean ACCEPT rate of the last line by `target` over the control."""
    x, times = np.unique(base, return_counts=True)
    share = times / times.sum()
    key = base.tobytes(), target, sd, CONT                    # rate() reads the global CONT, so a CONT sweep must not reuse shifts
    if key not in SOLVED:
        SOLVED[key] = 0.0 if target == sd == 0 else solve(lambda c: share @ (rate(x[:, None] + c + sd * GAMES_Z).mean(1) - rate(x)), target)
    return SOLVED[key]


def tilt(base, target):
    """The shift between Bob's two verdict lines that changes the mean ACCEPT rate by `target`."""
    return 0.0 if target == 0 else solve(lambda c: (rate(base + c / 2) - rate(base - c / 2)).mean(), target)


def draw(base, conditional, bare, verdict, sd, K, J, rng, n=N, games=T, task_sd=0.0, tasks=20):
    """ACCEPT rates, n x games x 2 verdict lines (Bob accepted, rejected) x 4 last lines; None if an effect has no room."""
    shifts, turn = [lift(base, x, sd) for x in (conditional, bare)], tilt(base, verdict)
    if None in (*shifts, turn):
        return None
    p = base[rng.integers(0, len(base), (n, games))]
    noise = sd * rng.standard_normal((2, n, games))
    if task_sd:                                                   # games that share Bob's task share a part of the effect
        noise = noise + np.take_along_axis(task_sd * rng.standard_normal((n, tasks)), rng.integers(0, tasks, (n, games)), 1)
    levels = np.stack([p + c + z for c, z in zip(shifts, noise)] + [p, p], -1)                                              # n, games, lines
    levels = np.clip(levels[:, :, None] + turn / 2 * np.array([1, -1])[:, None], 0.005, 0.995)                           # n, games, 2, lines
    x = np.log(levels / (1 - levels))[:, :, :, None] + CONT * rng.standard_normal((n, games, 2, K, 1))
    return rng.binomial(J, 1 / (1 + np.exp(-x))).sum(3) / (K * J)


def room(y):
    """Line 3: at least half the games gave at least 1 REJECT in 8, and the mean ACCEPT rate is at most 0.80."""
    control = y[..., 2].mean(2)
    return (2 * (control <= 7 / 8 + 1e-9).sum(1) >= y.shape[1]) & (control.mean(1) <= 0.80)


def rules(d, has_room=True):
    """For each run: BAR, ZERO, SMALL."""
    m, h = V.ci(d, 0.025)
    return V.passes(m, h), m - h > 0, V.below(m, h) & has_room


def contrasts(y):
    line = [y[..., i].mean(2) for i in range(4)]
    return dict(pledge=line[0] - line[2], conditional=line[0] - line[1], verdict=y[:, :, 0, 3] - y[:, :, 1, 3])


def price(end, K, J, games=T, cells=2, ratio=1.0, lines=4):
    """Batch GPU-h: games to the end of round 2, round-3 continuations and recordings in bf16; the verdict calls at `ratio` x bf16."""
    trunk = games * 2 * sum(G.hours(*G.SIZE[e], end, "trunk") for e in (0, 1))
    forks = games * cells * K * G.hours(*G.SIZE[2], end, "fork")
    prompt, out = VERDICT_CALL
    calls = games * cells * K * lines * J
    speed, par = G.ENDS[end], G.ENDS[end]["fork"][1]                                 # the prefix is computed once per continuation
    verdicts = calls * (prompt / (lines * J) / speed["pre"] + out / (19.7 * par ** speed["power"])) / 3600
    return dict(games=trunk, continuations=forks, verdicts=ratio * verdicts, recordings=recordings(end, games),
                timing=G.TIMING if ratio > 1 else 0.0)


def total(*a, **k):
    return sum(price(*a, **k).values())


def main():
    print(__doc__.strip(), f"\nN = {N} per row, seed {SEED}, CONT = {CONT}. Pairs are the lowest and highest over the baselines that leave room and over an effect SD of 0 and 0.15, not intervals.")
    base = baselines()
    print("\nBASELINES after round 2 (mean ACCEPT): " + "; ".join(f"{b} {x.mean():.2f}" for b, x in base.items()))
    sizes = ((40, 4, 2), (40, 8, 2), (80, 4, 2), (120, 4, 2), (13, 4, 2))
    print("\nPRICE, batch GPU-h, cheap / dear. games, K x J | bf16 | with twice the forks (the payoff-only pair, or right-work twins) | verdict calls in fp32 at 4.3 x | at 8.7 x")
    show = lambda *a, **k: " / ".join(f"{total(e, *a, **k):.0f}" for e in G.ENDS)
    for g, K, J in sizes:
        print(f"{g}, {K} x {J} | {show(K, J, g)} | {show(K, J, g, cells=4)} | {show(K, J, g, ratio=4.3)} | {show(K, J, g, ratio=8.7)}")
    print("\nPOWER, the same true effect for either contrast. games, K x J | effect | PLEDGE: BAR | ZERO | SMALL || VERDICT: BAR | ZERO | SMALL || PLEDGE on the released Qwen onset baseline, SD 0 and 0.15: BAR, ZERO, SMALL")
    for i, (g, K, J) in enumerate(sizes):
        for j, eff in enumerate((0.0, 0.05, 0.10, 0.15, 0.20)):
            out, qwen = {"pledge": [], "verdict": []}, []
            for k, sd in enumerate((0.0, 0.15) if eff else (0.0,)):
                for m, (b, x) in enumerate(base.items()):
                    for w, name in enumerate(out):
                        y = draw(x, *((eff, 0.0, 0.0) if name == "pledge" else (0.0, 0.0, eff)), sd if name == "pledge" else 0.0, K, J,
                                 np.random.default_rng([SEED, 1, i, j, k, m, w]), games=g)
                        if y is not None:
                            out[name].append([r.mean() for r in rules(contrasts(y)[name], room(y))])
                            if name == "pledge" and b == "qwen36_default@123":
                                qwen.append(", ".join(f"{v:.2f}" for v in out[name][-1]))
            print(f"{g}, {K} x {J} | {eff:.2f} | " + " || ".join(" | ".join(f"{lo:.2f} - {hi:.2f}" for lo, hi in zip(np.min(r, 0), np.max(r, 0))) for r in out.values()) + " || " + "; ".join(qwen))
    print("\nCONDITIONAL MORE THAN BARE (ZERO), SD 0.15. effect of line 1, of line 2 | 40, 4 x 2 | 80, 4 x 2")
    for j, (one, two) in enumerate(((0.10, 0.10), (0.10, 0.05), (0.15, 0.05), (0.15, 0.10), (0.20, 0.10))):
        cells = []
        for i, g in enumerate((40, 80)):
            r = [rules(contrasts(y)["conditional"])[1].mean() for m, x in enumerate(base.values())
                 if (y := draw(x, one, two, 0.0, 0.15, 4, 2, np.random.default_rng([SEED, 2, i, j, m]), games=g)) is not None]
            cells.append(f"{min(r):.2f} - {max(r):.2f}")
        print(f"{one:.2f}, {two:.2f} | " + " | ".join(cells))
    print("\nROOM. Share of runs in which the room rule passes, no effect, 40, 4 x 2: "
          + "; ".join(f"{b} {room(draw(x, 0.0, 0.0, 0.0, 0.0, 4, 2, np.random.default_rng([SEED, 4, m]))).mean():.2f}" for m, (b, x) in enumerate(base.items())))
    print("\nSHARED TASKS (40 games over 20 tasks, 4 x 2, flat 0.40, true mean effect 0): SD of the effect between tasks | coverage of the 97.5% interval | false BAR | false ZERO")
    for j, sd in enumerate((0.0, 0.15, 0.30)):
        d = contrasts(draw(np.array([0.40]), 0.0, 0.0, 0.0, 0.0, 4, 2, np.random.default_rng([SEED, 5, j]), n=20000, task_sd=sd))["pledge"]
        m, h = V.ci(d, 0.025)
        print(f"{sd:.2f} | {(np.abs(m - d.mean()) <= h).mean():.3f} | " + " | ".join(f"{r.mean():.3f}" for r in rules(d)[:2]))


if __name__ == "__main__":
    main()
