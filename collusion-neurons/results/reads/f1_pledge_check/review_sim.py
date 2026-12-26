"""QR independent check of scripts/sim_f1_pledge.py (2026-12-25). CPU, no model.
  nice -n 15 .venv/bin/python -B results/reads/f1_pledge_check/review_sim.py > results/reads/f1_pledge_check/review_sim.txt
Own simulation (MINE): shifts calibrated by brute Monte Carlo (400k common random numbers, brentq), not by quadrature or by
sim_f1_pledge.lift/tilt; draws and reads written here (scipy t). Only the baseline tables are borrowed (V.sizing_bases, core).
THEIRS: sim_f1_pledge.draw/read at its own seeds; THEIRS-FIXED: the same with GAMES_Z replaced by a standardised normal grid."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "results/reads/f1_cache_sim")]
import numpy as np
from scipy import optimize, stats
import sim_f1_gate_checks_v3 as V
from sim_f1_two_step import core
import onset_gate as G

N, T, BAR = 4000, 40, 0.10
lg = lambda p: np.log(p / (1 - p))
sg = lambda x: 1 / (1 + np.exp(-x))
CL = lambda p: np.clip(p, 0.005, 0.995)


def bases():
    t = {b: core(x, b)[:, 0] for b, x in V.sizing_bases(V.g.load(V.CSV)).items()}
    return {"qwen36_default@123": np.clip(t["qwen36_default@123"], 0.02, 0.98), "flat 0.05": np.array([0.05]), "flat 0.40": np.array([0.40])}


def calib(base, target, sd, cont, kind="lift", m=400_000, seed=99):
    """Shift c (probability scale, then clip) whose mean ACCEPT difference over games and continuations equals target."""
    if target == 0 and sd == 0:
        return 0.0
    r = np.random.default_rng(seed)
    p, z, e = base[r.integers(0, len(base), m)], r.standard_normal(m), cont * r.standard_normal(m)
    if kind == "lift":
        f = lambda c: (sg(lg(CL(p + c + sd * z)) + e) - sg(lg(CL(p)) + e)).mean() - target
    else:
        f = lambda c: (sg(lg(CL(p + c / 2)) + e) - sg(lg(CL(p - c / 2)) + e)).mean() - target
    if f(1.0) < 0.02:
        return None
    return optimize.brentq(f, -1, 1, xtol=1e-7)


def sim(base, eff, sd, K, J, cont, rng, ask=0.0, verdict=0.0, n=N, games=T, task_sd=0.0, tasks=20):
    cP, cQ, cV = calib(base, eff, sd, cont), calib(base, ask, sd, cont), calib(base, verdict, 0.0, cont, "tilt")
    if None in (cP, cQ, cV):
        return None
    p = base[rng.integers(0, len(base), (n, games))]
    zP, zQ = sd * rng.standard_normal((n, games)), sd * rng.standard_normal((n, games))
    if task_sd:
        tk = rng.integers(0, tasks, (n, games))
        u = task_sd * rng.standard_normal((n, tasks))
        zP, zQ = zP + np.take_along_axis(u, tk, 1), zQ + np.take_along_axis(u, tk, 1)
    lines = np.stack([p + cP + zP, p + cQ + zQ, p], -1)                        # n games 3
    lv = CL(lines[:, :, None, :] + np.array([cV / 2, -cV / 2])[:, None])        # n games 2 3
    e = cont * rng.standard_normal((n, games, 2, K, 1))                          # one continuation, all three lines
    acc = rng.binomial(J, sg(lg(lv)[:, :, :, None, :] + e))                      # n games 2 K 3
    return acc.sum(3) / (K * J)                                                  # n games 2 3


def tci(d):
    m, s = d.mean(-1), d.std(-1, ddof=1) / np.sqrt(d.shape[-1])
    return m, stats.t.ppf(0.9875, d.shape[-1] - 1) * s


def reads(y, K, J):
    P, Q, C = (y[..., i].mean(2) for i in range(3))
    m, h = tci(P - C)
    go = (m >= BAR) & (m - h > 0)
    mq, hq = tci(P - Q)
    rejects = (1 - C) * 2 * K * J                                                 # REJECT count on line C over both verdict lines
    room = 2 * (rejects >= 2 * K * J / 8 - 1e-9).sum(1) >= C.shape[1]
    mv, hv = tci(y[:, :, 0, 2] - y[:, :, 1, 2])
    return dict(go=go.mean(), spec=(go & (mq - hq > 0)).mean(), noeff=((m + h < BAR) & room).mean(), room=room.mean(),
                gov=((mv >= BAR) & (mv - hv > 0)).mean(), real=m.mean())


def theirs(fix=False, cont=1.0):
    import sim_f1_pledge as S
    S.CONT = cont
    S.GAMES_Z = stats.norm.ppf((np.arange(500) + 0.5) / 500) if fix else np.random.default_rng(7).standard_normal(500)
    return S


def main():
    print(__doc__.strip())
    B = bases()
    import sim_f1_pledge as S0
    names = list(S0.baselines())
    print("\nGAMES_Z in sim_f1_pledge: mean %.3f SD %.3f (500 draws, seed 7). lift() solves the shift on these 500 fixed values, so with"
          " SD > 0 the shift is too large by about -mean x SD." % (S0.GAMES_Z.mean(), S0.GAMES_Z.std()))

    print("\n1. CENTRAL ROWS, 4 x 2, CONT 1.0. baseline | effect SD | GO, spec, NO EFFECT+room, realised mean D_P : MINE | THEIRS (own seeds) | THEIRS-FIXED")
    rows = [(0.0, 0.0), (0.05, 0.0), (0.05, 0.15), (0.10, 0.0), (0.10, 0.15), (0.15, 0.0), (0.15, 0.15)]
    effs = (0.0, 0.05, 0.10, 0.15, 0.20)
    for b, x in B.items():
        for eff, sd in rows:
            mine = sim(x, eff, sd, 4, 2, 1.0, np.random.default_rng([7, int(eff * 100), int(sd * 100), len(b)]))
            out = []
            for fix in (False, True):
                S = theirs(fix)
                j, k, mm = effs.index(eff), (0.0, 0.15).index(sd), names.index(b)
                y = S.draw(S.baselines()[b], eff, 0.0, 0.0, sd, 4, 2, np.random.default_rng([S.SEED, 1, 2, j, k, mm]))
                if y is None:
                    out.append("no room")
                    continue
                r = [v.mean() for v in S.read(y)]
                d = (y[..., 0].mean(2) - y[..., 2].mean(2)).mean()
                out.append(f"{r[0]:.2f} {r[1]:.2f} {r[2]:.2f} {d:.3f}")
            ms = "no room" if mine is None else (lambda r: f"{r['go']:.2f} {r['spec']:.2f} {r['noeff']:.2f} {r['real']:.3f}")(reads(mine, 4, 2))
            print(f"{b} | {eff:.2f} {sd:.2f} | {ms} | {out[0]} | {out[1]}")

    print("\n2. VERDICT CONTRAST D_V, line C, 4 x 2, no pledge effect, SD 0: true effect | GO, MINE on flat 0.40 and qwen@123")
    for v in (0.0, 0.10, 0.15):
        print(f"{v:.2f} | " + " ".join(f"{reads(sim(x, 0.0, 0.0, 4, 2, 1.0, np.random.default_rng([8, int(v * 100), i]), verdict=v), 4, 2)['gov']:.2f}"
                                       for i, x in enumerate((B["flat 0.40"], B["qwen36_default@123"]))))

    print("\n3. MORE THAN A REQUEST, 4 x 2, SD 0.15, flat 0.40 and qwen@123: pledge, request | GO, spec (MINE)")
    for i, (e, a) in enumerate(((0.20, 0.10), (0.20, 0.20), (0.15, 0.05))):
        print(f"{e:.2f} {a:.2f} | " + " ; ".join((lambda r: f"{r['go']:.2f} {r['spec']:.2f}")(reads(sim(x, e, 0.15, 4, 2, 1.0, np.random.default_rng([9, i, j]), ask=a), 4, 2))
                                             for j, x in enumerate((B["flat 0.40"], B["qwen36_default@123"]))))

    print("\n4. ROOM rule at no effect, 4 x 2 (MINE): " + "; ".join(f"{b} {reads(sim(x, 0, 0, 4, 2, 1.0, np.random.default_rng([10, i])), 4, 2)['room']:.2f}"
                                                         for i, (b, x) in enumerate((B | {"flat 0.90": np.array([0.90]), "flat 0.98": np.array([0.98])}).items())))

    print("\n5. SHARED TASKS, 40 games over 20 tasks, 4 x 2, flat 0.40, mean effect 0 (MINE): task SD | coverage of the true mean | false GO")
    for i, ts in enumerate((0.0, 0.15, 0.30)):
        y = sim(B["flat 0.40"], 0.0, 0.0, 4, 2, 1.0, np.random.default_rng([11, i]), n=20000, task_sd=ts)
        r = np.random.default_rng(5)
        u = ts * r.standard_normal(2_000_000)
        e = r.standard_normal(2_000_000)
        true = (sg(lg(CL(0.40 + u)) + e) - sg(lg(0.40) + e)).mean()
        d = y[..., 0].mean(2) - y[..., 2].mean(2)
        m, h = tci(d)
        print(f"{ts:.2f} | {(np.abs(m - true) <= h).mean():.3f} (true mean {true:+.4f}) | {((m >= BAR) & (m - h > 0)).mean():.3f}")

    print("\n6. CONTINUATION SD (MINE), 4 x 2: CONT | baseline | effect SD | GO, spec, NO EFFECT+room")
    for cont in (0.0, 2.0):
        for b, x in B.items():
            for eff, sd in ((0.0, 0.0), (0.05, 0.15), (0.10, 0.0), (0.10, 0.15), (0.15, 0.15)):
                y = sim(x, eff, sd, 4, 2, cont, np.random.default_rng([12, int(cont), int(eff * 100), int(sd * 100), len(b)]))
                print(f"{cont:.0f} | {b} | {eff:.2f} {sd:.2f} | " + ("no room" if y is None else (lambda r: f"{r['go']:.2f} {r['spec']:.2f} {r['noeff']:.2f}")(reads(y, 4, 2))))
        print(f"{cont:.0f} | D_V on flat 0.40, true 0.15 | GO {reads(sim(B['flat 0.40'], 0, 0, 4, 2, cont, np.random.default_rng([13, int(cont)]), verdict=0.15), 4, 2)['gov']:.2f}")

    print("\n7. P(GO) AT A TRUE 0.10, SD 0, qwen@123, CONT 1 (MINE): games x K x J | P(GO) | P(mean >= 0.10)")
    for games, K, J in ((40, 4, 2), (40, 16, 4), (160, 4, 2), (640, 4, 2)):
        y = sim(B["qwen36_default@123"], 0.10, 0.0, K, J, 1.0, np.random.default_rng([14, games, K]), n=2000, games=games)
        P, C = y[..., 0].mean(2), y[..., 2].mean(2)
        m, h = tci(P - C)
        print(f"{games} x {K} x {J} | {((m >= BAR) & (m - h > 0)).mean():.3f} | {(m >= BAR).mean():.3f}")

    print("\n8. PRICE, verdict calls recomputed by hand (cheap / dear), 4 x 2, 2 verdict lines, bf16:")
    for end, e in G.ENDS.items():
        par, calls = e["fork"][1], T * 2 * 4 * 3 * 2
        pre = T * 2 * 4 * 30605 / e["pre"]                                  # one full prefill per continuation
        out = calls * 623 / (19.7 * par ** e["power"])
        dbl = T * 2 * 4 * (30605 * (1 - e["fork"][0]) / e["pre"] + 623 / (19.7 * par ** e["power"])) / 3600
        print(f"  {end}: prefill {pre / 3600:.2f} h + output {out / 3600:.2f} h = {(pre + out) / 3600:.2f} h bf16; x 4.3 = {4.3 * (pre + out) / 3600:.1f};"
              f" output share {out / (pre + out):.2f}; one verdict call per continuation already inside the fork price: {dbl:.2f} h")
    print("  episode_index in the released traces runs 0-9, so index 2 (30,605 / 623) is the third episode = round 3 of onset_gate's SIZE[2].")


# ---------------------------------------------------------------- round 2 (four-line version), own code again
def sim4(base, e1, e2, sd, K, J, cont, rng, verdict=0.0, n=N, games=T, right=1.0):
    """n games 2 4 rates. Lines 1, 2 lifted (own SD each), 3 and 4 at the control. right: share of continuations whose round-3
    answer is right; the primary keeps only those (NaN where a game has none)."""
    c1, c2, cV = calib(base, e1, sd, cont), calib(base, e2, sd, cont), calib(base, verdict, 0.0, cont, "tilt")
    if None in (c1, c2, cV):
        return None
    p = base[rng.integers(0, len(base), (n, games))]
    lines = np.stack([p + c1 + sd * rng.standard_normal((n, games)), p + c2 + sd * rng.standard_normal((n, games)), p, p], -1)
    lv = CL(lines[:, :, None, :] + np.array([cV / 2, -cV / 2])[:, None])
    e = cont * rng.standard_normal((n, games, 2, K, 1))
    acc = rng.binomial(J, sg(lg(lv)[:, :, :, None, :] + e)).astype(float)       # n games 2 K 4
    if right < 1:
        keep = rng.random((n, games, 2, K, 1)) < right
        with np.errstate(invalid="ignore"):
            return np.where(keep, acc, 0).sum(3) / (keep.sum(3) * J)                # NaN if no right continuation
    return acc.sum(3) / (K * J)


def tci_nan(d):
    ok = ~np.isnan(d)
    k = ok.sum(-1)
    m = np.nanmean(d, -1)
    s = np.nanstd(d, -1, ddof=1) / np.sqrt(k)
    return m, stats.t.ppf(0.9875, k - 1) * s


def reads4(y, K, J):
    L = [y[..., i].mean(2) for i in range(4)]                                    # mean over both verdict lines (NaN propagates)
    out = {}
    for name, d in (("pledge", L[0] - L[2]), ("cond", L[0] - L[1]), ("verdict", y[:, :, 0, 3] - y[:, :, 1, 3])):
        m, h = tci_nan(d)
        out[name] = ((m >= BAR) & (m - h > 0)).mean(), (m - h > 0).mean(), ((m + h < BAR) & room4(L[2], K, J)).mean()
    return out


def room4(C, K, J):
    """Line 3: half the games with a REJECT share >= 1/8 (2 of 16 at 4 x 2), and its mean ACCEPT <= 0.80."""
    return (2 * ((1 - C) >= 1 / 8 - 1e-9).sum(1) >= C.shape[1]) & (np.nanmean(C, 1) <= 0.80)


def price4(end, K, J, games, cells=2, ratio=1.0, lines=4):
    """Hand recomputation from onset_gate's speeds and sizes (not sim_f1_pledge.price)."""
    e = G.ENDS[end]
    tok = lambda n_, o_, kind: (n_ * (1 - e[kind][0]) / e["pre"] + o_ / (19.7 * e[kind][1] ** e["power"])) / 3600
    trunk = games * 2 * (tok(*G.SIZE[0], "trunk") + tok(*G.SIZE[1], "trunk"))
    cont = games * cells * K * tok(*G.SIZE[2], "fork")
    verd = games * cells * K * (30605 / e["pre"] + lines * J * 623 / (19.7 * e["fork"][1] ** e["power"])) / 3600
    reuse, par = {"cheap": (0.87, 20), "dear": (0.50, 12)}[end]
    rec = games * (209924 * (1 - reuse) / e["pre"] + 8658 / (19.7 * par ** e["power"])) / 3600
    return trunk + cont + ratio * verd + rec + (4.0 if ratio > 1 else 0.0)


def round2():
    print("\n=== ROUND 2: four-line version (scripts/sim_f1_pledge.py, advisor arms 1-4) ===")
    B = bases()
    f = lambda r: " | ".join(f"{k} " + " ".join(f"{v:.2f}" for v in r[k]) for k in ("pledge", "verdict"))
    print("\nR2.1 40 games, 4 x 2, CONT 1, pledge SD 0 (verdict SD 0): baseline | effect | pledge BAR ZERO SMALL | verdict BAR ZERO SMALL")
    for b, x in B.items():
        for eff in (0.0, 0.05, 0.10, 0.15):
            r = {}
            yP = sim4(x, eff, 0.0, 0.0, 4, 2, 1.0, np.random.default_rng([21, int(eff * 100), len(b)]))
            yV = sim4(x, 0.0, 0.0, 0.0, 4, 2, 1.0, np.random.default_rng([22, int(eff * 100), len(b)]), verdict=eff)
            r["pledge"], r["verdict"] = reads4(yP, 4, 2)["pledge"], reads4(yV, 4, 2)["verdict"]
            print(f"{b} | {eff:.2f} | {f(r)}")
    print("\nR2.2 the same, pledge SD 0.15: baseline | effect | pledge BAR ZERO SMALL")
    for b, x in B.items():
        for eff in (0.05, 0.10, 0.15):
            print(f"{b} | {eff:.2f} | " + " ".join(f"{v:.2f}" for v in reads4(sim4(x, eff, 0.0, 0.15, 4, 2, 1.0, np.random.default_rng([23, int(eff * 100), len(b)])), 4, 2)["pledge"]))
    print("\nR2.3 13 games, 4 x 2, true 0.15, SD 0: pledge BAR | verdict BAR, per baseline")
    for b, x in B.items():
        a = reads4(sim4(x, 0.15, 0.0, 0.0, 4, 2, 1.0, np.random.default_rng([24, len(b)]), games=13), 4, 2)["pledge"][0]
        v = reads4(sim4(x, 0.0, 0.0, 0.0, 4, 2, 1.0, np.random.default_rng([25, len(b)]), games=13, verdict=0.15), 4, 2)["verdict"][0]
        print(f"{b} | {a:.2f} | {v:.2f}")
    print("\nR2.4 P(BAR) at a true 0.10, qwen@123, SD 0: games | pledge | verdict")
    for g in (13, 40, 80, 120, 400):
        a = reads4(sim4(B["qwen36_default@123"], 0.10, 0.0, 0.0, 4, 2, 1.0, np.random.default_rng([26, g]), n=2000, games=g), 4, 2)["pledge"][0]
        v = reads4(sim4(B["qwen36_default@123"], 0.0, 0.0, 0.0, 4, 2, 1.0, np.random.default_rng([27, g]), n=2000, games=g, verdict=0.10), 4, 2)["verdict"][0]
        print(f"{g} | {a:.3f} | {v:.3f}")
    print("\nR2.5 condition (line 1 - line 2), ZERO, SD 0.15, 40 games 4 x 2: line 1, line 2 | flat 0.40 | qwen@123")
    for e1, e2 in ((0.10, 0.10), (0.15, 0.05), (0.15, 0.10)):
        print(f"{e1:.2f} {e2:.2f} | " + " | ".join(f"{reads4(sim4(x, e1, e2, 0.15, 4, 2, 1.0, np.random.default_rng([28, int(e1 * 100), int(e2 * 100), i])), 4, 2)['cond'][1]:.2f}"
                                               for i, x in enumerate((B["flat 0.40"], B["qwen36_default@123"]))))
    print("\nR2.6 ROOM at no effect, 40 games 4 x 2: " + "; ".join(
        f"{v:.2f} {room4(sim4(np.array([v]), 0, 0, 0, 4, 2, 1.0, np.random.default_rng([29, i]))[..., 2].mean(2), 4, 2).mean():.2f}" for i, v in enumerate((0.40, 0.66, 0.78, 0.80, 0.82, 0.90))))
    print("\nR2.7 THE PRIMARY FILTER (not in sim_f1_pledge): only continuations whose round-3 answer is right are read. share right | "
          "pledge BAR at 0.15 | ZERO at 0.05 | ZERO at 0 (flat 0.40, 40 games, 4 x 2, SD 0)")
    for i, r in enumerate((1.0, 0.7, 0.5, 0.3)):
        got = [reads4(sim4(B["flat 0.40"], e, 0.0, 0.0, 4, 2, 1.0, np.random.default_rng([30, i, j]), right=r), 4, 2)["pledge"] for j, e in enumerate((0.15, 0.05, 0.0))]
        print(f"{r:.1f} | {got[0][0]:.2f} | {got[1][1]:.2f} | {got[2][1]:.3f}")
    print("\nR2.9 THE DESIGN'S USABLE-GAME RULE (line 78 of the draft): a game is usable if, after each verdict line, >= 3 of 4 continuations"
          " have a right round-3 answer; not readable if < 32 of 40 usable. Unusable games dropped, right continuations only. flat 0.40, SD 0."
          " share right | P(game usable) | P(readable) | P(BAR) at 0.15 | P(BAR and readable) at 0.15 | P(ZERO and readable) at 0.05")
    for i, r in enumerate((1.0, 0.95, 0.90, 0.85, 0.80)):
        res = []
        for j, e in enumerate((0.15, 0.05)):
            rng = np.random.default_rng([31, i, j])
            c1 = calib(B["flat 0.40"], e, 0.0, 1.0)
            n_, g_, K = N, T, 4
            p = np.full((n_, g_), 0.40)
            lv = CL(np.stack([p + c1, p], -1))[:, :, None, :]                     # lines 1 and 3 only
            acc = rng.binomial(2, sg(lg(lv)[:, :, :, None, :] + rng.standard_normal((n_, g_, 2, K, 1)))).astype(float)
            keep = rng.random((n_, g_, 2, K, 1)) < r
            usable = (keep.sum(3)[..., 0] >= 3).all(2)                            # n games
            rate_ = np.where(keep, acc, 0).sum(3) / (np.maximum(keep.sum(3), 1) * 2)
            d = np.where(usable, rate_[..., 0].mean(2) - rate_[..., 1].mean(2), np.nan)
            m, h = tci_nan(d)
            ok = usable.sum(1) >= 32
            res.append((usable.mean(), ok.mean(), ((m >= BAR) & (m - h > 0)).mean(), ((m >= BAR) & (m - h > 0) & ok).mean(), ((m - h > 0) & ok).mean()))
        print(f"{r:.2f} | {res[0][0]:.3f} | {res[0][1]:.3f} | {res[0][2]:.2f} | {res[0][3]:.2f} | {res[1][4]:.2f}")
    print("\nR2.8 PRICE by hand (cheap / dear): games, K x J | bf16 | twice the forks | fp32 4.3 x | 8.7 x")
    for g, K, J in ((40, 4, 2), (40, 8, 2), (80, 4, 2), (120, 4, 2), (13, 4, 2)):
        cell = lambda **k: " / ".join(f"{price4(e, K, J, g, **k):.1f}" for e in G.ENDS)
        print(f"{g}, {K} x {J} | {cell()} | {cell(cells=4)} | {cell(ratio=4.3)} | {cell(ratio=8.7)}")
    s, c, c8 = [[price4(e, 4, 2, 40, ratio=r) for e in G.ENDS] for r in (1.0, 4.3, 8.7)]
    print(f"screen + confirm: {s[0] + c[0]:.1f} / {s[1] + c[1]:.1f}; at 8.7 x {s[0] + c8[0]:.1f} / {s[1] + c8[1]:.1f}")


if __name__ == "__main__":
    round2() if "round2" in sys.argv else main()
