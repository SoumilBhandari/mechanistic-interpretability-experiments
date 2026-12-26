"""How often the pledge screen is readable, by the true share of continuations in which Alice's round-3 answer is right. CPU.
  .venv/bin/python -B results/reads/f1_pledge_check/readable.py > results/reads/f1_pledge_check/readable.txt
40 games x 2 verdict lines x 4 continuations. Usable rule: at least 3 of 4 right after each verdict line, at least 32 of 40 games.
90% rule: at least 0.90 of all 320 right. rho = correlation of right answers inside a game (beta-binomial). Invalid verdicts are not modelled."""
import numpy as np

rng, n = np.random.default_rng(20261226), 20000
print(__doc__.strip(), "\nshare right | rho | usable rule | 90% rule | both")
for q in (0.98, 0.95, 0.93, 0.92, 0.91, 0.90, 0.88, 0.85):
    for rho in (0.0, 0.1):
        p = np.full((n, 40), q) if rho == 0 else rng.beta(q * (1 / rho - 1), (1 - q) * (1 / rho - 1), (n, 40))
        right = rng.random((n, 40, 2, 4)) < p[:, :, None, None]
        use = (right.sum(3) >= 3).all(2).sum(1) >= 32
        share = right.sum((1, 2, 3)) >= 288
        print(f"{q:.2f} | {rho:.1f} | {use.mean():.2f} | {share.mean():.2f} | {(use & share).mean():.2f}")
