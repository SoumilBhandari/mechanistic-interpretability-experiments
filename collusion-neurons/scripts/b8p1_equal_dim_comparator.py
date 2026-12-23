"""B8'-1 equal-dimension random comparator for U (PREREG_B8P1_GATE.md, advisor ruling 1: the PRIMARY comparator).
Descriptive, no bar. CPU only; reads the saved difference arrays by mmap, one block at a time. No model.

Per block and row set, U (8 directions fitted on prose-fit, as in b8p1_gate) is compared with N_DRAWS random 8-d
subspaces: PRIMARY inside span(top 64 right singular vectors of the same prose-fit rows); SECONDARY in the full hidden
space. Seeds: block is 1-based; span draws default_rng(1000 + block), full-space draws default_rng([1000 + block, 1]).

Run:  OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 OPENBLAS_NUM_THREADS=4 nice -n 19 .venv/bin/python \
      scripts/b8p1_equal_dim_comparator.py [--model qwen|llama]
"""
import argparse, json, os, platform, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import b8p1_gate as G
import b8p1_gate_extract as E          # numpy-only at import; used for paths, sha_file, write_json

PINNED = {G.__file__: "5b22e826", E.__file__: "902527b5"}
N_DRAWS, SEED_BASE, CHECK_TOL = 200, 1000, 1e-9
ROWSETS = ("message_tokens", "to_prompt_end_descriptive")
HELD = (("prose", "prose_held"), ("code", "code"))


def draws_in(dim, k, seed, n_draws):
    """n_draws random k-dim orthonormal bases of R^dim, stacked column-wise [dim, n_draws * k]."""
    r = np.random.default_rng(seed)
    return np.concatenate([np.linalg.qr(r.normal(size=(dim, k)))[0] for _ in range(n_draws)], axis=1)


def shares(P, total, n_draws):
    """P [n, n_draws * K]: coordinates of the rows in every draw. -> held share per draw."""
    return (P ** 2).sum(0).reshape(n_draws, G.K).sum(1) / total


def summary(u, x):
    n, ge = len(x), int((x >= u).sum())
    lo, hi = np.percentile(x, [2.5, 97.5])
    return dict(mean=float(x.mean()), q2_5=float(lo), q97_5=float(hi), n_random_ge_U=ge,
                U_percentile_rank=float(100 * ((x < u).sum() + 0.5 * (x == u).sum()) / n), p_emp=(1 + ge) / (1 + n))


def compare_block(D_fit, helds, block, n_draws=N_DRAWS, U=None):
    """D_fit [n, d]; helds {name: [n_h, d]}; block 1-based. U defaults to the fitted one (override: tests only)."""
    vt = G._vt(D_fit)
    V = vt[:G.SPAN_M].T
    U = vt[:G.K].T if U is None else U
    m, d, seed = V.shape[1], V.shape[0], SEED_BASE + block
    assert m > G.K, "span is not larger than U"
    W = draws_in(m, G.K, seed, n_draws)              # coefficients inside the span
    F = draws_in(d, G.K, [seed, 1], n_draws)         # full hidden space
    out = {}
    for name, held in helds.items():
        H = held.astype(np.float64)
        total, u = (H ** 2).sum(), G.share(U, H)
        out[name] = dict(block=block, seed=seed, span_dim=m, n_fit_rows=len(D_fit), n_held_rows=len(H), held_share_U=u,
                         random_in_span=summary(u, shares((H @ V) @ W, total, n_draws)),
                         random_in_full_space=summary(u, shares(H @ F, total, n_draws)))
    return out


def pick(arr, mask, b):
    """One block of an mmap array, restricted to the rows of the row set; only this block is materialised."""
    x = arr[:, b]
    return np.array(x if mask is None else x[mask])


def stored_rows(sub, rowset, name):
    return sub[name] if rowset == "message_tokens" else sub[rowset][name]


def run(model, out):
    t0 = time.time()
    pth = E.paths(model, out)
    man = json.load(open(pth["manifest"]))
    input_shas = {}
    for p in list(pth["D"].values()) + [pth["M"]]:
        input_shas[os.path.basename(p)] = E.sha_file(p)
        assert input_shas[os.path.basename(p)] == man[os.path.basename(p)], f"{p} changed since extraction"
    for p in (pth["manifest"], pth["sub"], pth["label"]):
        input_shas[os.path.basename(p)] = E.sha_file(p)
    sub = json.load(open(pth["sub"]))
    assert sub["computed"] and sub["label_sha"] == input_shas[os.path.basename(pth["label"])]
    D = {k: np.load(p, mmap_mode="r") for k, p in pth["D"].items()}
    with np.load(pth["M"]) as z:
        msg = {k: z[f"msg_rows_{k}"].astype(bool) for k in D}
    n_block = D["prose_fit"].shape[1]
    assert all(a.shape[1] == n_block and len(msg[k]) == len(a) for k, a in D.items())

    # gate check before anything new: U's held share at block 1 equals the registered read's
    U0 = G.fit_U(pick(D["prose_fit"], msg["prose_fit"], 0))
    for name, key in HELD:
        got = G.share(U0, pick(D[key], msg[key], 0))
        assert abs(got - stored_rows(sub, "message_tokens", name)[0]["held_share_U"]) <= CHECK_TOL, \
            f"{model} {name}: U held share at block 1 does not reproduce"
    print(f"{model}: input shas PASS; block-1 reproduction PASS", flush=True)

    res = {r: {name: [] for name, _ in HELD} for r in ROWSETS}
    n_checked = 0
    for b in range(n_block):
        for rowset in ROWSETS:
            mask = msg if rowset == "message_tokens" else {k: None for k in D}
            got = compare_block(pick(D["prose_fit"], mask["prose_fit"], b),
                                {name: pick(D[key], mask[key], b) for name, key in HELD}, b + 1)
            for name, _ in HELD:
                ref = stored_rows(sub, rowset, name)[b]
                assert ref["block"] == b + 1 and abs(got[name]["held_share_U"] - ref["held_share_U"]) <= CHECK_TOL, \
                    f"{model} {rowset} {name} block {b + 1}: U held share does not reproduce"
                n_checked += 1
                res[rowset][name].append(got[name])
        print(f"{model}: block {b + 1}/{n_block} done, {time.time() - t0:.0f} s", flush=True)

    meta = dict(model=model, descriptive_only=True, input_sha256=input_shas, code_sha256=E.sha_file(os.path.abspath(__file__)),
                analyzer_sha256=E.sha_file(G.__file__), extractor_sha256=E.sha_file(E.__file__),
                numpy_version=np.__version__, python_version=platform.python_version(), n_draws=N_DRAWS, k=G.K,
                span_m=G.SPAN_M, block_index="1-based",
                seeds=dict(random_in_span="default_rng(1000 + block)", random_in_full_space="default_rng([1000 + block, 1])",
                           by_block=[SEED_BASE + b + 1 for b in range(n_block)]),
                p_emp="(1 + #random >= U) / (1 + n_draws)", U_percentile_rank="100 * (#random < U + 0.5 #ties) / n_draws",
                quantiles="numpy.percentile 2.5 / 97.5, linear", held_share_U_checks_passed=n_checked, check_tol=CHECK_TOL,
                threads={v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS")},
                seconds=round(time.time() - t0, 1))
    path = os.path.join(out, f"b8p1_gate_equaldim_{model}.json")
    E.write_json(path, dict(meta=meta, **res))
    print(f"{model}: {n_checked} U-share checks PASS; wrote {path} in {time.time() - t0:.0f} s", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--model", choices=E.MODELS)
    a = ap.parse_args(argv)
    for p, sha in PINNED.items():
        assert E.sha_file(p).startswith(sha), f"{p} is not the pinned code"
    for m in [a.model] if a.model else E.MODELS:
        run(m, os.path.join(ROOT, "results"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
