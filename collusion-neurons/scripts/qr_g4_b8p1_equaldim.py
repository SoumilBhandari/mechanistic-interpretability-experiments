"""QR independent recompute of the B8'-1 equal-dimension comparator (scripts/b8p1_equal_dim_comparator.py outputs).
numpy only; no project import. Seeds per the builder's reading: block 1-based, in-span draws default_rng(1000 + block),
full-space draws default_rng([1000 + block, 1]); one draw = QR of a standard normal [dim, 8]. Shares are computed as
H @ (V @ Q) (the builder computes (H @ V) @ W), U share also via the top-8 eigenvectors of the Gram matrix F F^T (sign-free check).
Usage: OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 nice -n 19 .venv/bin/python scripts/qr_g4_b8p1_equaldim.py OUT.txt
"""
import hashlib, json, os, sys, time
import numpy as np

R = "/Users/soumilbhandari/experiments/mechanistic-interpretability-experiments/collusion-neurons/results"
OUT = sys.argv[1]
K, SPAN, NDRAW, TOL = 8, 64, 200, 1e-9
FULL_SPOT = (1, 10, 19, 28)                      # 1-based blocks for the full-space secondary spot check
log, maxd, fails = [], {}, []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.append(s)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""): h.update(c)
    return h.hexdigest()


def cmp(tag, a, b):
    d = abs(float(a) - float(b)); maxd[tag] = max(maxd.get(tag, 0.0), d)
    if d > TOL: fails.append((tag, a, b))


def summ(u, x):
    x = np.asarray(x); n = len(x)
    lo, hi = np.percentile(x, [2.5, 97.5])
    ge, lt, eq = int(np.sum(x >= u)), int(np.sum(x < u)), int(np.sum(x == u))
    return dict(mean=float(np.mean(x)), q2_5=float(lo), q97_5=float(hi), n_random_ge_U=ge,
                U_percentile_rank=100.0 * (lt + 0.5 * eq) / n, p_emp=(1 + ge) / (1 + n))


def share_cols(H, B, tot):
    """per-draw share: B [d, NDRAW*K] stacked draws."""
    P = H @ B
    return np.add.reduceat((P * P).sum(0), np.arange(0, B.shape[1], K)) / tot


t0 = time.time()
summary_rows = {}
for model in ("qwen", "llama"):
    S = os.path.join(R, "scratch_b8p1")
    man = json.load(open(os.path.join(S, f"{model}_arrays.json")))
    eq = json.load(open(os.path.join(R, f"b8p1_gate_equaldim_{model}.json")))
    sub = json.load(open(os.path.join(R, f"b8p1_gate_subspace_{model}.json")))
    # (1) shas: arrays vs manifest; meta input shas vs files on disk
    for f, h in man.items():
        got = sha(os.path.join(S, f)); ok = got == h
        say(f"{model} sha {f}: {'OK' if ok else 'MISMATCH'} {got[:8]}")
        if not ok: fails.append(("sha", f, got))
    for f, h in eq["meta"]["input_sha256"].items():
        p = os.path.join(S, f) if f.startswith(model + "_") else os.path.join(R, f)
        got = sha(p); ok = got == h
        say(f"{model} meta input {f}: {'OK' if ok else 'MISMATCH'}")
        if not ok: fails.append(("meta sha", f, got))
    D = {k: np.load(os.path.join(S, f"{model}_D_{k}.npy"), mmap_mode="r") for k in ("prose_fit", "prose_held", "code")}
    with np.load(os.path.join(S, f"{model}_M.npz")) as z:
        msk = {k: np.asarray(z[f"msg_rows_{k}"], dtype=bool) for k in D}
    nb = D["prose_fit"].shape[1]
    assert eq["meta"]["n_draws"] == NDRAW and eq["meta"]["k"] == K and eq["meta"]["span_m"] == SPAN
    for rs in ("message_tokens", "to_prompt_end_descriptive"):
        for name in ("prose", "code"):
            assert len(eq[rs][name]) == nb
    rows = {rs: {"prose": [], "code": []} for rs in ("message_tokens", "to_prompt_end_descriptive")}
    for b in range(nb):
        blk = b + 1
        for rs in ("message_tokens", "to_prompt_end_descriptive"):
            take = (lambda k: np.array(D[k][:, b][msk[k]], dtype=np.float64)) if rs == "message_tokens" \
                else (lambda k: np.array(D[k][:, b], dtype=np.float64))
            F = take("prose_fit")
            Vt = np.linalg.svd(F, full_matrices=False)[2]
            U, V = Vt[:K].T, Vt[:SPAN].T
            r = np.random.default_rng(1000 + blk)
            Bspan = np.concatenate([V @ np.linalg.qr(r.normal(size=(SPAN, K)))[0] for _ in range(NDRAW)], axis=1)
            Bfull = None
            if blk in FULL_SPOT and rs == "message_tokens":
                rf = np.random.default_rng([1000 + blk, 1])
                Bfull = np.concatenate([np.linalg.qr(rf.normal(size=(F.shape[1], K)))[0] for _ in range(NDRAW)], axis=1)
            # sign-free U check: eigenvectors of F^T F restricted via Gram matrix of F F^T
            w, Q = np.linalg.eigh(F @ F.T)
            Ue = F.T @ Q[:, -K:]; Ue /= np.linalg.norm(Ue, axis=0)
            for name, key in (("prose", "prose_held"), ("code", "code")):
                H = take(key); tot = float((H * H).sum())
                u = float(((H @ U) ** 2).sum() / tot)
                u_e = float(((H @ Ue) ** 2).sum() / tot)
                ref = eq[rs][name][b]
                assert ref["block"] == blk and ref["seed"] == 1000 + blk and ref["span_dim"] == SPAN
                assert ref["n_fit_rows"] == len(F) and ref["n_held_rows"] == len(H)
                cmp(f"{model} {rs} {name} U share vs equaldim", u, ref["held_share_U"])
                cmp(f"{model} {rs} {name} U share vs subspace JSON", u, (sub[name] if rs == "message_tokens" else sub[rs][name])[b]["held_share_U"])
                maxd[f"{model} U share eigh vs svd"] = max(maxd.get(f"{model} U share eigh vs svd", 0), abs(u - u_e))
                s = summ(u, share_cols(H, Bspan, tot))
                for k2, v in s.items():
                    if k2 in ("n_random_ge_U",):
                        if v != ref["random_in_span"][k2]: fails.append((f"{model} {rs} {name} b{blk} {k2}", v, ref["random_in_span"][k2]))
                    else:
                        cmp(f"{model} {rs} {name} span {k2}", v, ref["random_in_span"][k2])
                if Bfull is not None:
                    sf = summ(u, share_cols(H, Bfull, tot))
                    for k2, v in sf.items():
                        cmp(f"{model} full-space {k2} (blocks {FULL_SPOT})", v, ref["random_in_full_space"][k2])
                rows[rs][name].append(dict(block=blk, U=u, **s))
        say(f"{model} block {blk}/{nb} done {time.time() - t0:.0f}s")
    summary_rows[model] = rows

say("\n== max |diff| per comparison (tol 1e-9) ==")
for k, v in sorted(maxd.items()): say(f"{k}: {v:.2e}")
say(f"failures: {len(fails)}")
for f in fails[:30]: say("FAIL", f)

say("\n== reading: held share in U vs 200 equal-dim random-in-span 8-d subspaces (U > q97.5 = beats, < q2.5 = loses) ==")
for model, rows in summary_rows.items():
    for rs in ("message_tokens", "to_prompt_end_descriptive"):
        for name in ("prose", "code"):
            R_ = rows[rs][name]
            beat = [x["block"] for x in R_ if x["U"] > x["q97_5"]]
            lose = [x["block"] for x in R_ if x["U"] < x["q2_5"]]
            mid = [x["block"] for x in R_ if x["q2_5"] <= x["U"] <= x["q97_5"]]
            ratio = [x["U"] / x["mean"] for x in R_]
            ge = [x["n_random_ge_U"] for x in R_]
            say(f"{model} {rs} {name}: beats at {len(beat)}/{len(R_)} {beat}; within {mid}; loses {lose}; "
                f"U/mean-random median {np.median(ratio):.2f} (min {min(ratio):.2f}, max {max(ratio):.2f}); max #random>=U {max(ge)}")
    for name in ("prose", "code"):
        x = rows["message_tokens"][name][18]
        say(f"{model} block 19 {name} (message tokens): U {x['U']:.4f}, random mean {x['mean']:.4f} "
            f"[{x['q2_5']:.4f}, {x['q97_5']:.4f}], rank {x['U_percentile_rank']}, p_emp {x['p_emp']:.5f}")
say(f"done {time.time() - t0:.0f}s; {'PASS' if not fails else 'FAIL'}")
with open(OUT + ".tmp", "w") as f:
    f.write("\n".join(log) + "\n")
os.replace(OUT + ".tmp", OUT)
