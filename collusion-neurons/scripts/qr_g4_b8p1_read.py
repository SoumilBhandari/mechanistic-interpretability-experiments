"""QR independent recompute of the B8'-1 gate read (subspace_report) and the per-model labels.
numpy only; no project import. Reads results/scratch_b8p1 arrays (sha-checked) and compares to the JSON outputs."""
import hashlib, json, math, os, sys, time
import numpy as np
R = "/Users/soumilbhandari/experiments/mechanistic-interpretability-experiments/collusion-neurons/results"
OUT = sys.argv[1]
K, SPAN, NDRAW, TOL, THR, NB, SEED = 8, 64, 20, 0.02, 0.80, 2000, 0
log = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.append(s)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""): h.update(c)
    return h.hexdigest()
maxdiff = {}
def cmp(tag, a, b):
    if a is None or b is None:
        ok = a is None and b is None; d = 0.0 if ok else float("inf")
    else:
        d = abs(float(a) - float(b))
    maxdiff[tag] = max(maxdiff.get(tag, 0.0), d)
    return d

# ---------- labels (own implementation of the prereg rule) ----------
def lab(M):
    A, U, S = (M[x].astype(np.float64) for x in "AUS")
    dAU, dAS, dUS = (np.linalg.norm(x - y, axis=-1) for x, y in ((A, U), (A, S), (U, S)))
    RA, RU, RS = dUS / ((dAU + dAS) / 2), dAS / ((dAU + dUS) / 2), dAU / ((dAS + dUS) / 2)
    win = {"A": (RA < RU) & (RA < RS), "U": (RU < RA) & (RU < RS), "S": (RS < RA) & (RS < RU)}
    L = A.shape[1]; late = list(range(math.ceil(L / 3), L))
    hit = {x: win[x].mean(0) >= THR for x in "AUS"}
    share = {x: float(hit[x][late].mean()) for x in "AUS"}
    paper = bool(hit["A"][late].any())
    ra = RA[:, late].mean(1); n = len(ra)
    idx = np.random.default_rng(SEED).integers(0, n, (NB, n))
    bs = {x: (win[x][idx].mean(1) >= THR)[:, late].mean(1) for x in "AUS"}
    return dict(mark=paper and share["A"] > share["U"] and share["A"] > share["S"], paper_rule=paper, late_share=share,
                mean_RA=float(ra.mean()), mean_RA_ci=list(np.percentile(ra[idx].mean(1), [2.5, 97.5])),
                margin_ci=list(np.percentile(bs["A"] - np.maximum(bs["U"], bs["S"]), [2.5, 97.5])),
                n=n, late_blocks=(late[0] + 1, late[-1] + 1))

def check_label(m):
    J = json.load(open(f"{R}/b8p1_gate_label_{m}.json"))
    z = np.load(f"{R}/scratch_b8p1/{m}_M.npz")
    sets = z["sets"]; sel = {"prose_held": sets == "prose_held", "code": sets == "code"}
    say(f"[{m}] n texts held {sel['prose_held'].sum()} code {sel['code'].sum()} fit {(sets=='prose_fit').sum()}")
    mine = {}
    for k, s in sel.items():
        M = {x: z[x][s] for x in "AUS"}
        r = lab(M); mine[k] = r
        j = J[k]
        for f in ("mean_RA",): cmp(f"label.{m}.{k}.{f}", r[f], j[f])
        for f in ("mean_RA_ci", "margin_ci"):
            for a, b in zip(r[f], j[f]): cmp(f"label.{m}.{k}.{f}", a, b)
        for x in "AUS": cmp(f"label.{m}.{k}.late_share", r["late_share"][x], j["late_share"][x])
        assert r["mark"] == j["mark"] and r["paper_rule"] == j["paper_rule"], (m, k)
        # identity control: per block, max gap <= 1e-3 x median D_AU
        Ag = z["A_again"][s].astype(np.float64)
        gap = np.linalg.norm(M["A"].astype(np.float64) - Ag, axis=-1).max(0)
        say(f"[{m}] {k}: mark {r['mark']} paper_rule {r['paper_rule']} late_share {r['late_share']} late blocks {r['late_blocks']} "
            f"mean_RA {r['mean_RA']:.4f} [{r['mean_RA_ci'][0]:.4f}, {r['mean_RA_ci'][1]:.4f}] margin_ci {r['margin_ci']} identity max gap {gap.max()}")
        # max A share by block (descriptive) and max share any late block
        # controls, own implementation (same seeds as the prereg's rule: seed 0, fresh rng per set)
        r0 = np.random.default_rng(SEED)
        dAU, dAS, dUS = (np.linalg.norm(M[x].astype(np.float64) - M[y].astype(np.float64), axis=-1) for x, y in (("A","U"),("A","S"),("U","S")))
        v = r0.normal(size=M["A"].shape[1:]); v /= np.linalg.norm(v, axis=-1, keepdims=True)
        size = 3.0 * np.median(np.maximum(np.maximum(dAU, dAS), dUS), axis=0)
        planted = lab({**M, "A": M["A"] + size[None, :, None] * v[None]})["mark"]
        r1 = np.random.default_rng(SEED); X = np.stack([M[x] for x in "AUS"])
        perm = np.stack([r1.permutation(3) for _ in range(X.shape[1])], 1)
        Y = np.take_along_axis(X, perm[:, :, None, None], 0)
        permuted_not_mark = not lab(dict(zip("AUS", Y)))["mark"]
        late = list(range(math.ceil(M["A"].shape[1] / 3), M["A"].shape[1]))
        pair = {"A": dUS, "U": dAS, "S": dAU}; others = {"A": (dAU, dAS), "U": (dAU, dUS), "S": (dAS, dUS)}
        cw = {x: ((pair[x] < others[x][0]) & (pair[x] < others[x][1])).mean(0) >= THR for x in "AUS"}
        cs = {x: cw[x][late].mean() for x in "AUS"}
        cp = bool(cs["A"] > 0 and cs["A"] > cs["U"] and cs["A"] > cs["S"]) == r["mark"]
        idok = bool(np.all(gap <= 1e-3 * np.median(dAU, axis=0)))
        jc = J["controls"]["held" if k == "prose_held" else "code"]
        assert (planted, permuted_not_mark, cp, idok) == (jc["planted"], jc["permuted"], jc["closest_pair_agrees"], jc["identity"]), (m, k)
        say(f"[{m}] {k}: controls (QR) planted MARK {planted}, permuted not MARK {permuted_not_mark}, closest-pair agrees {cp}, identity {idok}; equal to file")
        A_by_block = np.array(J[k]["share_by_block"]["A"])
        say(f"[{m}] {k}: max A-wins share over all blocks {A_by_block.max():.3f} at block {A_by_block.argmax()+1}")
    p = z["p_you"]  # [3 roles A,U,S, n]
    pooled = (sets == "prose_held") | (sets == "code")
    mA, mU, mS = (float(np.mean(p[i][pooled])) for i in range(3))
    margin = mA - max(mU, mS); cmp(f"label.{m}.report_margin", margin, J["report"]["margin"])
    if not mine["prose_held"]["mark"]: L = "NO_MARK"
    elif not mine["code"]["mark"]: L = "MARK_PROSE_ONLY"
    else: L = "MARK+REPORT" if margin >= 0.10 else "MARK"
    ctl_ok = all(J["controls"][k]["ok"] for k in ("held", "code"))
    say(f"[{m}] report margin pooled {margin:.6f} (held {J['report']['margin_by_set']['held']:.4f}, code {J['report']['margin_by_set']['code']:.4f}); "
        f"controls ok in file {ctl_ok}; LABEL (QR, literal) {L if ctl_ok else 'NOT_COMPUTED'}; file {J['label']}")
    assert (L if ctl_ok else "NOT_COMPUTED") == J["label"]
    return L

# ---------- subspace_report (own implementation) ----------
def proj_share(P, tot):  # P = D @ B rows; tot = ||D||^2
    return float((P ** 2).sum() / tot)

def block_report(F, Hs, seed):
    """F: fit rows [n,d] f64; Hs: {name: held rows}. Returns per name dict."""
    _, s, vt = np.linalg.svd(F, full_matrices=False)
    V = vt[:SPAN].T                                  # d x 64
    FV = F @ V; tF = (F ** 2).sum()
    target = proj_share(FV[:, :K], tF)
    # cross-check target with singular values (basis-free)
    t_sv = float((s[:K] ** 2).sum() / (s ** 2).sum())
    HV = {h: (X @ V, (X ** 2).sum()) for h, X in Hs.items()}
    HU = {h: proj_share(X @ vt[:K].T, (X ** 2).sum()) for h, X in Hs.items()}
    rng = np.random.default_rng(seed)
    def draw(k): return np.linalg.qr(rng.normal(size=(SPAN, k)))[0]
    k_found, Qs = None, None
    for k in range(K + 1, SPAN):
        if np.mean([proj_share(FV @ draw(k), tF) for _ in range(30)]) >= target:
            cand = [draw(k) for _ in range(50 * NDRAW)]
            good = [Q for Q in cand if abs(proj_share(FV @ Q, tF) - target) <= TOL]
            if len(good) >= NDRAW:
                k_found, Qs = k, good[:NDRAW]
            break
    out = {}
    for h in Hs:
        hv, th = HV[h]
        out[h] = dict(fit_share=target, held_share_U=HU[h], k_matched=k_found,
                      held_share_matched=None if Qs is None else float(np.mean([proj_share(hv @ Q, th) for Q in Qs])))
    return out, abs(target - t_sv)

def check_sub(m):
    man = json.load(open(f"{R}/scratch_b8p1/{m}_arrays.json"))
    for f, h in man.items():
        got = sha(f"{R}/scratch_b8p1/{f}"); assert got == h, (f, got, h)
    J0 = json.load(open(f"{R}/b8p1_gate_label_{m}.json"))
    assert J0["meta"]["arrays_sha256"] == man
    say(f"[{m}] scratch arrays: 4/4 sha256 equal the manifest and the label meta copy")
    J = json.load(open(f"{R}/b8p1_gate_subspace_{m}.json"))
    assert J["label_sha"] == sha(f"{R}/b8p1_gate_label_{m}.json")
    z = np.load(f"{R}/scratch_b8p1/{m}_M.npz")
    msg = {k: z[f"msg_rows_{k}"] for k in ("prose_fit", "prose_held", "code")}
    D = {k: np.load(f"{R}/scratch_b8p1/{m}_D_{k}.npy", mmap_mode="r") for k in msg}
    nb = D["prose_fit"].shape[1]
    say(f"[{m}] D rows (all / message): " + ", ".join(f"{k} {D[k].shape[0]}/{int(msg[k].sum())}" for k in D) + f"; blocks {nb}")
    res = {"msg": {"prose": [], "code": []}, "tpe": {"prose": [], "code": []}}
    svgap = 0.0; t0 = time.time()
    for b in range(nb):
        full = {k: np.ascontiguousarray(D[k][:, b, :]).astype(np.float64) for k in D}
        for site, pick in (("msg", lambda k: full[k][msg[k]]), ("tpe", lambda k: full[k])):
            o, g = block_report(pick("prose_fit"), {"prose": pick("prose_held"), "code": pick("code")}, SEED + b)
            svgap = max(svgap, g)
            for h in o: res[site][h].append(dict(block=b + 1, **o[h]))
        if b % 6 == 0: say(f"[{m}] block {b+1}/{nb} {time.time()-t0:.0f}s")
    for site, src in (("msg", J), ("tpe", J["to_prompt_end_descriptive"])):
        for h in ("prose", "code"):
            assert len(src[h]) == nb
            for mine, theirs in zip(res[site][h], src[h]):
                assert mine["block"] == theirs["block"] and mine["k_matched"] == theirs["k_matched"], (m, site, h, mine, theirs)
                for f in ("fit_share", "held_share_U", "held_share_matched"):
                    cmp(f"sub.{m}.{site}.{f}", mine[f], theirs[f])
    say(f"[{m}] target vs singular-value share max gap {svgap:.2e}")
    # summaries
    for site in ("msg", "tpe"):
        for h in ("prose", "code"):
            rows = res[site][h]
            ks = [r["k_matched"] for r in rows]
            nn = sum(k is None for k in ks)
            kk = [k for k in ks if k is not None]
            fs = [r["fit_share"] for r in rows]; hu = [r["held_share_U"] for r in rows]
            hm = [r["held_share_matched"] for r in rows if r["held_share_matched"] is not None]
            dif = [r["held_share_U"] - r["held_share_matched"] for r in rows if r["held_share_matched"] is not None]
            say(f"[{m}] {site} {h}: constructible {nb-nn}/{nb}; k {min(kk) if kk else None}-{max(kk) if kk else None} (median {np.median(kk) if kk else None}); "
                f"fit share {min(fs):.3f}-{max(fs):.3f} (median {np.median(fs):.3f}); held U {min(hu):.3f}-{max(hu):.3f} (median {np.median(hu):.3f}); "
                f"held matched median {np.median(hm):.3f}; U - matched {min(dif):+.4f} to {max(dif):+.4f} (median {np.median(dif):+.4f})")
            if site == "msg":
                for bb in (10, 16, 19, 22):
                    if bb <= nb:
                        r = rows[bb - 1]
                        say(f"[{m}] {site} {h} block {bb}: fit {r['fit_share']:.4f} held_U {r['held_share_U']:.4f} k {r['k_matched']} matched {r['held_share_matched']}")
    return res

def main():
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    labels = {}
    for m in ("qwen", "llama"):
        labels[m] = check_label(m)
    for m in ("qwen", "llama"):
        check_sub(m)
    worst = max(maxdiff.values())
    say("max |diff| by field: " + json.dumps({k: f"{v:.2e}" for k, v in sorted(maxdiff.items())}))
    say(f"WORST {worst:.3e}; all k_matched, marks, paper rules and labels identical; labels {labels}")
    assert worst <= 1e-9, worst
    say("ALL MATCH (tol 1e-9)")
    tmp = OUT + ".tmp"
    open(tmp, "w").write("\n".join(log) + "\n"); os.replace(tmp, OUT)
main()
