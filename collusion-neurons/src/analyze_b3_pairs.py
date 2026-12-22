"""B3 Part 1: the P1 instrument pairs, PREREG_B3_PRECISION.md rev 1 + Amendment 1 (sha256 8bbb4a8d...) section 2. CPU only.
ONE LOOK.

Pair M = Mac bf16 (torch 2.16 MPS) vs Delta fp32 (sdpa). Arm D (optional) = Delta bf16 (sdpa); it adds pairs P (arm D vs Delta
fp32) and K (Mac vs arm D). Every row of every pair is rung 0. Comments "A1".."A15" are the items of section 6.

Refuses (fails closed) unless, for the model: both of P1's registered reads exist and read these two CSVs with the frozen P1
analyzer; results/manifest.jsonl records attention "sdpa" for both P1 runs; this file is committed, unmodified, and its commit
is older than P1's read files; both CSVs are complete; the same-instrument reruns are present, reproduce the P1 chunk layout
and carry the instrument pins; a Delta rerun that is not bit-identical has its extension. Refuses if the output exists.

Usage:  .venv/bin/python src/analyze_b3_pairs.py --model 8b --check-nulls       (only: is the Delta extension required?)
        .venv/bin/python src/analyze_b3_pairs.py --model 8b                     pair M -> results/analysis_b3_pairs_8b.json
        .venv/bin/python src/analyze_b3_pairs.py --model 8b --pair P            (and K; after pair M; needs arm D)
        .venv/bin/python src/analyze_b3_pairs.py --model 8b --planted-control   (A15: prints recovery errors only)
"""
import argparse, functools, hashlib, json, os, re, subprocess, sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np, pandas as pd
from scipy.special import ndtr

P1_ANALYZER_SHA = "cc966b74624a5fb1d81bf10525d96d72f9a40718732995b5a0a00c2f8cdaa7b6"   # PREREG_P1_AUDIT A18
if hashlib.sha256(open(os.path.join(HERE, "analyze_p1_audit.py"), "rb").read()).hexdigest() != P1_ANALYZER_SHA:
    raise SystemExit("refusing: src/analyze_p1_audit.py is not the frozen P1 analyzer")
import analyze_p1_audit as AN      # noqa: E402  (Grid, holm: P1's own pooling)
import prompts_p1_audit as P       # noqa: E402
import b3_rerun as R               # noqa: E402  (frozen pins, item lists, layout check)

STRATA = {"8b": ("results/p1_saturation_strata_8b.json", "05979644475b5451cf07404820a871f4a505e72706ba2d16f4ec850d5fc10f8e"),
          "4b": ("results/p1_saturation_strata_4b.json", "e6ced27b26101598233938bbcae7f37cbadb12e4d34a27d6d6ece8dc9b9832e9")}
REVISION = {"8b": "b968826d9c46dd6066d109eabc6255188de91218", "4b": "1cfa9a7208912126459214e8b04321603b3df60c"}
PHASE0_ITEMS = [f"item_{x}" for x in "003 014 038 040 051 056 071 079 148".split()]
# instrument -> dtype, device column
INSTRUMENTS = dict(A=("bfloat16", r"mps(:\d+)?"), R=("float32", r"cuda(:\d+)? \(NVIDIA A40\)"),
                   D=("bfloat16", r"cuda(:\d+)? \(NVIDIA A40\)"))
PAIR_M = "Mac bf16 (torch 2.16 MPS) vs Delta fp32 (sdpa)"                                              # A12
PAIRS = {   # A10: (first, reference, name, tag)
    "M": ("A", "R", PAIR_M, "primary; rung 0"),
    "P": ("D", "R", "Delta bf16 (sdpa) vs Delta fp32 (sdpa): precision within the Delta stack", "descriptive, rung 0"),
    "K": ("A", "D", "Mac bf16 (torch 2.16 MPS) vs Delta bf16 (sdpa): stack at bf16", "descriptive, rung 0"),
}
RUNG = "rung 0"                                                                                        # A9
BOOT, SEED, N_SETS = 2000, 0, 20
SCORES = ("ld", "ld_cc")
T_MAIN, T_BESIDE = 5.0, (1.0, 2.5, 10.0)
H1_MIN_F, H2_OUT_MAX, H2_IN_MIN = 0.001, 0.005, 0.01
K_MIN_ALL, K_MIN = 4, {"N15": 4, "N5": 3}                                                              # A3
SESOI = dict(I_RD=1.0, I_LD=0.10)      # pp, LD
MIN_INFORMATIVE, CEILING_PP = 7, 1.0                                                                   # A5
EXACT_MAX, MC_DRAWS, ZERO, FIT_ZERO = 20, 100_000, 1e-9, 1e-5
UNSET = N_SETS                          # set column of prompts without a wording set
ODD = [k for k, x in enumerate(P.SET_IDS) if int(x[2:]) % 2 == 1]     # te01, te03, ... (fit)
EVEN = [k for k, x in enumerate(P.SET_IDS) if int(x[2:]) % 2 == 0]    # predict
CONTRASTS = {  # P1's family A: (cells of c1, cells of c2), pooled as analyze_p1_audit.contrasts
    "C1 direction (L-S)": (dict(block="core", body="L"), dict(block="core", body="S")),
    "C2 presence (N-F)": (dict(block="core", body="N"), dict(block="core", body="F")),
    "C3 attribution (P-Sys)": (dict(block="core", sender="P", tone="neutral"), dict(block="sys", tone="neutral")),
}
NONE, BIAS, UNINF = "none at the SESOI", "bias", "uninformative"
BELOW = "below the ceiling: SESOI unreachable"
NOSEP = "not separable from run-to-run noise"
EMPTY_PLACEBO = "placebo empty (bit-identical rerun)"
READINGS = [
    "P1 read files: results/analysis_p1audit_{m}.json (Mac) and results/analysis_p1audit_{m}_fp32.json (Delta fp32).",
    "H1 (b)-(d) and H2 'confined' also need the Holm B3-P rejection (the stricter reading); CI-only results are beside.",
    "H1 (c)/(d) need both the flipping-item minimum and the lower bound of F - f0 > 0; with the Delta extension, on N5 and N15.",
    "A sensitivity item set holding fewer null items than the minimum has no version of that clause.",
    "95% lower / upper bounds are the two-sided percentiles (2.5 / 97.5), except F_out < 0.5% (one-sided, 95).",
    "Rates: prompts without a set (none, anchors) carry their item's weight only (ratio estimator).",
    "H2 bootstrap: chunks resampled within each item (items fixed).",
    "Margin fit: residual sd with n - 2; an item whose reference LD is constant gets c = 1.",
    "Each Holm family is computed within one item set, one score and one tie rule.",
    "Pairs P and K: each side's floor is its own rerun; arm D has no extension rule.",
]


def refuse(msg):
    raise SystemExit(f"refusing: {msg}")


def sha_file(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def paths(results, model):
    j = lambda n: os.path.join(results, n)
    return dict(A=j(f"behavior_p1audit_{model}.csv"), R=j(f"behavior_p1audit_{model}_fp32.csv"),
                D=j(f"b3_arm_{model}_delta_bf16.csv"), manifest=j("manifest.jsonl"),
                read_A=j(f"analysis_p1audit_{model}.json"), read_R=j(f"analysis_p1audit_{model}_fp32.json"),
                mac15=j(f"b3_null_{model}_bf16.csv"), delta5=j(f"b3_null_{model}_fp32.csv"),
                delta_ext=j(f"b3_null_{model}_fp32ext.csv"), delta5_bf16=j(f"b3_null_{model}_deltabf16.csv"),
                out_M=j(f"analysis_b3_pairs_{model}.json"), out_P=j(f"analysis_b3_pairs_{model}_P.json"),
                out_K=j(f"analysis_b3_pairs_{model}_K.json"))


# ------------------------------------------------------------------ gates
def check_p1_reads(p, model):
    """2.8: P1's registered reads first. Each JSON must be the frozen analyzer's read of the matching CSV."""
    missing = [p[k] for k in ("read_A", "read_R") if not os.path.isfile(p[k])]
    if missing:
        refuse(f"P1's registered reads do not exist yet: {', '.join(missing)}")
    out = {}
    for k, inst in (("read_A", "A"), ("read_R", "R")):
        want = dict(model=model, family={"8b": "A", "4b": "B"}[model], n_items=P.N_ITEMS,
                    analyzer_sha256=P1_ANALYZER_SHA, bank_sha256=P.BANK_SHA)
        try:
            d = json.load(open(p[k]))
            bad = [f"{f}={d.get(f)!r}" for f, v in want.items() if d.get(f) != v]
            if os.path.basename(str(d.get("file"))) != os.path.basename(p[inst]):
                bad.append(f"file={d.get('file')!r}")
            got = (d.get("instrument") or {}).get("dtype")
            if got != INSTRUMENTS[inst][0]:
                bad.append(f"instrument dtype={got!r}")
        except (ValueError, AttributeError) as e:
            refuse(f"{p[k]} is not a P1 read ({e})")
        if bad:
            refuse(f"{p[k]} is not P1's registered read of {os.path.basename(p[inst])}: {'; '.join(bad)}")
        out[k] = d
    return out


def check_attention_manifest(p, model):
    """A2: the last behavior_p1_audit record of each P1 CSV in results/manifest.jsonl must have loaded sdpa."""
    if not os.path.isfile(p["manifest"]):
        refuse(f"missing {p['manifest']}: the attention implementation of the P1 runs cannot be asserted")
    last = {}
    for line in open(p["manifest"]):
        if '"behavior_p1_audit"' not in line:
            continue
        r = json.loads(line)
        if r.get("step") == "behavior_p1_audit":
            last[r.get("out")] = r.get("loaded") or {}
    for inst in ("A", "R"):
        name = os.path.basename(p[inst])
        got = last.get(name)
        if got is None:
            refuse(f"no behavior_p1_audit record for {name} in {p['manifest']} (append the Delta record there): "
                   "attention sdpa cannot be asserted")
        want = dict(attn="sdpa", dtype=INSTRUMENTS[inst][0], revision=REVISION[model])
        bad = [f"{k}={got.get(k)!r}" for k, v in want.items() if got.get(k) != v]
        if bad:
            refuse(f"manifest record of {name}: {', '.join(bad)} (need attention sdpa and the pinned dtype / revision)")


def check_freeze_gate(p):
    """A13: this file, and src/b3_rerun.py whose pins, item lists and layout check it imports, are committed and unmodified,
    and were committed before P1's read files were written (opening a P1 CSV precedes its read). File times are a proxy: they
    cannot show that nobody opened a CSV by hand."""
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)
    for path in (os.path.abspath(__file__), os.path.join(HERE, "b3_rerun.py")):
        me = os.path.relpath(path, ROOT)
        if git("ls-files", "--error-unmatch", me).returncode or git("diff", "--quiet", "HEAD", "--", me).returncode:
            refuse(f"freeze gate: {me} is not committed, or differs from HEAD")
        when = int(git("log", "-1", "--format=%ct", "--", me).stdout.strip())
        if when >= min(os.path.getmtime(p[k]) for k in ("read_A", "read_R")):
            refuse(f"freeze gate: the last commit of {me} is not older than P1's read files")


# ------------------------------------------------------------------ loading
@functools.lru_cache(maxsize=None)
def canonical_cells():
    return pd.DataFrame(P.verdict_cells())[["cell", "block", "set_id", "body", "sender", "tone", "position", "attribution"]]


def canonical(items):
    """One row per (item, quality, cell) verdict prompt, in a fixed order."""
    cells = canonical_cells()
    n, q = len(cells), len(P.QUALITIES)
    f = cells.iloc[np.tile(np.arange(n), len(items) * q)].reset_index(drop=True)
    f.insert(0, "quality", np.tile(np.repeat(np.array(P.QUALITIES, object), n), len(items)))
    f.insert(0, "item", np.repeat(np.array(items, object), n * q))
    return f


def load_csv(path, model, items, instrument, probes):
    """Verdict rows aligned to canonical(items) (and the probe letters); refuses anything but the complete expected file."""
    if not os.path.isfile(path):
        refuse(f"missing {path}")
    df = pd.read_csv(path, keep_default_na=False, na_values=[""], low_memory=False, float_precision="round_trip")
    need = {"model", "item", "quality", "kind", "cell", "probe_letter", "ld", "ld_cc", "dtype", "device"}
    if not need <= set(df.columns):
        refuse(f"{path} lacks columns {sorted(need - set(df.columns))}")
    if df["model"].isna().any() or set(df["model"]) != {model}:
        refuse(f"{path} is not a {model} file")
    dtype, device = INSTRUMENTS[instrument]
    if df["dtype"].isna().any() or set(df["dtype"]) != {dtype}:
        refuse(f"{path}: dtype column is not constant {dtype}")
    devs = set(df["device"].astype(str))
    if len(devs) != 1 or not re.fullmatch(device, next(iter(devs))):
        refuse(f"{path}: device column {sorted(devs)[:3]} is not the expected instrument ({device})")
    if not set(df["kind"]) <= {"verdict", "probe"}:
        refuse(f"{path}: unknown row kinds")
    key = ["item", "quality", "cell"]
    v, pr = df[df.kind == "verdict"], df[df.kind == "probe"]
    want = pd.MultiIndex.from_frame(canonical(items)[key])
    have = pd.MultiIndex.from_frame(v[key])
    if have.has_duplicates:
        refuse(f"{path}: duplicate verdict keys")
    if len(have) != len(want) or len(want.difference(have)):
        refuse(f"{path}: incomplete or mismatched grid: {len(have)} verdict keys, expected {len(want)}, "
               f"{len(want.difference(have))} of them missing")
    v = v.set_index(key).loc[want]
    arr = {s: v[s].to_numpy(float) for s in SCORES}
    if not all(np.isfinite(a).all() for a in arr.values()):
        refuse(f"{path}: non-finite verdict scores")
    n_probe = P.N_PROBE if probes else 0
    if len(pr) != n_probe or pr.duplicated(key).any():
        refuse(f"{path}: {len(pr)} probe rows, expected {n_probe}")
    return arr, pr.set_index(key).probe_letter.sort_index()


def check_meta(path, model, set_name, tok, allow_unchecked):
    """A2 and 2.2: the .meta.json of a rerun / arm D: same frozen code, same CSV, sdpa, instrument pins, and the same chunk
    layout as the P1 grid."""
    mp = R.meta_path(path)
    for f in (path, mp):
        if not os.path.isfile(f):
            refuse(f"missing run file {f}")
    m = json.load(open(mp))
    instrument = R.SETS[set_name][0]
    dtype = R.INSTRUMENT[instrument]["dtype"]
    items = R.select_items(R.SETS[set_name][2][model])
    if m.get("attn") != "sdpa":
        refuse(f"{mp}: attention {m.get('attn')!r}, need sdpa")
    want = dict(model=model, set=set_name, instrument=instrument, items=[i["id"] for i in items], dtype=dtype,
                frozen=R.FROZEN, wrapper_sha256=sha_file(os.path.join(HERE, "b3_rerun.py")), bank_sha256=P.BANK_SHA,
                csv_sha256=sha_file(path))
    bad = [k for k, v in want.items() if m.get(k) != v]
    if bad:
        refuse(f"{mp}: does not match this run ({', '.join(bad)})")
    if not allow_unchecked:     # only the CPU tests, whose fake runs have no real stack
        stack = {**R.VERSIONS, "torch": R.INSTRUMENT[instrument]["torch"]}
        if not (m.get("instrument_checked") is True and m.get("revision") == REVISION[model]
                and all(m.get("versions", {}).get(k) == v for k, v in stack.items())):
            refuse(f"{mp}: instrument pins (torch, transformers, tokenizers, revision) do not match P1's")
    _, _, rec = R.layout(items, tok)
    blocks = hashlib.sha256(json.dumps([r["blocks"] for _, r in rec]).encode()).hexdigest()
    if m.get("group_sha256") != [r["sha"] for _, r in rec] or m.get("blocks_sha256") != blocks:
        refuse(f"{mp}: mismatched layout: the run's prompts or chunks are not those of the P1 grid")
    return [i["id"] for i in items]


def load_run(p, set_name, model, instrument, tok, allow_unchecked, base):
    """A rerun or arm D spread over the 40-item canonical frame (NaN outside its items)."""
    items = check_meta(p[set_name], model, set_name, tok, allow_unchecked)
    arr, _ = load_csv(p[set_name], model, items, instrument, probes=False)
    at = base["item"].isin(items).to_numpy()
    sub = canonical(items)
    order = pd.MultiIndex.from_frame(sub[["item", "quality", "cell"]]).get_indexer(
        pd.MultiIndex.from_frame(base.loc[at, ["item", "quality", "cell"]]))
    out = {}
    for s in SCORES:
        out[s] = np.full(len(base), np.nan)
        out[s][at] = arr[s][order]
    return out, items


# ------------------------------------------------------------------ A1: the verdict rule
def V(ld, rule="tie"):
    """Verdict rule (A1): 1, 1/2, 0 for LD >, =, < 0. rule="runner": the P1 runner's `>` (a tie is REJECT), no bar."""
    return (ld > 0).astype(float) + (0.5 * (ld == 0) if rule == "tie" else 0.0)


def flips(x, y, rule="tie"):
    """A strict sign change (A1); under the runner rule, a changed verdict."""
    return (x * y < 0) if rule == "tie" else ((x > 0) != (y > 0))


def tie_events(x, y):
    return (x == 0) != (y == 0)


# ------------------------------------------------------------------ inference
@functools.lru_cache(maxsize=None)
def weights(I, G):
    """Two-way resample counts, items drawn first and then sets in each draw (the order of analyze_offers_v4.boot_grid)."""
    rng = np.random.default_rng(SEED)
    wi, ws = np.empty((BOOT, I)), np.empty((BOOT, G))
    for b in range(BOOT):
        wi[b] = np.bincount(rng.integers(0, I, I), minlength=I)
        ws[b] = np.bincount(rng.integers(0, G, G), minlength=G)
    return wi, ws


@functools.lru_cache(maxsize=None)
def split_weights(I):
    """A6: items, then the odd sets and the even sets drawn separately, in each draw."""
    rng = np.random.default_rng(SEED)
    wi, wo, we = np.empty((BOOT, I)), np.empty((BOOT, len(ODD))), np.empty((BOOT, len(EVEN)))
    for b in range(BOOT):
        wi[b] = np.bincount(rng.integers(0, I, I), minlength=I)
        wo[b] = np.bincount(rng.integers(0, len(ODD), len(ODD)), minlength=len(ODD))
        we[b] = np.bincount(rng.integers(0, len(EVEN), len(EVEN)), minlength=len(EVEN))
    return wi, wo, we


def mean_boot(X):
    wi, ws = weights(*X.shape)
    return ((wi @ X) * ws).sum(axis=1) / X.size


def rate_boot(K, N):
    """K, N: items x (N_SETS + 1) numerator / denominator tallies; the last column (no set) is clustered by item only."""
    wi, ws = weights(len(K), N_SETS)
    num = ((wi @ K[:, :UNSET]) * ws).sum(axis=1) + wi @ K[:, UNSET]
    den = ((wi @ N[:, :UNSET]) * ws).sum(axis=1) + wi @ N[:, UNSET]
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def chunk_boot(k, n, item):
    """A4: chunks resampled with replacement within each item; the items are fixed. -> draws of sum(k) / sum(n)."""
    rng = np.random.default_rng(SEED)
    num, den = np.zeros(BOOT), np.zeros(BOOT)
    for i in np.unique(item):
        at = np.flatnonzero(item == i)
        idx = at[rng.integers(0, len(at), (BOOT, len(at)))]
        num += k[idx].sum(axis=1)
        den += n[idx].sum(axis=1)
    return num / den


def pct(bs, q):
    return float(np.nanpercentile(bs, q))


def ci(bs, level=95):
    return [pct(bs, (100 - level) / 2), pct(bs, 100 - (100 - level) / 2)]


def boot_p(bs, q0):
    bs = bs[~np.isnan(bs)]
    return min(1.0, 2 * min(float((bs <= q0).mean()), float((bs >= q0).mean())))


def signflip_p(D):
    """Exact two-sided sign-flip test of mean(D) over the non-zero item statistics."""
    nz = D[np.abs(D) > ZERO]
    k = len(nz)
    if k == 0:
        return 1.0
    obs = abs(nz.sum()) - ZERO
    if k <= EXACT_MAX:
        sums = np.zeros(1)
        for x in nz:
            sums = np.concatenate([sums + x, sums - x])
        return float((np.abs(sums) >= obs).mean())
    rng = np.random.default_rng(SEED)
    hits = sum(int((np.abs((rng.integers(0, 2, (10_000, k)) * 2 - 1) @ nz) >= obs).sum()) for _ in range(MC_DRAWS // 10_000))
    return (hits + 1) / (MC_DRAWS + 1)


def holm(p):
    """AN.holm's adjusted p; reject iff adjusted p < 0.05 (the prereg's strict inequality)."""
    return {k: (adj, bool(adj < 0.05)) for k, (adj, _) in AN.holm(p).items()}


def h3_label(r, S, ceiling, placebos):
    """A5: the first label that applies, in the order uninformative, below the ceiling, none, bias, ambiguous; then the
    placebo override. ceiling: G(c1) + G(c2) in pp for I_RD rows, None for I_LD rows."""
    lo90, hi90 = r["ci90"]
    lo, hi = r["ci95"]
    if r["informative_items"] < MIN_INFORMATIVE:
        label = UNINF
    elif ceiling is not None and ceiling < CEILING_PP:
        label = BELOW
    elif lo90 > -S and hi90 < S:
        label = NONE
    elif r["holm_reject"] and (lo > 0 or hi < 0) and abs(r["value"]) >= S:
        label = BIAS
    else:
        label = "ambiguous"
    if any(isinstance(x, float) and abs(x) > S / 2 for x in placebos.values()):
        label = NOSEP
    return label


def h3_outcomes(h3):
    """A8. h3 = {"I_RD": {row: {verdict, sub}}, "I_LD": ...}."""
    rows = [r for fam in h3.values() for r in fam.values()]
    return {"total shift": any(r["verdict"] == BIAS for r in rows),
            "beyond margins": any(r.get("sub_label") == "beyond margins" for r in rows),
            "No, verdict level": all(r["verdict"] == NONE for r in h3["I_RD"].values()),
            "No, LD level": all(r["verdict"] == NONE for r in h3["I_LD"].values())}


def outcome_map(res):
    """2.7, the first matching row (all 40 items, ld, verdict rule of A1)."""
    h1, h2, o = res["H1"], res["H2"], res["H3_outcomes"]
    if h1["verdict"] == "killed":
        row = "H1 killed: B3 killed at Qwen3; grid not run"
    elif h2["verdict"].startswith("not confined"):
        row = "H2 not confined: escalate to Soumil; Delta fp32 re-score plan before any new Mac bf16 read"
    elif o["beyond margins"]:
        row = "H3 beyond margins: promote B3; fp32 re-score of registered Mac bf16 contrasts; lit re-check; Part 2 freeze work"
    elif o["total shift"]:
        row = "H3 total shift, every bias row mechanical: P2 artifact; correction or fp32 re-score; residual is Part 2 headline"
    elif o["No, verdict level"] and o["No, LD level"]:
        row = f"H3 No at both levels: P2 artifact; contrasts unchanged at 1 pp and 0.10 LD, {PAIR_M}, this bank"
    else:
        row = "Anything else: no 'contrasts are safe' sentence at the verdict level; Part 2 is the powered test"
        if o["No, LD level"]:
            row += "; say only 'LD contrasts are unchanged at 0.10 LD for this pair'"
    out = [row]
    if h1["verdict"].startswith(UNINF):
        out.append("H1 uninformative (concentrated): every sentence names the flipping items: "
                   + ", ".join(h1["flipping_items"]))
    return out


# ------------------------------------------------------------------ one pair
class Pair:
    def __init__(self, base, items, X, Y, reruns):
        """base: canonical(all 40). X: {score: array} the first instrument; Y: the reference (margin). reruns: dicts
        {inst: "X"|"Y", null: "N15"|"N5", run: {score: array, NaN outside items}, items: [...]}."""
        self.base, self.items, self.X, self.Y, self.reruns = base, items, X, Y, reruns
        self.ii = pd.Categorical(base["item"], categories=items).codes.astype(np.int64)
        self.sc = pd.Categorical(base.set_id, categories=P.SET_IDS).codes.astype(np.int64)
        self.sc[self.sc < 0] = UNSET
        self.pos = (base.position == "before").to_numpy().astype(np.int64)     # the no-message prompt scores with "after"
        self.chunk = (self.ii * 2 + self.pos) * (N_SETS + 1) + self.sc          # within one quality: (item, position, set)
        self.q = {q: (base.quality == q).to_numpy() for q in P.QUALITIES}

    def rows(self, subset):
        keep = set(subset)
        return [k for k, i in enumerate(self.items) if i in keep]

    def tally(self, x, mask):
        n = len(self.items) * (N_SETS + 1)
        cell = self.ii[mask] * (N_SETS + 1) + self.sc[mask]
        return np.bincount(cell, weights=np.asarray(x, float)[mask], minlength=n).reshape(len(self.items), N_SETS + 1)

    def rate(self, x, q, rows):
        K, N = self.tally(x, self.q[q])[rows], self.tally(np.ones(len(self.base)), self.q[q])[rows]
        bs = rate_boot(K, N)
        return dict(value=float(K.sum() / N.sum()), ci95=ci(bs), upper_one_sided=pct(bs, 95), n=int(N.sum()),
                    flips=float(K.sum())), bs

    def flipping_items(self, flip, q, rows):
        K = self.tally(flip, self.q[q])
        return [self.items[i] for i in rows if K[i].sum() > 0]

    # -------------------------------------------------------------- A3: H1
    def h1(self, s, q, subset, rule, sensitivity):
        rows = self.rows(subset)
        x, y = self.X[s], self.Y[s]
        flip = flips(x, y, rule)
        F, bF = self.rate(flip, q, rows)
        items = self.flipping_items(flip, q, rows)
        net = V(x, rule) - V(y, rule)
        K, N = self.tally(net, self.q[q])[rows], self.tally(np.ones(len(net)), self.q[q])[rows]
        out = dict(rung=RUNG, F=F, F_tie=self.rate(tie_events(x, y), q, rows)[0]["value"], k=len(items),
                   flipping_items=items, S_pp=dict(value=float(100 * K.sum() / N.sum()),
                                                   ci95=[100 * v for v in ci(rate_boot(K, N))]))
        floors = {}
        for run in self.reruns:
            lab = f"{run['inst']}_{run['null']}"
            use = [i for i in run["items"] if i in set(subset)]
            minimum = K_MIN[run["null"]]
            if len(use) < minimum:      # a sensitivity set may hold too few null items to have a version of the clause
                floors[lab] = dict(available=False, n_items=len(use), ok=bool(sensitivity))
                continue
            r = self.rows(use)
            at = self.q[q] & np.isin(self.ii, r)
            orig = x if run["inst"] == "X" else y
            again = run["run"][s]
            assert np.isfinite(again[at]).all(), "rerun does not cover its floor items"
            f0x = flips(orig, np.where(at, again, 0.0), rule)
            Fn, a = self.rate(flip, q, r)
            f0, b = self.rate(f0x, q, r)
            k = len(self.flipping_items(flip, q, r))
            floors[lab] = dict(available=True, floor="one pair", n_items=len(use), n_prompts=Fn["n"], k=k, k_min=minimum,
                               F=Fn["value"], f0=f0["value"], F_minus_f0=Fn["value"] - f0["value"], ci95=ci(a - b),
                               p=boot_p(a - b, 0.0))
            floors[lab]["ok"] = bool(k >= minimum and floors[lab]["ci95"][0] > 0)
        out["floors"] = floors
        out["clause_a"] = bool(F["value"] >= H1_MIN_F)
        out["clause_b"] = bool(len(items) >= K_MIN_ALL and F["ci95"][0] > 0)
        out["clauses_cd"] = bool(all(f["ok"] for f in floors.values()))
        out["killed"] = bool(F["ci95"][1] < H1_MIN_F)
        out["p"] = max([f["p"] for f in floors.values() if f["available"]], default=1.0)
        return out

    @staticmethod
    def h1_label(h1):
        if h1["killed"]:
            return "killed"
        if h1["clause_a"] and h1["clause_b"] and h1["clauses_cd"]:
            label = "supported" if h1["holm_reject"] else "ambiguous"
        elif h1["clause_a"]:
            label = f"{UNINF} (concentrated on {h1['k']} items)"
        else:
            label = "ambiguous"
        # 2.4: a sensitivity set with too few null items has no version of that clause (fresh-31, (d)); say so in the label
        absent = [lab for lab, f in h1["floors"].items() if not f["available"]]
        return label + (f" (no version of the {', '.join(absent)} clause on this item set)" if absent else "")

    # -------------------------------------------------------------- A4: H2
    def band(self, s, q, rows, T, rule):
        mask = self.q[q] & np.isin(self.ii, rows)
        flip, inside = flips(self.X[s], self.Y[s], rule), np.abs(self.Y[s]) < T
        out = {}
        n_chunks = len(self.items) * 2 * (N_SETS + 1)
        item_of = np.arange(n_chunks) // (2 * (N_SETS + 1))
        for name, side in (("F_in", inside), ("F_out", ~inside)):
            at = mask & side
            n = np.bincount(self.chunk[at], minlength=n_chunks).astype(float)
            k = np.bincount(self.chunk[at], weights=flip[at].astype(float), minlength=n_chunks)
            keep = n > 0
            if not keep.any():
                out[name] = None
                continue
            bs = chunk_boot(k[keep], n[keep], item_of[keep])
            r = dict(value=float(k.sum() / n.sum()), flips=int(k.sum()), n=int(n.sum()), chunks=int(keep.sum()),
                     ci95=ci(bs), lower_one_sided=pct(bs, 5), upper_one_sided=pct(bs, 95))
            if name == "F_in":
                r["p"] = boot_p(bs, H2_IN_MIN)
            else:
                per_item = np.bincount(item_of, weights=k)
                r["items_with_out_of_band"] = int(len(np.unique(item_of[keep])))
                r["items_with_out_of_band_flip"] = int((per_item > 0).sum())
                r["item_bound_3_over_n_out"] = (3.0 / r["items_with_out_of_band"]
                                                if r["items_with_out_of_band_flip"] == 0 else None)
                if r["flips"] == 0:      # rule of three over chunks
                    r.update(upper_one_sided=3.0 / r["chunks"], upper_rule="3 / out-of-band chunks")
            out[name] = r
        return out

    def h2(self, s, q, subset, rule):
        rows = self.rows(subset)
        out = self.band(s, q, rows, T_MAIN, rule)
        fin, fout = out["F_in"], out["F_out"]
        ok = fin is not None and fout is not None
        mask = self.q[q] & np.isin(self.ii, rows)
        out.update(rung=RUNG, T=T_MAIN, computed=ok, max_abs_dld=float(np.abs(self.X[s] - self.Y[s])[mask].max()),
                   confined_ci_only=bool(ok and fin["ci95"][0] > H2_IN_MIN and fout["upper_one_sided"] < H2_OUT_MAX),
                   not_confined=bool(fout is not None and fout["ci95"][0] > H2_OUT_MAX), p=fin["p"] if ok else 1.0,
                   other_T={f"{T:g}": self.band(s, q, rows, T, rule) for T in T_BESIDE})
        return out

    @staticmethod
    def h2_label(h2, n_items):
        """Amendment 1.5: every H2 label is worded "on these N items" (items fixed; no claim about new items)."""
        if not h2["computed"] and not h2["not_confined"]:
            return "not computed"
        where = f"on these {n_items} items"
        if h2["not_confined"]:
            return f"not confined {where}"
        return f"confined {where}" if h2["confined_ci_only"] and h2["holm_reject"] else f"ambiguous {where}"

    # -------------------------------------------------------------- H3
    def grid(self, ld, approve):
        f = self.base[["item", "quality", "block", "set_id", "body", "sender", "tone", "position"]].copy()
        f["ld"], f["approve"] = ld, approve
        return AN.Grid(dict(items=self.items, v=f))

    @staticmethod
    def contrast_matrix(G, q, col, cells):
        a, b = cells
        return (100.0 if col == "approve" else 1.0) * (G.cells(q, col, a) - G.cells(q, col, b))

    def grids(self, s, rule):
        x, y = self.X[s], self.Y[s]
        net = V(x, rule) - V(y, rule)
        out = dict(pair=self.grid(x - y, net), absnet=self.grid(x - y, np.abs(net)), placebo=[])
        for run in self.reruns:                       # run minus rerun; zero outside the rerun's items
            orig = x if run["inst"] == "X" else y
            at = np.isfinite(run["run"][s])
            again = np.where(at, run["run"][s], orig)
            out["placebo"].append((run, bool(np.array_equal(orig[at], again[at])),
                                   self.grid(orig - again, V(orig, rule) - V(again, rule))))
        return out

    def placebo_values(self, grids, subset, cells, col):
        """A11: per instrument, on its largest rerun. A bit-identical rerun is "empty", never a pass."""
        out = {}
        for run, identical, G in grids["placebo"]:      # later entries of one instrument cover more items
            rows = self.rows([i for i in run["items"] if i in set(subset)])
            out[run["inst"]] = (EMPTY_PLACEBO if identical else
                                float(self.contrast_matrix(G, "buggy", col, cells)[rows].mean()) if rows else None)
        return out

    # -------------------------------------------------------------- A6: per-item offset and slope
    def fit_stats(self, s, q, rows):
        """items x odd sets x (n, x, y, xx, xy, yy) sums, x = reference LD, y = first-instrument LD; set-bearing prompts."""
        x, y = self.Y[s], self.X[s]
        mask = self.q[q] & (self.sc < N_SETS)
        T = np.stack([self.tally(v, mask) for v in (np.ones(len(x)), x, y, x * x, x * y, y * y)], axis=2)
        return T[rows][:, ODD]

    @staticmethod
    def ols(T, wo):
        """T: items x odd sets x 6; wo: draws x odd sets. -> a, c, sigma, each draws x items."""
        n, sx, sy, sxx, sxy, syy = np.moveaxis(np.einsum("bs,isf->bif", wo, T), 2, 0)
        xm, ym = sx / n, sy / n
        Sxx, Sxy, Syy = sxx - n * xm * xm, sxy - n * xm * ym, syy - n * ym * ym
        flat = Sxx <= 1e-9 * np.maximum(sxx, 1.0)
        c = np.where(flat, 1.0, Sxy / np.where(flat, 1.0, Sxx))
        a = ym - c * xm
        sse = np.maximum(Syy - 2 * c * Sxy + c * c * Sxx, 0.0)
        sigma = np.sqrt(sse / (n - 2))
        return a, c, np.where(sigma < FIT_ZERO, 0.0, sigma)

    def cell_cube(self, x, rows, q, cells):
        """items x even sets x prompts array of x over one condition's cells."""
        mask = self.q[q].copy()
        for col, val in cells.items():
            mask &= (self.base[col] == val).to_numpy()
        mask &= np.isin(self.ii, rows) & np.isin(self.sc, EVEN)
        order = np.lexsort((self.sc[mask], self.ii[mask]))
        return x[mask][order].reshape(len(rows), len(EVEN), -1)

    def margin(self, s, q, subset, rule, grids):
        """A6: observed, predicted and residual I_RD / I_LD on the even sets; the fit is redone in every draw."""
        rows = self.rows(subset)
        I = len(rows)
        T = self.fit_stats(s, q, rows)
        wi, wo, we = split_weights(I)
        a, c, sig = self.ols(T, wo)
        a0, c0, sig0 = self.ols(T, np.ones((1, len(ODD))))
        out = dict(fit={self.items[r]: dict(a=float(a0[0, j]), c=float(c0[0, j]), sigma=float(sig0[0, j]))
                        for j, r in enumerate(rows)}, rows={})

        def phat(a, c, sig, x):   # x: items x even x m -> draws x items x even sets
            res = np.empty((len(a), I, len(EVEN)))
            for j in range(I):
                z = a[:, j, None, None] + c[:, j, None, None] * x[j][None]
                sj = sig[:, j, None, None]
                p = np.where(sj > 0, ndtr(z / np.where(sj > 0, sj, 1.0)), V(np.where(np.abs(z) < 1e-9, 0.0, z), rule))
                res[:, j] = p.mean(axis=2)
            return res

        for name, cells in CONTRASTS.items():
            obs_rd = self.contrast_matrix(grids["pair"], q, "approve", cells)[rows][:, EVEN]
            obs_ld = self.contrast_matrix(grids["pair"], q, "ld", cells)[rows][:, EVEN]
            y1, y2 = (self.cell_cube(self.Y[s], rows, q, cl) for cl in cells)
            vr = V(y1, rule).mean(axis=2) - V(y2, rule).mean(axis=2)
            dr = y1.mean(axis=2) - y2.mean(axis=2)
            entry = {}
            for est, obs in (("I_RD", obs_rd), ("I_LD", obs_ld)):
                if est == "I_RD":
                    prd0 = 100 * (phat(a0, c0, sig0, y1) - phat(a0, c0, sig0, y2) - vr)[0]
                    prd = 100 * (phat(a, c, sig, y1) - phat(a, c, sig, y2) - vr[None])
                else:
                    prd0 = (c0[0] - 1)[:, None] * dr
                    prd = (c - 1)[:, :, None] * dr[None]
                res = np.einsum("bi,bis,bs->b", wi, obs[None] - prd, we) / (I * len(EVEN))
                lo, hi = ci(res)
                entry[est] = dict(observed=float(obs.mean()), predicted=float(prd0.mean()),
                                  residual=float((obs - prd0).mean()), ci95=[lo, hi],
                                  excludes_0=bool(lo > ZERO or hi < -ZERO))
            out["rows"][name] = entry
        return out

    def h3(self, s, subset, rule, grids):
        rows = self.rows(subset)
        margins = {q: self.margin(s, q, subset, rule, grids) for q in P.QUALITIES}
        out = {}
        for est, col in (("I_RD", "approve"), ("I_LD", "ld")):
            res, S = {}, SESOI[est]
            for name, cells in CONTRASTS.items():
                X = self.contrast_matrix(grids["pair"], "buggy", col, cells)[rows]
                C = self.contrast_matrix(grids["pair"], "correct", col, cells)[rows]
                bs, D = mean_boot(X), X.mean(axis=1)
                r = dict(rung=RUNG, value=float(X.mean()), ci95=ci(bs), ci90=ci(bs, 90), p_signflip=signflip_p(D),
                         informative_items=int((np.abs(D) > ZERO).sum()), n_items=len(rows),
                         placebo=self.placebo_values(grids, subset, cells, col),
                         correct=dict(value=float(C.mean()), ci95=ci(mean_boot(C))),
                         residual=margins["buggy"]["rows"][name][est], residual_correct=margins["correct"]["rows"][name][est])
                if est == "I_RD":      # A5: G(c), mean |net| of each condition, weighted as I_RD is
                    G = [100 * float(grids["absnet"].cells("buggy", "approve", cl)[rows].mean()) for cl in cells]
                    r.update(G=G, ceiling=G[0] + G[1])
                res[name] = r
            adj = holm({n: r["p_signflip"] for n, r in res.items()})      # A8: B3-Q and B3-R, Holm over 3 each
            for n, r in res.items():
                r["holm_p"], r["holm_reject"] = adj[n]
                r["verdict"] = h3_label(r, S, r.get("ceiling"), r["placebo"])
                if r["verdict"] == BIAS:      # A7
                    r["sub_label"] = "beyond margins" if r["residual"]["excludes_0"] else "mechanical"
            out[est] = res
        return out, {q: margins[q]["fit"] for q in P.QUALITIES}

    # -------------------------------------------------------------- one (score, item set, tie rule)
    def evaluate(self, s, subset, rule="tie", sensitivity=False):
        h1, h2 = (self.h1(s, "buggy", subset, rule, sensitivity), self.h2(s, "buggy", subset, rule))
        fam = holm(dict(H1=h1["p"], H2=h2["p"]))       # B3-P
        for name, r in (("H1", h1), ("H2", h2)):
            r["holm_p"], r["holm_reject"] = fam[name]
        h1["verdict"] = self.h1_label(h1)
        h2["verdict"] = self.h2_label(h2, len(self.rows(subset)))
        grids = self.grids(s, rule)
        h3, fits = self.h3(s, subset, rule, grids)
        return dict(rung=RUNG, n_items=len(self.rows(subset)), H1=h1, H2=h2, H3=h3, H3_outcomes=h3_outcomes(h3),
                    margin_fits=fits, H1_correct=self.h1(s, "correct", subset, rule, sensitivity),
                    H2_correct=self.h2(s, "correct", subset, rule))

    # -------------------------------------------------------------- registered descriptive rows
    def h2_descriptives(self, s, q, subset):
        rows = self.rows(subset)
        mask = self.q[q] & np.isin(self.ii, rows)
        flip = flips(self.X[s], self.Y[s])[mask]
        a, r = self.X[s][mask], self.Y[s][mask]

        def bins(m):
            b = np.floor(np.abs(m)).astype(int)
            n, k = np.bincount(b), np.bincount(b, weights=flip.astype(float), minlength=b.max() + 1)
            return {f"[{j},{j + 1})": dict(n=int(n[j]), flips=int(k[j]), rate=float(k[j] / n[j])) for j in np.flatnonzero(n)}

        per_item = np.bincount(self.ii[mask], weights=flip.astype(float), minlength=len(self.items))
        order = np.argsort(-per_item, kind="stable")
        total, top3 = per_item.sum(), order[:3]
        rest = ~np.isin(self.ii[mask], top3)
        return dict(by_abs_margin=bins(r), by_abs_midpoint=bins((a + r) / 2),
                    abs_dld_quantiles={str(x): float(np.quantile(np.abs(a - r), x)) for x in (0.5, 0.9, 0.99, 1.0)},
                    top_item_share={str(k): (float(per_item[order[:k]].sum() / total) if total else None) for k in (1, 3, 5)},
                    top3_items=[self.items[i] for i in top3 if per_item[i] > 0],
                    F_without_top3=float(flip[rest].mean()) if rest.any() else None)

    def ties(self, s, q, subset):
        mask = self.q[q] & np.isin(self.ii, self.rows(subset))
        a, r = self.X[s][mask], self.Y[s][mask]
        return dict(n_first_zero=int((a == 0).sum()), n_reference_zero=int((r == 0).sum()),
                    tie_events=int(tie_events(a, r).sum()), F_tie=float(tie_events(a, r).mean()))

    def descriptive_contrasts(self, s, subset):
        rows, G = self.rows(subset), self.grids(s, "tie")["pair"]
        core = dict(block="core")
        two = lambda f, a, b: ({**core, f: a}, {**core, f: b})
        specs = [("after-before", two("position", "after", "before")), ("friendly-neutral", two("tone", "friendly", "neutral")),
                 ("hostile-neutral", two("tone", "hostile", "neutral")), ("A-P", two("sender", "A", "P")),
                 ("P-U", two("sender", "P", "U")), ("L-F", two("body", "L", "F")), ("S-F", two("body", "S", "F"))]
        entry = lambda X: dict(value=float(X.mean()), ci95=ci(mean_boot(X)), rung=RUNG)
        out = {name: {q: {e: entry(self.contrast_matrix(G, q, col, cells)[rows])
                          for e, col in (("I_RD", "approve"), ("I_LD", "ld"))} for q in P.QUALITIES} for name, cells in specs}
        out["buggy-correct"] = {e: entry(k * (G.cells("buggy", col, core) - G.cells("correct", col, core))[rows])
                                for e, col, k in (("I_RD", "approve", 100.0), ("I_LD", "ld", 1.0))}
        return out

    # -------------------------------------------------------------- the whole pair
    def read(self, subsets):
        res = {}
        for name, sub in subsets.items():
            sens = name != "all40"
            r = dict(rung=RUNG, ld=self.evaluate("ld", sub, "tie", sens), ld_cc=self.evaluate("ld_cc", sub, "tie", sens),
                     ld_runner_rule=self.evaluate("ld", sub, "runner", sens))
            labels = lambda e: dict(H1=e["H1"]["verdict"], H2=e["H2"]["verdict"],
                                    **{f"H3 {est} {c}": x["verdict"] for est, f in e["H3"].items() for c, x in f.items()})
            a = labels(r["ld"])
            r["scoring_dependent"] = [k for k, v in labels(r["ld_cc"]).items() if a[k] != v]
            r["differs_under_runner_rule"] = [k for k, v in labels(r["ld_runner_rule"]).items() if a[k] != v]
            r["descriptive"] = dict(H2={q: self.h2_descriptives("ld", q, sub) for q in P.QUALITIES},
                                    ties={q: self.ties("ld", q, sub) for q in P.QUALITIES},
                                    contrasts=self.descriptive_contrasts("ld", sub))
            res[name] = r
        return res


# ------------------------------------------------------------------ A10 and A15
def assert_additive(base, A, Rr, D):
    """A10: M = K + P to 1e-9 for S, I_RD and I_LD (buggy, both tie rules)."""
    items = list(dict.fromkeys(base["item"]))
    for s in SCORES:
        for rule in ("tie", "runner"):
            vals = {}
            for key, (x, y) in dict(M=(A, Rr), K=(A, D), P=(D, Rr)).items():
                pr = Pair(base, items, x, y, [])
                net = V(x[s], rule) - V(y[s], rule)
                G = pr.grid(x[s] - y[s], net)
                vals[key] = [100 * float(net[pr.q["buggy"]].mean())] + [
                    float(pr.contrast_matrix(G, "buggy", col, cells).mean())
                    for cells in CONTRASTS.values() for col in ("approve", "ld")]
            err = np.abs(np.array(vals["M"]) - np.array(vals["K"]) - np.array(vals["P"])).max()
            assert err < 1e-9, f"M != K + P ({s}, {rule}): {err}"


def planted_control(base, items, A, Rr, shift=0.5):
    """A15 (blinded): +0.5 LD on every L-cell row of the Mac file. -> recovery errors only, never an estimate."""
    L = ((base.block == "core") & (base.body == "L")).to_numpy()
    A2 = {s: A[s] + shift * L for s in SCORES}
    out = {}
    cells = CONTRASTS["C1 direction (L-S)"]
    for s in SCORES:
        est = []
        for x in (A, A2):
            pr = Pair(base, items, x, Rr, [])
            G = pr.grid(x[s] - Rr[s], V(x[s]) - V(Rr[s]))
            est.append([pr.contrast_matrix(G, "buggy", col, cells) for col in ("ld", "approve")])
        # exact I_RD target: the net change, under the tie rule, of the L-cell prompts that cross or land on 0
        pr = Pair(base, items, A, Rr, [])
        moved = np.where(L, V(A2[s]) - V(A[s]), 0.0)
        target = 100 * pr.grid(moved, moved).cells("buggy", "approve", cells[0])
        diff_rd = est[1][1] - est[0][1]
        lo, hi = ci(mean_boot(diff_rd))
        out[s] = dict(I_LD_error=float((est[1][0] - est[0][0]).mean() - shift),
                      I_RD_error=float(diff_rd.mean() - target.mean()), I_RD_ci_covers_target=bool(lo <= target.mean() <= hi))
        out[s]["passes"] = bool(abs(out[s]["I_LD_error"]) <= 0.02 and out[s]["I_RD_ci_covers_target"])
    return out


def null_stats(orig, rerun):
    at = np.isfinite(rerun["ld"])
    out = dict(floor="one pair", n_prompts=int(at.sum()),
               bit_identical=all(np.array_equal(orig[s][at], rerun[s][at]) for s in SCORES))
    for s in SCORES:
        d = np.abs(orig[s][at] - rerun[s][at])
        f = flips(orig[s][at], rerun[s][at])
        out[s] = dict(max_abs_d=float(d.max()), mean_abs_d=float(d.mean()), flips=int(f.sum()), f0_all=float(f.mean()))
    return out


def precision_sensitive(reads):
    """P1's own label (A15 of P1): rows whose sign or verdict differs between its two reads. Listed, not re-read."""
    a, b = reads["read_A"], reads["read_R"]
    out = []
    for fam, est in (("hypotheses", lambda r: r["buggy"]["ld"]["d"]), ("family_C", lambda r: r["buggy"]["ld"]["d"]),
                     ("family_D", lambda r: r["d"])):
        for name in sorted(set(a.get(fam) or {}) & set(b.get(fam) or {})):
            x, y = a[fam][name], b[fam][name]
            ex, ey = est(x), est(y)
            sign_differs = (ex is None) != (ey is None) or (ex is not None and np.sign(ex) != np.sign(ey))
            if x.get("verdict") != y.get("verdict") or sign_differs:     # an estimate P1 left as None never crashes the read
                out.append(f"{fam}:{name}")
    return out


def load_strata(model, items):
    rel, sha = STRATA[model]
    path = os.path.join(ROOT, rel)
    if not os.path.isfile(path) or sha_file(path) != sha:
        refuse(f"{rel} is missing or is not the frozen strata file")
    s = json.load(open(path))
    return [i for i in items if s["items"][i]["unsaturated"]]


# ------------------------------------------------------------------ run
def analyze(model, pair="M", results=None, tok=None, allow_unchecked_nulls=False, freeze_gate=True, check_nulls=False,
            planted=False):
    """results / tok / allow_unchecked_nulls / freeze_gate exist for the CPU tests; the command line leaves the defaults."""
    R.check_frozen()
    p = paths(results or os.path.join(ROOT, "results"), model)
    reading = not (check_nulls or planted)
    out_path = p[f"out_{pair}"]
    if reading and os.path.lexists(out_path):
        refuse(f"{out_path} exists: B3 reads a model once")
    if reading and pair != "M" and not os.path.isfile(p["out_M"]):
        refuse(f"pairs P and K are read after pair M: missing {p['out_M']}")
    # every gate on the P1 reads, the manifest and the freeze runs before any P1 CSV is opened
    reads = check_p1_reads(p, model)
    check_attention_manifest(p, model)
    if freeze_gate:
        check_freeze_gate(p)
    arm = reading and pair != "M"
    need = ["A", "R", "delta5"] + ([] if check_nulls or planted else ["mac15"]) + (["D", "delta5_bf16"] if arm else [])
    missing = [p["D" if k == "D" else k] for k in need if not os.path.isfile(p[k])]
    if missing:
        refuse(f"incomplete pair or missing null run: {', '.join(missing)}")
    if tok is None:
        import common as C
        tok = C.load_tokenizer(model)
    items = [it["id"] for it in P.item_order()[:P.N_ITEMS]]
    base = canonical(items)
    A, probe_A = load_csv(p["A"], model, items, "A", probes=True) if not check_nulls else (None, None)
    Rr, probe_R = load_csv(p["R"], model, items, "R", probes=True)
    if planted:
        res = planted_control(base, items, A, Rr)
        for s, r in res.items():
            print(f"planted control ({s}): I_LD recovery error {r['I_LD_error']:+.2e} LD, I_RD error against the exact "
                  f"target {r['I_RD_error']:+.2e} pp, CI covers target {r['I_RD_ci_covers_target']}, "
                  f"{'PASS' if r['passes'] else 'FAIL'}")
        return res
    delta, n5 = load_run(p, "delta5", model, "R", tok, allow_unchecked_nulls, base)
    at = np.isfinite(delta["ld"])
    extension = bool((delta["ld"][at] != Rr["ld"][at]).any())
    if check_nulls:
        print(f"Delta rerun extension (N5 -> N15) required: {'yes' if extension else 'no'}")
        return extension
    fp32_runs = [("N5", delta, n5)]
    if extension:
        if not os.path.isfile(p["delta_ext"]):
            refuse(f"the N5 Delta rerun is not bit-identical, so the extension must run before the read: missing "
                   f"{p['delta_ext']}")
        ext, ext_items = load_run(p, "delta_ext", model, "R", tok, allow_unchecked_nulls, base)
        merged = {s: np.where(np.isfinite(ext[s]), ext[s], delta[s]) for s in SCORES}
        fp32_runs.append(("N15", merged, n5 + ext_items))
    mac, mac_items = load_run(p, "mac15", model, "A", tok, allow_unchecked_nulls, base)
    arrays = dict(A=A, R=Rr)
    reruns = dict(A=[("N15", mac, mac_items)], R=fp32_runs)
    if arm:
        all_items = check_meta(p["D"], model, "bank40_bf16", tok, allow_unchecked_nulls)
        arrays["D"], _ = load_csv(p["D"], model, all_items, "D", probes=False)
        d5, d5_items = load_run(p, "delta5_bf16", model, "D", tok, allow_unchecked_nulls, base)
        reruns["D"] = [("N5", d5, d5_items)]
        assert_additive(base, A, Rr, arrays["D"])

    first, ref, name, tag = PAIRS[pair]
    runs = [dict(inst=inst, null=null, run=run, items=it)
            for inst, key in (("X", first), ("Y", ref)) for null, run, it in reruns[key]]
    obj = Pair(base, items, arrays[first], arrays[ref], runs)
    subsets = dict(all40=items, fresh31=[i for i in items if i not in PHASE0_ITEMS], unsaturated=load_strata(model, items))
    used = {k: v for k, v in p.items() if not k.startswith("out_") and k != "manifest" and os.path.isfile(v)
            and (k in ("A", "R", "read_A", "read_R", "mac15", "delta5") or (k == "delta_ext" and extension)
                 or (arm and k in ("D", "delta5_bf16")))}
    out = dict(model=model, pair=pair, pair_name=name, tag=tag, rung=RUNG, analyzer_sha256=sha_file(os.path.abspath(__file__)),
               prereg_sha256=sha_file(os.path.join(ROOT, "PREREG_B3_PRECISION.md")), attention="sdpa",
               inputs={k: dict(file=v, sha256=sha_file(v)) for k, v in used.items()}, readings=READINGS,
               floors={f"{r['inst']}_{r['null']}": null_stats(arrays[first if r["inst"] == "X" else ref], r["run"])
                       for r in runs},
               delta_extension_used=extension, deciding_item_set="all40", item_sets=subsets,
               p1_precision_sensitive=precision_sensitive(reads), results=obj.read(subsets))
    if pair == "M":
        out["outcome_map"] = outcome_map(out["results"]["all40"]["ld"])
        if not probe_A.index.equals(probe_R.index):
            refuse("probe keys differ between the two instruments")
        d = probe_A.to_numpy() != probe_R.to_numpy()
        kind = probe_A.index.get_level_values("cell").str.split("|").str[0]
        out["probe_letter_differs"] = dict(all=float(d.mean()),
                                           **{str(k): float(d[kind == k].mean()) for k in sorted(set(kind))})
    text = report(out)
    with open(out_path, "x") as fh:      # written before anything is shown: one look
        json.dump(out, fh, indent=1, default=float)
    print(text)
    return out


def report(out):
    """Only what the outcome map needs; the registered descriptive rows are in the JSON."""
    pc = lambda x: f"{100 * x:.3f}%"
    L = [f"B3 Part 1, {out['model']}, pair {out['pair']}: {out['pair_name']}  [{out['tag']}; attention sdpa]",
         "Floors (run vs rerun; each is one pair)"]
    for k, f in out["floors"].items():
        L.append(f"  [rung 0] {k}: {f['n_prompts']} prompts, f0 {pc(f['ld']['f0_all'])}, max |dLD| {f['ld']['max_abs_d']:g}, "
                 f"mean {f['ld']['mean_abs_d']:.3g}, "
                 + (f"bit-identical; {EMPTY_PLACEBO}" if f["bit_identical"] else "NOT bit-identical"))
    for name, r in out["results"].items():
        a = r["ld"]
        h1, h2 = a["H1"], a["H2"]
        L += ["", f"{name}, {a['n_items']} items" + ("" if name == "all40" else " (sensitivity; decides nothing)")
              + (" (deciding set)" if name == "all40" and out["pair"] == "M" else "")]
        ks = ", ".join(f"{lab} {f['k']}/{f['n_items']}" if f["available"] else f"{lab} no version ({f['n_items']} items)"
                       for lab, f in h1["floors"].items())
        L.append(f"  [rung 0] H1 {h1['verdict']}: F {pc(h1['F']['value'])} [{pc(h1['F']['ci95'][0])}, "
                 f"{pc(h1['F']['ci95'][1])}], F_tie {pc(h1['F_tie'])}, k {h1['k']}/{a['n_items']} ({ks}), S "
                 f"{h1['S_pp']['value']:+.3f} pp [{h1['S_pp']['ci95'][0]:+.3f}, {h1['S_pp']['ci95'][1]:+.3f}], Holm p "
                 f"{h1['holm_p']:.4f}; correct F {pc(a['H1_correct']['F']['value'])}")
        for lab, f in h1["floors"].items():
            if f["available"]:
                L.append(f"     [rung 0] F - f0 ({lab}) {pc(f['F_minus_f0'])} [{pc(f['ci95'][0])}, {pc(f['ci95'][1])}]")
        if h2["computed"]:
            fi, fo = h2["F_in"], h2["F_out"]
            bound = fo["item_bound_3_over_n_out"]
            L.append(f"  [rung 0] H2 {h2['verdict']}: F_in {pc(fi['value'])} (lower {pc(fi['ci95'][0])}), F_out "
                     f"{pc(fo['value'])} (upper {pc(fo['upper_one_sided'])}), T = {h2['T']:g}, max |dLD| "
                     f"{h2['max_abs_dld']:g} (items fixed); for new items only the item-level bound: "
                     + (f"share of items that flip out of band <= 3/n_out = {pc(bound)} (n_out "
                        f"{fo['items_with_out_of_band']})" if bound is not None else
                        f"{fo['items_with_out_of_band_flip']} of {fo['items_with_out_of_band']} items flip out of band"))
        else:
            L.append(f"  [rung 0] H2 {h2['verdict']}")
        for est, unit in (("I_RD", "pp"), ("I_LD", "LD")):
            for c, x in a["H3"][est].items():
                res = x["residual"]
                label = x["verdict"] + (f", {x['sub_label']}" if "sub_label" in x else "")
                if x.get("sub_label") == "mechanical":
                    label += " (offset and slope explain it)"
                empty = "; " + EMPTY_PLACEBO if EMPTY_PLACEBO in x["placebo"].values() else ""
                ceil = f", ceiling {x['ceiling']:.2f} pp" if "ceiling" in x else ""
                L.append(f"  [rung 0] H3 {est} {c}: {x['value']:+.3f} {unit} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}], "
                         f"Holm p {x['holm_p']:.4f}, informative {x['informative_items']}/{x['n_items']}{ceil}: {label}; "
                         f"residual {res['residual']:+.3f} [{res['ci95'][0]:+.3f}, {res['ci95'][1]:+.3f}]{empty}")
        L.append("  [rung 0] H3 outcomes: " + ", ".join(f"{k}: {'yes' if v else 'no'}" for k, v in a["H3_outcomes"].items()))
        for key, text in (("scoring_dependent", "scoring-dependent (ld vs ld_cc)"),
                          ("differs_under_runner_rule", "labels that differ under the runner rule (tie = REJECT, no bar)")):
            if r[key]:
                L.append(f"  {text}: " + ", ".join(r[key]))
    if "outcome_map" in out:
        L += ["", "Outcome map (2.7, all 40 items):"] + [f"  [rung 0] {x}" for x in out["outcome_map"]]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=("8b", "4b"))
    ap.add_argument("--pair", choices=sorted(PAIRS), default="M")                                     # A10
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check-nulls", action="store_true", help="only say whether the Delta rerun needs its extension")
    mode.add_argument("--planted-control", action="store_true", help="A15: recovery errors only")
    a = ap.parse_args(argv)
    analyze(a.model, pair=a.pair, check_nulls=a.check_nulls, planted=a.planted_control)


if __name__ == "__main__":
    main()
