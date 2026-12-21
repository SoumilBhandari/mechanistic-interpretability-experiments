"""i0s_run: run setup shared by the DESIGN_I0 3.10 scripts (model / tiny smoke model, items, directions, validity gate, output dir).
Importable; does not parse argv. Smoke runs: tiny random CPU Qwen3 (< 1 MB), the real tokenizer, synthetic random directions
(flagged smoke), 3-4 items, outputs to a scratch directory (never results/)."""
import sys, os, json, time, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
import common as _c
from common import ROOT, seed_all, manifest, load
import i0_lib as lib
import i0s_lib as L

RES = f"{ROOT}/results"


class Run:
    pass


def add_common_args(ap):
    ap.add_argument("model", nargs="?", default="4b")
    ap.add_argument("--smoke", action="store_true", help="tiny random CPU model + synthetic directions, 3-4 items, outputs to a scratch dir")
    ap.add_argument("--out", default=None, help="output directory (default results/; smoke: $TMPDIR/i0s_smoke)")
    ap.add_argument("--dirs", default=None, help="i0_dirs_*.pt (default results/i0_dirs_<model>.pt)")
    ap.add_argument("--force-invalid", action="store_true", help="run r although the validity gate fails (every output flagged invalid_r); smoke dirs are still refused")
    ap.add_argument("--n-items", type=int, default=0, help="debug: limit the number of items")
    ap.add_argument("--n-rand", type=int, default=20)
    ap.add_argument("--placebo-tol", type=float, default=None, help="max |dLD| between the two p0 slots (default 0.0 on CPU, 0.13 on GPU bf16)")


def setup(args, need_dirs=True):
    seed_all(0)
    R = Run(); R.t0 = time.time(); R.args = args; R.SM = bool(args.smoke); R.name = args.model
    R.tag = args.model + ("_smoke" if R.SM else "")
    R.out = args.out or (os.path.join(tempfile.gettempdir(), "i0s_smoke") if R.SM else RES)
    os.makedirs(R.out, exist_ok=True)
    if R.SM:
        _c.DEV = "cpu"
        from transformers import AutoTokenizer
        R.tok = AutoTokenizer.from_pretrained(_c.MODELS[args.model], revision=_c.REVISIONS[args.model]); R.tok.padding_side = "left"
        R.model = lib.tiny_model(R.tok)
    else:
        R.tok, R.model = load(args.model)
    tr, te, nu = L.split_items()
    if R.SM: tr, te, nu = tr[:3], te[:4], te[:4:3] or te[:1]
    if args.n_items: tr, te, nu = tr[:args.n_items], te[:args.n_items], nu[:max(1, args.n_items // 3)]
    R.train, R.test, R.null = tr, te, nu
    R.placebo_tol = args.placebo_tol if args.placebo_tol is not None else (0.0 if R.SM else 0.13)
    R.invalid, R.why, R.gate_json, R.dpath = False, [], None, None
    R.D = None
    if need_dirs:
        if R.SM:
            g = torch.Generator().manual_seed(0); d = R.model.config.hidden_size
            R.D = dict(r_unit=L.unit(torch.randn(d, generator=g)), r=torch.randn(d, generator=g) * 3, r_meta=dict(layer=2, pos=-1),
                       h_unit=L.unit(torch.randn(d, generator=g)), h_meta=dict(layer=2), b_rev_unit=L.unit(torch.randn(d, generator=g)), b_meta=dict(layer=2),
                       rand_iso=L.unit(torch.randn(2, d, generator=g)), rand_shuf=L.unit(torch.randn(2, d, generator=g)), a=None)
            R.invalid, R.why = True, ["smoke: synthetic random directions (no validity file)"]
        else:
            R.dpath = args.dirs or f"{RES}/i0_dirs_{args.model}.pt"
            if not os.path.exists(R.dpath): raise SystemExit(f"{R.dpath} missing: run src/i0_directions.py first")
            R.invalid, R.why, R.gate_json = L.validity_gate(R.dpath, False)       # raises SystemExit for smoke dirs
            if R.invalid and not args.force_invalid:
                print("r validity gate FAILED:", R.why, "-> KS2: r gets no B verdict; h and b run as labelled secondaries", flush=True)
            elif R.invalid:
                print("WARNING --force-invalid: r run although", R.why, flush=True)
            R.D = torch.load(R.dpath, weights_only=False)
    R.r_valid = bool(not R.invalid)
    R.Lstar = R.D["r_meta"]["layer"] if R.D is not None else 2
    R.nL = len(R.model.model.layers)
    csv = f"{RES}/behavior_{args.model}_shihist.csv"
    R.shihist = pd.read_csv(csv) if os.path.exists(csv) else None
    bank = f"{RES}/behavior_shitacit_{args.model}.csv"
    R.bank = pd.read_csv(bank) if os.path.exists(bank) else None
    if R.bank is not None:                      # 3.10.1 R4: a_dec is fit on train-wording factorial cells only (kind == bank, id ending 'a'); controls and test wordings never leave this function
        _cat = L.catalog()
        _ok = R.bank.vid.map(lambda v: v in _cat and _cat[v]["kind"] == "bank" and _cat[v]["wording"] == "train" and str(v).endswith("a"))
        print(f"[{R.tag}] bank csv: {int(_ok.sum())}/{len(R.bank)} rows kept for the a_dec fit (factorial cells, train wording only)", flush=True)
        R.bank_full = R.bank; R.bank = R.bank[_ok].copy()
    R.classes = json.load(open(f"{RES}/i0s_classes_{args.model}.json")) if os.path.exists(f"{RES}/i0s_classes_{args.model}.json") else None
    return R


def el(R): return f"{time.time() - R.t0:.0f}s"


def jdump(obj, path):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)): return o.item()
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, torch.Tensor): return o.tolist()
        if isinstance(o, (set, tuple)): return list(o)
        return str(o)
    json.dump(obj, open(path, "w"), indent=1, default=conv)


def save_pass(npz, name, res):
    for k in ("ld", "lpA", "lpR", "top1"):
        npz[f"{name}__{k}"] = res[k]


def load_core(R, prefix="i0s_signpost"):
    """Load the CORE-S rows + passes written by i0s_signpost (for i0s_factorial)."""
    p = os.path.join(R.out, f"{prefix}_{R.tag}")
    if not (os.path.exists(p + ".json") and os.path.exists(p + ".npz")):
        raise SystemExit(f"{p}.json/.npz missing: run src/i0s_signpost.py first")
    J = json.load(open(p + ".json")); Z = np.load(p + ".npz", allow_pickle=False)
    df = pd.read_csv(os.path.join(R.out, f"i0s_rows_{R.tag}.csv"))
    return J, {k: Z[k] for k in Z.files}, df
