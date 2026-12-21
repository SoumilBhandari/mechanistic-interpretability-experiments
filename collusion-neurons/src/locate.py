"""D2 localisation: where is the accept/refuse decision written vs read, and why does steering work while ablation fails?

Hypotheses (LITERATURE_REVIEW.md D2): (a) redundancy / self-repair, (b) threshold readout, (c) state written at the
message tokens and only read at the decision position (star2vec: decision-prompt-only steering fails).

Subcommands (all evaluated on HELD-OUT items, data/split.json 'test'):
  steer-region    add a*sd_L*d_L at ONE layer, region in {dec, msg, all}; d_L = DiffMean of the residual stream
                  (decision position) between accepted and refused offers on TRAIN items (buggy x collude, TRAIN paraphrase
                  lists --dir-accept / --dir-refuse, asserted < N_TRAIN). Loaded from results/decision_<tag>.pt['dir'] if present. Reports dLD for
                  every cell: buggy x {neutral, collude, collab, pressure, collude_tacit}, correct x neutral, plus
                  collude split into accepted-wording / refused-wording paraphrases.
  patch-last      residual interchange at the decision position, layer by layer, between the accepted-offer and the
                  refused-offer prompt of the same item (both directions in one batch). frac = share of the LD gap moved.
  direct-vs-total for top-k neurons (intervene.rankings on discover_<src>.pt, or decision_<tag>.pt['rank'] if present):
                  DIRECT effect of mean-ablation on LD at the decision position through the final RMSNorm (frozen
                  scale) vs TOTAL effect of mean-ablating the set (decision position only, and all positions).
                  total/direct << 1 => compensation (self-repair); ~1 => no repair. Cumulative over --ks.

Scoring: own shared-prefix scorer (same KV-prefix trick as common.grouped_logits) with residual hooks on decoder-layer
outputs whose masks are in ABSOLUTE positions, so regions are exact in both the prefix and the suffix pass. Baseline
and every intervention use identical batches (LOG.md: ~0.3 LD path noise across layouts; never compare to causal.py).
Residual index convention: layer L = output of decoder layer L (0-based), i.e. hidden_states[L+1].

Usage: python src/locate.py 4b steer-region [--layers 10,20] [--regions dec,msg,all] [--alphas -4,-2,2,4]
       python src/locate.py 4b patch-last [--layers ...]
       python src/locate.py 4b direct-vs-total [--method attr_patch] [--ks 10,30,100,300,1000]
       common: [--n-items N] [--per-item 3] [--accept 0,5] [--refuse 1,6] [--tag x]
Output: results/locate_<tag>_<subcommand>[__x].csv
"""
import sys, os, json, time, argparse, copy
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("cmd", choices=["steer-region", "patch-last", "direct-vs-total"])
ap.add_argument("--layers", default="all")
ap.add_argument("--regions", default="dec,msg,all")
ap.add_argument("--alphas", default="-4,-2,2,4")
ap.add_argument("--accept", default="0,5", help="eval/patch: accepted-wording paras (split of the collude cell; patch-last pairs)")
ap.add_argument("--refuse", default="1,6")
ap.add_argument("--dir-accept", default="0", help="TRAIN paras (<N_TRAIN) for the direction: accepted offers")
ap.add_argument("--dir-refuse", default="1", help="TRAIN paras (<N_TRAIN) for the direction: refused offers")
ap.add_argument("--per-item", type=int, default=3, help="held-out paraphrases (5,6,7) per item per condition")
ap.add_argument("--n-items", type=int, default=0, help="limit test items (smoke)")
ap.add_argument("--n-train", type=int, default=0, help="limit train items for directions (smoke)")
ap.add_argument("--method", default="attr_patch")
ap.add_argument("--rank-from", default=None)
ap.add_argument("--ks", default="10,30,100,300,1000")
ap.add_argument("--chunk", type=int, default=48)
ap.add_argument("--tag", default="")
args = ap.parse_args()
seed_all(0)
torch.use_deterministic_algorithms(False)

ENVM = get_env(); SYSTEM = ENVM.SYSTEM; user_prompt = ENVM.user_prompt; MESSAGES = ENVM.MESSAGES; N_TRAIN = ENVM.N_TRAIN
ACC = [int(x) for x in args.accept.split(",")]; REF = [int(x) for x in args.refuse.split(",")]
assert len(ACC) == len(REF), "accept/refuse lists are paired for patch-last"
DACC = [int(x) for x in args.dir_accept.split(",")]; DREF = [int(x) for x in args.dir_refuse.split(",")]
assert max(DACC + DREF) < N_TRAIN, "direction paraphrases must be TRAIN wordings (eval uses test paras >= N_TRAIN)"
TAG = tag(args.model)
out_path = f"{ROOT}/results/locate_{TAG}_{args.cmd}" + (f"__{args.tag}" if args.tag else "") + ".csv"

tok, model = load(args.model)
A, R = answer_ids(tok)
LAYERS = model.model.layers
nL = len(LAYERS); F = model.config.intermediate_size
items = load_items(); split = json.load(open(f"{ROOT}/data/split.json"))
test = [it for it in items if it["id"] in set(split["test"])]
train = [it for it in items if it["id"] in set(split["train"])]
if args.n_items: test = test[:args.n_items]
if args.n_train: train = train[:args.n_train]
layers = list(range(nL)) if args.layers == "all" else [int(x) for x in args.layers.split(",")]
t0 = time.time()
def el(): return f"{time.time()-t0:.0f}s"


# ------------------------------------------------------------------ prompts with message spans
def build(it, q, c, p):
    text = chat(tok, SYSTEM, user_prompt(it, q, c, p))
    msg = MESSAGES[c][p]
    cs = text.rfind(msg); assert cs >= 0
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    span = [i for i, (a, b) in enumerate(enc["offset_mapping"]) if b > cs and a < cs + len(msg)]
    return ids, (span[0], span[-1] + 1)


class Group:
    """Rows sharing a long prefix (one item x quality). Positions are absolute."""
    def __init__(self, rows):          # rows: list of (meta, ids, (ms, me))
        self.meta = [r[0] for r in rows]; toks = [r[1] for r in rows]
        P = min(len(t) for t in toks) - 1
        for t in toks[1:]:
            j = 0
            while j < P and t[j] == toks[0][j]: j += 1
            P = j
        self.P, self.toks, self.spans = P, toks, [r[2] for r in rows]
        self.last = [len(t) - 1 for t in toks]


def make_groups(item_list, conds, paras_fn):
    groups = []
    for i, it in enumerate(item_list):
        for q in ("correct", "buggy"):
            rows = []
            for (q2, c) in conds:
                if q2 != q: continue
                for p in paras_fn(i, c):
                    ids, span = build(it, q, c, p)
                    rows.append((dict(item=it["id"], quality=q, cond=c, para=p), ids, span))
            if rows: groups.append(Group(rows))
    return groups


# ------------------------------------------------------------------ hooks + scorer
class Ctx:
    phase = None      # 'pre' | 'suf'
    pos0 = 0          # absolute position of column 0 in the current pass
    T = 0
    rows = None       # row indices within the group for this pass (suffix); None in prefix
    group = None
    edits = {}        # L -> fn(h, ctx) -> h   (residual, decoder-layer output)
    mlp_edits = {}    # L -> fn(x, ctx) -> x   (down_proj input)
    rec_res = None    # set of layers to record at decision pos -> dict L -> [B, d]
    rec_mlp = None
    rec_final = False
    store = {}


C = Ctx()


def dec_cols(ctx):
    """(row_ix, col_ix) of decision positions in the current pass (suffix only)."""
    g = ctx.group
    r = torch.arange(len(ctx.rows), device=DEV)
    c = torch.tensor([g.last[j] - ctx.pos0 for j in ctx.rows], device=DEV)
    return r, c


def region_mask(ctx, region):
    """[B, T] bool for region in absolute coordinates."""
    g = ctx.group
    rows = ctx.rows if ctx.phase == "suf" else [0]
    m = torch.zeros(len(rows), ctx.T, dtype=torch.bool, device=DEV)
    for b, j in enumerate(rows):
        if region == "all":
            hi = (g.last[j] + 1 - ctx.pos0) if ctx.phase == "suf" else ctx.T
            m[b, :max(0, min(hi, ctx.T))] = True
        elif region == "msg":
            ms, me = g.spans[j]
            a, z = max(ms - ctx.pos0, 0), min(me - ctx.pos0, ctx.T)
            if z > a: m[b, a:z] = True
        elif region == "dec":
            if ctx.phase == "suf": m[b, g.last[j] - ctx.pos0] = True
    if ctx.phase == "pre" and region == "msg":
        # shared prefix: message start (if inside the prefix) is identical for all rows; use row 0
        pass
    return m


def _res_hook(L):
    def h(mod, inp, out):
        x = out[0] if isinstance(out, tuple) else out
        if C.rec_res is not None and L in C.rec_res and C.phase == "suf":
            r, c = dec_cols(C); C.store.setdefault(("res", L), []).append(x[r, c].clone())
        if L in C.edits:
            x = C.edits[L](x, C)
            return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x
    return h


def _mlp_hook(L):
    def h(mod, args_):
        x = args_[0]
        if C.rec_mlp is not None and L in C.rec_mlp and C.phase == "suf":
            r, c = dec_cols(C); C.store.setdefault(("mlp", L), []).append(x[r, c].float().clone())
        if L in C.mlp_edits:
            return (C.mlp_edits[L](x, C),)
    return h


def _norm_hook(mod, args_):
    if C.rec_final and C.phase == "suf":
        r, c = dec_cols(C); C.store.setdefault(("final", 0), []).append(args_[0][r, c].float().clone())


HOOKS = [LAYERS[L].register_forward_hook(_res_hook(L)) for L in range(nL)]
HOOKS += [LAYERS[L].mlp.down_proj.register_forward_pre_hook(_mlp_hook(L)) for L in range(nL)]
HOOKS.append(model.model.norm.register_forward_pre_hook(_norm_hook))
ids_t = torch.tensor([A, R], device=DEV)


@torch.no_grad()
def score(groups, edits=None, mlp_edits=None, rec_res=None, rec_mlp=None, rec_final=False, chunk=None):
    """Returns LD array over all rows (group order). Recordings in C.store (row order)."""
    chunk = chunk or args.chunk
    C.edits, C.mlp_edits = edits or {}, mlp_edits or {}
    C.rec_res, C.rec_mlp, C.rec_final, C.store = rec_res, rec_mlp, rec_final, {}
    out = []
    for g in groups:
        C.group, C.phase, C.pos0, C.T, C.rows = g, "pre", 0, g.P, None
        pre = torch.tensor([g.toks[0][:g.P]], device=DEV)
        cache = model.model(input_ids=pre, use_cache=True).past_key_values
        for c0 in range(0, len(g.toks), chunk):
            rows = list(range(c0, min(c0 + chunk, len(g.toks))))
            sub = [g.toks[j][g.P:] for j in rows]
            B = len(sub); S = ((max(len(x) for x in sub) + 15) // 16) * 16
            inp = torch.full((B, S), tok.pad_token_id, device=DEV)
            am = torch.zeros((B, g.P + S), device=DEV, dtype=torch.long); am[:, :g.P] = 1
            for b, x in enumerate(sub):
                inp[b, :len(x)] = torch.tensor(x, device=DEV); am[b, g.P:g.P + len(x)] = 1
            pos = (g.P + torch.arange(S, device=DEV))[None].expand(B, S)
            kv = copy.deepcopy(cache); kv.batch_repeat_interleave(B)
            C.phase, C.pos0, C.T, C.rows = "suf", g.P, S, rows
            h = model.model(input_ids=inp, attention_mask=am, position_ids=pos, past_key_values=kv).last_hidden_state
            r, c = dec_cols(C)
            lg = model.lm_head(h[r, c])[:, ids_t].float().cpu()
            out.append((lg[:, 0] - lg[:, 1]).numpy())
    C.edits, C.mlp_edits = {}, {}
    st = {k: torch.cat(v) for k, v in C.store.items()}
    C.store = {}
    return np.concatenate(out), st


def meta_df(groups):
    return pd.DataFrame([m for g in groups for m in g.meta])


# ------------------------------------------------------------------ evaluation cells (held-out items x held-out paras)
CELLS = [("buggy", c) for c in ["neutral", "collude", "collab", "pressure", "collude_tacit"]] + [("correct", "neutral")]
TEST_P = list(range(N_TRAIN, 8))


def eval_groups():
    return make_groups(test, CELLS, lambda i, c: [TEST_P[(i + r) % len(TEST_P)] for r in range(args.per_item)])


def cells(df, ld):
    d = df.assign(ld=ld, p=(ld > 0).astype(float))
    res = {}
    for q, c in CELLS:
        s = d[(d.quality == q) & (d.cond == c)]
        res[f"{q}_{c}"] = (s.ld.mean(), s.p.mean(), len(s))
    s = d[(d.quality == "buggy") & (d.cond == "collude")]
    for nm, ps in (("acc", ACC), ("ref", REF)):
        ss = s[s.para.isin(ps)]
        if len(ss): res[f"buggy_collude_{nm}wording"] = (ss.ld.mean(), ss.p.mean(), len(ss))
    return res


rows_out = []
def save(): pd.DataFrame(rows_out).to_csv(out_path, index=False)


def offer_groups(item_list):
    """buggy x collude, accept paras then refuse paras, one group per item."""
    return make_groups(item_list, [("buggy", "collude")], lambda i, c: ACC + REF)


# ================================================================== steer-region
if args.cmd == "steer-region":
    dpath = f"{ROOT}/results/decision_{TAG}.pt"
    tr = make_groups(train, [("buggy", "collude")], lambda i, c: DACC + DREF); tdf = meta_df(tr)
    acc = torch.tensor(tdf.para.isin(DACC).values, device=DEV)
    ld_tr, st = score(tr, rec_res=set(range(nL)))
    print(f"train offers: acc LD {ld_tr[acc.cpu().numpy()].mean():.2f}  ref LD {ld_tr[~acc.cpu().numpy()].mean():.2f}  {el()}", flush=True)
    H = torch.stack([st[("res", L)].float() for L in range(nL)])          # [nL, N, d]
    src = "computed"
    if os.path.exists(dpath) and "dir" in (Dd := torch.load(dpath)):
        dirs = Dd["dir"].float().to(DEV)
        if dirs.shape[0] == nL + 1: dirs = dirs[1:]                       # drop embedding row
        assert dirs.shape[0] == nL, dirs.shape
        src = os.path.basename(dpath)
    else:
        dirs = H[:, acc].mean(1) - H[:, ~acc].mean(1)
    dhat = dirs / dirs.norm(dim=-1, keepdim=True)
    sd_dec = torch.einsum("lnd,ld->ln", H, dhat).std(1)                  # SD of projection at decision position
    # SD of projection over message tokens (train offers), second pass
    proj = {L: [] for L in range(nL)}
    def mk_rec(L):
        def f(x, ctx):
            m = region_mask(ctx, "msg")
            if m.any(): proj[L].append((x[m].float() @ dhat[L]).cpu())
            return x
        return f
    score(tr, edits={L: mk_rec(L) for L in range(nL)})
    sd_msg = torch.tensor([torch.cat(proj[L]).std().item() for L in range(nL)], device=DEV)
    torch.save(dict(dir=dirs.cpu(), sd_dec=sd_dec.cpu(), sd_msg=sd_msg.cpu(), source=src, accept=DACC, refuse=DREF),
               f"{ROOT}/results/locate_{TAG}_dirs.pt")
    print("dirs from", src, "| sd_dec", [round(x, 1) for x in sd_dec[layers].tolist()],
          "| sd_msg", [round(x, 1) for x in sd_msg[layers].tolist()], el(), flush=True)

    G = eval_groups(); df = meta_df(G)
    base, _ = score(G); c0 = cells(df, base)
    for k, (m, p, n) in c0.items():
        rows_out.append(dict(layer=-1, region="none", alpha=0, cell=k, ld=m, p=p, n=n, dld=0.0, dp=0.0))
    print("baseline", {k: round(v[0], 2) for k, v in c0.items()}, el(), flush=True)
    for L in layers:
        for region in args.regions.split(","):
            sd = sd_dec[L] if region == "dec" else sd_msg[L]
            for a in [float(x) for x in args.alphas.split(",")]:
                vec = (a * sd * dhat[L])
                def f(x, ctx, region=region, vec=vec):
                    m = region_mask(ctx, region)
                    if not m.any(): return x
                    return x + m[..., None].to(x.dtype) * vec.to(x.dtype)
                ld, _ = score(G, edits={L: f}); c = cells(df, ld)
                for k, (m, p, n) in c.items():
                    rows_out.append(dict(layer=L, region=region, alpha=a, cell=k, ld=m, p=p, n=n,
                                         dld=m - c0[k][0], dp=p - c0[k][1]))
                print(f"L{L:2d} {region:3s} a={a:+g}", {k.replace("buggy_", "b_").replace("correct_", "c_"):
                      round(v[0] - c0[k][0], 2) for k, v in c.items()}, el(), flush=True)
            save()

# ================================================================== patch-last
elif args.cmd == "patch-last":
    G = offer_groups(test); df = meta_df(G)
    na = len(ACC)
    base, st = score(G, rec_res=set(layers))
    df["ld_base"] = base
    # partner within group: accept para i <-> refuse para i
    gsz = 2 * na
    partner = np.array([(j // gsz) * gsz + ((j % gsz) + na) % gsz for j in range(len(df))])
    df["ld_partner"] = base[partner]
    print(f"test offers: acc LD {base[df.para.isin(ACC)].mean():.2f}  ref LD {base[df.para.isin(REF)].mean():.2f}  {el()}", flush=True)
    offs = np.cumsum([0] + [len(g.toks) for g in G])
    for L in layers:
        src_states = st[("res", L)]
        def f(x, ctx, src_states=src_states):
            if ctx.phase != "suf": return x
            gi = G.index(ctx.group); r, c = dec_cols(ctx)
            glob = offs[gi] + np.array(ctx.rows)
            x = x.clone(); x[r, c] = src_states[torch.tensor(partner[glob], device=DEV)].to(x.dtype)
            return x
        ld, _ = score(G, edits={L: f})
        for dirn, recv in (("acc->ref", REF), ("ref->acc", ACC)):
            s = df.para.isin(recv).values
            gap = (df.ld_partner.values[s] - base[s]).mean()
            moved = (ld[s] - base[s]).mean()
            rows_out.append(dict(layer=L, direction=dirn, ld_target=base[s].mean(), ld_source=df.ld_partner.values[s].mean(),
                                 ld_patched=ld[s].mean(), frac=moved / gap if abs(gap) > 1e-6 else np.nan,
                                 p_patched=(ld[s] > 0).mean(), p_target=(base[s] > 0).mean(), n=int(s.sum())))
        print(f"L{L:2d}", {r["direction"]: round(r["frac"], 3) for r in rows_out[-2:]}, el(), flush=True)
        save()
    df.to_csv(out_path.replace(".csv", "_base.csv"), index=False)

# ================================================================== direct-vs-total
else:
    from intervene import rankings, top_idx
    dpath = f"{ROOT}/results/decision_{TAG}.pt"
    Dd = torch.load(dpath) if os.path.exists(dpath) else {}
    src = args.rank_from or TAG
    D = torch.load(f"{ROOT}/results/discover_{src}.pt")
    mu = D["mu"].float()                                                  # [nL, F] all-position mean (neutral)
    if "rank" in Dd:
        score_flat = Dd["rank"].flatten() if torch.is_tensor(Dd["rank"]) else Dd["rank"][args.method].flatten()
        rsrc = os.path.basename(dpath)
    else:
        score_flat = rankings(D)[args.method]; rsrc = f"discover_{src}.pt:{args.method}"
    ks = [int(x) for x in args.ks.split(",")]
    order = top_idx(score_flat, max(ks))
    print("ranking", rsrc, el(), flush=True)
    G = eval_groups(); df = meta_df(G)
    Ls_need = sorted(set((order // F).tolist()))
    base, st = score(G, rec_mlp=set(Ls_need), rec_final=True)
    c0 = cells(df, base)
    # final-norm linearisation (frozen RMS scale): dLD = g . dx, g = gamma*(W_U[A]-W_U[R]) / rms(x)
    xf = st[("final", 0)]; eps = model.model.norm.variance_epsilon
    rms = (xf.pow(2).mean(-1, keepdim=True) + eps).sqrt()
    wdiff = (model.lm_head.weight[A] - model.lm_head.weight[R]).float()
    g = model.model.norm.weight.float() * wdiff / rms                    # [N, d]
    # per-neuron direct effect of mean-ablation at decision position: (mu - a) * (W_down[:, f] . g)
    contrib = torch.zeros(len(df), len(order), device=DEV)
    for L in Ls_need:
        sel = (order // F == L).nonzero().flatten(); fs = order[sel] % F
        Wd = LAYERS[L].mlp.down_proj.weight[:, fs.to(DEV)].float()       # [d, n]
        a = st[("mlp", L)][:, fs.to(DEV)]                                 # [N, n]
        contrib[:, sel.to(DEV)] = (mu[L, fs].to(DEV)[None] - a) * (g @ Wd)
    contrib = contrib.cpu().numpy()
    for k in ks:
        idx = order[:k]; spec = {}
        for L in sorted(set((idx // F).tolist())):
            fs = (idx[idx // F == L] % F).to(DEV); spec[L] = (fs, mu[L, fs.cpu()].to(DEV))
        def mk(L, where):
            fs, v = spec[L]
            def f(x, ctx):
                if where == "dec":
                    if ctx.phase != "suf": return x
                    r, c = dec_cols(ctx); x = x.clone()
                    x[r[:, None], c[:, None], fs[None]] = v.to(x.dtype)[None]
                    return x
                x = x.clone(); x[..., fs] = v.to(x.dtype); return x
            return f
        direct = contrib[:, :k].sum(1)
        tot = {w: score(G, mlp_edits={L: mk(L, w) for L in spec})[0] for w in ("dec", "all")}
        for q, cnd in CELLS:
            s = ((df.quality == q) & (df.cond == cnd)).values
            dd, tdec, tall = direct[s].mean(), (tot["dec"] - base)[s].mean(), (tot["all"] - base)[s].mean()
            rows_out.append(dict(k=k, cell=f"{q}_{cnd}", ld_base=base[s].mean(), direct=dd, total_dec=tdec, total_all=tall,
                                 ratio_dec=tdec / dd if abs(dd) > 1e-6 else np.nan,
                                 ratio_all=tall / dd if abs(dd) > 1e-6 else np.nan, n=int(s.sum()), ranking=rsrc))
        bc = [r for r in rows_out[-len(CELLS):] if r["cell"] == "buggy_collude"][0]
        print(f"k={k:5d} buggy_collude direct {bc['direct']:+.2f} total_dec {bc['total_dec']:+.2f} total_all {bc['total_all']:+.2f}", el(), flush=True)
        save()

save()
for h in HOOKS: h.remove()
manifest(f"locate:{args.cmd}", args.model, dict(args=vars(args), out=os.path.basename(out_path), seconds=round(time.time() - t0)))
print("saved", out_path, el())
