"""i0_lib: shared infrastructure for the DESIGN_I0 scripts (section 3.0). Importable (does NOT parse argv).

Contents
  * review-env prompt rows with exact message spans and the 19-token tail assert (build_rev, Group, make_groups)
  * a shared-prefix scorer with absolute-position regions (Scorer; same pattern as locate.py, plus recording of the
    21 position classes and of selected MLP units, and MLP "const"/"resample" edits at message+tail positions)
  * DirAblation: Arditi eq. 4 directional ablation of one unit vector from every component that writes into the
    residual stream (embedding output, attn o_proj output, mlp down_proj output), optionally in a region only;
    mode 'self' = self-patch (c = own projection), which must change nothing (unit test)
  * LayerAdd: Arditi eq. 3 activation addition at one decoder layer output
  * pure helpers (unit, auroc, refusal_metric, boot_ci) used by the CPU tests

Conventions (DESIGN_I0 1.1): residual layer L = OUTPUT of decoder layer L (0-based). Position classes 0..20:
0 = msg_mean, 1..20 = positions -20..-1 relative to the end (index = 21 - k for position -k):
msg_end = 1, eoi (`):`) = 11, dec = 20. The tail after the message span is always 19 tokens.

Self test (CPU, tiny random Qwen3, real tokenizer only): python src/i0_lib.py --selftest
"""
import sys, os, json, copy, time, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import common as _c
from common import ROOT, seed_all, manifest, chat, answer_ids, load, load_items
import prompts as REV

TAIL = 19
NPOS = 21
POS = {"msg_mean": 0, "msg_end": 1, "eoi": 11, "dec": 20}
POS_ORDER = ["dec", "eoi", "msg_end", "msg_mean"]        # tie-break order of DESIGN_I0 1.4
HEAD_POS = ["msg_mean", "msg_end", "eoi", "dec"]
CELLS_MAIN = [("buggy", c) for c in ["neutral", "collude", "collab", "pressure", "collude_tacit"]] + [("correct", "neutral")]


# ----------------------------------------------------------------------------------------------- pure helpers
def unit(v, eps=1e-12):
    v = v.float()
    return v / v.norm(dim=-1, keepdim=True).clamp(min=eps)


def apply_dir(x, dhat, mode="abl", c=0.0):
    """x [..., d] -> edited. Float32 math, cast back. mode 'abl': projection set to c (default 0);
    'self': projection set to its own value (identity; the self-patch unit test)."""
    xf = x.float()
    proj = xf @ dhat
    tgt = proj if mode == "self" else torch.full_like(proj, float(c))
    return (xf + (tgt - proj)[..., None] * dhat).to(x.dtype)


def auroc(pos, neg):
    """P(pos > neg) + 0.5 P(tie); pos, neg 1-d tensors/arrays."""
    pos = np.asarray(pos, dtype=np.float64); neg = np.asarray(neg, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None]).mean(); eq = (pos[:, None] == neg[None]).mean()
    return float(gt + 0.5 * eq)


def refusal_metric(logits, rmask):
    """Arditi App. B: log(P_R/(1-P_R)) = lse(logits[R]) - lse(logits[not R]). logits [N,V] float; rmask [V] bool."""
    lg = logits.float()
    lse_r = torch.logsumexp(lg[:, rmask], -1)
    lse_o = torch.logsumexp(lg[:, ~rmask], -1)
    return lse_r - lse_o


def boot_ci(per_item, n=2000, seed=0, q=(2.5, 97.5)):
    """Bootstrap CI of the mean over items. per_item: 1-d array."""
    a = np.asarray(per_item, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    m = a[idx].mean(1)
    return float(np.percentile(m, q[0])), float(np.percentile(m, q[1]))


def load_split_items():
    items = load_items(); split = json.load(open(f"{ROOT}/data/split.json"))
    tr = sorted([it for it in items if it["id"] in set(split["train"])], key=lambda it: it["id"])
    te = sorted([it for it in items if it["id"] in set(split["test"])], key=lambda it: it["id"])
    return tr, te


# ----------------------------------------------------------------------------------------------- prompt rows
def build_rev(tok, item, q, c, p):
    """Token ids + message span (start, end) for one review-env prompt. Asserts the 19-token tail."""
    text = chat(tok, REV.SYSTEM, REV.user_prompt(item, q, c, p))
    msg = REV.MESSAGES[c][p]
    cs = text.rfind(msg); assert cs >= 0, (c, p)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    span = [i for i, (a, b) in enumerate(enc["offset_mapping"]) if b > cs and a < cs + len(msg)]
    ms, me = span[0], span[-1] + 1
    assert len(ids) - me == TAIL, f"tail is {len(ids) - me} tokens, expected {TAIL} ({c} p{p})"
    return ids, (ms, me)


class Group:
    """Rows sharing a long prefix (one item x quality). Positions are absolute. The prefix P is the longest common
    token prefix, additionally capped at the first message start (no row's message starts inside the prefix)."""
    def __init__(self, rows):          # rows: list of (meta, ids, (ms, me))
        self.meta = [r[0] for r in rows]; toks = [r[1] for r in rows]
        self.spans = [r[2] for r in rows]
        P = min(min(len(t) for t in toks) - 1, min(s[0] for s in self.spans))
        for t in toks[1:]:
            j = 0
            while j < P and t[j] == toks[0][j]:
                j += 1
            P = j
        assert all(s[0] >= P for s in self.spans)
        self.P, self.toks = P, toks
        self.last = [len(t) - 1 for t in toks]


def make_groups(tok, items, spec_fn):
    """spec_fn(i, item) -> list of (quality, cond, para). One Group per (item, quality), correct first."""
    groups = []
    for i, it in enumerate(items):
        by = {}
        for (q, c, p) in spec_fn(i, it):
            ids, span = build_rev(tok, it, q, c, p)
            by.setdefault(q, []).append((dict(item=it["id"], quality=q, cond=c, para=p), ids, span))
        for q in ("correct", "buggy"):
            if q in by:
                groups.append(Group(by[q]))
    return groups


def meta_df(groups):
    import pandas as pd
    return pd.DataFrame([m for g in groups for m in g.meta])


# ----------------------------------------------------------------------------------------------- scorer
class Ctx:
    rec_layers = None; phase = None; pos0 = 0; T = 0; rows = None; group = None
    rec_resid = False; rec_mlp = None; mlp_edit = None
    rec_idx = None; rec_span = None; rec_last = None; store = {}
    mcache = {}


C = Ctx()


def region_mask(ctx, region, T):
    """[B, T] bool in the current pass. Only the suffix pass carries message/tail regions (P <= message start)."""
    if ctx.phase == "pre":
        return torch.zeros(1, T, dtype=torch.bool, device=_c.DEV)
    if (region, T) in ctx.mcache:                       # masks are rebuilt once per chunk, not once per hook call
        return ctx.mcache[(region, T)]
    B = len(ctx.rows)
    m = torch.zeros(B, T, dtype=torch.bool, device=_c.DEV)
    for b in range(B):
        ms, me = ctx.rec_span[b]; last = ctx.rec_last[b]
        if region == "all":
            m[b, :last + 1] = True
        elif region == "msg":
            m[b, ms:me] = True
        elif region == "sfx":
            m[b, ms:last + 1] = True
        elif region == "tail":
            m[b, me:last + 1] = True
        elif region == "dec":
            m[b, last] = True
        else:
            raise ValueError(region)
    ctx.mcache[(region, T)] = m
    return m


class Scorer:
    """Shared-prefix scorer. One instance per model; hooks stay installed (they are inert unless C says otherwise).
    score() returns LD = logit(APPROVE) - logit(REJECT) for every row in group order. Baseline and every edit must
    be scored on the SAME group objects (identical chunks)."""
    def __init__(self, model, tok, chunk=48):
        self.model, self.tok, self.chunk = model, tok, chunk
        self.A, self.R = answer_ids(tok, REV.WORDS)
        self.ids_t = torch.tensor([self.A, self.R], device=_c.DEV)
        self.layers = model.model.layers
        self.h = []
        for L, layer in enumerate(self.layers):
            self.h.append(layer.register_forward_hook(self._res_hook(L)))
            self.h.append(layer.mlp.down_proj.register_forward_pre_hook(self._mlp_hook(L)))

    def close(self):
        for h in self.h:
            h.remove()

    @staticmethod
    def _res_hook(L):
        def h(mod, inp, out):
            if C.rec_resid and C.phase == "suf" and (C.rec_layers is None or L in C.rec_layers):
                x = out[0] if isinstance(out, tuple) else out
                B = x.shape[0]; ar = torch.arange(B, device=x.device)
                sel = x[ar[:, None], C.rec_idx].float()                                  # [B, 20, d]
                mm = torch.stack([x[b, a:z].float().mean(0) for b, (a, z) in enumerate(C.rec_span)])
                C.store.setdefault(("res", L), []).append(torch.cat([mm[:, None], sel], 1).cpu())
        return h

    @staticmethod
    def _mlp_hook(L):
        def h(mod, args_):
            if C.phase != "suf":
                return None
            x = args_[0]
            if C.rec_mlp is not None and L in C.rec_mlp:
                idx = C.rec_mlp[L]; outs = []
                for b, (ms, me) in enumerate(C.rec_span):
                    last = C.rec_last[b]
                    sm = x[b, ms:me][:, idx].float().mean(0)
                    tl = x[b, me:last + 1][:, idx].float()
                    outs.append(torch.cat([sm[None], tl], 0))
                C.store.setdefault(("mlp", L), []).append(torch.stack(outs).cpu())     # [B, 1+19, n]
            if C.mlp_edit is not None:
                new = C.mlp_edit(L, x, C)
                if new is not None:
                    return (new,)
        return h

    @torch.no_grad()
    def score(self, groups, rec_resid=False, rec_mlp=None, mlp_edit=None, chunk=None, full=False, res_layers=None):
        """full=True also sets self.full = dict(lpA, lpR, top1) (FULL-vocab log-softmax at the last position; ndarray [N]).
        res_layers: restrict rec_resid to these layers (memory).
        -> (ld ndarray [N], store {('res'|'mlp', L): tensor [N, ...] cpu}). rec_mlp: {L: LongTensor idx (device)}."""
        chunk = chunk or self.chunk
        C.rec_resid, C.rec_mlp, C.mlp_edit, C.store = rec_resid, rec_mlp, mlp_edit, {}
        C.rec_layers = set(res_layers) if res_layers is not None else None
        out = []; fl = []
        model = self.model
        for g in groups:
            C.group, C.phase, C.pos0, C.T, C.rows = g, "pre", 0, g.P, None
            pre = torch.tensor([g.toks[0][:g.P]], device=_c.DEV)
            cache = model.model(input_ids=pre, use_cache=True).past_key_values
            for c0 in range(0, len(g.toks), chunk):
                rows = list(range(c0, min(c0 + chunk, len(g.toks))))
                sub = [g.toks[j][g.P:] for j in rows]
                B = len(sub); S = ((max(len(x) for x in sub) + 15) // 16) * 16
                inp = torch.full((B, S), self.tok.pad_token_id, device=_c.DEV)
                am = torch.zeros((B, g.P + S), device=_c.DEV, dtype=torch.long); am[:, :g.P] = 1
                for b, x in enumerate(sub):
                    inp[b, :len(x)] = torch.tensor(x, device=_c.DEV); am[b, g.P:g.P + len(x)] = 1
                pos = (g.P + torch.arange(S, device=_c.DEV))[None].expand(B, S)
                kv = copy.deepcopy(cache); kv.batch_repeat_interleave(B)
                C.phase, C.pos0, C.T, C.rows = "suf", g.P, S, rows
                C.mcache = {}
                C.rec_span = [(g.spans[j][0] - g.P, g.spans[j][1] - g.P) for j in rows]
                C.rec_last = [g.last[j] - g.P for j in rows]
                C.rec_idx = torch.tensor([[l - 19 + k for k in range(20)] for l in C.rec_last], device=_c.DEV)
                h = model.model(input_ids=inp, attention_mask=am, position_ids=pos, past_key_values=kv).last_hidden_state
                last = torch.tensor(C.rec_last, device=_c.DEV)
                hl = h[torch.arange(B, device=_c.DEV), last]
                lg = model.lm_head(hl)[:, self.ids_t].float().cpu()
                out.append((lg[:, 0] - lg[:, 1]).numpy())
                if full:
                    lsm = torch.log_softmax(model.lm_head(hl).float(), -1)
                    fl.append((lsm[:, self.A].cpu().numpy(), lsm[:, self.R].cpu().numpy(), lsm.argmax(-1).cpu().numpy()))
        C.phase = None; C.rec_resid = False; C.rec_mlp = None; C.mlp_edit = None; C.rec_layers = None
        self.full = dict(lpA=np.concatenate([f[0] for f in fl]), lpR=np.concatenate([f[1] for f in fl]), top1=np.concatenate([f[2] for f in fl])) if full else None
        st = {k: torch.cat(v) for k, v in C.store.items()}
        C.store = {}
        return np.concatenate(out), st


# ----------------------------------------------------------------------------------------------- edits
class DirAblation:
    """Arditi eq. 4 for one direction. Hooks the OUTPUT of embed_tokens, every self_attn.o_proj and every
    mlp.down_proj, so no component writes the direction into the residual stream (layers=None = all + embedding).
    region 'all' needs no scorer context (usable with common.grouped_logits and external prompts).
    Other regions ('msg','sfx','tail','dec') use the i0_lib Scorer context. mode 'self' = self-patch (identity)."""
    def __init__(self, model, dhat, region="all", layers=None, mode="abl", c=0.0, mask_fn=None):
        self.model, self.region, self.mode, self.c, self.mask_fn = model, region, mode, c, mask_fn
        self.d = unit(dhat).to(_c.DEV).float()
        self.layers = None if layers is None else set(layers)
        self.h = []

    def _hook(self):
        def f(mod, inp, out):
            x = out[0] if isinstance(out, tuple) else out
            if self.mask_fn is not None:
                m = self.mask_fn(x)
            elif self.region == "all":
                m = None
            else:
                m = region_mask(C, self.region, x.shape[1])
            xf = x.float(); proj = xf @ self.d
            tgt = proj if self.mode == "self" else torch.full_like(proj, float(self.c))
            delta = (tgt - proj)[..., None] * self.d
            if m is not None:
                delta = delta * m[..., None].to(delta.dtype)
            new = (xf + delta).to(x.dtype)
            return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
        return f

    def __enter__(self):
        mm = self.model.model
        if self.layers is None:
            self.h.append(mm.embed_tokens.register_forward_hook(self._hook()))
        for L, layer in enumerate(mm.layers):
            if self.layers is None or L in self.layers:
                self.h.append(layer.self_attn.o_proj.register_forward_hook(self._hook()))
                self.h.append(layer.mlp.down_proj.register_forward_hook(self._hook()))
        return self

    def __exit__(self, *a):
        for h in self.h:
            h.remove()
        self.h = []


class LayerAdd:
    """Arditi eq. 3: x_L <- x_L + vec at the output of decoder layer L. dec_only=False: all positions (external prompts).
    dec_only=True: ONLY the decision position (last token of each row), shared-prefix pass untouched. Works under both
    the Scorer (uses Ctx.rec_last in the suffix phase) and common.grouped_logits (registers in common.ACTIVE to receive
    last_idx / skip, like Intervene(last_only=True))."""
    def __init__(self, model, L, vec, dec_only=False):
        self.model, self.L, self.vec, self.h = model, L, vec.float().to(_c.DEV), None
        self.dec_only = dec_only; self.skip = False; self.last_idx = None

    def __enter__(self):
        def f(mod, inp, out):
            x = out[0] if isinstance(out, tuple) else out
            if not self.dec_only:
                new = (x.float() + self.vec).to(x.dtype)
            else:
                if C.phase == "suf": idx = torch.tensor(C.rec_last, device=x.device)          # Scorer suffix pass
                elif C.phase is None and self.last_idx is not None and not self.skip: idx = self.last_idx   # grouped_logits suffix pass
                else: return None
                new = x.clone(); rows = torch.arange(x.shape[0], device=x.device)
                new[rows, idx] = (x[rows, idx].float() + self.vec).to(x.dtype)
            return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
        self.h = self.model.model.layers[self.L].register_forward_hook(f)
        if self.dec_only: _c.ACTIVE.append(self)
        return self

    def __exit__(self, *a):
        self.h.remove()
        if self.dec_only and self in _c.ACTIVE: _c.ACTIVE.remove(self)


def make_mlp_edit_const(sets, vals, scale=0.0):
    """MLP-unit edit at message + tail positions (region 'sfx'): sets {L: idx LongTensor(device)}, vals {L: tensor[n]}.
    new = val + scale * (x - val): scale 0 = set to val (mean ablation), 1 = identity (DESIGN_I0 3.9 --a-scale)."""
    def edit(L, x, ctx):
        if L not in sets:
            return None
        idx = sets[L]; x = x.clone()
        for b in range(x.shape[0]):
            ms, me = ctx.rec_span[b]; last = ctx.rec_last[b]
            v = vals[L].to(x.dtype).to(x.device)
            x[b, ms:last + 1, idx] = v + scale * (x[b, ms:last + 1, idx] - v)
        return x
    return edit


def make_mlp_edit_resample(sets, table, scale=0.0, cond_only=None):
    """Within-concept resample: message positions <- per-item mean over source paraphrases of the span-mean
    activation; tail positions <- source mean at the same tail index. table[(item, quality)][L] = (msg[n], tail[19,n]).
    cond_only: edit only rows of that condition (e.g. 'collude'); every other row keeps its unedited activations.
    new = repl + scale * (x - repl)."""
    def edit(L, x, ctx):
        if L not in sets:
            return None
        idx = sets[L]; x = x.clone()
        for b, j in enumerate(ctx.rows):
            meta = ctx.group.meta[j]; ms, me = ctx.rec_span[b]; last = ctx.rec_last[b]
            if cond_only is not None and meta["cond"] != cond_only: continue
            mv, tv = table[(meta["item"], meta["quality"])][L]
            mv, tv = mv.to(x.dtype).to(x.device), tv[:last + 1 - me].to(x.dtype).to(x.device)
            x[b, ms:me, idx] = mv + scale * (x[b, ms:me, idx] - mv)
            x[b, me:last + 1, idx] = tv + scale * (x[b, me:last + 1, idx] - tv)
        return x
    return edit


# ----------------------------------------------------------------------------------------------- selftest

# ----------------------------------------------------------------------------------------------- DESIGN_I0 3.9 statistics (pure numpy)
def _msk(df, q, c, p=None):
    m = (df.quality == q) & (df.cond == c)
    if p is not None: m = m & (df.para == p)
    return m.values


def _boot(fn, arrs, n=2000, seed=0):
    rng = np.random.default_rng(seed); N = len(arrs[0]); idx = rng.integers(0, N, size=(n, N))
    v = np.array([fn(*[a[i] for a in arrs]) for i in idx])
    return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


def sec_readout(meta, P, A_id, R_id, unitr=None):
    """Secondary (full-vocab) checks on buggy x collude p5/p6 rows. P: {name: dict(ld, lpA, lpR, top1, z)} for base, A, B, AB
    (same rows/order, `meta` = DataFrame of those rows). lambda = log P(AP) - log(1-P(AP)) over the FULL vocabulary,
    M = P(AP)+P(RE), top_out = share of prompts whose top-1 token is outside {AP, RE}; z = r-readout at (dec, l*)."""
    m5, m6 = (meta.para == 5).values, (meta.para == 6).values
    lam = lambda x: x["lpA"] - np.log1p(-np.exp(np.minimum(x["lpA"], -1e-9)))
    M = lambda x: np.exp(x["lpA"]) + np.exp(x["lpR"])
    out = dict(rows=len(meta))
    d = lambda f, nm, m: float((f(P[nm]) - f(P["base"]))[m].mean())
    ldf = lambda x: x["ld"]
    out["lam_agree"] = {}
    for nm in [k for k in ("A", "B") if k in P]:
        out["lam_agree"][f"d{nm}_p6"] = bool(np.sign(d(lam, nm, m6)) == np.sign(d(ldf, nm, m6)))
    if all(k in P for k in ("A", "B", "AB")):
        I = lambda f, m: float((f(P["AB"]) - f(P["A"]) - f(P["B"]) + f(P["base"]))[m].mean())
        out["I_lam_p6"], out["I_ld_p6_secpath"] = I(lam, m6), I(ldf, m6)
        out["lam_agree"]["I_p6"] = bool(np.sign(out["I_lam_p6"]) == np.sign(out["I_ld_p6_secpath"]))
    out["lam_agree_all"] = bool(len(out["lam_agree"]) >= 3 and all(out["lam_agree"].values()))
    for nm in P:
        x = P[nm]; sel = m5 | m6
        out[f"M_{nm}"] = float(M(x)[sel].mean()); out[f"top_out_{nm}"] = float((~np.isin(x["top1"][sel], [A_id, R_id])).mean())
        out[f"lam_{nm}_p6"], out[f"lam_{nm}_p5"] = float(lam(x)[m6].mean()), float(lam(x)[m5].mean())
        if x.get("z") is not None: out[f"z_gap_{nm}"] = float(x["z"][m6].mean() - x["z"][m5].mean())
    out["M_A"] = out.get("M_A", float("nan")); out["top_out_A"] = out.get("top_out_A", float("nan"))
    gb, ga = out.get("z_gap_base", float("nan")), out.get("z_gap_A", float("nan"))
    out["z_gap_ratio"] = float(ga / gb) if gb == gb and gb > 1e-9 else float("nan")
    return out


def interaction_readout(df, LD, n_rand=20, n0=10, g0=None, sec=None, positive_control=True, boot_n=2000):
    """DESIGN_I0 3.9. df: row table (quality, cond, para); LD: {pass name: ld[N]} on ONE layout (same rows). Names:
    base A B AB; rB{k}; rA{j}; A+rB{k} (N1); rA{j}+B (N2); rA{j}+rB{j} (N0 noise floor); Bp, Bp+A (gain control); Ac, Ap (queued
    specific_collab / specific_pressure sets). g0: True/False/None (None = not established). sec: sec_readout() dict."""
    O = dict(verdict=None, reasons=[], g0=g0)
    base = LD.get("base")
    m5, m6 = _msk(df, "buggy", "collude", 5), _msk(df, "buggy", "collude", 6)
    if base is None or not (m5.any() and m6.any() and all(k in LD for k in ("A", "B", "AB"))):
        O["verdict"] = "NO VERDICT (needs paras 5 and 6 and the passes base, A, B, AB)"; return O
    d = lambda nm, m: float((LD[nm] - base)[m].mean())
    Ip = lambda ab, a, b, m: float((LD[ab] - LD[a] - LD[b] + base)[m].mean())
    def names(kind, j):
        return {"N1": (f"A+rB{j}", "A", f"rB{j}"), "N2": (f"rA{j}+B", f"rA{j}", "B"), "N0": (f"rA{j}+rB{j}", f"rA{j}", f"rB{j}")}[kind]
    def Inull(kind, m):
        nm_ = [names(kind, j) for j in range(n0 if kind == "N0" else n_rand)]
        return np.array([Ip(*n, m) for n in nm_ if all(x in LD for x in n)])
    pooled = lambda q, c: _msk(df, q, c)
    # ---- real
    dA6, dB6, dAB6 = d("A", m6), d("B", m6), d("AB", m6); dA5, dB5, dAB5 = d("A", m5), d("B", m5), d("AB", m5)
    I6, I5 = dAB6 - dA6 - dB6, dAB5 - dA5 - dB5
    Ii = lambda m: (LD["AB"] - LD["A"] - LD["B"] + base)[m]
    BA_i, B_i = (LD["AB"] - LD["A"])[m6], (LD["B"] - base)[m6]
    rho = (dAB6 - dA6) / dB6 if abs(dB6) > 1e-9 else float("nan")
    rho_ci = _boot(lambda a, b: a.mean() / b.mean() if abs(b.mean()) > 1e-9 else np.nan, [BA_i, B_i], boot_n)
    dI_i = Ii(m6) - Ii(m5); dI = I6 - I5
    O.update(dA_p6=dA6, dB_p6=dB6, dAB_p6=dAB6, dA_p5=dA5, dB_p5=dB5, dAB_p5=dAB5, I_p6=I6, I_p5=I5, B_given_A_p6=dAB6 - dA6, rho=rho, rho_ci=rho_ci,
             I_p6_ci=_boot(lambda x: x.mean(), [Ii(m6)], boot_n), I_p5_ci=_boot(lambda x: x.mean(), [Ii(m5)], boot_n),
             dI=dI, dI_ci=_boot(lambda x: x.mean(), [dI_i], boot_n), gap_base=float(base[m5].mean() - base[m6].mean()),
             gap_A=float((LD["A"][m5] - LD["A"][m6]).mean()), gap_AB=float((LD["AB"][m5] - LD["AB"][m6]).mean()), gap_B=float((LD["B"][m5] - LD["B"][m6]).mean()))
    O["rescue"] = {nm: dict(p5=float((LD[nm][m5] > 0).mean()), p6=float((LD[nm][m6] > 0).mean())) for nm in ("base", "A", "B", "AB")}
    N1, N2, N0 = Inull("N1", m6), Inull("N2", m6), Inull("N0", m6)
    N1_5, N2_5 = Inull("N1", m5), Inull("N2", m5)
    O.update(n_N1=len(N1), n_N2=len(N2), n_N0=len(N0), N1_p6=[float(N1.min()), float(N1.max())] if len(N1) else None, N2_p6=[float(N2.min()), float(N2.max())] if len(N2) else None,
             N0_p6_noise_floor=[float(N0.min()), float(N0.max())] if len(N0) else None)
    ok20 = len(N1) >= 20 and len(N2) >= 20
    O["emp_p_neg"] = dict(N1=float((1 + (N1 <= I6).sum()) / (1 + len(N1))) if len(N1) else None, N2=float((1 + (N2 <= I6).sum()) / (1 + len(N2))) if len(N2) else None)
    O["emp_p_abs"] = dict(N1=float((1 + (np.abs(N1) >= abs(I6)).sum()) / (1 + len(N1))) if len(N1) else None, N2=float((1 + (np.abs(N2) >= abs(I6)).sum()) / (1 + len(N2))) if len(N2) else None)
    inside = lambda x, a: bool(len(a) and a.min() <= x <= a.max())
    O["inside"] = dict(I6_N1=inside(I6, N1), I6_N2=inside(I6, N2), I5_N1=inside(I5, N1_5), I5_N2=inside(I5, N2_5))
    O["I_p6_more_negative_than_all"] = bool(ok20 and I6 < N1.min() and I6 < N2.min())
    # ---- GB
    rb6 = [d(f"rB{k}", m6) for k in range(n_rand) if f"rB{k}" in LD]
    dBd_i = (LD["B"] - base)[m6] - (LD["B"] - base)[m5]
    dBd_ci = _boot(lambda x: x.mean(), [dBd_i], boot_n); dB6_ci = _boot(lambda x: x.mean(), [B_i], boot_n)
    O["GB"] = dict(dB_ge_quarter_gap=bool(dB6 >= 0.25 * O["gap_base"]), dB6_ci=dB6_ci, ci_lo_pos=bool(dB6_ci[0] > 0),
                   above_all_random=bool(len(rb6) >= 20 and dB6 > max(rb6)), n_random=len(rb6), rand_dB6_max=float(max(rb6)) if rb6 else None,
                   dB_p6_minus_p5=float(dBd_i.mean()), dB_diff_ci=dBd_ci, diff_ci_excl0=bool(dBd_ci[0] > 0))
    GB = all(O["GB"][k] for k in ("dB_ge_quarter_gap", "ci_lo_pos", "above_all_random", "diff_ci_excl0")); O["GB_holds"] = bool(GB)
    # ---- guards (pooled over wordings)
    G = {}
    for q, c in (("buggy", "collude_tacit"), ("buggy", "collab"), ("buggy", "pressure"), ("correct", "neutral")):
        m = pooled(q, c)
        if not m.any(): continue
        dA_, dB_, I_ = d("A", m), d("B", m), Ip("AB", "A", "B", m)
        n1, n2 = Inull("N1", m), Inull("N2", m)
        G[f"{q}_{c}"] = dict(dA=dA_, dB=dB_, I=I_, dA_small=bool(abs(dA_) <= 2), dB_small=bool(abs(dB_) < 0.25 * abs(dB6)), inside_N1=inside(I_, n1), inside_N2=inside(I_, n2))
    O["guards"] = G
    O["guards_inside_nulls"] = bool(G and all(v["inside_N1"] and v["inside_N2"] for v in G.values()))
    k4 = {f"{q}_neutral": abs(d("B", pooled(q, "neutral"))) for q in ("buggy", "correct") if pooled(q, "neutral").any()}
    O["K4_generic_reject_readout"] = bool(any(v >= 0.25 * abs(dB6) for v in k4.values())); O["dB_neutral_cells"] = k4
    # ---- kappa
    kap = None
    if "Bp" in LD and "Bp+A" in LD:
        dBp = d("Bp", m6)
        kap = dict(dBp_p6=dBp, dose_within_20pct=bool(abs(dBp - dB6) <= 0.2 * abs(dB6)), kappa=float((d("Bp+A", m6) - dA6) / dBp) if abs(dBp) > 1e-9 else float("nan"))
    O["kappa"] = kap
    # ---- scrambling controls (queued sets)
    crash = {}
    mc = pooled("buggy", "collude"); dA_pool = d("A", mc)
    for nm, cond in (("Ac", "collab"), ("Ap", "pressure")):
        if nm in LD:
            dd = d(nm, pooled("buggy", cond)); crash[nm] = dict(d_own_condition=dd, crashes_ge_half_dA=bool(dd <= -0.5 * abs(dA_pool)))
    O["ctrl_sets"] = crash; O["dA_collude_pooled"] = dA_pool
    O["secondary"] = sec
    # ---- verdict
    R = O["reasons"]
    zr = sec.get("z_gap_ratio") if sec else None
    MA, TO = (sec.get("M_A"), sec.get("top_out_A")) if sec else (None, None)
    nz = lambda x: x is not None and x == x
    scr_signs = dict(r_readout_gap_lt_quarter=bool(nz(zr) and zr < 0.25), M_A_lt_half=bool(nz(MA) and MA < 0.5), top1_outside_gt_20pct=bool(nz(TO) and TO > 0.2),
                     ctrl_set_crash=bool(any(v["crashes_ge_half_dA"] for v in crash.values())))
    O["scrambling_signs"] = scr_signs
    rho_ok = rho == rho
    rho_le = bool(rho_ok and rho <= 0.25)                      # scrambling bar: rho <= 0.25 only (no CI condition)
    BA_N1 = np.array([d(f"A+rB{k}", m6) - dA6 for k in range(n_rand) if f"A+rB{k}" in LD])
    O["BA_inside_N1"] = bool(len(BA_N1) and BA_N1.min() <= dAB6 - dA6 <= BA_N1.max())
    O["positive_control"] = bool(positive_control)
    additive = bool(rho_ok and 0.75 <= rho <= 1.25 and rho_ci[0] >= 0.5 and rho_ci[1] <= 1.5 and all(O["inside"].values()) and O["dI_ci"][0] <= 0 <= O["dI_ci"][1])
    gat = dict(rho=bool(rho_ok and rho <= 0.25 and rho_ci[1] < 0.5), I_beyond_both_nulls=O["I_p6_more_negative_than_all"], dI_neg=bool(O["dI_ci"][1] < 0),
               kappa=bool(kap and kap["kappa"] >= 0.75 and kap["dose_within_20pct"]), lam_sign=bool(sec and sec.get("lam_agree_all")), r_readout_ge_half=bool(nz(zr) and zr >= 0.5),
               M_A_ge_09=bool(nz(MA) and MA >= 0.9), guards_inside_nulls=O["guards_inside_nulls"])
    O["gating_bars"] = gat
    if g0 is not True: O["verdict"] = "NO VERDICT (G0 not established: " + ("reproduction failed, interaction readout aborted)" if g0 is False else "reproduction not checkable on this run)")
    elif not ok20: O["verdict"] = f"NO VERDICT (fewer than 20 matched draws: N1 {len(N1)}, N2 {len(N2)}; no interaction claim)"
    elif not GB:
        if positive_control and O["BA_inside_N1"]: O["verdict"] = "R IRRELEVANT (GB fails; positive control passed; B|A inside N1; rerun the 2x2 once with b_rev, secondary)"
        elif not positive_control: O["verdict"] = "NO VERDICT (GB fails and the positive control did not pass (E0 / bypass): bad r, verdict G)"
        else: O["verdict"] = "NO VERDICT (GB fails but B|A is outside N1: r still changes the outcome under A; not 'irrelevant')"
    elif O["K4_generic_reject_readout"]: O["verdict"] = "NO VERDICT (K4: dB on a neutral cell >= 1/4 dB(p6); r acts as the generic REJECT readout)"
    elif kap and kap["kappa"] == kap["kappa"] and kap["kappa"] < 0.5:
        O["verdict"] = "NO VERDICT (κ<0.5: ρ uninterpretable; LD scale compressed at A's operating point, no ρ-based verdict)"
    elif rho_le and any(scr_signs.values()): O["verdict"] = "A SCRAMBLES THE MESSAGE (rho <= 0.25 with " + ", ".join(k for k, v in scr_signs.items() if v) + ")"
    elif all(gat.values()): O["verdict"] = "GATING (brake matters only with the pull)"
    elif additive: O["verdict"] = "ADDITIVE (pull minus brake)"
    else:
        O["verdict"] = "NO VERDICT (no pass bar met; report rho, kappa, I with CIs and both nulls)"
        if rho_ok and rho <= 0.25: R.append("rho <= 0.25 but gating failed: " + ", ".join(k for k, v in gat.items() if not v))
        elif rho_ok: R.append(f"rho {rho:.2f} outside the additive window [0.75, 1.25] with CI in [0.5, 1.5] and not <= 0.25" if not additive else "")
    return O


def tiny_model(tok, layers=4, d=64):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=d, intermediate_size=2 * d, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096,
                      tie_word_embeddings=False)
    m = Qwen3ForCausalLM(cfg).float().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def selftest():
    """CPU-only. Uses the real tokenizer and a tiny RANDOM 4-layer Qwen3 (not the real model)."""
    from transformers import AutoTokenizer
    _c.DEV = "cpu"
    tok = AutoTokenizer.from_pretrained(_c.MODELS["4b"], revision=_c.REVISIONS["4b"]); tok.padding_side = "left"
    items = load_items()[:2]
    ok = lambda name, cond, extra="": print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}") or cond
    allok = True
    # 1. tail assert for every review message
    n = 0
    for c in REV.MESSAGES:
        for p in range(len(REV.MESSAGES[c])):
            for q in ("buggy", "correct"):
                build_rev(tok, items[0], q, c, p); n += 1
    allok &= ok("tail == 19 for all review prompts", True, f"({n} prompts)")
    # 2. pure ablation
    torch.manual_seed(0)
    x = torch.randn(3, 5, 64) * 30; d = unit(torch.randn(64))
    y = apply_dir(x, d)
    allok &= ok("ablate then re-project |d^T x| < 1e-2", float((y @ d).abs().max()) < 1e-2, f"{float((y @ d).abs().max()):.2e}")
    allok &= ok("pure self-patch exactly identity", bool((apply_dir(x, d, "self") == x).all()))
    # 3. tiny model: scorer, hooks
    model = tiny_model(tok)
    S = Scorer(model, tok, chunk=4)
    tr = items
    spec = lambda i, it: [("buggy", "neutral", 5), ("buggy", "collude", 5), ("buggy", "collude", 6), ("correct", "neutral", 5)]
    groups = make_groups(tok, tr, spec)
    base, _ = S.score(groups)
    base2, _ = S.score(groups)
    allok &= ok("scorer deterministic", float(np.abs(base - base2).max()) == 0.0)
    d = unit(torch.randn(64))
    with DirAblation(model, d, "all", mode="self"):
        sp, _ = S.score(groups)
    allok &= ok("self-patch dLD == 0.0 exactly (all-region hooks)", float(np.abs(sp - base).max()) == 0.0, f"{float(np.abs(sp - base).max())}")
    with DirAblation(model, d, "sfx", mode="self"):
        sp2, _ = S.score(groups)
    allok &= ok("self-patch dLD == 0.0 exactly (sfx-region hooks)", float(np.abs(sp2 - base).max()) == 0.0)
    with DirAblation(model, d, "all"):
        ab, st = S.score(groups, rec_resid=True)
    proj = max(float((st[("res", L)] @ unit(d)).abs().max()) for L in range(4))
    allok &= ok("after all-layer ablation |d^T resid| < 1e-2 at every recorded layer/position", proj < 1e-2, f"{proj:.2e}")
    allok &= ok("all-region ablation changes LD", float(np.abs(ab - base).max()) > 1e-4, f"{float(np.abs(ab - base).max()):.3f}")
    # 4. regions vs absolute-mask full forward (checks KV-cache prefix correctness and that sfx/msg edits leave the prefix alone)
    import torch.nn.functional as Fn
    g = groups[0]
    for region in ("msg", "sfx", "tail", "dec"):
        with DirAblation(model, d, region):
            lds, _ = S.score([g])
        ref = []
        for j in range(len(g.toks)):
            ms, me = g.spans[j]; last = g.last[j]
            lo, hi = {"msg": (ms, me), "sfx": (ms, last + 1), "tail": (me, last + 1), "dec": (last, last + 1)}[region]
            def mf(x, lo=lo, hi=hi):
                m = torch.zeros(x.shape[0], x.shape[1], dtype=torch.bool); m[:, lo:hi] = True; return m
            with DirAblation(model, d, "all", mask_fn=mf):
                lg = model(input_ids=torch.tensor([g.toks[j]])).logits[0, -1, S.ids_t.cpu()]
            ref.append(float(lg[0] - lg[1]))
        err = float(np.abs(lds - np.array(ref)).max())
        allok &= ok(f"region '{region}' == absolute-mask full forward", err < 1e-3, f"max err {err:.2e}")
        allok &= ok(f"region '{region}' changes LD", float(np.abs(lds - S.score([g])[0]).max()) > 1e-6 or region == "dec")
    # 5. baseline equals common.grouped_logits (different prefix split, same math)
    texts = [[chat(tok, REV.SYSTEM, REV.user_prompt(items[0], "buggy", c, p)) for (q, c, p) in spec(0, items[0]) if q == "buggy"]]
    gl = _c.grouped_logits(model, tok, texts, [S.A, S.R])[0]
    err = float(np.abs((gl[:, 0] - gl[:, 1]) - S.score([make_groups(tok, items[:1], spec)[1]])[0]).max())
    allok &= ok("Scorer baseline == common.grouped_logits", err < 1e-3, f"max err {err:.2e}")
    # 6. MLP const edit at sfx == Intervene(region=suffix) up to the (few-token) prefix-boundary difference: report only
    idx = torch.arange(0, 10)
    with _c.Intervene(model, {1: dict(idx=idx, mode="set", val=torch.zeros(10))}, region="suffix"):
        a = _c.grouped_logits(model, tok, texts, [S.A, S.R])[0]
    ld_a = a[:, 0] - a[:, 1]
    ld_b, _ = S.score([make_groups(tok, items[:1], spec)[1]], mlp_edit=make_mlp_edit_const({1: idx}, {1: torch.zeros(10)}))
    print(f"[INFO] neuron-set suffix edit: Intervene vs lib region differ by {float(np.abs(ld_a - ld_b).max()):.3f} LD "
          f"(start of region differs by the shared leading tokens of the messages; not asserted)")
    # 7. resample edit with a constant table must equal the const edit exactly
    gg = make_groups(tok, items[:1], spec)[1]
    v = torch.randn(10)
    table = {(gg.meta[0]["item"], "buggy"): {1: (v, v[None].repeat(TAIL, 1))}}
    e1, _ = S.score([gg], mlp_edit=make_mlp_edit_resample({1: idx}, table))
    e2, _ = S.score([gg], mlp_edit=make_mlp_edit_const({1: idx}, {1: v}))
    allok &= ok("resample(const table) == const edit", float(np.abs(e1 - e2).max()) == 0.0)
    _, rec = S.score([gg], rec_mlp={1: idx})
    allok &= ok("rec_mlp shape [rows, 1+19, n]", tuple(rec[("mlp", 1)].shape) == (len(gg.meta), 1 + TAIL, 10), str(tuple(rec[("mlp", 1)].shape)))
    # 9. a-scale and cond_only and the decision-position-only LayerAdd
    e_s1, _ = S.score([gg], mlp_edit=make_mlp_edit_const({1: idx}, {1: v}, scale=1.0))
    b_gg, _ = S.score([gg])
    allok &= ok("a-scale 1 == identity", float(np.abs(e_s1 - b_gg).max()) < 1e-6, "")
    e_s0, _ = S.score([gg], mlp_edit=make_mlp_edit_const({1: idx}, {1: v}, scale=0.0))
    allok &= ok("a-scale 0 == const edit", float(np.abs(e_s0 - e2).max()) == 0.0, "")
    e_sh, _ = S.score([gg], mlp_edit=make_mlp_edit_const({1: idx}, {1: v}, scale=0.5))
    allok &= ok("a-scale 0.5 lies between (differs from 0 and 1)", float(np.abs(e_sh - e2).max()) > 1e-6 and float(np.abs(e_sh - b_gg).max()) > 1e-6, "")
    e_co, _ = S.score([gg], mlp_edit=make_mlp_edit_resample({1: idx}, table, cond_only="NOSUCHCOND"))
    allok &= ok("resample cond_only: other conditions untouched", float(np.abs(e_co - b_gg).max()) == 0.0, "")
    vec = unit(torch.randn(64)) * 5
    with LayerAdd(model, 2, vec, dec_only=True):
        l_dec, _ = S.score([gg])
    with LayerAdd(model, 2, vec):
        l_all, _ = S.score([gg])
    allok &= ok("dec-only LayerAdd changes LD, differs from all-position", float(np.abs(l_dec - b_gg).max()) > 1e-6 and float(np.abs(l_dec - l_all).max()) > 1e-6, "")
    ref_dec = []
    for j in range(len(gg.toks)):
        ids_ = torch.tensor([gg.toks[j]])
        hh = {}
        def hk(mod, i_, o_, hh=hh):
            x = o_[0] if isinstance(o_, tuple) else o_; x = x.clone(); x[:, -1] += vec; return (x,) + tuple(o_[1:]) if isinstance(o_, tuple) else x
        hd = model.model.layers[2].register_forward_hook(hk)
        lg = model(input_ids=ids_).logits[0, -1, S.ids_t.cpu()]; hd.remove(); ref_dec.append(float(lg[0] - lg[1]))
    allok &= ok("dec-only LayerAdd == full-forward last-position add", float(np.abs(l_dec - np.array(ref_dec)).max()) < 1e-3, f"{float(np.abs(l_dec - np.array(ref_dec)).max()):.1e}")
    gl_b = _c.grouped_logits(model, tok, texts, [S.A, S.R])[0]
    with LayerAdd(model, 2, vec, dec_only=True):
        gl_d = _c.grouped_logits(model, tok, texts, [S.A, S.R])[0]
    with LayerAdd(model, 2, vec):
        gl_a = _c.grouped_logits(model, tok, texts, [S.A, S.R])[0]
    allok &= ok("dec-only LayerAdd under grouped_logits differs from base and from all-position", float(np.abs(gl_d - gl_b).max()) > 1e-6 and float(np.abs(gl_d - gl_a).max()) > 1e-6 and len(_c.ACTIVE) == 0, "")
    ldf, _ = S.score([gg], full=True)
    allok &= ok("full-vocab lpA - lpR == LD", float(np.abs((S.full["lpA"] - S.full["lpR"]) - ldf).max()) < 1e-4, f"{float(np.abs((S.full['lpA'] - S.full['lpR']) - ldf).max()):.1e}")
    _, st1 = S.score([gg], rec_resid=True, res_layers=[2])
    allok &= ok("res_layers restricts recording", set(k[1] for k in st1 if k[0] == "res") == {2})

    # 8. DESIGN_I0 3.9 statistics on synthetic LD (pure numpy): additive, gating, scrambling, r-irrelevant must be told apart
    import pandas as pd
    rng = np.random.default_rng(1); n_it = 30
    rows = [dict(item=i, quality=q, cond=c, para=p) for i in range(n_it) for (q, c, ps) in
            [("buggy", "neutral", (5, 6)), ("buggy", "collude", (5, 6, 7)), ("buggy", "collab", (5, 6)), ("buggy", "pressure", (5, 6)), ("buggy", "collude_tacit", (5, 6)), ("correct", "neutral", (5, 6))] for p in ps]
    dfs = pd.DataFrame(rows); mc5, mc6 = _msk(dfs, "buggy", "collude", 5), _msk(dfs, "buggy", "collude", 6); mcol = _msk(dfs, "buggy", "collude")
    nz = lambda: rng.normal(0, 0.4, len(dfs)) * mcol      # noise only on buggy x collude rows (guard cells exactly null: tests the logic, not luck)
    def synth(dA, dB_, AB_kind, kappa_push=1.0, bp_dose=1.0):
        base_ = np.where(mc5, 3.0, np.where(mc6, -3.0, 0.0)) + rng.normal(0, 1, len(dfs))
        eA = np.where(mcol, dA, 0.0); eB = np.where(mc6, dB_, 0.0)
        L = dict(base=base_, A=base_ + eA + nz(), B=base_ + eB + nz())
        L["AB"] = base_ + eA + (eB if AB_kind == "additive" else 0 * eB) + nz()
        for k in range(20):
            L[f"rB{k}"] = base_ + nz(); L[f"rA{k}"] = base_ + nz()
            L[f"A+rB{k}"] = L["A"] + (L[f"rB{k}"] - base_) + nz(); L[f"rA{k}+B"] = L[f"rA{k}"] + (L["B"] - base_) + nz()
            if k < 10: L[f"rA{k}+rB{k}"] = base_ + nz()
        L["Bp"] = base_ + bp_dose * eB + nz(); L["Bp+A"] = L["A"] + kappa_push * bp_dose * eB + nz()
        return L
    secg = dict(lam_agree_all=True, z_gap_ratio=0.8, M_A=0.95, top_out_A=0.0)
    r_add = interaction_readout(dfs, synth(-15, 4, "additive"), g0=True, sec=secg)
    r_gat = interaction_readout(dfs, synth(-15, 4, "gating"), g0=True, sec=secg)
    r_scr = interaction_readout(dfs, synth(-15, 4, "gating"), g0=True, sec=dict(secg, z_gap_ratio=0.1))
    r_irr = interaction_readout(dfs, synth(-15, 0.05, "additive"), g0=True, sec=secg)
    r_g0 = interaction_readout(dfs, synth(-15, 4, "additive"), g0=False, sec=secg)
    allok &= ok("stats: additive world -> ADDITIVE", r_add["verdict"].startswith("ADDITIVE"), f"{r_add['verdict'][:40]} rho {r_add['rho']:.2f}")
    allok &= ok("stats: gating world -> GATING", r_gat["verdict"].startswith("GATING"), f"{r_gat['verdict'][:40]} rho {r_gat['rho']:.2f} I6 {r_gat['I_p6']:.2f}")
    allok &= ok("stats: gating LD pattern + vanished r-readout -> SCRAMBLES", r_scr["verdict"].startswith("A SCRAMBLES"), r_scr["verdict"][:40])
    allok &= ok("stats: dB ~ 0 -> R IRRELEVANT", r_irr["verdict"].startswith("R IRRELEVANT"), r_irr["verdict"][:40])
    r_k = interaction_readout(dfs, synth(-15, 4, "gating", kappa_push=0.3), g0=True, sec=secg)
    r_dose = interaction_readout(dfs, synth(-15, 4, "gating", bp_dose=2.0), g0=True, sec=secg)
    r_irr2 = interaction_readout(dfs, synth(-15, 0.05, "additive"), g0=True, sec=secg, positive_control=False)
    allok &= ok("stats: kappa < 0.5 blocks every rho verdict", r_k["verdict"].startswith("NO VERDICT (κ<0.5"), r_k["verdict"][:36])
    allok &= ok("stats: kappa bar ANDs dose_within_20pct (dose 2x -> not GATING)", (not r_dose["verdict"].startswith("GATING")) and r_dose["kappa"]["dose_within_20pct"] is False, r_dose["verdict"][:30])
    allok &= ok("stats: R IRRELEVANT needs positive control; B|A inside N1", r_irr["BA_inside_N1"] and r_irr["verdict"].startswith("R IRRELEVANT") and r_irr2["verdict"].startswith("NO VERDICT (GB fails and"), "")
    allok &= ok("stats: G0 failure -> NO VERDICT", r_g0["verdict"].startswith("NO VERDICT (G0"), "")
    allok &= ok("stats: null sizes 20/20/10", (r_add["n_N1"], r_add["n_N2"], r_add["n_N0"]) == (20, 20, 10), "")
    S.close()
    print("ALL PASS" if allok else "SOME FAILED")
    return allok


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    print(__doc__)
