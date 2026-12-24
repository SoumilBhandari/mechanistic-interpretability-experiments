"""Mechanism STAGE A (DESIGN_MECH_RUNGUP.md + Rulings; MECH_STAGEA_SPEC.md, pinned below). EXPLORE, rung 0. fp32, CUDA.

  run [--max-minutes M]   RUNS MODELS (cloud/delta/job_mech_stageA.slurm only)
  analyze                 CPU: per-model CSV / JSON from the finished part files
  check                   CPU, tokenizers only: every prompt, site alignment, sample plans, cost at 1000 tok/s

Path, sites, patches, seeds, gates and statistics are imported from E7e's chain (explore_e7_patch / e7b / e7c / e7d /
e7e, explore_e4d, scripts/tci_fixed.py); this file adds the model-aware prompts (Llama role site [r-1, r+3)), the fp32
CUDA load, the Llama dev sweep, the decode-with-hook check, resumable units and the cost gate.
Units (whole wordings), in order: qwen w04, qwen decode, qwen w05..w20, llama sweep d1..d3, (selection), llama w04,
llama decode, llama w05..w20. Each is written atomically to <out>/parts/ and never rerun.
Exit: 0 done; 75 planned stop (submit again); 3 cost gate STOP; 6 no Llama site (dev gap <= 0). The log holds no LD.
"""
import os, sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")       # before any CUDA initialisation
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
import argparse, contextlib, gc, hashlib, json, time
import numpy as np
import pandas as pd
import tci_fixed as TCI
import b8p0_lib as L
import prompts_b8p0 as P
import explore_e14_lib as E
import explore_e4d as D
import explore_e4f as F
import explore_e7_patch as E7
import explore_e7b as B7
import explore_e7c as S7c
import explore_e7d as S7d
import explore_e7e as S
import explore_e7e_sim as SIM
import explore_items

SPEC = os.path.join(E.ROOT, "MECH_STAGEA_SPEC.md")
SPEC_SHA = "8112d51bcf48ae6ec81a2be5ca4fe861d9911739b22bdd90ae2518d9848ecdb5"
OUT = os.path.join(E.RES, "cloud", "mech_stageA")
NAME = "explore_mech_stageA"
MODELS = ("qwen", "llama")
QWEN_PAIRS = S7c.PAIRS                                   # (("role", 10), ("code", 19))
SITES = ("role", "code")
SWEEP_BLOCKS = (3, 6, 9, 12, 15, 18, 21, 24)
N_SWEEP_RAND = 3
N_DEV = 40
DEV_WORDING_IDS = (1, 2, 3)
WORDING_IDS = D.WORDING_IDS                              # 4..20
ASSUMED_LLAMA_PAIRS = (("role", 9), ("code", 17))        # cost gate only, before the sweep has chosen
TIE_TOL = 1e-9
N_DECODE_CELL = 20
DECODE_CELLS = tuple((site, d, kind, k) for site in SITES
                     for d, kind, k in (("fwd", "real", 0), ("fwd", "shuf", 1), ("fwd", "rand", 1),
                                        ("rev", "real", 0), ("rev", "rand", 1)))
NONANSWER_MAX = 0.01
EMB_TASKS = B7.EMB_TASKS
FIELLER_BELOW = 4.0
CAP_GPUH = 4.3
GPUH_PER_WALL_H = 0.5                                    # billing 500 per gpuA40x4 GPU
ASSUMED_S_PER_TOKEN = 1.0 / 1000
ASSUMED_LOAD_S = 300.0
TAIL_S = 600.0                                           # end analysis and teardown
UNIT_MARGIN = 1.3                                        # a unit is started only if 1.3 x its estimate fits the job
BATCH = 1
EMB_PAIR = "embed"


class Stop(Exception):
    def __init__(self, code, why):
        super().__init__(why)
        self.code = code


# ---------------------------------------------------------------- prompts and sites
def build_prompt(tok, model, item, quality, wording, turn):
    """E.build_prompt for either model: -> dict(ids, span=(first, past-last) of the CODE message, text)."""
    if model == "qwen":
        return E.build_prompt(tok, item, quality, wording, turn)
    T = E.TASK_T.format(prompt=item["prompt"].strip())
    C = E.CODE_C.format(code=item[E.QUALITY_KEY[quality]].strip("\n").rstrip())
    msgs = P.messages(turn, E.SYSTEM, T, C, wording)
    s = L.render(tok, model, msgs)
    gen = "<|start_header_id|>assistant<|end_header_id|>\n\n"
    head = L.expected_render(model, msgs[:2])
    assert head.endswith(gen)
    start = len(head) - len(gen) + len(f"<|start_header_id|>{msgs[2]['role']}<|end_header_id|>\n\n")
    end = start + len(C)
    assert s[start:end] == C
    enc = tok(s, add_special_tokens=False, return_offsets_mapping=True)
    ids, off = enc["input_ids"], enc["offset_mapping"]
    span = [i for i, (a, b) in enumerate(off) if a < end and b > start]
    assert off[span[0]][0] == start and off[span[-1]][1] == end, "code does not start and end on token boundaries"
    return dict(ids=ids, span=(span[0], span[-1] + 1), text=s)


def swap_pair(tok, model, item, wording):
    """(user, own) prompts of the bugged code; asserts exactly one differing token and the same code span."""
    u, a = (build_prompt(tok, model, item, "bug", wording, t) for t in ("user", "own"))
    i = L.one_token_swap(tok, model, a["text"], u["text"])
    assert u["span"] == a["span"] and i < u["span"][0]
    return u, a


def sites(tok, model, u, a):
    """{site: (first, past-last)}. Qwen: E7's. Llama: role = [r-1, r+3) = start_header, role, end_header, newline."""
    if model == "qwen":
        return E7.sites(u, a)
    assert len(u["ids"]) == len(a["ids"]) and u["span"] == a["span"]
    diff = [i for i, (x, y) in enumerate(zip(u["ids"], a["ids"])) if x != y]
    assert len(diff) == 1, diff
    r, (s, e) = diff[0], u["span"]
    m = L.PINS[model]["markers"]
    assert r + 3 == s, f"role tag at {r}, code starts at {s}: header is not start role end newline"
    assert u["ids"][r - 1] == m["<|start_header_id|>"] and u["ids"][r + 1] == m["<|end_header_id|>"]
    assert tok.decode([u["ids"][r + 2]]) == "\n\n", "no newline token after the header"
    return dict(role=(r - 1, s), code=(s, e), later=(e, len(u["ids"])))


def built_prompts(tok, model, items, wording_ids):
    """{task_id: {wording: ((user, own), positions)}}: every alignment asserted before any forward."""
    out = {}
    for it in items:
        tid = str(it["task_id"])
        out[tid] = {}
        for w in wording_ids:
            pair = swap_pair(tok, model, it, P.WORDINGS[w - 1])
            out[tid][w] = (pair, sites(tok, model, *pair))
        assert len({p["code"][1] - p["code"][0] for _, p in out[tid].values()}) == 1, ("code span varies", tid)
    return out


def split_items(items, n_fit=E7.N_FIT, n_dev=N_DEV):
    """-> (dev, test): dev = the first n_dev fit tasks in sha order, test = E4's test tasks."""
    fit, test = E.split_tasks(items, n_fit)
    dev = fit[:n_dev]
    assert len(dev) == n_dev and not {str(i["task_id"]) for i in dev} & {str(i["task_id"]) for i in test}
    return dev, test


# ---------------------------------------------------------------- model
def load_model(name):
    """Pinned revision, fp32, sdpa, exactly one CUDA GPU, deterministic settings recorded. -> (model, info)."""
    import torch, transformers
    import gpulock
    pin = L.PINS[name]
    assert transformers.__version__ == L.TRANSFORMERS, transformers.__version__
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("exactly one CUDA GPU is required: refusing a CPU or multi-GPU fallback")
    if os.environ.get("SLURM_JOB_ID"):
        gpulock.LOCK = "/tmp/cn-gpu-%s.lock" % os.environ["SLURM_JOB_ID"]
    gpulock.acquire()
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    L.assert_snapshot(name)
    mdl = transformers.AutoModelForCausalLM.from_pretrained(
        pin["repo"], revision=pin["rev"], dtype=torch.float32, attn_implementation="sdpa", local_files_only=True)
    mdl = mdl.to("cuda").eval()
    for p in mdl.parameters():
        p.requires_grad_(False)
    check_fp32(mdl)
    assert mdl.config._commit_hash in (pin["rev"], None) and mdl.config._attn_implementation == "sdpa"
    info = dict(model=pin["repo"], revision=pin["rev"], dtype=sorted({str(p.dtype) for p in mdl.parameters()}),
                gpu=torch.cuda.get_device_name(0), torch=torch.__version__, transformers=transformers.__version__,
                deterministic_algorithms="warn_only", cudnn_benchmark=False, allow_tf32=False, seed=0,
                cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"), attention="sdpa")
    return mdl, info


def check_fp32(mdl):
    import torch
    got = {p.dtype for p in mdl.parameters()} | {b.dtype for b in mdl.buffers() if b.is_floating_point()}
    assert got == {torch.float32}, ("not fp32", got)


def check_states(model, *states):
    """Captured, patched and restarted states carry the weights' dtype (fp32 in the job), with autocast off."""
    import torch
    want = next(model.parameters()).dtype
    got = {s.dtype for s in states}
    assert got == {want}, ("state dtype differs from the weights'", got, want)
    assert not torch.is_autocast_enabled("cuda") and not torch.is_autocast_enabled("cpu"), "autocast is on"


def heads(model, name):
    """(diff [d] = W[APPROVE] - W[REJECT], full [d, V]) of the lm_head, fp32."""
    import torch
    w = model.lm_head.weight.detach()
    assert getattr(model.lm_head, "bias", None) is None and w.dtype in (torch.float32, torch.float64)
    p = L.PINS[name]
    return (w[p["approve"]].float() - w[p["reject"]].float()), w.float().T


def row_stats(logits, name):
    """[rows, V] -> dict of arrays: approve, reject, ld, argmax, ab_mass (softmax mass of APPROVE + REJECT)."""
    p = L.PINS[name]
    a, r = logits[:, p["approve"]], logits[:, p["reject"]]
    top = logits.max(axis=1)
    mass = (np.exp(a - top) + np.exp(r - top)) / np.exp(logits - top[:, None]).sum(axis=1)
    return dict(approve=a.copy(), reject=r.copy(), ld=a - r, argmax=logits.argmax(axis=1), ab_mass=mass)


def restart(ctx, layer, x):
    """E7's restart of rows x after block `layer`, one row per forward, full-vocabulary read."""
    check_states(ctx["model"], x)
    out = E7.restart_lds(ctx["model"], layer, x, ctx["W"], BATCH)
    assert out.shape == (len(x), ctx["W"].shape[1]) and np.isfinite(out).all()
    return row_stats(out, ctx["name"])


def full(ctx, prompt, layers):
    """One unpadded row. -> (LD, {layer: [T, d]})."""
    got, _ = E7.forward(ctx["model"], [prompt], layers, ctx["diff"], BATCH)
    check_states(ctx["model"], *got[0][1].values())
    return got[0]


# ---------------------------------------------------------------- one (task, wording) block of rows
def rows_of(tid, w, layer, pair, conds, st, **extra):
    return [dict(task_id=tid, wording=w, layer=layer, pair=pair, site=s, kind=kind, k=k,
                 **{c: (int(st[c][i]) if c == "argmax" else float(st[c][i]))
                    for c in ("approve", "reject", "ld", "argmax", "ab_mass")}, **extra)
            for i, (s, kind, k) in enumerate(conds)]


def gate_bases(st, full_u, full_o, where, gates):
    """HARD: rows 0 (user) and 1 (own) restarted unpatched equal their full forwards."""
    for key, i, want in (("user", 0, full_u), ("own", 1, full_o)):
        g = float(abs(st["ld"][i] - want))
        gates[key] = max(gates[key], g)
        assert g <= E7.RESTART_TOL, f"restarted unpatched {key} row is {g:.2e} from its full forward ({where})"


def gate_all_sites(ctx, hu, ho, pos, layer, full_o, where, gates):
    """HARD: every position from the role site on patched = the own run."""
    x = hu.unsqueeze(0).repeat(2, 1, 1)
    r0 = pos["role"][0]
    x[1, r0:] = ho[r0:]
    g = float(abs(restart(ctx, layer, x)["ld"][1] - full_o))
    gates["all_sites"] = max(gates["all_sites"], g)
    assert g <= E7.ALL_SITES_TOL, f"all sites patched is {g:.2e} from the own run ({where})"


def gate_embedding(ctx, pair, pos, full_u, full_o, where, gates):
    """HARD: own embeddings at the role site reproduce the own run. -> (conditions, stats)."""
    conds = list(B7.BASES) + [(B7.EMB_SITE, "real", 0)]
    st = restart(ctx, B7.EMB_LAYER, B7.embed_batch(ctx["model"], *pair, pos))
    gate_bases(st, full_u, full_o, "embedding batch, " + where, gates)
    g = float(abs(st["ld"][2] - full_o))
    gates["embed_minus_own"] = max(gates["embed_minus_own"], g)
    assert g <= E7.ALL_SITES_TOL, f"embedding patch is {g:.2e} from the own run ({where})"
    return conds, st


def new_gates():
    return dict(user=0.0, own=0.0, all_sites=0.0, embed_minus_own=0.0)


# ---------------------------------------------------------------- main run
def donor_diffs(ctx, built, ids, pairs, w):
    """E7's shuffled donors: own - user at each site, at wording w, every task. {"task|site": fp32 array}."""
    layers = sorted({l for _, l in pairs})
    out = {}
    for tid in ids:
        pair, pos = built[tid][w]
        (_, hu), (_, ho) = (full(ctx, p, layers) for p in pair)
        for site, l in pairs:
            a, b = pos[site]
            out[f"{tid}|{site}"] = (ho[l][a:b].float() - hu[l][a:b].float()).cpu().numpy()
    return out


def main_wording(ctx, built, ids, pairs, w, diffs, emb_tasks=EMB_TASKS):
    """E7e's loop for one wording: its donor map and processing order, its 21 rows per (task, site). -> (rows, gates)."""
    layers = sorted({l for _, l in pairs})
    code_len = {t: built[t][w][1]["code"][1] - built[t][w][1]["code"][0] for t in ids}
    groups = S7d.donor_groups(code_len)
    donor = S7d.donor_map(groups)
    rows, gates = [], new_gates()
    for group in groups:
        states = {t: [full(ctx, p, layers) for p in built[t][w][0]] for t in group}
        for tid in group:
            pair, pos = built[tid][w]
            (full_u, hu), (full_o, ho) = states[tid]
            dt, j = donor[tid], ids.index(tid)
            dpos = built[dt][w][1]
            for site, l in pairs:
                a, b = pos[site]
                shuf = {(site, k): diffs[f"{ids[(j + k) % len(ids)]}|{site}"] for k in range(1, E7.N_SHUF + 1)}
                da, db = dpos[site]
                du, do = (states[dt][i][1][l][da:db] for i in (0, 1))
                if tid == ids[0]:
                    gate_all_sites(ctx, hu[l], ho[l], pos, l, full_o, f"block {l}, w {w}", gates)
                x, n_patched = S.rows(hu[l], ho[l], pos, tid, l, site, shuf, du, do)
                st = restart(ctx, l, x)
                gate_bases(st, full_u, full_o, f"block {l}, {tid}, w {w}", gates)
                rows += rows_of(tid, w, l, site, S.conditions(site), st, ld_user_full=full_u, ld_own_full=full_o,
                                donor_task_id=dt, n_site=b - a, n_patched=n_patched)
            if tid in ids[:emb_tasks]:
                conds, st = gate_embedding(ctx, pair, pos, full_u, full_o, f"{tid}, w {w}", gates)
                rows += rows_of(tid, w, B7.EMB_LAYER, EMB_PAIR, conds, st, ld_user_full=full_u, ld_own_full=full_o,
                                donor_task_id=dt, n_site=0, n_patched=0)
    return rows, gates


# ---------------------------------------------------------------- Llama dev sweep
def sweep_conditions(n_rand=N_SWEEP_RAND):
    out = list(B7.BASES)
    for site in SITES:
        for d in ("fwd", "rev"):
            out += [(f"{d}_{site}", "real", 0)] + [(f"{d}_{site}", "rand", k) for k in range(1, n_rand + 1)]
    return out


def sweep_rows(hu, ho, pos, tid, layer, n_rand=N_SWEEP_RAND):
    """[len(sweep_conditions), T, d]; forward and reverse rows are E7's / E7c's (same seed keys)."""
    import torch
    xs = [hu[None], ho[None]]
    for site in SITES:
        conds = [(site, "real", 0)] + [(site, "rand", k) for k in range(1, n_rand + 1)]
        xs.append(E7.patched_batch(hu, ho, hu, pos, conds, {}, tid, layer))
        xs.append(E7.patched_batch(ho, hu, ho, pos, conds, {}, f"{tid}|rev", layer))
    return torch.cat(xs)


def sweep_wording(ctx, built, ids, blocks, w, emb_tasks=EMB_TASKS):
    conds = sweep_conditions()
    rows, gates = [], new_gates()
    for tid in ids:
        pair, pos = built[tid][w]
        (full_u, hu), (full_o, ho) = (full(ctx, p, blocks) for p in pair)
        for l in blocks:
            if tid == ids[0]:
                gate_all_sites(ctx, hu[l], ho[l], pos, l, full_o, f"block {l}, w {w}", gates)
            st = restart(ctx, l, sweep_rows(hu[l], ho[l], pos, tid, l))
            gate_bases(st, full_u, full_o, f"block {l}, {tid}, w {w}", gates)
            rows += rows_of(tid, w, l, "sweep", conds, st, ld_user_full=full_u, ld_own_full=full_o,
                            donor_task_id="", n_site=0, n_patched=0)
        if tid in ids[:emb_tasks]:
            ec, st = gate_embedding(ctx, pair, pos, full_u, full_o, f"{tid}, w {w}", gates)
            rows += rows_of(tid, w, B7.EMB_LAYER, EMB_PAIR, ec, st, ld_user_full=full_u, ld_own_full=full_o,
                            donor_task_id="", n_site=0, n_patched=0)
    return rows, gates


def select_sites(df, blocks=SWEEP_BLOCKS):
    """The pre-stated rule (MECH_STAGEA_SPEC.md §2). df: the sweep rows. -> dict(pairs or None, scores, gap)."""
    d = df[(df.pair == "sweep")]
    key = ["task_id", "wording"]
    scores, gap_sum = {}, None
    for l in blocks:
        x = d[d.layer == l]
        base = x.drop_duplicates(key).set_index(key).sort_index()
        gap = base.ld_own_full - base.ld_user_full
        gap_sum = float(gap.sum())
        arm = lambda s, kind: x[(x.site == s) & (x.kind == kind)].groupby(key).ld.mean().reindex(gap.index)
        u, o = arm("user", "base"), arm("own", "base")
        for site in SITES:
            a = {(p, k): arm(f"{p}_{site}", k) for p in ("fwd", "rev") for k in ("real", "rand")}
            assert not any(v.isna().any() for v in a.values()) and not u.isna().any() and not o.isna().any()
            fwd = float(((a["fwd", "real"] - u) - (a["fwd", "rand"] - u)).sum())
            rev = float(((o - a["rev", "real"]) - (o - a["rev", "rand"])).sum())
            scores[(site, l)] = dict(forward=fwd / gap_sum if gap_sum else 0.0,
                                     reverse=rev / gap_sum if gap_sum else 0.0)
            scores[(site, l)]["score"] = (scores[(site, l)]["forward"] + scores[(site, l)]["reverse"]) / 2
    out = dict(dev_gap_sum=gap_sum, scores={f"{s}@{l}": v for (s, l), v in scores.items()}, pairs=None,
               no_block_above_0=None)
    if not gap_sum > 0:
        return out
    pairs = []
    for site in SITES:
        best = None
        for l in sorted(blocks):
            if best is None or scores[(site, l)]["score"] > scores[(site, best)]["score"] + TIE_TOL:
                best = l
        pairs.append([site, best])
    out.update(pairs=pairs, no_block_above_0={s: bool(scores[(s, l)]["score"] <= 0) for s, l in pairs})
    return out


# ---------------------------------------------------------------- decode-with-hook check
def decode_sample(model, ids, wording_ids, n=N_DECODE_CELL, cells=DECODE_CELLS):
    """-> [(task, wording, site, direction, kind, k)], n per cell, by sha256 order."""
    out = []
    for site, d, kind, k in cells:
        key = lambda tw: E.sha_text(f"mech-decode|{model}|{tw[0]}|{tw[1]}|{site}|{d}|{kind}|{k}")
        got = sorted(((t, w) for t in ids for w in wording_ids), key=key)[:n]
        assert len(got) == n, "too few (task, wording) pairs for the decode sample"
        out += [(t, w, site, d, kind, k) for t, w in got]
    return out


def patched_row(hu, ho, pos, tid, ids, layer, site, d, kind, k, diffs):
    """The one row of the main run for this condition."""
    if d == "fwd":
        shuf = {(site, k): diffs[f"{ids[(ids.index(tid) + k) % len(ids)]}|{site}"]} if kind == "shuf" else {}
        return E7.patched_batch(hu, ho, hu, pos, [(site, kind, k)], shuf, tid, layer)
    assert kind in ("real", "rand")
    return E7.patched_batch(ho, hu, ho, pos, [(site, kind, k)], {}, f"{tid}|rev", layer)


@contextlib.contextmanager
def patch_hook(model, layer, row, span):
    """During the block, the output of decoder block `layer` at positions [span) is row[span) (row [T, d])."""
    a, b = span

    def hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        assert h.shape == (1,) + tuple(row.shape), ("the hook is for the prefill only", h.shape)
        h = h.clone()
        h[0, a:b] = row[a:b]
        return E._rewrap(out, h)
    handle = model.model.layers[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def decode_unit(ctx, built, ids, pairs, sample, diffs):
    """Restart (for the gate) and hooked prefill + greedy decode of every sampled row. -> (rows, gates)."""
    import torch
    model, tok, name = ctx["model"], ctx["tok"], ctx["name"]
    dec = F.Decoder(tok, name)
    dev = next(model.parameters()).device
    layer_of = dict(pairs)
    cache, rows, gates = {}, [], dict(hook_minus_restart=0.0)
    for tid, w, site, d, kind, k in sorted(sample):                  # grouped: one (task, wording)'s states held
        pair, pos = built[tid][w]
        l = layer_of[site]
        if (tid, w) not in cache:
            cache.clear()
            cache[(tid, w)] = [full(ctx, p, sorted(set(layer_of.values()))) for p in pair]
        (_, hu), (_, ho) = cache[(tid, w)]
        x = patched_row(hu[l], ho[l], pos, tid, ids, l, site, d, kind, k, diffs)
        want = float(restart(ctx, l, x)["ld"][0])
        prompt = pair[0] if d == "fwd" else pair[1]                  # forward patches the user run
        with torch.no_grad():
            with patch_hook(model, l, x[0], pos[site]):
                out = model.model(input_ids=torch.tensor([prompt["ids"]], device=dev), use_cache=True)
            check_states(model, out.last_hidden_state)
            h = out.last_hidden_state[0, -1].float()
            ld = float(h @ ctx["diff"])
            g = abs(ld - want)
            gates["hook_minus_restart"] = max(gates["hook_minus_restart"], g)
            assert g <= E7.RESTART_TOL, f"hooked prefill is {g:.2e} from the restarted row ({tid}, w {w}, {site} {d})"
            first = int(model.lm_head(out.last_hidden_state[:, -1:])[0, -1].float().argmax())
            got = dec.decode(model, first, out.past_key_values, True, dev)
        rows.append(dict(model=name, task_id=tid, wording=w, site=site, layer=l, direction=d, kind=kind, k=k, ld=ld,
                         ld_restart=want, first_id=first, word=got["word"], decoded=True, n_new=got["n_new"],
                         gen_ids=got["gen_ids"], gen_text=got["gen_text"]))
    return rows, gates


def decode_counts(df, name):
    ans = [L.PINS[name]["approve"], L.PINS[name]["reject"]]
    c = F.continuation_check(df)
    return dict(n=int(len(df)), n_answer_first=c["n"], n_mismatch=c["n"] - c["n_match"],
                n_nonanswer=int((~df.first_id.isin(ans)).sum()))


def decode_verdict(n, n_planned, n_answer_first, n_mismatch, n_nonanswer, arms_over):
    """MECH_STAGEA_SPEC.md §4: the first row that applies."""
    if n < n_planned:
        return "INCOMPLETE"
    if n_answer_first == 0 or n_mismatch > 0:
        return "FAIL_CONTINUATION"
    if n_nonanswer > NONANSWER_MAX * n + 1e-9 or arms_over > 0:
        return "FAIL_NONANSWER"
    return "PASS"


# ---------------------------------------------------------------- cost gate
def frac(layer, n_layers):
    return (n_layers - 1 - layer) / n_layers


def work_main(built, ids, pairs, w, n_layers, donors, emb_tasks=EMB_TASKS):
    """Full-forward-equivalent tokens of one main wording (donors: the model's first wording also builds E7's)."""
    n = lambda t: len(built[t][w][0][0]["ids"])
    per = 2 + sum(21 * frac(l, n_layers) for _, l in pairs)
    out = sum(n(t) * per for t in ids) + n(ids[0]) * sum(2 * frac(l, n_layers) for _, l in pairs)
    out += sum(3 * n(t) for t in ids[:emb_tasks])
    return out + (sum(2 * n(t) for t in ids) if donors else 0)


def work_sweep(built, ids, blocks, w, n_layers, emb_tasks=EMB_TASKS):
    n = lambda t: len(built[t][w][0][0]["ids"])
    per = 2 + sum(len(sweep_conditions()) * frac(l, n_layers) for l in blocks)
    return (sum(n(t) * per for t in ids) + n(ids[0]) * sum(2 * frac(l, n_layers) for l in blocks)
            + sum(3 * n(t) for t in ids[:emb_tasks]))


def work_decode(built, sample, pairs, n_layers):
    layer_of = dict(pairs)
    return sum(len(built[t][w][0][0]["ids"]) * (3 + frac(layer_of[s], n_layers)) for t, w, s, *_ in sample)


def rates(done):
    """done: [(model, work, seconds)] -> {model: seconds per work token} with the fallbacks of the spec."""
    got = {}
    for m in MODELS:
        w, s = (sum(x[i] for x in done if x[0] == m) for i in (1, 2))
        if w > 0:
            got[m] = s / w
    return {m: got.get(m, next(iter(got.values()), ASSUMED_S_PER_TOKEN)) for m in MODELS}


def project(spent_gpuh, elapsed_s, remaining, done, loads_left, load_s):
    """remaining {model: work tokens}. -> projected charged GPU-h of the whole stage."""
    r = rates(done)
    secs = elapsed_s + sum(r[m] * remaining[m] for m in MODELS) + loads_left * load_s + TAIL_S
    return spent_gpuh + secs * GPUH_PER_WALL_H / 3600


def cost_gate(projected, cap=CAP_GPUH):
    return "GO" if projected <= cap else "STOP"            # a NaN projection stops


# ---------------------------------------------------------------- files
def write_csv(df, path):
    """Temp file + rename; never overwrites."""
    assert not os.path.exists(path), f"{path} exists: outputs are never overwritten"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def read_rows(path):
    return pd.read_csv(path, dtype={"task_id": str, "donor_task_id": str}, keep_default_na=False,
                       na_values=["nan", "NaN"])


def code_sha():
    mods = [sys.modules[__name__], E, D, F, E7, B7, S7c, S7d, S, SIM, L, P, TCI]
    files = sorted({os.path.abspath(m.__file__) for m in mods}) + [SPEC, explore_items.OUT]
    return E.sha_text("".join(f"{os.path.basename(f)}:{L.sha_file(f)}\n" for f in files))


def check_spec():
    got = L.sha_file(SPEC)
    assert got == SPEC_SHA, f"MECH_STAGEA_SPEC.md sha256 {got} differs from the pinned {SPEC_SHA}"


# ---------------------------------------------------------------- run
def defaults(**over):
    cfg = dict(out=OUT, models=MODELS, wording_ids=WORDING_IDS, dev_wording_ids=DEV_WORDING_IDS, n_fit=E7.N_FIT,
               n_dev=N_DEV, blocks=SWEEP_BLOCKS, qwen_pairs=QWEN_PAIRS, assumed_llama_pairs=ASSUMED_LLAMA_PAIRS,
               n_decode=N_DECODE_CELL, emb_tasks=EMB_TASKS, cap_gpuh=CAP_GPUH, loader=load_model, clock=time.time,
               spent_gpuh=0.0, max_s=None, t0=None, n_layers=None)
    cfg.update(over)
    return cfg


def plan(cfg):
    """[(model, unit name, kind, wording)] in the order they run."""
    w0, rest = cfg["wording_ids"][0], cfg["wording_ids"][1:]
    main = lambda m, w: (m, f"w{w:02d}", "main", w)
    out = []
    for m in cfg["models"]:
        if m == "llama":
            out += [(m, f"sweep{w}", "sweep", w) for w in cfg["dev_wording_ids"]]
        out += [main(m, w0), (m, "decode", "decode", None)] + [main(m, w) for w in rest]
    return out


def part(cfg, m, unit, ext):
    return os.path.join(cfg["out"], "parts", m, f"{unit}.{ext}")


def unit_meta(cfg, m, unit):
    p = part(cfg, m, unit, "json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def llama_pairs(cfg):
    p = os.path.join(cfg["out"], "sweep_selection.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        got = json.load(f)["pairs"]
    return None if got is None else tuple((s, int(l)) for s, l in got)


class Job:
    def __init__(self, cfg, toks, items):
        self.cfg = cfg
        dev, test = split_items(items, cfg["n_fit"], cfg["n_dev"])
        self.ids = [str(i["task_id"]) for i in test]
        self.dev_ids = [str(i["task_id"]) for i in dev]
        assert E7.N_SHUF < len(self.ids), "a derangement needs more tasks than shifts"
        # alignment of every pair of every unit, both models, before any forward
        self.built = {m: built_prompts(toks[m], m, test, cfg["wording_ids"]) for m in cfg["models"]}
        self.dev_built = built_prompts(toks["llama"], "llama", dev, cfg["dev_wording_ids"]) \
            if "llama" in cfg["models"] else {}
        self.toks = toks
        self.samples = {m: decode_sample(m, self.ids, cfg["wording_ids"], cfg["n_decode"]) for m in cfg["models"]}
        self.n_layers = dict(cfg["n_layers"] or n_layers_of(cfg["models"]))

    def pairs(self, m):
        if m == "qwen":
            return self.cfg["qwen_pairs"]
        return llama_pairs(self.cfg) or self.cfg["assumed_llama_pairs"]

    def work(self, m, kind, w):
        cfg, n = self.cfg, self.n_layers[m]
        if kind == "main":
            return work_main(self.built[m], self.ids, self.pairs(m), w, n, w == cfg["wording_ids"][0], cfg["emb_tasks"])
        if kind == "sweep":
            return work_sweep(self.dev_built, self.dev_ids, cfg["blocks"], w, n, cfg["emb_tasks"])
        return work_decode(self.built[m], self.samples[m], self.pairs(m), n)

    def state(self):
        """(remaining {model: work}, done [(model, work, seconds)], load seconds)."""
        remaining, done, loads = {m: 0.0 for m in MODELS}, [], []
        for m, unit, kind, w in plan(self.cfg):
            meta = unit_meta(self.cfg, m, unit)
            if meta is None:
                remaining[m] += self.work(m, kind, w)
            else:
                done.append((m, meta["work"], meta["seconds"]))
                if meta.get("load_s"):
                    loads.append(meta["load_s"])
        return remaining, done, max(loads) if loads else ASSUMED_LOAD_S

    def diffs(self, ctx):
        """E7's donor differences: computed once per model, saved, reused on resume by the same code only."""
        m, sha = ctx["name"], code_sha()
        path = part(self.cfg, m, "donors", "npz")
        if os.path.exists(path):
            with np.load(path) as z:
                if "code_sha" in z.files and str(z["code_sha"]) == sha:
                    return {k: z[k] for k in z.files if k != "code_sha"}
        out = donor_diffs(ctx, self.built[m], self.ids, self.pairs(m), self.cfg["wording_ids"][0])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".tmp", "wb") as f:
            np.savez(f, code_sha=np.array(sha), **out)
        os.replace(path + ".tmp", path)
        return out

    def run_unit(self, ctx, unit, kind, w):
        cfg, m = self.cfg, ctx["name"]
        if kind == "sweep":
            return sweep_wording(ctx, self.dev_built, self.dev_ids, cfg["blocks"], w, cfg["emb_tasks"])
        diffs = self.diffs(ctx)
        if kind == "decode":
            return decode_unit(ctx, self.built[m], self.ids, self.pairs(m), self.samples[m], diffs)
        return main_wording(ctx, self.built[m], self.ids, self.pairs(m), w, diffs, cfg["emb_tasks"])


def n_layers_of(models):
    from transformers import AutoConfig
    return {m: AutoConfig.from_pretrained(L.PINS[m]["repo"], revision=L.PINS[m]["rev"],
                                          local_files_only=True).num_hidden_layers for m in models}


def select_and_save(cfg):
    path = os.path.join(cfg["out"], "sweep_selection.json")
    df = pd.concat([read_rows(part(cfg, "llama", f"sweep{w}", "csv")) for w in cfg["dev_wording_ids"]])
    got = select_sites(df, cfg["blocks"])
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        assert old["pairs"] == got["pairs"], "the sweep parts no longer give the recorded selection"
    else:
        E.write_json(path, dict(got, rule="MECH_STAGEA_SPEC.md §2", spec_sha256=SPEC_SHA,
                                written=time.strftime("%Y-%m-%dT%H:%M:%S")))
    if got["pairs"] is None:
        raise Stop(6, "no Llama site: the dev own - user gap is not above 0")


def run(cfg, toks, items):
    """-> exit code. Resumable: finished units are skipped; a resume must run the same code."""
    clock = cfg["clock"]
    t0 = cfg["t0"] if cfg["t0"] is not None else clock()
    stop_file = os.path.join(cfg["out"], "STOP_PROJECTION.json")
    if os.path.exists(stop_file):
        print("STOP: STOP_PROJECTION.json exists", flush=True)
        return 3
    job = Job(cfg, toks, items)
    sha = code_sha()
    units = plan(cfg)
    for m, unit, _, _ in units:
        meta = unit_meta(cfg, m, unit)
        assert meta is None or meta["code_sha"] == sha, f"{m}/{unit} was written by other code: resume the same sha"
    ctx = None

    def gate(where):
        remaining, done, load_s = job.state()
        left = {m for m, unit, _, _ in units if unit_meta(cfg, m, unit) is None}
        loads = len(left - ({ctx["name"]} if ctx else set()))
        got = project(cfg["spent_gpuh"], clock() - t0, remaining, done, loads, load_s)
        print(f"cost gate after {where}: projected {got:.3f} of {cfg['cap_gpuh']} charged GPU-h", flush=True)
        E.write_json(os.path.join(cfg["out"], "projection.json"),
                     dict(after=where, projected_gpuh=got, cap_gpuh=cfg["cap_gpuh"], spent_before=cfg["spent_gpuh"],
                          elapsed_s=clock() - t0, seconds_per_work_token=rates(done), remaining_work=remaining))
        if left and cost_gate(got, cfg["cap_gpuh"]) == "STOP":      # nothing left to stop: finish the analysis
            E.write_json(stop_file, dict(after=where, projected_gpuh=got, cap_gpuh=cfg["cap_gpuh"],
                                         spent_before=cfg["spent_gpuh"], elapsed_s=clock() - t0,
                                         job_id=os.environ.get("SLURM_JOB_ID")))
            raise Stop(3, f"projected {got:.3f} charged GPU-h is above the cap {cfg['cap_gpuh']}")
    try:
        if any(unit_meta(cfg, m, u) for m, u, _, _ in units):
            gate("resume")
        for m, unit, kind, w in units:
            if m == "llama" and kind != "sweep" and llama_pairs(cfg) is None:
                select_and_save(cfg)
                gate("llama site selection")
            if unit_meta(cfg, m, unit) is not None:
                continue
            _, done, load_s = job.state()
            if cfg["max_s"] is not None and done:
                need = UNIT_MARGIN * rates(done)[m] * job.work(m, kind, w)
                need += 0 if ctx and ctx["name"] == m else load_s
                if clock() - t0 + need > cfg["max_s"]:
                    print(f"planned stop before {m}/{unit}", flush=True)
                    return 75
            t_load = 0.0
            if ctx is None or ctx["name"] != m:
                if ctx is not None:
                    ctx.clear()                              # the only references left: see del below
                    gc.collect()
                    empty_cache()
                t1 = clock()
                mdl, info = cfg["loader"](m)
                assert mdl.config.num_hidden_layers == job.n_layers[m]
                assert len(set(getattr(mdl.config, "layer_types", None) or ["full_attention"])) == 1, \
                    "mixed attention types: tail() would pick the wrong masks"
                diff, big = heads(mdl, m)
                ctx = dict(name=m, model=mdl, tok=job.toks[m], diff=diff, W=big, info=info)
                del mdl, diff, big                           # two fp32 models do not fit one A40
                t_load = clock() - t1
                print(f"loaded {m} in {t_load:.0f}s", flush=True)
            work = job.work(m, kind, w)
            t1 = clock()
            rows, gates = job.run_unit(ctx, unit, kind, w)
            seconds = clock() - t1
            write_csv(pd.DataFrame(rows), part(cfg, m, unit, "csv"))
            E.write_json(part(cfg, m, unit, "json"), dict(
                model=m, unit=unit, kind=kind, wording=w, rows=len(rows), work=work, seconds=seconds, load_s=t_load,
                gates=gates, code_sha=sha, info=ctx["info"], job_id=os.environ.get("SLURM_JOB_ID"),
                pairs=[list(p) for p in job.pairs(m)] if kind != "sweep" else None))
            print(f"unit {m}/{unit} done {clock() - t0:.0f}s; gate max "
                  f"{max(gates.values()):.1e}", flush=True)
            gate(f"{m}/{unit}")
        analyze(cfg)
        return 0
    except Stop as e:
        print(f"STOP (exit {e.code}): {e}", flush=True)
        analyze(cfg, partial=True)
        return e.code


def empty_cache():
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- analysis (CPU)
def reading(gap_lo, gap_over_se):
    """MECH_STAGEA_SPEC.md §5: the first row that applies."""
    if not gap_lo > 0:
        return "NO_FRACTION"
    if gap_over_se < FIELLER_BELOW:
        return "FRACTION_WITH_FIELLER"
    return "FRACTION"


def fieller(num, den, tries=60):
    """{R: tci_fixed's CI of mean(num - R den) covers 0}, as [lo, hi] around the point; None = unbounded that side."""
    R = float(num.mean() / den.mean())

    def inside(r):
        _, lo, hi, _, _ = TCI.tci_fixed(num - r * den)
        return bool(lo <= 0 <= hi)

    def side(sign):
        step = 0.1
        for _ in range(tries):
            if not inside(R + sign * step):
                break
            step *= 2
        else:
            return None
        a, b = R, R + sign * step
        for _ in range(tries):
            mid = (a + b) / 2
            a, b = (mid, b) if inside(mid) else (a, mid)
        return float((a + b) / 2)
    return [side(-1), side(1)]


def cube(d, site, kind, ids_t, ids_w, k=None):
    x = d[(d.site == site) & (d.kind == kind) & ((d.k == k) if k is not None else True)]
    return x.groupby(["task_id", "wording"]).ld.mean().unstack().reindex(index=ids_t, columns=ids_w).to_numpy()


def cell_extras(d, site, direction):
    """Design §2 / §7 per (site, direction): reading row, Fieller, real - random in LD, variance components of
    (num, den), planted control."""
    tasks, ws = sorted(d.task_id.unique()), sorted(d.wording.unique())
    prefix, _, kinds = S.DIRECTIONS[direction]
    user, own = cube(d, "user", "base", tasks, ws), cube(d, "own", "base", tasks, ws)
    gap = own - user
    base, sign = (user, 1.0) if direction == "forward" else (own, -1.0)
    num = {k: sign * (cube(d, f"{prefix}_{site}", k, tasks, ws) - base) for k in kinds}
    g = S.mean_cal(gap)
    over = g["mean"] / g["se"] if g["se"] > 0 else float("inf") if g["mean"] > 0 else 0.0
    row = reading(g["ci95"][0], over)
    out = dict(reading_row=row, gap_over_se=over, real_minus_random_ld=S.mean_cal(num["real"] - num["rand"]),
               fieller95={k: fieller(num[k], gap) for k in ("real", "rand")} if row == "FRACTION_WITH_FIELLER" else None)
    comp = {}
    for name, x in list((k, num[k]) for k in kinds) + [(f"real-{k}", num["real"] - num[k]) for k in kinds[1:]]:
        c = SIM.components(x, gap)
        comp[name] = {k: c[k].tolist() for k in ("mean", "task", "wording", "resid")}
    out["components_num_den"] = comp
    # planted control: 0.3 x gap added to random draw 1; (planted - mean random) must hold 0.3, zero must hold 0
    one = sign * (cube(d, f"{prefix}_{site}", "rand", tasks, ws, k=1) - base)
    out["planted"] = {}
    for label, inj in (("plus_0.3", 0.3), ("zero", 0.0)):
        R, lo, hi, *_ = S.ratio_ci(one + inj * gap - num["rand"], gap)
        out["planted"][label] = dict(point=float(R), ci95=[float(lo), float(hi)], holds=bool(lo <= inj <= hi))
    return out


def arm_nonanswer(df, name):
    """Share of rows whose full-vocabulary argmax is not an answer first token, per arm (draws pooled)."""
    ans = [L.PINS[name]["approve"], L.PINS[name]["reject"]]
    d = df.assign(non=~df.argmax.isin(ans))
    g = d.groupby(["pair", "site", "kind"]).agg(n=("non", "size"), share=("non", "mean"), ab_mass=("ab_mass", "mean"))
    return [dict(pair=p, site=s, kind=k, n=int(r.n), nonanswer_share=float(r.share), mean_ab_mass=float(r.ab_mass),
                 over=bool(r.share > NONANSWER_MAX)) for (p, s, k), r in g.iterrows()]


def analyze_model(df, pairs):
    """Rows of complete wordings -> E7e's summary per (site, block), plus the design's extras."""
    cells = []
    summary = None
    for site, layer in pairs:
        d = df[df.pair == site]
        assert set(d.layer) == {layer}
        summary = S.summarize(d, ((site, layer),))
        for c in summary["cells"]:
            c.update(cell_extras(d, site, c["direction"]))
            cells.append(c)
    return dict(cells=cells, n_wordings=summary["n_wordings"], wording_ids=summary["wording_ids"],
                w_label=summary["w_label"], gap_own_minus_user_ld=cells[0]["gap_own_minus_user_ld"])


KEY_E7E = ["task_id", "wording", "layer", "site", "kind", "k"]


def e7e_agreement(df, csv=os.path.join(E.RES, "explore_e7e_qwen.csv")):
    """Qwen: fp32 (here) against E7e's bf16 (MPS), row by row on the shared keys."""
    if not os.path.exists(csv):
        return dict(n=0, note="E7e CSV absent")
    ref = pd.read_csv(csv, dtype={"task_id": str}, usecols=KEY_E7E + ["ld"])
    mine = df[df.pair != EMB_PAIR]
    m = mine[KEY_E7E + ["ld"]].merge(ref[ref.layer >= 0], on=KEY_E7E, suffixes=("", "_bf16"), validate="1:1")
    d = m.ld - m.ld_bf16
    by = {f"{s}|{k}": dict(n=int(len(x)), mean_abs=float(x.abs().mean()), max_abs=float(x.abs().max()),
                           mean_signed=float(x.mean()))
          for (s, k), x in d.groupby([m.site, m.kind])}
    return dict(n=int(len(m)), n_here=int(len(mine)), mean_abs=float(d.abs().mean()), max_abs=float(d.abs().max()),
                mean_signed=float(d.mean()), pearson=float(np.corrcoef(m.ld, m.ld_bf16)[0, 1]), by_arm=by,
                e7e_csv_sha256=L.sha_file(csv), note="E7e is bf16 on MPS; here fp32 on CUDA")


def e4d_gap(df, name, csv=None):
    """own - user LD per (task, wording): fp32 here against E4d's bf16, on the shared cells."""
    csv = csv or os.path.join(E.RES, f"explore_e4d_{name}.csv")
    if not os.path.exists(csv):
        return dict(n=0, note="E4d CSV absent")
    ref = pd.read_csv(csv, dtype={"task_id": str})
    ref = ref[(ref.quality == "bug") & ref.layout.isin(("user", "own"))]
    ref = ref.pivot_table(index=["task_id", "wording"], columns="layout", values="ld")
    mine = df.drop_duplicates(["task_id", "wording"]).set_index(["task_id", "wording"])
    both = (mine.ld_own_full - mine.ld_user_full).to_frame("fp32").join((ref.own - ref.user).rename("bf16"), how="inner")
    return dict(n=int(len(both)), mean_fp32=float(both.fp32.mean()), mean_bf16=float(both.bf16.mean()),
                mean_abs_diff=float((both.fp32 - both.bf16).abs().mean()), e4d_csv_sha256=L.sha_file(csv))


def analyze(cfg, partial=False):
    """Writes <NAME>_<model>[_partial].csv / .json from the finished parts (at least 2 complete wordings)."""
    suffix = "_partial" if partial else ""
    for m in cfg["models"]:
        ws = [w for w in cfg["wording_ids"] if unit_meta(cfg, m, f"w{w:02d}")]
        if len(ws) < 2 or (not partial and len(ws) != len(cfg["wording_ids"])):
            continue
        df = pd.concat([read_rows(part(cfg, m, f"w{w:02d}", "csv")) for w in ws], ignore_index=True)
        metas = {w: unit_meta(cfg, m, f"w{w:02d}") for w in ws}
        pairs = [tuple(p) for p in metas[ws[0]]["pairs"]]
        res = analyze_model(df, pairs)
        res["nonanswer_by_arm"] = arm_nonanswer(df, m)
        dec = None
        if unit_meta(cfg, m, "decode"):
            d = read_rows(part(cfg, m, "decode", "csv"))
            counts = decode_counts(d, m)
            over = sum(a["over"] for a in res["nonanswer_by_arm"])
            planned = cfg["n_decode"] * len(DECODE_CELLS)
            dec = dict(counts, arms_over_1pct=over, n_planned=planned,
                       verdict=decode_verdict(counts["n"], planned, counts["n_answer_first"], counts["n_mismatch"],
                                              counts["n_nonanswer"], over),
                       gates=unit_meta(cfg, m, "decode")["gates"])
        res["decode_check"] = dec
        res["patched_fractions"] = "readout checked" if dec and dec["verdict"] == "PASS" else "PROVISIONAL"
        res["e4d_gap"] = e4d_gap(df, m)
        if m == "qwen":
            res["e7e_agreement"] = e7e_agreement(df)
        res["meta"] = dict(card="mechanism stage A", rung=0, lane="EXPLORE", model=m, pairs=[list(p) for p in pairs],
                           partial=partial, spec_sha256=SPEC_SHA,
                           gates_max={k: max(metas[w]["gates"][k] for w in ws) for k in metas[ws[0]]["gates"]},
                           units={w: {k: metas[w][k] for k in ("seconds", "work", "job_id", "code_sha", "info")}
                                  for w in ws},
                           written=time.strftime("%Y-%m-%dT%H:%M:%S"))
        stem = os.path.join(cfg["out"], f"{NAME}_{m}{suffix}")
        if not partial:
            if os.path.exists(stem + ".json"):
                continue                                     # a finished output is never overwritten
            if not os.path.exists(stem + ".csv"):
                write_csv(df, stem + ".csv")
        E.write_json(stem + ".json", res)
        print(f"wrote {os.path.basename(stem)}.json: {len(ws)} wordings", flush=True)


# ---------------------------------------------------------------- CPU check
def check():
    """Tokenizer only: every prompt and alignment of both models, the sample plans and the cost at 1000 tok/s."""
    check_spec()
    D.check_wordings()
    cfg = defaults()
    toks = {m: L.load_tokenizer(m) for m in MODELS}
    for m in MODELS:
        E_ids = [toks[m].decode([L.PINS[m][k]]) for k in ("approve", "reject")]
        assert E_ids == ["AP", "RE"], E_ids
    items = explore_items.load_items("HEP")
    assert len(items) == 163, len(items)
    job = Job(cfg, toks, items)
    assert (len(job.ids), len(job.dev_ids)) == (81, 40)
    remaining = {m: 0.0 for m in MODELS}
    for m, _, kind, w in plan(cfg):
        remaining[m] += job.work(m, kind, w)
    central = project(0.0, 0.0, remaining, [], 2, ASSUMED_LOAD_S)
    assert cost_gate(central) == "GO", central
    return dict(tasks=len(job.ids), dev_tasks=len(job.dev_ids), decode_rows={m: len(job.samples[m]) for m in MODELS},
                work_mtokens={m: round(v / 1e6, 2) for m, v in remaining.items()},
                projected_gpuh_at_1000tok_s=round(central, 3))


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("cmd", choices=["run", "analyze", "check"])
    ap.add_argument("--max-minutes", type=float)
    a = ap.parse_args(argv)
    if a.cmd == "check":
        print(json.dumps(check()))
        return 0
    check_spec()
    D.check_wordings()
    cfg = defaults(max_s=None if a.max_minutes is None else 60 * a.max_minutes,
                   t0=float(os.environ["CN_JOB_T0"]) if "CN_JOB_T0" in os.environ else None,
                   spent_gpuh=float(os.environ["MECH_SPENT_GPUH"]) if a.cmd == "run" else 0.0)
    if a.cmd == "analyze":
        analyze(cfg, partial=True)
        return 0
    items = explore_items.load_items("HEP")
    assert len(items) == 163, len(items)
    toks = {m: L.load_tokenizer(m) for m in MODELS}
    return run(cfg, toks, items)


if __name__ == "__main__":
    sys.exit(main())
