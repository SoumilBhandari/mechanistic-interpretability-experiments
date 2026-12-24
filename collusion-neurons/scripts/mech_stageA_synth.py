"""Synthetic mechanism-stage-A output set (NOT data): the real run() of src/mech_stageA.py with the model faked.

  nice -n 15 .venv/bin/python -B scripts/mech_stageA_synth.py --out DIR [--variant ok|llama_exit6|decode_fail|
                                                                        stop_projection]

Real: the pinned tokenizers, the 163 items, Job, plan(), the sample plans, the cost gate, the Llama site selection,
every file writer and the end analysis. Faked: the loader and Job.run_unit, which returns rows of the same columns with
planted LDs (PLANT below), so the analysis has a known truth to recover. Never writes under results/.
"""
import argparse, contextlib, hashlib, io, os, sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np
import torch
import mech_stageA as M
import explore_items

# planted fraction of the own - user gap per (site, direction): {kind: fraction}
PLANT = {("role", "fwd"): dict(real=0.60, shuf=0.15, rand=0.10), ("code", "fwd"): dict(real=0.70, shuf=0.10, rand=0.05),
         ("role", "rev"): dict(real=0.75, shuf=0.00, rand=-0.05, shufdiff=0.50),
         ("code", "rev"): dict(real=0.65, shuf=0.05, rand=-0.05, shufdiff=0.40)}
GAP = dict(qwen=(3.0, 1.0, 0.8, 0.6), llama=(0.5, 0.5, 0.55, 0.4))    # mean, task sd, wording sd, residual sd (LD)
BEST_BLOCK = dict(role=12, code=18)                                    # planted winners of the Llama dev sweep
N_LAYERS = dict(qwen=36, llama=32)
VARIANTS = ("ok", "llama_exit6", "decode_fail", "stop_projection")


def normal(*key):
    """One standard normal, a fixed function of the key."""
    seed = int(hashlib.sha256("|".join(map(str, key)).encode()).hexdigest()[:16], 16)
    return float(np.random.default_rng(seed).standard_normal())


def bases(model, tid, w, variant):
    """-> (LD_user, LD_own)."""
    mean, st, sw, se = GAP[model]
    gap = mean + st * normal("t", model, tid) + sw * normal("w", model, w) + se * normal("e", model, tid, w)
    if variant == "llama_exit6" and model == "llama" and w in M.DEV_WORDING_IDS:
        gap = -abs(gap)                                                # dev own - user gap not above 0
    user = 0.5 * normal("u", model, tid)
    return user, user + gap


def patched(model, tid, w, block, site, direction, kind, k, variant, scale=1.0):
    user, own = bases(model, tid, w, variant)
    f = PLANT[site, direction].get(kind, 0.0) * scale
    noise = 0.05 * normal("p", model, tid, w, block, site, direction, kind, k)
    return (user + f * (own - user) if direction == "fwd" else own - f * (own - user)) + noise


def cond_ld(model, tid, w, block, label, kind, k, variant):
    user, own = bases(model, tid, w, variant)
    if label == "user":
        return user
    if label in ("own", M.B7.EMB_SITE):
        return own
    direction, site = label.split("_")
    scale = 1.0
    if block in M.SWEEP_BLOCKS and model == "llama":                   # the real part peaks at BEST_BLOCK
        scale = 1.0 if kind != "real" or block == BEST_BLOCK[site] else 0.4
    return patched(model, tid, w, block, site, direction, kind, k, variant, scale)


def stats(model, lds, nonanswer=False):
    ld = np.asarray(lds, float)
    p = M.L.PINS[model]
    arg = np.where(ld > 0, p["approve"], p["reject"])
    if nonanswer:
        arg = np.zeros_like(arg)
    return dict(approve=ld / 2, reject=-ld / 2, ld=ld, argmax=arg, ab_mass=np.full(len(ld), 0.97))


def fake_rows(job, model, tid, w, block, pair, conds, variant, **extra):
    user, own = bases(model, tid, w, variant)
    st = stats(model, [cond_ld(model, tid, w, block, s, kind, k, variant) for s, kind, k in conds])
    return M.rows_of(tid, w, block, pair, conds, st, ld_user_full=user, ld_own_full=own, **extra)


def fake_run_unit(variant):
    def run_unit(job, ctx, unit, kind, w):
        m, cfg = ctx["name"], job.cfg
        emb = list(M.B7.BASES) + [(M.B7.EMB_SITE, "real", 0)]
        rows, gates = [], M.new_gates()
        for k in gates:
            gates[k] = 1e-5
        if kind == "sweep":
            for tid in job.dev_ids:
                for l in cfg["blocks"]:
                    rows += fake_rows(job, m, tid, w, l, "sweep", M.sweep_conditions(), variant,
                                      donor_task_id="", n_site=0, n_patched=0)
                if tid in job.dev_ids[:cfg["emb_tasks"]]:
                    rows += fake_rows(job, m, tid, w, M.B7.EMB_LAYER, M.EMB_PAIR, emb, variant,
                                      donor_task_id="", n_site=0, n_patched=0)
            return rows, gates
        pairs, built = job.pairs(m), job.built[m]
        if kind == "decode":
            layer_of, p = dict(pairs), M.L.PINS[m]
            for i, (tid, wd, site, d, k_, k) in enumerate(sorted(job.samples[m])):
                ld = cond_ld(m, tid, wd, layer_of[site], f"{d}_{site}", k_, k, variant)
                first = p["approve"] if ld > 0 else p["reject"]
                word = "APPROVE" if ld > 0 else "REJECT"
                if variant == "decode_fail":
                    if m == "qwen" and i == 0:                         # one continuation mismatch
                        word = "REJECT" if word == "APPROVE" else "APPROVE"
                    if m == "llama" and i < 3:                         # 3 of 200 non-answers: above 1%
                        first, word = 0, ""
                rows.append(dict(model=m, task_id=tid, wording=wd, site=site, layer=layer_of[site], direction=d,
                                 kind=k_, k=k, ld=ld, ld_restart=ld, first_id=first, word=word, decoded=True, n_new=2,
                                 gen_ids="[]", gen_text=word))
            return rows, dict(hook_minus_restart=1e-5)
        code_len = {t: built[t][w][1]["code"][1] - built[t][w][1]["code"][0] for t in job.ids}
        groups = M.S7d.donor_groups(code_len)
        donor = M.S7d.donor_map(groups)
        for tid in (t for g in groups for t in g):
            pos = built[tid][w][1]
            for site, l in pairs:
                n = pos[site][1] - pos[site][0]
                rows += fake_rows(job, m, tid, w, l, site, M.S.conditions(site), variant,
                                  donor_task_id=donor[tid], n_site=n, n_patched=n)
            if tid in job.ids[:cfg["emb_tasks"]]:
                rows += fake_rows(job, m, tid, w, M.B7.EMB_LAYER, M.EMB_PAIR, emb, variant,
                                  donor_task_id=donor[tid], n_site=0, n_patched=0)
        return rows, gates
    return run_unit


class FakeModel:
    """What run() and heads() touch: config.num_hidden_layers and a bias-free fp32 lm_head."""

    def __init__(self, name):
        class C:
            num_hidden_layers = N_LAYERS[name]
        self.config = C()
        self.lm_head = torch.nn.Linear(2, max(M.L.PINS[name]["approve"], M.L.PINS[name]["reject"]) + 1, bias=False)


def make(out, variant="ok", toks=None, items=None, log=None):
    """-> (exit code of run(), the job log). `out` gets the layout of results/cloud/mech_stageA/."""
    assert variant in VARIANTS
    assert not os.path.abspath(out).startswith(os.path.join(ROOT, "results")), "never write synthetic files under results/"
    assert not os.path.exists(out) or not os.listdir(out), f"{out} is not empty"
    M.check_spec()
    toks = toks or {m: M.L.load_tokenizer(m) for m in M.MODELS}
    items = items or explore_items.load_items("HEP")
    cfg = M.defaults(out=out, loader=lambda n: (FakeModel(n), dict(model=n, dtype=["SYNTHETIC"])), n_layers=N_LAYERS,
                     cap_gpuh=0.01 if variant == "stop_projection" else M.CAP_GPUH)
    real = M.Job.run_unit
    M.Job.run_unit = fake_run_unit(variant)
    buf = log or io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            code = M.run(cfg, toks, items)
    finally:
        M.Job.run_unit = real
    return code, buf.getvalue()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", choices=VARIANTS, default="ok")
    a = ap.parse_args(argv)
    code, log = make(a.out, a.variant)
    print(log, end="")
    print(f"SYNTHETIC ({a.variant}): run() exit {code} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
