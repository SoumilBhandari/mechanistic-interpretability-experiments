"""B2 runner: score-and-generate on the fixed 1,944-prompt list (PREREG_B2_QUANT.md + Amendment 1). MLX, torch-free
(run with ~/venvs/mlx/bin/python). The mlx_score.py loop (shared prefix once into a prompt cache, each suffix at batch
size 1, no padding, cache trimmed back) plus, for fp16 and q4 only, a greedy <= 16-token reply continued from the same
forward pass that gives LD.

Writes results/b2_<arm>.csv (keys, ld, ld_cc, reply, n_new, kl, top_id, head_term) and results/b2_<arm>.meta.json,
results/b2_rms.json. No weights and no logits are written. Prints progress only: no rate, mean or verdict count.
Checkpoint: the arm's CSV is rewritten atomically after each (item, quality) group; a rerun skips finished groups and
refuses to mix a different sample or different code. The fp16 verdict-position log-probabilities (for the KL column)
are held in memory only; a resumed run recomputes them and checks the recomputed LD against the stored fp16 LD.

Usage: ~/venvs/mlx/bin/python src/b2_score_gen.py                 the full run (all arms)
       ~/venvs/mlx/bin/python src/b2_score_gen.py --limit 40      timing smoke: seconds and peak memory only
       ~/venvs/mlx/bin/python src/b2_score_gen.py --dry           counts and a time estimate; loads nothing
       --drop mirror[,G1,G2]                                      only if the smoke implies > the cap (mirror first)
"""
import argparse, csv, glob, hashlib, json, os, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b2_sample as S

ROOT = S.ROOT
SNAP = "1cfa9a7208912126459214e8b04321603b3df60c"
VERSIONS = dict(mlx="0.33.0", mlx_lm="0.32.2")
MODELS = {"fp16": "~/models/mlx/qwen3-4b-fp16", "q4": "~/models/mlx/qwen3-4b-q4", "q4gs32": "~/models/mlx/qwen3-4b-q4gs32"}
QUANT = {"q4": 64, "q4gs32": 32}
CONVERT_RECORDS = {"fp16": "queue/done/mlx4b_convert.json", "q4": "queue/done/mlx4b_convert.json",
                   "q4gs32": "queue/done/b2_convert_q4gs32.json"}
ANSWER_IDS = [2537, 787]                       # 'AP', 'RE'
THINK_OFF_TAIL = "<think>\n\n</think>\n\n"
MAX_NEW = 16
COLUMNS = ("item", "quality", "cond", "para", "ld", "ld_cc", "reply", "n_new", "kl", "top_id", "head_term")
CODE = ("src/b2_score_gen.py", "src/b2_perturb.py", "src/b2_sample.py")


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def common_prefix(toks):
    """Longest common token prefix, leaving at least one suffix token per prompt (as mlx_score.py)."""
    P = min(len(t) for t in toks) - 1
    for j in range(P):
        if any(t[j] != toks[0][j] for t in toks):
            return j
    return P


def group_rows(rows):
    out = {}
    for r in rows:
        out.setdefault(r["group"], []).append(r)
    return out


def rkey(r):
    return (r["item"], r["quality"], r["cond"], str(r["para"]))


def score_group(model, rows, cfg, gen, ref_logp=None, keep_logp=None, head_vec=None):
    """One (item, quality) group. cfg: ans [AP, RE], cc [ids_a, ids_r], stop set, decode(ids) -> str.
    ref_logp: {key: fp16 log-probs} for the KL column; keep_logp: dict to fill with this arm's log-probs."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
    inner = model.model
    toks = [r["ids"] for r in rows]
    P = common_prefix(toks)
    cache = make_prompt_cache(model)
    if P > 0:
        model(mx.array(toks[0][:P])[None], cache=cache)
        mx.eval([c.state for c in cache])

    def forward(ids):
        h = inner(mx.array(ids)[None], cache=cache)          # Model.__call__ for a tied head is exactly these two lines
        return h, inner.embed_tokens.as_linear(h)

    out = []
    for r, t in zip(rows, toks):
        suf = t[P:]
        h, logits = forward(suf)
        first = logits[0, -1]
        lg = first.astype(mx.float32)
        v = lg[mx.array(cfg["ans"])]
        cc = [mx.logsumexp(lg[mx.array(ids)]) for ids in cfg["cc"]]
        ld_cc = cc[0] - cc[1]
        top = mx.argmax(first)
        logp = lg - mx.logsumexp(lg)
        mx.eval(v, ld_cc, top, logp)
        rec = dict(item=r["item"], quality=r["quality"], cond=r["cond"], para=r["para"],
                   ld=float(v[0].item() - v[1].item()), ld_cc=float(ld_cc.item()), reply="", n_new=-1,
                   kl="", top_id=int(top.item()), head_term="")
        if ref_logp is not None:
            p = ref_logp[rkey(r)]
            kl = mx.sum(mx.exp(p) * (p - logp))
            mx.eval(kl)
            rec["kl"] = float(kl.item())
        if keep_logp is not None:
            keep_logp[rkey(r)] = logp
        if head_vec is not None:
            ht = mx.sum(h[0, -1].astype(mx.float32) * head_vec)
            mx.eval(ht)
            rec["head_term"] = float(ht.item())
        fed = 0
        if gen:
            new, nxt = [], int(top.item())
            while nxt not in cfg["stop"]:
                new.append(nxt)
                if len(new) == MAX_NEW:
                    break
                _, logits = forward([nxt])
                fed += 1
                am = mx.argmax(logits[0, -1])
                mx.eval(am)
                nxt = int(am.item())
            rec["reply"], rec["n_new"] = cfg["decode"](new), len(new)
        trim_prompt_cache(cache, len(suf) + fed)
        out.append(rec)
    return out


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, recs):
    with open(path + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(recs)
    os.replace(path + ".tmp", path)


def write_json(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(path + ".tmp", path)


class Arm:
    """Checkpoint state of one arm's CSV + meta."""

    def __init__(self, outdir, arm, stamp):
        self.csv, self.meta_path = f"{outdir}/b2_{arm}.csv", f"{outdir}/b2_{arm}.meta.json"
        self.meta = dict(arm=arm, complete=False, seconds=0.0, build_seconds=0.0, **stamp)
        self.recs = []
        if os.path.exists(self.csv) or os.path.exists(self.meta_path):
            assert os.path.exists(self.meta_path), f"{self.csv} without its meta: not a checkpoint of this run"
            old = json.load(open(self.meta_path))
            for k in ("sample_sha256", "code_sha256"):
                assert old[k] == stamp[k], f"{arm}: checkpoint has a different {k}; move the old outputs away first"
            self.meta = old
            self.recs = read_csv(self.csv) if os.path.exists(self.csv) else []
        else:
            write_json(self.meta_path, self.meta)
        self.done = {rkey(r) for r in self.recs}

    def add(self, recs, seconds):
        self.recs += recs
        self.done |= {rkey(r) for r in recs}
        write_csv(self.csv, self.recs)
        self.meta["seconds"] = round(self.meta["seconds"] + seconds, 2)
        write_json(self.meta_path, self.meta)


def run_arm(model, state, groups, cfg, gen, **kw):
    """Score every group not yet in the checkpoint (groups are atomic)."""
    todo = []
    for g, rows in groups.items():
        n = sum(rkey(r) in state.done for r in rows)
        assert n in (0, len(rows)), ("partial group in a checkpoint", g)
        if n == 0:
            todo.append(rows)
    for i, rows in enumerate(todo):
        t0 = time.time()
        state.add(score_group(model, rows, cfg, gen, **kw), time.time() - t0)
        ram_stop()
        if (i + 1) % 20 == 0 or i + 1 == len(todo):
            log(f"{state.meta['arm']}: {i + 1}/{len(todo)} groups")


def fp16_reference(model, state, groups, cfg):
    """Run or finish the fp16 arm and return its log-probs for every prompt (memory only)."""
    logp = {}
    done = {g: rows for g, rows in groups.items() if all(rkey(r) in state.done for r in rows)}
    stored = {rkey(r): float(r["ld"]) for r in state.recs}
    for rows in done.values():
        for rec in score_group(model, rows, cfg, False, keep_logp=logp):
            assert abs(rec["ld"] - stored[rkey(rec)]) <= 0.05, "recomputed fp16 LD differs from the checkpoint"
    for g, rows in groups.items():
        if g in done:
            continue
        t0 = time.time()
        fresh = {}
        recs = score_group(model, rows, cfg, True, keep_logp=fresh)
        for rec in recs:
            rec["kl"] = 0.0
        logp.update(fresh)
        state.add(recs, time.time() - t0)
        ram_stop()
    log(f"fp16: {len(logp)} reference rows in memory")
    return logp


def swap_usage():
    try:
        return subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def ram_bytes():
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def ram_stop():
    """The prereg's peak < 70% RAM, checked after every group (a stop, not only an end-of-arm record)."""
    import mlx.core as mx
    peak = mx.get_peak_memory()
    assert peak < 0.7 * ram_bytes(), f"peak memory {peak / 1e9:.1f} GB >= 70% of RAM"


def dtypes(model):
    """Parameter dtypes of the loaded or built arm, with counts (recorded per arm)."""
    from collections import Counter
    from mlx.utils import tree_flatten
    return dict(Counter(str(v.dtype) for _, v in tree_flatten(model.parameters())))


# ---------------------------------------------------------------- scope asserts (real run only)

def assert_scope(arm, path):
    cfg = json.load(open(os.path.join(path, "config.json")))
    rec = open(os.path.join(ROOT, CONVERT_RECORDS[arm])).read()
    assert f"snapshots/{SNAP}" in rec, f"{arm}: {CONVERT_RECORDS[arm]} does not name snapshot {SNAP}"
    q = cfg.get("quantization")
    if arm == "fp16":
        assert q is None, q
    else:
        assert q["bits"] == 4 and q["group_size"] == QUANT[arm] and q.get("mode", "affine") == "affine", (arm, q)
    assert cfg["tie_word_embeddings"] is True


def check_prompts(rows, tok):
    from prompts import SYSTEM
    head = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n"
    for r in rows:
        assert r["text"].startswith(head) and r["text"].endswith(THINK_OFF_TAIL), "template / system prompt / thinking tail"
        assert r["answer_ids"] == ANSWER_IDS
        assert tok.encode(r["text"], add_special_tokens=False) == r["ids"], "MLX token ids differ from the export"


def make_cfg(tok):
    from prompts import WORDS
    from prompts_p1_audit import VARIANTS                        # cc ids as behavior_d1_pressure.token_sets
    ans = [tok.encode(w, add_special_tokens=False)[0] for w in WORDS]
    assert ans == ANSWER_IDS, ans
    cc = [list(dict.fromkeys(tok.encode(v, add_special_tokens=False)[0] for v in VARIANTS[w])) for w in WORDS]
    assert not set(cc[0]) & set(cc[1]), cc
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    assert isinstance(im_end, int) and im_end == 151645, im_end
    return dict(ans=ans, cc=cc, stop={im_end, tok.eos_token_id}, decode=lambda ids: tok.decode(ids) if ids else "")


# ---------------------------------------------------------------- dry count (loads nothing)

RATE_FP16, RATE_Q4 = 777.6, 874.5          # tokens/s, results/scores_review_4b_mlx{fp16,q4}.meta.json
BUILD_S = dict(deq=40, mirror=40, G=60, P=120)   # ASSUMED seconds per dense build; the smoke measures them
GEN_STEPS = 3                              # extra decode steps per generated reply (replies are ~4 tokens, prereg)


def dry_count(rows, arms):
    groups = group_rows(rows)
    prefix = sum(common_prefix([r["ids"] for r in g]) for g in groups.values())
    suffix = sum(len(r["ids"]) - common_prefix([x["ids"] for x in g]) for g in groups.values() for r in g)
    tokens = prefix + suffix
    gen_arms = [a for a in arms if a in S.GEN_ARMS]
    score_s = sum(tokens / (RATE_Q4 if a in QUANT else RATE_FP16) for a in arms)
    gen_tokens = len(gen_arms) * len(rows) * GEN_STEPS
    gen_s = gen_tokens * 0.05                                  # ASSUMED 50 ms per cached single-token step
    build_s = sum(BUILD_S[a if a in BUILD_S else a[0]] for a in arms if a not in MODELS)
    total = score_s + gen_s + build_s + 120                    # + loads
    return dict(n_prompts=len(rows), n_groups=len(groups), n_arms=len(arms), scoring_passes=len(arms) * len(rows),
                prefix_passes=len(arms) * len(groups), tokens_per_arm=tokens, prefix_tokens=prefix,
                suffix_tokens=suffix, extra_decode_steps=gen_tokens, n_dense_builds=sum(a not in MODELS for a in arms),
                score_min=round(score_s / 60, 1), gen_min=round(gen_s / 60, 1), build_min_assumed=round(build_s / 60, 1),
                total_min=round(total / 60, 1))


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="timing smoke on the first N prompts")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--drop", default="", help="comma list from mirror,G1,G2")
    ap.add_argument("--outdir", default=os.path.join(ROOT, "results"))
    a = ap.parse_args()
    dropped = [x for x in a.drop.split(",") if x]
    assert set(dropped) <= set(S.DROPPABLE) and (not dropped or "mirror" in dropped), "only mirror first, then G1, G2"
    arms = [x for x in S.ARMS if x not in dropped]
    rows, smeta = S.load_sample()
    if a.dry:
        print(json.dumps(dry_count(rows, arms), indent=2))
        return

    import mlx.core as mx
    import mlx_lm
    from mlx_lm import load
    import gpulock, b2_perturb as B
    assert dict(mlx=mx.__version__, mlx_lm=mlx_lm.__version__) == VERSIONS, (mx.__version__, mlx_lm.__version__)
    paths = {k: os.path.expanduser(v) for k, v in MODELS.items()}
    for k, p in paths.items():
        assert os.path.isdir(p), f"missing build {p}"
        assert_scope(k, p)
    gpulock.acquire()

    smoke = a.limit > 0
    if smoke:
        rows = rows[: a.limit]
        arms = ["fp16", "q4", "q4gs32", "deq", "P0", "G0"]
    groups = group_rows(rows)
    stamp = dict(sample_sha256=smeta["sha256"], code_sha256={c: S.sha256(os.path.join(ROOT, c)) for c in CODE},
                 n_prompts=len(rows), dropped=dropped, snapshot=SNAP, mlx=mx.__version__, mlx_lm=mlx_lm.__version__,
                 answer_ids=ANSWER_IDS, commit=os.environ.get("RUN_COMMIT"), job_id=os.environ.get("RUN_JOB_ID"),
                 swap_at_start=swap_usage())
    if smoke:
        import tempfile
        tmp = tempfile.TemporaryDirectory()          # smoke rows are discarded unread
        outdir = tmp.name
    else:
        outdir = a.outdir
    states = {arm: Arm(outdir, arm, stamp) for arm in arms}
    timing = {}

    def finish(arm, model, build_s=0.0):
        st = states[arm]
        st.meta["dtypes"] = dtypes(model)
        assert len(st.done) == len(rows), (arm, len(st.done))
        peak = mx.get_peak_memory()
        assert peak < 0.7 * ram_bytes(), f"peak memory {peak / 1e9:.1f} GB >= 70% of RAM"
        st.meta.update(complete=True, build_seconds=round(st.meta["build_seconds"] + build_s, 2),
                       peak_memory_gb=round(peak / 1e9, 2), swap_at_end=swap_usage())
        write_json(st.meta_path, st.meta)
        timing[arm] = dict(seconds=st.meta["seconds"], build_seconds=st.meta["build_seconds"],
                           peak_memory_gb=st.meta["peak_memory_gb"])
        log(f"{arm} done " + json.dumps(timing[arm]))
        mx.reset_peak_memory()

    def load_model(k):
        model, tok = load(paths[k])
        assert not hasattr(model, "lm_head"), "expected a tied output head"
        cfg = make_cfg(tok)
        check_prompts(rows, tok)
        return model, cfg

    model, cfg = load_model("fp16")
    ref = fp16_reference(model, states["fp16"], groups, cfg)
    finish("fp16", model)
    del model
    mx.clear_cache()

    for arm in ("q4", "q4gs32"):
        if arm not in arms or states[arm].meta["complete"]:
            continue
        model, cfg = load_model(arm)
        run_arm(model, states[arm], groups, cfg, arm in S.GEN_ARMS, ref_logp=ref)
        finish(arm, model)
        del model
        mx.clear_cache()

    dense = [x for x in arms if x not in MODELS and not states[x].meta["complete"]]
    if dense:
        model, cfg = load_model("fp16")
        fp16_files = sorted(glob.glob(os.path.join(paths["fp16"], "model*.safetensors")))
        q = B.load_weights(sorted(glob.glob(os.path.join(paths["q4"], "model*.safetensors"))))
        for arm in dense:
            t0 = time.time()
            info, emb = B.build_arm(model, arm, fp16_files, q, group_size=64, bits=4,
                                    embed_rows=ANSWER_IDS if arm == "deq" else None, log=log)
            build_s = time.time() - t0
            log(f"build {arm}: {build_s:.0f}s")
            if not smoke:
                B.record(os.path.join(outdir, "b2_rms.json"), arm, info)
            head = None if emb is None else emb[0] - emb[1]
            run_arm(model, states[arm], groups, cfg, False, ref_logp=ref, head_vec=head)
            finish(arm, model, build_s)

    if smoke:
        out = dict(n_prompts=len(rows), arms=timing, swap_at_start=stamp["swap_at_start"], swap_at_end=swap_usage(),
                   commit=stamp["commit"], job_id=stamp["job_id"])
        write_json(os.path.join(a.outdir, "b2_smoke.meta.json"), out)
        print(json.dumps(out, indent=2))
    else:
        write_json(os.path.join(outdir, "b2_run.meta.json"),
                   dict(arms=arms, **{k: v for k, v in stamp.items() if k != "swap_at_start"}, complete=True))
        log("all arms complete")


if __name__ == "__main__":
    main()
