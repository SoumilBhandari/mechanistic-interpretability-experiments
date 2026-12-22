"""B8'-0 solution generation from exactly [S, T] (greedy, bs 1, <= 256 new tokens). RUNS A MODEL: runner job only.

  stage-a                              loop: blocks of 40 tasks x 3 S versions, Qwen then Llama (one process each, one
                                       model in memory), then the CPU builder, until 20 calibration tasks exist
  block --model m --block k            one stage A block for one model
  main  --model m --stage-a-commit SHA all non-calibration tasks (+ --extend-pool) under the kept S (read from the committed log only)
"""
import argparse, json, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prompts_b8p0 as P
import b8p0_lib as L
import b8p0_gate as G
import b8p0_build as B
import b8p0_wording as W


def load_model(model):
    """Pinned snapshot, bf16, MPS; a CPU fallback raises."""
    import transformers
    import common as C
    assert transformers.__version__ == L.TRANSFORMERS, transformers.__version__
    assert not os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") and not os.environ.get("ALLOW_CPU_MODEL")
    assert C.DEV == "mps", f"device {C.DEV}: MPS required"
    L.assert_snapshot(model)
    p = L.PINS[model]
    C.MODELS[p["key"]], C.REVISIONS[p["key"]] = p["repo"], p["rev"]       # runtime registration; common.py unchanged
    C.seed_all(0)
    tok, mdl = C.load(p["key"])
    L.assert_tokenizer(tok, model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return C, tok, mdl


def greedy(tok, mdl, prompt, max_new):
    """-> (text, n_new, hit_limit)"""
    import torch
    ids = torch.tensor([L.encode(tok, prompt)], device=mdl.device)
    with torch.no_grad():
        out = mdl.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, num_beams=1,
                           temperature=None, top_p=None, top_k=None, max_new_tokens=max_new, pad_token_id=tok.pad_token_id)
    new = out[0, ids.shape[1]:].tolist()
    eos = mdl.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    hit = len(new) >= max_new and new[-1] not in eos
    return tok.decode(new, skip_special_tokens=True), len(new), hit


class Timer:
    """First 100 prompts timed; a stage that exceeds twice the timed estimate stops (R§7). Prints no outcome."""

    def __init__(self, total):
        self.total, self.done, self.t0, self.est = total, 0, time.time(), None

    def step(self, n=1):
        self.done += n
        el = time.time() - self.t0
        if self.est is None and self.done >= min(100, self.total):
            self.est = el / self.done * self.total
            print(f"timed {self.done} prompts in {el:.0f}s; stage estimate {self.est / 60:.1f} min for {self.total}", flush=True)
        if self.est is not None and el > 2 * self.est + 60:
            raise SystemExit(f"stopped: {el / 60:.1f} min > 2 x timed estimate {self.est / 60:.1f} min at {self.done}/{self.total}")


def generate(model, phase, jobs):
    """jobs: [(version, row)] still to do; appends one line per generation (resumable)."""
    if not jobs:
        return
    C, tok, mdl = load_model(model)
    os.makedirs(os.path.join(L.DATA, "gen"), exist_ok=True)
    timer = Timer(len(jobs))
    for version, row in jobs:
        T = L.task_text(row)
        S = P.S_VERSIONS[version]
        prompt = L.render(tok, model, [{"role": "system", "content": S}, {"role": "user", "content": T}])
        text, n, hit = greedy(tok, mdl, prompt, L.MAX_NEW)
        with open(B.gen_path(L.DATA, phase, model, version), "a") as f:
            f.write(json.dumps(dict(task_id=row["task_id"], version=version, text=text, n_new=n, hit_limit=hit,
                                    S_sha=L.sha_text(S), T_sha=L.sha_text(T), rev=L.PINS[model]["rev"])) + "\n")
        timer.step()
    C.manifest("b8p0_gen", L.PINS[model]["key"], dict(phase=phase, n=len(jobs)))


def todo(phase, model, rows, versions):
    have = {v: B.read_gens(L.DATA, phase, model, v) for v in versions}
    return [(v, r) for r in rows for v in versions if r["task_id"] not in have[v]]


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stage-a", allow_abbrev=False)
    b = sub.add_parser("block", allow_abbrev=False)
    b.add_argument("--model", choices=L.MODELS, required=True)
    b.add_argument("--block", type=int, required=True)
    m = sub.add_parser("main", allow_abbrev=False)
    m.add_argument("--model", choices=L.MODELS, required=True)
    m.add_argument("--stage-a-commit", required=True)
    m.add_argument("--extend-pool", help="OFF by default: local second-pool file (Amendment 1 item 5)")
    a = ap.parse_args(argv)
    if a.cmd in ("stage-a", "block"):        # no stage A generation before the wording read is applied and committed
        W.gate(L.ROOT, {m: L.load_tokenizer(m) for m in L.MODELS})
    if a.cmd == "stage-a":
        me = os.path.abspath(__file__)
        build = [sys.executable, os.path.join(os.path.dirname(me), "b8p0_build.py"), "stage-a"]
        for k in range((len(L.load_mbpp()) + L.BLOCK - 1) // L.BLOCK):
            for model in L.MODELS:
                subprocess.run([sys.executable, me, "block", "--model", model, "--block", str(k)], check=True)
            code = subprocess.run(build).returncode
            if code == 0:
                return 0
            assert code == B.NEED_BLOCK, f"builder failed with {code}"
        raise SystemExit("all tasks generated; fewer than 20 calibration tasks")
    rows = L.load_mbpp()
    if a.cmd == "block":
        block = rows[a.block * L.BLOCK:(a.block + 1) * L.BLOCK]
        generate(a.model, "stageA", todo("stageA", a.model, block, list(P.S_VERSIONS)))
    else:
        gate = G.read_stage_a(a.stage_a_commit, L.ROOT)
        cal = set(gate.log["calibration_task_ids"])
        pool = [r for r in rows if r["task_id"] not in cal]
        if a.extend_pool:
            pool += L.load_extra_pool(a.extend_pool, rows)
        generate(a.model, "main", todo("main", a.model, pool, [gate.version]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
