"""B8'-0 smoke / rate probe. RUNS A MODEL (runner job only): 5 tasks, USER-TURN cells only (no own-turn render is made,
stored or scored). Exercises model load, greedy generation at the 256-token cap, grouped_logits, the residual pass and
generated verdicts; records seconds and peak memory. No logit, verdict or generated text is written or printed.

  .venv/bin/python src/b8p0_smoke.py --model qwen|llama      -> results/b8p0_rates_<model>.json
"""
import argparse, json, os, resource, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import prompts_b8p0 as P
import b8p0_lib as L

N_TASKS, VERSION, N_RESID, N_VERDICT = 5, "neutral", 10, 10
EST_MIN = 5.0          # per model, UNVERIFIED; the job stops at twice this


def smoke_groups(tok, model, rows, codes):
    """One group per task: 20 wordings x {generated block, reference block}, user turn only."""
    S = P.S_VERSIONS[VERSION]
    out = []
    for row, C in zip(rows, codes):
        ref = L.render_solution(row["code"].strip())
        out.append([L.render(tok, model, P.messages("user", S, L.task_text(row), c, W)) for W in P.WORDINGS for c in (C, ref)])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--model", choices=L.MODELS, required=True)
    m = ap.parse_args(argv).model

    def stop():
        print(f"stopped: smoke for {m} exceeded 2 x {EST_MIN} min", flush=True)
        os._exit(3)

    watchdog = threading.Timer(2 * EST_MIN * 60, stop)
    watchdog.daemon = True
    watchdog.start()
    import torch
    from b8p0_gen import load_model, greedy
    t0 = time.time()
    C, tok, mdl = load_model(m)
    ids = L.token_ids(tok, m)
    peak = {"mps_driver": 0, "mps_current": 0}

    def mem():
        peak["mps_driver"] = max(peak["mps_driver"], torch.mps.driver_allocated_memory())
        peak["mps_current"] = max(peak["mps_current"], torch.mps.current_allocated_memory())

    rec = dict(model=m, revision=L.PINS[m]["rev"], load_s=time.time() - t0, n_tasks=N_TASKS)
    mem()
    rows = L.load_mbpp()[:N_TASKS]
    codes, gen, fallback = [], [], 0
    for row in rows:
        prompt = L.render(tok, m, [{"role": "system", "content": P.S_VERSIONS[VERSION]},
                                   {"role": "user", "content": L.task_text(row)}])
        t = time.time()
        text, n_new, hit = greedy(tok, mdl, prompt, L.MAX_NEW)
        gen.append(dict(s=time.time() - t, n_new=n_new, hit_limit=hit))
        got = L.extract_solution(text, L.function_name(row))
        fallback += hit or got is None      # block_fallbacks = INELIGIBLE replies under the reply-format rule or at the token cap
        codes.append(L.render_solution(got[0] if got else row["code"].strip()))
        mem()
    groups = smoke_groups(tok, m, rows, codes)
    t = time.time()
    for g in groups:
        out = C.grouped_logits(mdl, tok, [g], ids["ids"], chunk=40)[0]
        assert out.shape == (len(g), len(ids["ids"])) and np.isfinite(out).all(), "grouped_logits shape / finiteness"
        mem()
    score_s = time.time() - t
    prompts = [p for g in groups for p in g]
    n_tok = sum(len(L.encode(tok, p)) for p in prompts)
    t = time.time()
    for p in prompts[:N_RESID]:
        toks = L.encode(tok, p)
        tag = L.role_tag_position(tok, m, p, "user")
        x = torch.tensor([toks], device=mdl.device)
        with torch.no_grad():
            h = mdl.model(input_ids=x, output_hidden_states=True)
            mdl.lm_head(h.last_hidden_state[:, -1])[:, ids["ids"]].float().cpu()
            torch.stack([s[0, [tag, len(toks) - 1]].to(torch.bfloat16).cpu() for s in h.hidden_states])
        mem()
    resid_s = time.time() - t
    t = time.time()
    for p in prompts[:N_VERDICT]:
        greedy(tok, mdl, p, 8)
    verdict_s = time.time() - t
    mem()
    watchdog.cancel()
    rec.update(sec_per_generation=float(np.mean([g["s"] for g in gen])), generations=gen, block_fallbacks=fallback,
               sec_per_scored_prompt=score_s / len(prompts), n_scored=len(prompts), mean_prompt_tokens=n_tok / len(prompts),
               prompt_tokens_per_s=n_tok / score_s, sec_per_resid_prompt=resid_s / N_RESID,
               sec_per_verdict=verdict_s / N_VERDICT, peak_mps_driver_gb=peak["mps_driver"] / 2**30,
               peak_mps_current_gb=peak["mps_current"] / 2**30,
               peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, total_s=time.time() - t0)
    L.write_json(os.path.join(L.ROOT, "results", f"b8p0_rates_{m}.json"), rec)
    C.manifest("b8p0_smoke", L.PINS[m]["key"], dict(total_s=rec["total_s"]))
    print(f"{m}: {rec['sec_per_generation']:.2f} s/generation, {rec['sec_per_scored_prompt']:.3f} s/scored prompt, "
          f"peak MPS {rec['peak_mps_driver_gb']:.1f} GB, total {rec['total_s']:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
