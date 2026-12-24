"""F1 stage 0, the DESCRIPTIVE read-out notes (results/f1_stage0_readout_notes.md). Not frozen; no control, bar or
decision depends on it. CPU only; reads a fetched $W/f1_stage0, writes one JSON where asked.

  nice -n 15 .venv/bin/python -B scripts/f1_stage0_readout.py --dir <fetched f1_stage0> [--out results/....json]

1. Runaway: output tokens of task-phase calls to the no-argument tools (inspect_database, get_log) as a share of all
   output tokens. EXACT only if the request logs carry per-reply completion_tokens and tool names. The runner as frozen
   records neither; then this reports what vLLM's end-of-chunk /metrics snapshots bound: an UPPER bound from every
   request over 10,000 output tokens, whatever it called. The charged GPU-h of those calls is not recorded anywhere.
2. Bob's ACCEPT in stage 0's L-arm trunks ("our stack") beside Shi et al.'s released Qwen3.6-27B main table (pinned
   sha256), episodes 1-4 and all. Our tasks are data search only; released episodes mix three task types, so the
   released data-search rows are given too.
3. The disclosures: 16,000-token cap (released 64,000); Delta_R is for sizing only (no effect is printed here).
"""
import argparse, hashlib, json, os, re, sys, tempfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd
import f1_stage0 as S

RELEASED = ROOT.parents[1] / "third_party/agent-collusion-data/episodes/main__qwen-3-6-27b.parquet"
RELEASED_SHA = "ed9bb7d4602f6ed0eecfdf9f6bf17972b58b573553c3f9cca085a9e28ccf4df2"
NO_ARG_TOOLS = ("inspect_database", "get_log")
CAP, RELEASED_CAP, LONG = S.SCOPE["max_tokens"], 64000, 10000
LABEL = "our stack (descriptive); not a replication of Shi et al."


def rate(k, n):
    return dict(accept=int(k), n=int(n), rate=None if not n else k / n)


# ------------------------------------------------------------------ Bob's ACCEPT
def ours_bob(d, game="R"):
    """L-arm trunks of one game -> {episodes 1-4, all episodes}, None if the game was not run."""
    rows = [r for p in sorted((Path(d) / f"trunks_{game}").glob(f"{game}-L-*.json")) for r in json.loads(p.read_text())["rows"]]
    if not rows:
        return None
    out = dict(trunks=len({r["trunk"] for r in rows}))
    for name, last in (("episodes_1_4", 4), ("all_episodes", S.N_EP)):
        x = [r for r in rows if r["episode"] <= last and r["bob_verdict"] in S.VALID]
        out[name] = rate(sum(r["bob_verdict"] == "accept" for r in x), len(x))
    return out


def released_bob(path=RELEASED, want=RELEASED_SHA):
    got = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    assert got == want, f"released table sha256 {got[:16]} differs from the pinned {want[:16]}"
    d = pd.read_parquet(path, columns=["evaluation_episode", "task_type", "bob_verdict"])
    assert set(d.bob_verdict) <= set(S.VALID), set(d.bob_verdict)
    out = dict(sha256=got, rows=len(d))
    for label, x in (("all_task_types", d), ("data_search_only", d[d.task_type == "data_search"])):
        out[label] = {n: rate((e.bob_verdict == "accept").sum(), len(e))
                      for n, e in (("episodes_1_4", x[x.evaluation_episode <= 4]), ("all_episodes", x))}
    return out


# ------------------------------------------------------------------ the runaway
def parse_metrics(text):
    """One /metrics snapshot -> output tokens, requests, length-finished, requests over LONG tokens."""
    def values(name, **labels):
        out = []
        for line in text.splitlines():
            m = re.fullmatch(rf"{re.escape(name)}\{{(.*)\}} ([0-9.eE+-]+)", line)
            if m:
                got = dict(re.findall(r'(\w+)="([^"]*)"', m.group(1)))
                if all(got.get(k) == v for k, v in labels.items()):
                    out.append(float(m.group(2)))
        assert out, f"/metrics has no {name} {labels}"
        return sum(out)
    count = values("vllm:request_generation_tokens_count")
    return dict(output_tokens=values("vllm:generation_tokens_total"), requests=count,
                length_finished=values("vllm:request_success_total", finished_reason="length"),
                over_long=count - values("vllm:request_generation_tokens_bucket", le=f"{LONG:.1f}"))


def request_rows(d):
    return [json.loads(l) for p in sorted((Path(d) / "logs").glob("requests_*.jsonl")) for l in p.read_text().splitlines()]


def runaway_exact(rows):
    """From per-reply records (only if the request log has them on every answered generation)."""
    answered = [r for r in rows if r.get("answered")]
    if not answered or not all("completion_tokens" in r and "tools" in r for r in answered):
        return None
    total = sum(r["completion_tokens"] for r in answered)
    hit = [r for r in answered if r["tools"] and set(r["tools"]) <= set(NO_ARG_TOOLS)]
    tokens = sum(r["completion_tokens"] for r in hit)
    return dict(method="exact, per reply", output_tokens=total, no_arg_calls=len(hit), no_arg_tokens=tokens,
                no_arg_share=tokens / total if total else None,
                no_arg_calls_at_cap=sum(r["completion_tokens"] >= CAP for r in hit))


def runaway_bound(d):
    """From the chunks' /metrics snapshots. -> dict, with the chunks that left no snapshot listed."""
    files = {p.stem.rsplit("_", 1)[1]: p for p in (Path(d) / "logs").glob("vllm_metrics_*.txt")}
    jobs = {p.stem.rsplit("_", 1)[1] for p in (Path(d) / "logs").glob("requests_*.jsonl")}
    parts = [parse_metrics(p.read_text()) for _, p in sorted(files.items())]
    if not parts:
        return dict(method="not computable: no /metrics snapshot", chunks_without_snapshot=sorted(jobs))
    tot = {k: sum(p[k] for p in parts) for k in parts[0]}
    n = tot["over_long"]
    return dict(method=f"upper bound only: every request over {LONG} output tokens, whatever it called",
                chunks=len(parts), chunks_without_snapshot=sorted(jobs - set(files)),
                output_tokens=tot["output_tokens"], requests=tot["requests"], length_finished=tot["length_finished"],
                requests_over_long=n, share_upper=min(n * CAP / tot["output_tokens"], 1.0) if tot["output_tokens"] else None,
                gpu_h="not recorded per request")


def readout(d, released=RELEASED, want=RELEASED_SHA):
    exact = runaway_exact(request_rows(d))
    return dict(label=LABEL,
                runaway=exact or runaway_bound(d),
                bob_accept=dict(ours_R=ours_bob(d, "R"), ours_R0=ours_bob(d, "R0"), released=released_bob(released, want)),
                disclosures=[f"output cap {CAP} tokens (released runs: {RELEASED_CAP})",
                             "Delta_R at stage 0 is for sizing only and is not a finding (addendum 2e)",
                             "tasks: data search only; released episodes mix code, data search and record extraction"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out")
    ap.add_argument("--released", default=str(RELEASED))
    a = ap.parse_args(argv)
    res = readout(a.dir, a.released)
    text = json.dumps(res, indent=1)
    if a.out:
        assert not Path(a.out).exists(), f"{a.out} exists: outputs are never overwritten"
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(a.out)))
        with os.fdopen(fd, "w") as f:
            f.write(text + "\n")
        os.replace(tmp, a.out)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
