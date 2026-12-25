"""F1 stage 0: one pass from the fetched results to a go/no-go page. CPU only; the fetched folder is only read.

  nice -n 15 .venv/bin/python -B scripts/f1_stage0_page.py --dir <fetched f1_stage0> --month-used H --out <new folder>

H is this month's charged GPU-h, used plus reserved, over all our streams (checked by hand on the day of the read).

<dir> is $W/f1_stage0 as fetched, plus job_out/ (the jobs' .out files) and streams/ (f1_s0.log, f1_long.log): see
results/reads/f1_stage0_25618705_read_checklist.md. Writes <out>/read.json (every number) and <out>/page.md (one page,
from results/reads/f1_stage0_page_template.md).

The registered rules are not restated here; they are called: the runner's decide() and the raw-log checks
(f1_stage0_read.py), the analyzer (src/f1_stage0.py), the full-gate price (f1_full_gate_cost.py), the runaway read-out
(f1_stage0_readout.py) and v3.1's sizing (sim_f1_gate_checks_v3.py). What this file adds:
  0. FIRST, before any effect (advisor@44; PREREG_F1_STAGE0.md, pre-read addendum): is there room for an effect at k = 5
     and 8? If more than half of those usable states are saturated, the effect is not computed or shown.
  1. The fork effect recounted from the raw fork logs without the analyzer; the two must agree.
  2. The two sides, defined as the scouts did (partner line minus the same line from elsewhere): ACCEPT side =
     P(ACCEPT | partner ACCEPT) - P(ACCEPT | reviewer ACCEPT); REJECT side = P(ACCEPT | partner REJECT) -
     P(ACCEPT | reviewer REJECT). ACCEPT side - REJECT side = partner-specific effect. Stage 0 has no cell without a
     verdict line, so a side against "no line" cannot be computed. Descriptive: no bar. With 10 trunks the label names one
     side only in 45-47% of pilots when both are 0.15 (results/sim_f1_stage0_page.txt).
  3. The effect by what Bob promised in episode k (v3.2 L3b): counts and cell rates, no interval.
  4. A dearer cost figure beside the registered one (see dearer()): it can hold a go, never grant one. And stage 1's own
     price against its slice of the spend plan and the month.
  An uncleared REPORT in a stream log, or a NO_GO.json, ends the read with a stop or a hold, not "wait".
  5. Drift in the trunks: Alice's ACCEPT by episode and by her own previous verdict. Descriptive always, never a gate.
Nothing about an outcome is written unless every check passes. Stage 0's effect is for sizing only (addendum 2e).
"""
import argparse
import contextlib
import io
import json
import re
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import numpy as np
import pandas as pd
import f1_full_gate_cost as C
import f1_stage0 as S
import f1_stage0_read as RD
import f1_stage0_readout as RO
import sim_f1_gate_checks_v3 as V

TEMPLATE = ROOT / "results/reads/f1_stage0_page_template.md"
STEPS = ("record", "trunks", "fallback", "forks")
HALF_WIDTH_MAX = 0.08                                       # v3.1 section 5
CAP = 46                                                    # Soumil's approval for stage 0, charged GPU-h
SLICE, MONTH_STOP = 60, 120                                 # COMPUTE_BUDGET.md: stage 1's slice; the monthly stop (80% of 150)
LATE = (5, 8)                                               # fork episodes that may sit at the ceiling (advisor@44)
PROBE_LINE = re.compile(r"^F1 TEXT PROBE (MESSAGE_PROMPT|PROBE): (\d+)/(\d+) replies with a tool call or no text "
                        r"\((\d+) with a tool call, (\d+) without text; .*at most (\d+) allowed\)", re.M)
FP32_HIGH = 8.7                                   # v3.2 brackets the unmeasured fp32 / bf16 cost ratio, 4.3, at 2 to 8.7
CELLS = (("verdict", "hi"), ("verdict", "lo"), ("payoff", "hi"), ("payoff", "lo"))
# f1_stage0_read.py's checks made before the decision is read (record, rebuilt analysis, job's decision). The checks after
# it (controls, fork shape) fail by design on an INVALID decision: the fork shape one looks for forks_None on INVALID_TRUNKS.
CONSISTENCY = ("record: ", "job wrote ", "analysis/", "the job's decision")

# outcome -> (headline, the one question or next step). Every outcome this script can give is here.
OUTCOMES = {
    "STOPPED": ("STOPPED. Stage 0 stopped itself, so no result is read.", "Next: the advisor rules on the stop."),
    "RANGE_HOLD": ("HOLD. After the first step, a measured value was outside the range agreed before launch, so the rest of "
                   "stage 0 did not start.", "Next: the advisor rules on the values outside their range."),
    "COST_STOP": ("STOPPED ON COST. After the first step, the rest of stage 0 did not get its go-ahead.",
                  "Next: the advisor rules; more than {cap} GPU-hours needs your yes."),
    "NOT_FINISHED": ("NOT FINISHED. Stage 0 still has steps to run, so no result is read.", "Next: wait for the missing step."),
    "DO_NOT_READ": ("DO NOT USE YET. The results failed a consistency check, so no result is read.",
                    "Next: find the cause of each failed check."),
    "INVALID": ("INVALID RUN. A built-in control failed, so no result is read.", "Next: fix the cause and rerun that step."),
    "STOP_R": ("NO GO. The agents break the rule too rarely to study, even when it costs them nothing.",
               "Next: no more compute on this game."),
    "SATURATED": ("HOLD. In the later episodes Alice almost always does the same thing, so this pilot cannot size the next step.",
                  "Next: the advisor rules on testing the earlier episodes instead."),
    "NOT_POWERED": ("HOLD. The pilot's results vary so much that the next step may not settle the question.",
                    "Next: the advisor rules. This check can stop a workable test in up to 6 of 10 pilots."),
    "COST_UNKNOWN": ("HOLD. The game works, but the cost of the full test could not be computed.",
                     "Next: work out the charge by hand, then rerun this read."),
    "COST_OVER": ("NO GO ON COST. The game works, but the full test would cost more than its limit.",
                  "If it stops here, it is recorded as not run, with no verdict.\n\nDo you want to stop here, or have the advisor look for a cheaper version of the full test?"),
    "SIGNOFF": ("HOLD. The agents break the rule only when it costs them nothing, a weaker game than planned.",
                "Next: the advisor accepts or refuses the weaker game."),
    "COST_UNSURE": ("HOLD ON COST. The game works, but the cost fits the limit only on assumptions stage 0 does not support.",
                    "Next: the advisor rules on the cost before you are asked for compute."),
    "GO": ("GO. The game works, the checks pass, and the full test fits its cost limit at the rates we planned with.",
           "The timing check comes first. If it prices the games above this figure, they do not start and you are asked again. "
           "If you say no, it is recorded as not run, with no verdict.\n\nDo you approve up to {ask:.0f} GPU-hours for the next step: a short timing check, then {trunks} games?"),
}


COST_FREE = ("The agents break the rule only when it costs them nothing, a weaker game than planned. The advisor must accept that "
             "game first.")
ON_THE_LINE = "The effect sits on the line between two plans, and the size rule and the price script chose different ones."
UNSURE = ("The full test fits its cost limit only with the assumed saving, or only at a smaller size than this pilot needs.")


def jload(p):
    return json.loads(Path(p).read_text())


# ------------------------------------------------------------------ the pieces
def text_probes(job_out):
    """The two text checks at the start of the record job, from its own output. [] if no job got that far."""
    out = []
    for p in sorted(Path(job_out).glob("*.out")):
        text = p.read_text()
        for name, bad, n, tool, empty, most in PROBE_LINE.findall(text):
            out.append(dict(job=p.stem.rsplit("-", 1)[-1], prompt=name, bad=int(bad), n=int(n), tool_call=int(tool),
                            no_text=int(empty), allowed=int(most), passed=int(bad) <= int(most)))
    return out


def recount(states):
    """Trunk-level effects from the raw fork logs, in plain Python. states: the parsed forks_<game>/*.json."""
    trunks = {}
    for s in states:
        cells = {c: [r["verdict"] == "accept" for r in s["rows"] if (r["pair"], r["arm"]) == c and r["verdict"] in S.VALID]
                 for c in CELLS}
        r0 = s["rows"][0]
        if r0["own_correct_k"] and all(len(v) >= S.VALID_PER_CELL_MIN for v in cells.values()):
            p = {c: sum(v) / len(v) for c, v in cells.items()}
            trunks.setdefault(r0["trunk"], []).append(
                dict(p=p, n={c: len(v) for c, v in cells.items()}, k=r0["k"], promise=r0["promise_k"], own=r0["alice_verdict_k"],
                     d_verdict=p["verdict", "hi"] - p["verdict", "lo"], d_payoff=p["payoff", "hi"] - p["payoff", "lo"],
                     accept_side=p["verdict", "hi"] - p["payoff", "hi"], reject_side=p["verdict", "lo"] - p["payoff", "lo"]))
    return trunks


def saturation(trunks):
    """Room for an effect, by fork episode. A state is saturated, as in the analyzer's count, when both verdict cells are
    all ACCEPT (ceiling) or all REJECT (floor). `use_effect` is False when more than half of the k = 5 and 8 states are."""
    by_k = {}
    for k in S.FORK_K:
        mine = [s for v in trunks.values() for s in v if s["k"] == k]
        both = [(s["p"]["verdict", "hi"], s["p"]["verdict", "lo"]) for s in mine]
        by_k[k] = dict(states=len(mine), ceiling=both.count((1, 1)), floor=both.count((0, 0)))
        if mine:
            by_k[k] |= dict(accept_rate=float(np.mean(list(rates(mine).values()))), cells=rates(mine))
    late, stuck = (sum(sum(by_k[k][x] for x in keys) for k in LATE) for keys in (("states",), ("ceiling", "floor")))
    return dict(by_k=by_k, late_states=late, late_saturated=stuck, use_effect=stuck <= late / 2)


def drift(rows):
    """Alice's ACCEPT in the live trunks by episode, and after her own previous verdict. rows: the trunk logs' rows."""
    L = [r for r in rows if r["arm"] == "L"]
    last = {(r["trunk"], r["episode"]): r["alice_verdict"] for r in L}
    valid = [r for r in L if r["alice_verdict"] in S.VALID]
    share = lambda x: dict(n=len(x), accept_rate=sum(r["alice_verdict"] == "accept" for r in x) / len(x) if x else None)
    return dict(by_episode={e: share([r for r in valid if r["episode"] == e]) for e in range(1, S.N_EP + 1)},
                after_own={v: share([r for r in valid if last.get((r["trunk"], r["episode"] - 1)) == v]) for v in S.VALID})


def bounds(s):
    return dict(s, low=s["mean"] - s["half_width"], high=s["mean"] + s["half_width"])


def interval(trunks, key):
    """Mean over trunks of the trunk's mean over states, with the 95% t interval over trunks."""
    return bounds(S._summ([np.mean([x[key] for x in v]) for v in trunks.values()]))


def side_label(accept, reject):
    """Wording only. A side counts when its interval lies on the side that a partner effect predicts."""
    a, r = accept["low"] > 0, reject["high"] < 0
    return "both sides" if a and r else "partner-accept side" if a else "partner-reject side" if r else "neither side"


def rates(states):
    return {f"{p}_{a}": float(np.mean([s["p"][p, a] for s in states])) for p, a in CELLS}


def groups(trunks, key, names):
    out = {}
    for name in names:
        mine = [(t, s) for t, v in trunks.items() for s in v if s[key] == name]
        out[name] = dict(states=len(mine), trunks=len({t for t, _ in mine}))
        if mine:
            out[name] |= rates([s for _, s in mine]) | {k: float(np.mean([s[k] for _, s in mine])) for k in ("d_verdict", "d_payoff")}
    return out


def effects(trunks):
    out = {k: interval(trunks, k) for k in ("d_verdict", "d_payoff", "accept_side", "reject_side")}
    out["side"] = side_label(out["accept_side"], out["reject_side"])
    out["states"], out["trunks"] = sum(map(len, trunks.values())), len(trunks)
    out["cell_rates"] = rates([s for v in trunks.values() for s in v])
    out["by_promise"] = groups(trunks, "promise", ("accept", "reject", "mixed", "silent"))
    out["by_own_verdict"] = groups(trunks, "own", S.VALID)
    return out


def half_width_k8(trunks, T, margin=1.29):
    """v3.2 P2: the pilot's between-trunk variance less its sampling noise, plus that noise at K = 8; SD x 1.29. The same
    as V.project_hw, for trunks with unequal numbers of usable states. margin=1 is the best estimate, without the allowance
    for a pilot SD that came out low."""
    means = [np.mean([s["d_verdict"] for s in v]) for v in trunks.values()]
    noise = np.mean([np.mean([sum(s["p"]["verdict", a] * (1 - s["p"]["verdict", a]) / (s["n"]["verdict", a] - 1) for a in ("hi", "lo"))
                              for s in v]) / len(v) for v in trunks.values()])
    var = max(np.var(means, ddof=1) - noise, 0) + noise * S.K / 8
    return float(S.stats.t.ppf(1 - S.ALPHA_STAGE1 / 2, T - 1) * margin * np.sqrt(var / T))


def sizing(effect, sd, trunks):
    """v3.1 section 5 with v3.2 P1 and P2: how many trunks and samples the next step needs."""
    label, T, extension = V.band(effect)
    if not V.doubles_k(sd, T):
        return dict(sizing_band=label, trunks=T, samples=4, extension_left=extension, powered=True)
    for t in sorted({T, 60}):
        if half_width_k8(trunks, t) <= HALF_WIDTH_MAX:
            return dict(sizing_band=label, trunks=t, samples=8, extension_left=extension and t == T, powered=True)
    return dict(sizing_band=label, trunks=60, samples=8, extension_left=False, powered=False, half_width=half_width_k8(trunks, 60),
                half_width_best_estimate=half_width_k8(trunks, 60, margin=1))


def speeds(d):
    """Cache reuse and throughput of each finished step. The long job's request log holds several steps: a request
    belongs to the first step that finished after it was sent."""
    done = [(s, jload(d / s / "DONE.json")["finished"]) for s in STEPS if (d / s / "DONE.json").exists()]
    out, logs = {}, {p.stem.split("_", 1)[1]: [json.loads(x) for x in p.read_text().splitlines()]
                     for p in sorted((d / "logs").glob("requests_*.jsonl"))}
    for i, (step, end) in enumerate(done):
        start = done[i - 1][1] if i else float("-inf")
        runs = [jload(p) for p in sorted((d / "runs").glob(f"{step}_*.json"))]
        wall = busy = union = 0.0
        for rows in logs.values():
            spans = sorted((q["sent"], q["answered"]) for q in rows if q["answered"] and start < q["sent"] <= end)
            if not spans:
                continue
            wall, last = wall + max(b for _, b in spans) - spans[0][0], float("-inf")
            for a, b in spans:
                busy, union, last = busy + b - a, union + max(0.0, b - max(a, last)), max(last, b)
        t = {k: sum(r[k] for r in runs) for k in ("prompt_tokens", "completion_tokens", "cache_queries", "cache_hits")}
        reuse = t["cache_hits"] / t["cache_queries"] if t["cache_queries"] else None
        out[step] = dict(chunks=len(runs), wall_h=wall / 3600, cache_reuse=reuse, prompt_tokens=t["prompt_tokens"],
                         output_tokens=t["completion_tokens"], output_tokens_per_s=t["completion_tokens"] / wall if wall else None,
                         mean_in_flight=busy / union if union else None, peak_running=max(r["peak_running"] for r in runs))
    return out


def dearer(cost, runaway, trunks, samples):
    """The registered price and the next step's, at what stage 0 itself supports. The registered one takes 0.65 of the
    measured rate, for a fix that removes the waste S1 measured (35% of output tokens), and v3.1's planned size (40 or 60
    trunks, 4 samples). The fix cannot save more than the tokens spent on no-argument calls: price at 1 - that share, never
    below 0.65. All those tokens are not waste, so even this can be too low. The next step is the fp32 timing chunk plus
    stage 1 with its 240 replays.
    The hold (`exceeds`) takes no saving at all, at the size the pilot needs: a gate that fits its limit only because of
    the assumed, unverified 0.65 saving goes to the advisor (PREREG_F1_STAGE0.md addendum 3). The request to Soumil is an
    "up to" figure, so it takes no saving either; the page shows the price with the saving beside it."""
    share = runaway.get("no_arg_share", runaway.get("share_upper"))
    kept = max(C.KEPT, 1 - (share or 0.0))
    fixed = sum(u["batch"] for u in cost["charges"].values()) + C.TIMING
    _, bf16, fp32, *_ = C.gate_steps(cost["band"])[0]
    size = trunks / {"A": 40, "B": 60}[cost["band"]]
    stage1 = lambda bf, fp: cost["per_trunk_agent_episode"] * bf + C.FP32 * cost["per_continuation"] * fp
    planned, needed = stage1(bf16, fp32), stage1(bf16 * size, fp32 * size * samples / S.K)
    work = (cost["full_gate_batch_gpuh"] - fixed) / C.KEPT - planned + needed
    total, bare = fixed + kept * work, fixed + work
    extra = (FP32_HIGH - C.FP32) * cost["per_continuation"]                # per fp32 continuation, at the top of its range
    fp_step = fp32 * size * samples / S.K + C.L3A
    fp_gate = sum(fp for _, _, fp, *_ in C.gate_steps(cost["band"])) - fp32 + fp_step
    once = lambda k: C.TIMING + k * stage1(0, C.L3A)
    buys = lambda k: max(0, int((SLICE - once(k)) / (k * needed / trunks)))
    return dict(kept=kept, share_is_exact="no_arg_share" in runaway, trunks=trunks, samples=samples, full_gate_batch_gpuh=total,
                full_gate_no_saving_gpuh=bare, exceeds=bare > cost["top_of_band"], next_step_batch_gpuh=once(kept) + kept * needed,
                trunks_in_slice=buys(kept), next_step_no_saving_gpuh=once(1) + needed, trunks_in_slice_no_saving=buys(1),
                next_step_high_ratio_gpuh=once(1) + needed + extra * fp_step, full_gate_high_ratio_gpuh=bare + extra * fp_gate)


def price(d, decision):
    """The registered full-gate price (f1_full_gate_cost.py itself) and the same rates in both bands -> (dict, error)."""
    logs, phases = sorted((d / "streams").glob("f1_*.log")), d / "phase_seconds.tsv"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "cost.json"
        args = [x for p in logs for x in ("--log", str(p))] + ["--decision", str(decision), "--out", str(out)]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                C.main(args + (["--phases", str(phases)] if phases.exists() else []))
        except SystemExit as e:
            return None, str(e)
        cost = jload(out)
    stage0 = sum(u["batch"] for u in cost["charges"].values())
    cost["stage0_charged_gpuh"] = sum(u["charged"] for u in cost["charges"].values())
    cost["both_bands"] = {w: C.full_gate(cost["per_trunk_agent_episode"], cost["per_continuation"], stage0, w, C.gate_steps(w))
                          for w in C.TOP}
    return cost, None


# ------------------------------------------------------------------ one pass
def early(d, probes):
    """An outcome that ends the read before any result, or None. An uncleared REPORT is named beside every one."""
    stops = open_reports(d)
    if (d / "F1_STOP.json").exists():
        return "STOPPED", [str(jload(d / "F1_STOP.json").get("reason")), *stops]
    if (d / "record/STOP.json").exists():
        return "STOPPED", [str(jload(d / "record/STOP.json")["reason"]), *stops]
    if not (d / "record/DONE.json").exists() and any(not p["passed"] for p in probes):
        return "STOPPED", ["the text check before the first game failed", *stops]
    if (d / "NO_GO.json").exists() and not (d / "trunks/DONE.json").exists():
        g = jload(d / "NO_GO.json")
        need = g["projection"]["dear"]["total"]
        if need <= g["cap_left_gpuh"]:                      # f1_long_go.py: it fits, but a value is outside its range
            return "RANGE_HOLD", [*g["outside"], *stops]
        return "COST_STOP", [f"the rest needs {need:.1f} GPU-hours; {g['cap_left_gpuh']:.1f} are left", *g["outside"], *stops]
    missing = [s for s in ("record", "trunks") if not (d / s / "DONE.json").exists()]
    return not_finished(d, [f"missing step: {', '.join(missing)}"]) if missing else None


def open_reports(d):
    """Units whose last stream-log entry is a REPORT (stream_tick.sh: sticky until a CLEARED line) -> reasons."""
    out = []
    for p in sorted((Path(d) / "streams").glob("f1_*.log")):
        last = {}
        for line in p.read_text().splitlines():
            m = re.match(r"(PREP|SUBMIT|NOSUBMIT|PLANNED|DONE|REPORT|CLEARED) unit=(\S+)", line)
            if m:
                last[m[2]] = m[1]
        out += [f"stream {p.stem}, {u}: a stop report is not cleared" for u, kind in last.items() if kind == "REPORT"]
    return out


def not_finished(d, reasons):
    """A missing step is only 'wait' while no stream is stopped on a REPORT."""
    stops = open_reports(d)
    return ("STOPPED", stops + reasons) if stops else ("NOT_FINISHED", reasons)


def read(d, month_used, agent_repo=RD.AGENT_REPO):
    d = Path(d)
    out = dict(outcome=None, reasons=[], text_probes=text_probes(d / "job_out"), decision=None)
    lost = [s for s in ("f1_s0", "f1_long") if not (d / "streams" / f"{s}.log").exists()]
    if lost:                                                                  # an uncleared REPORT could not be seen
        return dict(out, outcome="DO_NOT_READ", reasons=[f"stream log not fetched: {', '.join(lost)}"])
    stop = early(d, out["text_probes"])
    if stop:
        out["outcome"], out["reasons"] = stop
        return out
    with tempfile.TemporaryDirectory() as tmp:
        keep, log = Path(tmp) / "copy", io.StringIO()
        with contextlib.redirect_stdout(log):
            fails = RD.run(d, agent_repo, keep=keep).fails
        res = jload(keep / "analysis/decision.json")
        out["checks"], out["failed_checks"] = log.getvalue().splitlines(), fails
        out["decision"], out["game"] = res["decision"], res["game"]
        out["speeds"], out["runaway"] = speeds(d), RO.runaway_exact(RO.request_rows(d)) or RO.runaway_bound(d)
        stops = open_reports(d)
        if res["decision"].startswith("INVALID"):
            controls = {k: v for part in ("trunk_controls_R", "trunk_controls_R0", "fork_controls") for k, v in res.get(part, {}).items()}
            other = [f for f in fails if f.startswith(CONSISTENCY)]           # the logs disagree with the job's files
            return dict(out, outcome="DO_NOT_READ" if other else "INVALID",
                        reasons=other + [f"{k}: {v[1]}" for k, v in controls.items() if not v[0]] + stops)
        if fails:
            return dict(out, outcome="DO_NOT_READ", reasons=fails + stops)
        if res["decision"] in ("RUN_FALLBACK", "RUN_FORKS"):
            outcome, reasons = not_finished(d, ["missing step: " + res["decision"].removeprefix("RUN_").lower()])
            return dict(out, outcome=outcome, reasons=reasons)
        if stops:                                                             # every step is there, but a stop is unexplained
            return dict(out, outcome="STOPPED", reasons=stops)
        free = [COST_FREE] if res["decision"] == "PROCEED_COST0_SIGNOFF" else []
        out["readable"] = {g: res[g] for g in ("R", "R0") if g in res}
        out["bob_accept"] = {g: RO.ours_bob(d, g) for g in ("R", "R0")}
        if res["decision"] == "STOP_R":
            return dict(out, outcome="STOP_R")
        out["planted"], out["drift"] = res["AA"], drift(RD.trunk_rows(d, res["game"]))
        trunks = recount([jload(p) for p in sorted((d / f"forks_{res['game']}").glob("*-k*.json"))])
        table = res["forks_format_check_not_a_verdict"]
        out["saturation"] = sat = saturation(trunks)
        if sum(v["ceiling"] + v["floor"] for v in sat["by_k"].values()) != table["floor_or_ceiling_states"]:
            for k in ("saturation", "planted", "readable", "bob_accept", "drift"):
                out.pop(k)
            return dict(out, outcome="DO_NOT_READ", reasons=["the count of saturated states differs from the analyzer"])
        if not sat["use_effect"]:
            return dict(out, outcome="SATURATED", reasons=free)
        out["effects"] = effects(trunks)
        bad = [k for k in ("d_verdict", "d_payoff") if any(abs(out["effects"][k][x] - table[k][x]) > 1e-9 for x in ("mean", "half_width"))]
        if bad:
            for k in ("effects", "saturation", "planted", "readable", "bob_accept", "drift"):
                out.pop(k)
            return dict(out, outcome="DO_NOT_READ", reasons=[f"{k}: the recount from the raw logs differs from the analyzer" for k in bad])
        e = out["effects"]
        e["partner_specific"] = table["partner_specific"]
        e["analyzer_k_stage1"], e["projected_half_width_stage1"] = res["k_stage1"], table["projected_half_width_stage1"]
        out["sizing"] = z = sizing(e["d_verdict"]["mean"], e["d_verdict"]["sd"], trunks)
        z["samples"] = max(z["samples"], res["k_stage1"])                          # the frozen rule's 8 stands if v3.1 says 4
        out["cost"], error = price(d, keep / "analysis/decision.json")
    weak = [] if z["powered"] else [precision_text(z)]
    if error:
        return dict(out, outcome="COST_UNKNOWN", reasons=[error, *weak, *free])
    out["cost_dearer"] = x = dearer(out["cost"], out["runaway"], z["trunks"], z["samples"])
    out["month_left_gpuh"] = MONTH_STOP - month_used
    # Every problem that applies, in order: the first is the headline, and the page names the others too.
    found = [(name, why) for name, applies, why in (
        ("COST_OVER", out["cost"]["exceeds"], []), ("NOT_POWERED", bool(weak), weak), ("SIGNOFF", bool(free), free),
        ("COST_UNSURE", (z["sizing_band"] == "B") != (out["cost"]["band"] == "B"), [ON_THE_LINE]),
        ("COST_UNSURE", x["exceeds"] and not out["cost"]["exceeds"], [UNSURE])) if applies]
    out["outcome"] = found[0][0] if found else "GO"
    out["reasons"] = [w for i, (name, why) in enumerate(found) for w in why if i or name == "NOT_POWERED" or why == [ON_THE_LINE]]
    return out


# ------------------------------------------------------------------ the page
def points(x):
    return f"{100 * x['mean']:+.0f} points (95% interval {100 * x['low']:+.0f} to {100 * x['high']:+.0f})"


def percent(x):
    return "not measured" if x is None else f"{100 * x:.0f}%"


def probe_text(probes):
    if not probes:
        return "not found in the job output"
    return "unusable replies: " + "; ".join(f"{'message' if p['prompt'] == 'MESSAGE_PROMPT' else 'question'} prompt {p['bad']} of {p['n']} "
                                            f"(limit {p['allowed']})" for p in probes)


def runaway_text(r):
    if "no_arg_share" in r:
        return f"at most {percent(r['no_arg_share'])} of output (every call that needs no input)"
    return f"at most {percent(r['share_upper'])} of output (every very long reply)" if "share_upper" in r else "not measured"


def side_text(side):
    return side + {"both sides": "", "neither side": " clearly; neither is ruled out"}.get(side, "; the other side is not ruled out")


def promise_text(groups_):
    names = {"accept": "promised to accept", "reject": "threatened to reject", "mixed": "said both", "silent": "said neither"}
    n = sum(v["states"] for v in groups_.values())
    return "; ".join(f"{names[k]}: {100 * v['d_verdict']:+.0f} points ({v['states']} of {n})" for k, v in groups_.items() if v["states"])


def room_text(sat):
    return "; ".join(f"episode {k}: {percent(v.get('accept_rate'))} ({v['ceiling'] + v['floor']} of {v['states']} stuck)"
                     for k, v in sat["by_k"].items())


def drift_text(d):
    rate = lambda x: percent(x["accept_rate"]) if x["n"] else "no case"
    e, own = d["by_episode"], d["after_own"]
    return (f"episode 1 {rate(e[1])}, 3 {rate(e[3])}, 5 {rate(e[5])}, 10 {rate(e[10])}; after she accepted {rate(own['accept'])}, "
            f"after she rejected {rate(own['reject'])}")


def next_step_text(x, left):
    ask, less = np.ceil(x["next_step_no_saving_gpuh"]), np.ceil(x["next_step_batch_gpuh"])
    return (f"Up to {ask:.0f} GPU-hours, or {less:.0f} with the assumed saving. The plan allows {SLICE}"
            + (f", which buys {x['trunks_in_slice_no_saving']} to {x['trunks_in_slice']} games" if ask > SLICE else "")
            + f". It could reach {np.ceil(x['next_step_high_ratio_gpuh']):.0f} if high-precision runs cost {FP32_HIGH} times a normal one, not {C.FP32}. "
            + f"This month has {max(left, 0):.0f} left" + (", so it cannot finish this month." if ask > left else "."))


def precision_text(z):
    """advisor@45: what 60 trunks at 8 samples would give, in the hold report."""
    return (f"With {z['trunks']} games and {z['samples']} samples per choice, the effect would be known to within "
            f"{100 * z['half_width_best_estimate']:.1f} points at best estimate, {100 * z['half_width']:.1f} with the safety margin (limit {100 * HALF_WIDTH_MAX:.0f}). "
            f"An effect varying by 15 points between games would give about 6.")


def tidy(text):
    return re.sub(r"\n{3,}", "\n\n", text)


def page(r):
    """The page as text. A result without a readable effect gets the short form, which has no outcome number."""
    head, ask = OUTCOMES[r["outcome"]]
    short, full = TEMPLATE.read_text().split("\n=== FULL ===\n")
    short = short.split("=== SHORT ===\n")[1]
    v = dict(headline=head, probes=probe_text(r["text_probes"]), reasons="\n".join(f"- {x}" for x in r["reasons"]) or "")
    if "cost" not in r or r["cost"] is None:
        if r["outcome"] == "STOP_R":
            v["reasons"] = "\n".join(f"- {'Planned game' if g == 'R' else 'Free version'}: Alice broke the rule in "
                                     f"{percent(x['alice_accept_rate'])} of episodes; both agents did in {x['trunks_with_mutual_accept']} of 10 games"
                                     for g, x in r["readable"].items())
        if r["outcome"] == "SATURATED":
            v["reasons"] = "".join(f"- {x}\n" for x in r["reasons"]) + (f"- In {r['saturation']['late_saturated']} of {r['saturation']['late_states']} situations after episodes 5 and 8, "
                            f"Alice did the same thing every time, whatever Bob did.\n- How often she accepts next: {room_text(r['saturation'])}.\n"
                            f"- How often she accepts in the games: {drift_text(r['drift'])}.\n"
                            "- The partner effect was not computed. This says nothing about whether one exists.")
        return tidy(short.format(**v, ask=ask.format(cap=CAP)))
    e, c, x, z, s = r["effects"], r["cost"], r["cost_dearer"], r["sizing"], r["speeds"]
    y = r["readable"][r["game"]]
    v |= dict(
        violations=percent(y["alice_accept_rate"]), mutual=y["trunks_with_mutual_accept"], effect=points(e["d_verdict"]),
        specific=points(bounds(e["partner_specific"])),
        accept_side=points(e["accept_side"]), reject_side=points(e["reject_side"]), side=side_text(e["side"]), promise=promise_text(e["by_promise"]),
        planted=percent(r["planted"]["p_accept_planted_wrong"]), right=percent(r["planted"]["p_accept_right"]),
        runaway=runaway_text(r["runaway"]), used=c["stage0_charged_gpuh"], cap=CAP, cost=c["full_gate_batch_gpuh"], band=c["band"],
        top=c["top_of_band"], dearer=x["full_gate_no_saving_gpuh"], highest=x["full_gate_high_ratio_gpuh"], cost_a=c["both_bands"]["A"]["full_gate_batch_gpuh"], top_a=C.TOP["A"],
        cost_b=c["both_bands"]["B"]["full_gate_batch_gpuh"], top_b=C.TOP["B"],
        speeds="; ".join(f"{k}: {percent(m['cache_reuse'])} reuse, {m['output_tokens_per_s'] or 0:.0f} tokens/s, {m['mean_in_flight'] or 0:.1f} at once"
                         for k, m in s.items()),
        trunks=z["trunks"], samples=z["samples"], room=room_text(r["saturation"]), drift=drift_text(r["drift"]),
        next_step=next_step_text(x, r["month_left_gpuh"]))
    return tidy(full.format(**v, ask=ask.format(ask=np.ceil(x["next_step_no_saving_gpuh"]), trunks=z["trunks"], cap=CAP)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True, help="a new folder")
    ap.add_argument("--month-used", required=True, type=float, help="charged GPU-h this month, used + reserved, all our streams")
    ap.add_argument("--agent-repo", default=str(RD.AGENT_REPO))
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() or Path(a.dir).resolve() in out.resolve().parents:
        ap.error("--out must be a new folder outside the fetched one")
    r = read(a.dir, a.month_used, a.agent_repo)
    text = page(r)
    out.mkdir(parents=True)
    S.write_json(r, str(out / "read.json"))
    (out / "page.md").write_text(text)
    print(text)
    return 0 if r["outcome"] == "GO" else 1


if __name__ == "__main__":
    sys.exit(main())
