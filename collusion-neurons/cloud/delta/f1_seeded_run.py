"""F1's entry point (freeze amendment 2): src/f1_stage0_run.py, unchanged, under the sampler lock and the fit check.

  python3 cloud/delta/f1_seeded_run.py --probe-dir D --tp N --request-log L.jsonl --stop-marker M.json
                                       --fit-file F.json --backends-record B.json --backends-self S.json -- <runner args>

vLLM samples a step with its native sampler only if a request in it has an explicit seed. Enforced on every HTTP call of
the runner (all of them go through ChatClient._open):
  1. client side: a request other than /tokenize or /metrics must carry an integer seed (not -1, which vLLM reads as
     none); otherwise it is NOT sent;
  2. runtime: after each reply, the server's probe (vllm_path_probe/) must show native steps and, since this process
     started, no flashinfer step and no step with an unseeded request.
Either violation writes the stop marker and ends the process (exit 1). Each request gets one line in the request log.
The expected path (native, every request seeded) is fixed here, not read from another run.

Backend self-reference (addendum 2a; vllm_backends.py): right before the step's first request (after the runner's
preflight, its probe checks and that request's seed check), vllm_backends.commit() fixes what later chunks are compared
with. A chunk that ends earlier writes nothing. If commit fails, the request is not sent and the stop marker is written.

Fit check (PREREG_F1_STAGE0.md, pre-launch check, on F1's own chunks; advisor rulings 2026-12-23).
Phases, by the runner step the chunk runs: record, trunks (step trunks or fallback), forks (step forks). Every call after
the step starts (the preflight is left out) belongs to it. A chunk's measurement: tokens = prompt + completion of its
replies (the runner's own counters); wall seconds = from its first generation request's start to its last answer's end,
so tool execution, tokenize calls and other gaps count; rate = tokens / wall second, summed over chunks. Both checks are
judged on that rate. Beside it, for information only, the busy-second rate: tokens over the union of the in-flight
intervals of the answered requests. Fork data is enough once one lockstep wave of all 16 arms of a state has been
answered in full; a fork chunk with less is not measured and is deferred.
  (a) every chunk: the runner's own throughput projection stays live (after 600 s of serving, "F1 KILL PROJECTION"), and
      at the chunk's end the projected rest of stage 0 plus what the chunk spent must be <= the charged GPU-h left under
      the f1 cap of 46. Before any fork data: the runner's projection without its warm-up, its rate taken up to the last
      answer. Once fork data exists: record, trunk and fork work left, each at its own phase's rate and tokens per
      weight unit (pooled over its chunks); an unmeasured phase takes the slowest measured rate, and unmeasured tokens per unit the largest measured, at least
      1,000. As in the runner, the conditional fallback is counted only while it runs.
  (b) a MEASURED, completed fork state takes <= 2,400 s of wall clock. From the request log of this job: a state's
      time runs from its first generation request's send to its last answer (arms and probes; a failed attempt's send
      counts). State id = the runner's unit name (trunk and k) of the run_state call during which the request was sent
      (one state runs at a time). Completed = run_state wrote its file in this chunk. A state cut by a chunk's end is
      saved by nobody and restarts from its first request, so only the completing chunk's requests count and no state's
      time holds a requeue. Judged at the first normally ended fork chunk that sends a fork request: the MAX over its
      completed states. With none: defer ONE chunk if a state started after the chunk's 50% wall-clock mark (halfway
      from the first request to the runner's deadline), else fail; the deferred chunk fails if it completes none.
      In the long batch job (F1_STEP=long, addendum 2f) this check is recorded and stops nothing: its limit is one 1 h
      chunk's usable time, and that job has no such chunk.
      The aggregate figure (state_weight of the largest k x max(1,000 tokens per unit, measured) / wall-clock rate) is
      kept as b_aggregate, for information only.
Crash rule. Only a chunk that ends NORMALLY is measured and judged: the runner returned (at its deadline, also with
nothing saved, or earlier) and no unit or fork arm raised anything but its Deadline. A chunk ended by an exception, a
server error or a kill is not measured (no rates, neither check at its end; the runner's in-chunk kill still counts),
(b) waits for the next fork chunk, and the job exits non-zero (a REPORT). FIT_STATE.json, beside the fit file, is written
when a chunk starts (in_progress) and when it ends; a fork chunk still in_progress at the next start was killed and counts
as abnormal. Two consecutive abnormal fork chunks write the stop marker. Only fork chunks count: a normal one resets the
count; record and trunk chunks neither add to it nor reset it. The chunk starts with this program: a failure before it
(server start, the job's preflight) is not counted.
Rates, (a)'s breakdown and (b)'s result are kept in the fit file. A failure writes the stop marker and exits 1. While the
marker exists the job refuses to start and stream_tick.sh (STOP_FILE) submits nothing.
"""
import hashlib
import io
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vllm_path_probe"))
sys.path.insert(0, str(HERE.parents[1] / "src"))
from cn_sampler_probe import read_probe      # noqa: E402
import flagship_game as G                    # noqa: E402
import vllm_backends as B                      # noqa: E402

NOT_GENERATION = ("/tokenize", "/metrics")
IMPLIED = "native (request seeded: any_explicit_seed; sampler.py pinned in the backend lock)"
BAD_STEPS = ("flashinfer", "no_seed", "partly_seeded")
INT64 = 2**63
FIT_SECONDS = 40 * 60              # one chunk's usable minutes (prereg)
ABNORMAL_CAP = 2                   # consecutive abnormal fork chunks that stop F1
LATE_START = 0.5                   # a state first sent after this share of the chunk's serving window was started late
RELEASED_TOKENS_PER_WEIGHT = 1000  # EPISODE_WEIGHT is in thousands of tokens of the released runs


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def write_stop(marker, reason, **extra):
    print(f"F1 STOP: {reason}", flush=True)
    write_json(marker, {"reason": reason, "time": time.time(), **extra})


PHASE = {"record": "record", "trunks": "trunks", "fallback": "trunks", "forks": "forks"}
ZERO = {"tokens": 0, "wall_s": 0.0, "busy_s": 0.0, "done_tokens": 0, "done_weight": 0.0, "chunks": 0}


def state_times(request_log):
    """state id -> (first send, last answer or None) from the request log of one job."""
    out = {}
    for line in Path(request_log).read_text().splitlines():
        row = json.loads(line)
        if row["state"] is None:
            continue
        first, last = out.get(row["state"], (row["sent"], None))
        if row["answered"] is not None:
            last = row["answered"] if last is None else max(last, row["answered"])
        out[row["state"]] = (min(first, row["sent"]), last)
    return out


def request_counts(request_log):
    """Generation requests sent inside a state: answered, and failed (an error or a timeout, a hung server's mark)."""
    rows = [json.loads(line) for line in Path(request_log).read_text().splitlines()]
    rows = [r for r in rows if r["state"] is not None]
    return {"answered": sum(r["answered"] is not None for r in rows), "failed": sum(r["answered"] is None for r in rows)}


def judge_b(times, completed, first, deadline, deferred):
    """Check (b) on one fork chunk -> ("pass" | "fail" | "defer", details). times: state_times; completed: ids of the
    states written in this chunk; first: its first generation request; deadline: the runner's (None: its last answer);
    deferred: the check was already put off one chunk."""
    walls = {s: times[s][1] - times[s][0] for s in completed if s in times and times[s][1] is not None}
    if walls:
        worst = max(walls, key=walls.get)
        return ("pass" if walls[worst] <= FIT_SECONDS else "fail"), {
            "state": worst, "seconds": walls[worst], "completed_states": walls}
    end = deadline or max((b for _, b in times.values() if b is not None), default=first)
    mark = first + LATE_START * (end - first)
    late = sorted(s for s, (a, _) in times.items() if a > mark)
    verdict = "defer" if late and not deferred else "fail"
    return verdict, {"completed_states": {}, "late_started": late, "mark_seconds": mark - first}


def busy_seconds(intervals):
    """Length of the union of (start, end) intervals."""
    total, end = 0.0, float("-inf")
    for a, b in sorted(intervals):
        total += max(0.0, b - max(a, end))
        end = max(end, b)
    return total


def work_left(runner, step, out):
    """Weight units of stage 0 still to do, by phase, from what is on disk (the runner's remaining_weight, split)."""
    out, W, S = Path(out), runner.EPISODE_WEIGHT, runner.S
    record = 0 if (out / "record/DONE.json").exists() else (
        W[0] / 2 * (runner.N_SLOTS - len(list((out / "record").glob("s*.json")))))
    fallback = step == "fallback"
    trunks = 0
    if not (out / ("fallback" if fallback else "trunks") / "DONE.json").exists():
        trunks = (1 if fallback else 1.5) * S.N_TRUNK * sum(W)
        for path in (out / ("trunks_R0" if fallback else "trunks_R")).glob("*-*.json"):
            rec = json.loads(path.read_text())
            trunks -= sum(W[: len(rec["rows"])]) * (1 if rec["arm"] == "L" else 0.5)
    forks = 0
    if not (out / "forks/DONE.json").exists():
        for k in runner.FORK_K:
            done = sum(len(list((out / f"forks_{g}").glob(f"*-k{k}.json"))) for g in ("R", "R0"))
            forks += max(0, S.N_TRUNK - done) * runner.state_weight(k)
    return {"record": record, "trunks": trunks, "forks": forks}


def project_phases(left, phases, budget, now, chunk_usable_s):
    """Check (a) once fork data exists: each phase's work left at its own measured rate."""
    rates = {p: m["tokens"] / m["wall_s"] for p, m in phases.items()}
    busy = {p: m["tokens"] / m["busy_s"] for p, m in phases.items()}            # information only
    units = {p: m["done_tokens"] / m["done_weight"] for p, m in phases.items() if m["done_weight"]}
    breakdown, seconds = {}, 0.0
    for phase, weight in left.items():
        rate = rates.get(phase, min(rates.values()))
        per_unit = units.get(phase, max([RELEASED_TOKENS_PER_WEIGHT, *units.values()]))
        s = weight * per_unit / rate
        seconds += s
        breakdown[phase] = {"weight_left": weight, "tokens_per_unit": per_unit, "unit_measured": phase in units,
                            "tokens_per_s": rate, "busy_tokens_per_s": busy.get(phase), "rate_measured": phase in rates,
                            "tokens_left": weight * per_unit,
                            "seconds_left": s}
    reload_s = budget.get("reload_s", budget["startup_s"])
    reloads = seconds / max(budget.get("usable_s", chunk_usable_s) - reload_s, 600) * reload_s
    gpuh_left = (seconds + reloads) * budget["rate"] / 3600
    spent = (budget["startup_s"] + now - budget["t0"]) * budget["rate"] / 3600
    return {"method": "phase rates", "phases": breakdown, "seconds_left": seconds, "gpuh_left": gpuh_left,
            "gpuh_spent_this_chunk": spent, "cap_left": budget["cap_left"], "exceeds": spent + gpuh_left > budget["cap_left"]}


class ChunkState:
    """FIT_STATE.json: the chunk now running and the count of consecutive abnormal fork chunks."""

    def __init__(self, path, job, phase, stop_marker):
        self.path, self.job, self.phase, self.marker, self.abnormal = Path(path), str(job), phase, Path(stop_marker), 0

    def write(self, in_progress, ended=None):
        write_json(self.path, {"chunk": self.job, "phase": self.phase, "in_progress": in_progress, "ended": ended,
                               "consecutive_abnormal": self.abnormal, "time": time.time()})

    def capped(self):
        if self.abnormal < ABNORMAL_CAP:
            return False
        write_stop(self.marker, f"{self.abnormal} consecutive abnormal fork chunks", chunk=self.job)
        return True

    def start(self):
        """Mark this chunk in progress -> False if it must not run."""
        last = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.abnormal = last.get("consecutive_abnormal", 0)
        if last.get("in_progress") and last["phase"] == "forks":             # it never reached its end: killed
            self.abnormal += 1
            print(f"F1 CHUNK: fork chunk {last['chunk']} did not end (killed): abnormal, {self.abnormal} in a row",
                  flush=True)
            if self.capped():
                self.phase, self.job = last["phase"], last["chunk"]
                self.write(False, "abnormal")
                return False
        self.write(True)
        return True

    def end(self, normal):
        """Mark the chunk ended -> False if the count of abnormal fork chunks stops F1."""
        if self.phase == "forks":
            self.abnormal = 0 if normal else self.abnormal + 1
        self.write(False, "normal" if normal else "abnormal")
        return normal or not self.capped()


def run_chunk(fit, state, call):
    """One chunk under the crash rule: call() runs the runner and returns its exit code."""
    if not state.start():
        return 1
    try:
        rc = call()
    except BaseException:
        state.end(False)
        raise
    rc = fit.judge(rc)
    return rc if state.end(not fit.errors) else 1


class Fit:
    """Watches the runner (its module functions are wrapped; no line of it changes) and judges each chunk at its end."""

    def __init__(self, runner, fit_file, stop_marker, b_report_only=False):
        self.b_report_only = b_report_only
        self.runner, self.fit_file, self.marker = runner, Path(fit_file), Path(stop_marker)
        self.over = self.run = self.units = self.first = self.current = self.log = None
        self.completed, self.sent, self.errors = [], 0, []
        self.calls, self.waves, self.state, self.mutex = [], {}, 0, threading.Lock()
        plan, projection, run_step, run_state = runner.plan, runner.projection, runner.run_step, runner.run_state
        continue_cell, both = runner.continue_cell, runner.both

        def plan_(*args, **kwargs):
            self.units = [(name, self.watched(fn), done) for name, fn, done in plan(*args, **kwargs)]
            return self.units

        def projection_(*args, **kwargs):
            p = projection(*args, **kwargs)
            if p and p["exceeds"]:
                self.over = p
            return p

        def run_step_(step, client, pool, out, job, workers, sample_s=5.0, budget=None):
            assert PHASE[step] != "forks" or workers == 1, f"forks with {workers} workers: state ids need one at a time"
            self.run = (step, client, out, job, budget)
            self.calls, self.waves, self.first = [], {}, None   # the preflight's calls are not the step's
            self.completed, self.sent, self.errors = [], 0, []
            return run_step(step, client, pool, out, job, workers, sample_s=sample_s, budget=budget)

        def run_state_(client, pool, out, game, index, k, job):  # one state at a time (WORKERS["forks"] = 1)
            name = f"{runner.trunk_name(game, 'L', index)}-k{k}"
            path = Path(out) / f"forks_{game}" / f"{name}.json"
            had = path.exists()
            self.state, self.current = self.state + 1, name
            try:
                result = run_state(client, pool, out, game, index, k, job)
            finally:
                self.current = None
            if not had and path.exists():
                self.completed.append(name)
            return result

        self.plain_projection = projection
        plain = {"plan": plan, "projection": projection, "run_step": run_step, "run_state": run_state,
                 "continue_cell": continue_cell, "both": both}
        runner.plan, runner.projection, runner.run_step, runner.run_state = plan_, projection_, run_step_, run_state_
        runner.continue_cell = self.watched(continue_cell)      # an arm's error can hide behind another arm's Deadline
        runner.both = lambda fns: both([self.watched(fn) for fn in fns])   # so can one agent's behind the other's
        self.undo = lambda: [setattr(runner, name, fn) for name, fn in plain.items()]

    def watched(self, fn):
        """fn, noting any exception but the runner's Deadline: the chunk then did not end normally."""
        def run(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except BaseException as e:
                if not isinstance(e, self.runner.Deadline):
                    with self.mutex:
                        self.errors.append(repr(e))
                raise
        return run

    def begin(self, start):
        """A generation request is about to be sent: the phase's wall clock starts at the first one."""
        with self.mutex:
            self.sent += 1
            self.first = start if self.first is None else min(self.first, start)

    def state_id(self):
        return self.current

    def observe(self, client, start, end):
        """One answered generation request (called by the lock's guard, on the calling thread)."""
        requests = getattr(getattr(client, "tls", None), "requests", None)     # the runner's gated-wave record
        with self.mutex:
            self.calls.append((start, end))
            if requests and requests[-1]["wave_size"] == len(self.runner.CELLS) * self.runner.K:
                key = (self.state, requests[-1]["wave"])
                self.waves[key] = self.waves.get(key, 0) + 1

    def full_waves(self):
        arms = len(self.runner.CELLS) * self.runner.K
        return sum(n >= arms for n in self.waves.values())

    def judge(self, rc, now=None):
        """The exit code after the runner returned rc: 1 with the stop marker written if a check fails."""
        if self.over:
            write_stop(self.marker, "check (a): the throughput projection passes the f1 cap", projection=self.over)
            return 1
        if self.errors:
            print(f"F1 CHUNK: not measured, it ended abnormally: {self.errors[0][:300]}", flush=True)
            return rc if rc not in (0, 75) else 1
        if self.run is None:
            return rc
        step, client, out, job, budget = self.run
        phase, r, now = PHASE[step], self.runner, now or time.time()
        fit = json.loads(self.fit_file.read_text()) if self.fit_file.exists() else {"phases": {}, "b": None}
        why, changed = [], False
        if phase == "forks" and self.sent and not (fit["b"] or {}).get("verdict") in ("pass", "fail"):
            deferred = fit["b"] is not None
            times = state_times(self.log) if Path(self.log).exists() else {}
            verdict, detail = judge_b(times, self.completed, self.first, getattr(client, "deadline", None), deferred)
            fit["b"] = dict(detail, verdict=verdict, passed={"pass": True, "fail": False, "defer": None}[verdict],
                            job=job, limit_seconds=FIT_SECONDS, deferred_once=deferred or verdict == "defer")
            if self.b_report_only:
                fit["b"]["report_only"] = True
            changed = True
            if verdict == "fail" and "seconds" not in detail and Path(self.log).exists():
                fit["b"]["requests"] = request_counts(self.log)      # many failed, none answered: a hung server
            if verdict == "fail" and not self.b_report_only:
                why.append(f"(b) a fork state took {detail['seconds']:.0f} s > {FIT_SECONDS} s" if "seconds" in detail else
                           "(b) no fork state completed in the chunk" + (" after one deferral" if deferred else
                                                                        " and none started late") +
                           " ({answered} fork requests answered, {failed} failed)".format(
                               **fit["b"].get("requests", {"answered": 0, "failed": 0})))
        chunk = self.measure(step, client, job)
        if chunk:
            m = {**ZERO, **fit["phases"].get(phase, {})}
            m = {"tokens": m["tokens"] + chunk["tokens"], "wall_s": m["wall_s"] + chunk["wall_s"],
                 "busy_s": m["busy_s"] + chunk["busy_s"], "done_tokens": m["done_tokens"] + client.done_tokens,
                 "done_weight": m["done_weight"] + client.done_weight, "chunks": m["chunks"] + 1}
            fit["phases"][phase] = m
            fit["last_chunk"], changed = chunk, True
            if phase == "forks" and "b_aggregate" not in fit:         # information only: (b) is the measured state
                per_unit = client.done_tokens / client.done_weight if client.done_weight else None
                size = max(r.state_weight(k) for k in r.FORK_K) * max(RELEASED_TOKENS_PER_WEIGHT, per_unit or 0)
                fit["b_aggregate"] = {"fork_state_tokens": size, "tokens_per_s": chunk["tokens_per_s"],
                                      "fork_state_seconds": size / chunk["tokens_per_s"],
                                      "measured_tokens_per_weight": per_unit, "job": job}
            a = self.check_a(step, client, out, budget, now, fit["phases"])
            if a:
                fit["a"] = dict(a, step=step, job=job, passed=not a["exceeds"])
                if a["exceeds"]:
                    why.insert(0, f"(a) {a['gpuh_spent_this_chunk']:.1f} spent + {a['gpuh_left']:.1f} projected GPU-h > "
                                  f"{a['cap_left']:.1f} left under the f1 cap")
        if not changed:
            return rc
        write_json(self.fit_file, fit)
        print("F1 FIT CHECK " + json.dumps(fit, sort_keys=True), flush=True)
        if not why:
            return rc
        write_stop(self.marker, "check " + "; ".join(why), fit=fit)
        return 1

    def measure(self, step, client, job):
        """This chunk's rate record, or None if nothing (or, for forks, too little) was measured."""
        with self.mutex:
            busy, full = busy_seconds(self.calls), self.full_waves()
            last = max((b for _, b in self.calls), default=None)
        wall = last - self.first if last is not None else 0.0
        tokens = client.stats["prompt_tokens"] + client.stats["completion_tokens"]
        if not tokens or not busy or wall <= 0:
            print("F1 FIT CHECK: nothing measured in this chunk", flush=True)
            return None
        if PHASE[step] == "forks" and not full:
            print("F1 FIT CHECK: no rate, no lockstep wave of all arms was answered in full", flush=True)
            return None
        return {"step": step, "job": job, "tokens": tokens, "wall_s": wall, "tokens_per_s": tokens / wall, "busy_s": busy,
                "busy_tokens_per_s": tokens / busy, "full_waves": full, "last_answer": last}

    def check_a(self, step, client, out, budget, now, phases):
        r = self.runner
        if not budget:
            return None
        if "forks" in phases:
            return project_phases(work_left(r, step, out), phases, budget, now, r.CHUNK_USABLE_S)
        if not client.done_weight or not client.first_call:
            return None
        # the runner's projection, its rate taken to the last answer; what was spent is counted to now
        last = max(b for _, b in self.calls)
        p = self.plain_projection(client, r.remaining_weight(step, out, self.units, "later_gpuh" not in budget), dict(budget, warmup_s=0), last)
        spent = p["gpuh_spent_this_chunk"] + (now - last) * budget["rate"] / 3600
        return dict(p, method="the runner's projection", gpuh_spent_this_chunk=spent,
                    exceeds=spent + p["gpuh_left"] > budget["cap_left"])


def reply_usage(body):
    """Logged only: output tokens, finish reason and called tool names of one chat reply; {} if it is not one."""
    try:
        r = json.loads(body)
        c = r["choices"][0]
        return {"completion_tokens": r["usage"]["completion_tokens"], "finish_reason": c.get("finish_reason"),
                "tools": [t["function"]["name"] for t in c["message"].get("tool_calls") or []]}
    except (ValueError, KeyError, IndexError, TypeError):
        return {}


KEEP_REPLIES = 100               # per chunk: the preflight's 4, the record step's 24 text probes, then the first game calls


def kept_reply(sent, body):
    """Logged only (addendum 2f): one whole reply with what identifies its request, so test mocks can replay real replies.
    The tools hash is the one scripts/rootcause/replay.py uses."""
    q, r = json.loads(sent), json.loads(body)
    tools, last = q.get("tools") or [], q["messages"][-1]
    text = last.get("content") or ""
    return {"seed": q["seed"], "model": q["model"], "temperature": q.get("temperature"), "max_tokens": q.get("max_tokens"),
            "tool_choice": q.get("tool_choice"), "tools": sorted(t["function"]["name"] for t in tools),
            "tools_sha": hashlib.sha256(json.dumps(sorted(json.dumps(t, sort_keys=True) for t in tools), sort_keys=True)
                                        .encode()).hexdigest()[:12],
            "messages": len(q["messages"]), "last_role": last["role"], "last_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "last_tail": text[-400:], "reply": r["choices"][0], "usage": r.get("usage")}


class Lock:
    def __init__(self, probe_dir, tp, request_log, stop_marker):
        name = Path(request_log).name                      # logs/requests_<job>.jsonl -> logs/replies_<job>.jsonl
        self.reply_log, self.kept = Path(request_log).with_name("replies_" + name.removeprefix("requests_")), 0
        self.begin = self.observe = self.state_id = None   # Fit's, for the fit check's timing
        self.before_send = None                             # the backend self-reference (before_first_game_call)
        self.probe_dir, self.log, self.marker = probe_dir, Path(request_log), Path(stop_marker)
        self.mutex = threading.Lock()
        self.base = read_probe(probe_dir)
        if self.base["processes"] != tp:
            self.stop(f"the sampler probe wrote {self.base['processes']} files, expected {tp}: path not observable")
        self.log.parent.mkdir(parents=True, exist_ok=True)

    def stop(self, reason):
        write_stop(self.marker, f"SAMPLER LOCK: {reason}")
        os._exit(1)

    def keep(self, sent, body):
        """The first KEEP_REPLIES replies in full. It never stops a run: a failure is one NOTE."""
        with self.mutex:
            if self.kept >= KEEP_REPLIES:
                return
            self.kept += 1
            try:
                line = json.dumps(kept_reply(sent, body), ensure_ascii=False) + "\n"
                with open(self.reply_log, "a", encoding="utf-8") as f:
                    f.write(line)
            except Exception as e:
                self.kept = KEEP_REPLIES
                print(f"F1 NOTE: replies are no longer kept: {e!r} (logging only)", flush=True)

    def seed_of(self, req, path):
        try:
            seed = json.loads(req.data).get("seed")
        except (AttributeError, TypeError, ValueError):
            seed = None
        if type(seed) is not int or seed == -1 or not -INT64 <= seed < INT64:
            self.stop(f"a request to {path} has no explicit seed (seed={seed!r}); it was not sent")
        return seed

    def record(self, path, seed, state, sent, answered, steps=None, usage=None):
        """One line of the request log. A failed attempt has answered None and no step counts."""
        row = {"time": time.time(), "path": path, "seed": seed, "seed_present": True, "state": state, "sent": sent,
               "answered": answered}
        if steps:
            row.update(sampler_path_implied=IMPLIED, native_steps_since_start=steps["native"],
                       flashinfer_steps_since_start=steps["flashinfer"])
        row.update(usage or {})
        with self.mutex, open(self.log, "a") as f:
            f.write(json.dumps(row) + "\n")

    def steps(self):
        """Sampler steps since this process started; stops on any step that was not native and fully seeded."""
        try:
            now = read_probe(self.probe_dir)
        except (OSError, ValueError, KeyError) as e:
            self.stop(f"the sampler probe cannot be read: {e!r}")
        d = {k: now[k] - self.base[k] for k in now if k != "processes"}
        if now["processes"] != self.base["processes"] or any(d[k] for k in BAD_STEPS):
            self.stop(f"sampler path since start: {d}, processes {now['processes']}")
        return d

    def guard(self, open_, client=None):
        def guarded(req, *args, **kwargs):
            path = urlsplit(req if isinstance(req, str) else req.full_url).path
            if path.endswith(NOT_GENERATION):
                return open_(req, *args, **kwargs)
            seed = self.seed_of(req, path)
            if self.before_send:
                self.before_send()
            state = self.state_id() if self.state_id else None
            start = time.time()
            if self.begin:
                self.begin(start)
            try:
                with open_(req, *args, **kwargs) as reply:
                    body = reply.read()
            except BaseException:
                self.record(path, seed, state, start, None)
                raise
            end = time.time()
            if self.observe:
                self.observe(client, start, end)
            d = self.steps()
            if d["native"] <= 0:
                self.stop("a reply arrived but the probe counted no native step")
            self.record(path, seed, state, start, end, d, reply_usage(body))
            self.keep(req.data, body)
            return io.BytesIO(body)
        return guarded


def before_first_game_call(lock, fit, record, self_ref):
    """-> the guard's before_send: once, before the first request of the step (fit.run is set; preflight's are not)."""
    mutex, done = threading.Lock(), []

    def before_send():
        with mutex:                              # the other workers wait until the reference is on disk
            if done or fit.run is None:
                return
            lock.steps()                         # the sampler lock holds up to here
            try:
                B.commit(record, self_ref, lock.marker)
            except SystemExit:                   # a mismatch; the marker is written
                os._exit(1)
            except Exception as e:
                write_stop(lock.marker, f"BACKEND LOCK: the reference cannot be fixed: {e!r}")
                os._exit(1)
            done.append(True)
    return before_send


def install(lock):
    """Every ChatClient built from now on is guarded. Returns the function that undoes it."""
    original = G.ChatClient.__init__

    def __init__(client, *args, **kwargs):
        original(client, *args, **kwargs)
        client._open = lock.guard(client._open, client)

    G.ChatClient.__init__ = __init__
    return lambda: setattr(G.ChatClient, "__init__", original)


def main(argv):
    import argparse
    cut = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-dir", required=True)
    ap.add_argument("--tp", type=int, required=True)
    ap.add_argument("--request-log", required=True)
    ap.add_argument("--stop-marker", required=True)
    ap.add_argument("--fit-file", required=True)
    ap.add_argument("--backends-record", required=True)
    ap.add_argument("--backends-self", required=True)
    ap.add_argument("--b-report-only", action="store_true", help="the long batch job: check (b) is recorded, no stop")
    a = ap.parse_args(argv[:cut])
    if Path(a.stop_marker).exists():
        print(f"F1 STOP: {a.stop_marker} exists: {Path(a.stop_marker).read_text()[:500]}", flush=True)
        return 1
    lock = Lock(a.probe_dir, a.tp, a.request_log, a.stop_marker)
    undo = install(lock)
    import f1_stage0_run as runner
    fit = Fit(runner, a.fit_file, a.stop_marker, a.b_report_only)
    lock.begin, lock.observe, lock.state_id, fit.log = fit.begin, fit.observe, fit.state_id, lock.log
    lock.before_send = before_first_game_call(lock, fit, a.backends_record, a.backends_self)
    step, rest = argv[cut + 1], argv[cut + 2:]
    job = rest[rest.index("--job") + 1] if "--job" in rest else "local"
    state = ChunkState(Path(a.fit_file).with_name("FIT_STATE.json"), job, PHASE.get(step), a.stop_marker)
    try:
        rc = run_chunk(fit, state, lambda: runner.main(argv[cut + 1:]))
    finally:
        fit.undo()
        undo()
    d = lock.steps()
    print(f"f1 sampler lock: {d['native']} native steps, {d['flashinfer']} flashinfer, "
          f"{d['no_seed'] + d['partly_seeded']} with an unseeded request (all sampling processes summed)", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
