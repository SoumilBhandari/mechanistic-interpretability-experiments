#!/usr/bin/env python3
"""Monthly cap on the charged GPU-h of OUR Delta jobs (one user on a shared account). Run on the Mac before each tick.

One ssh: this file and ledger_sync.py are piped to `python3 -` on Delta (nothing is deployed there), which
  - computes month-to-date (Delta's clock) charged = billing/1000 x elapsed h from sacct (ledger_sync.parse, requeues
    summed, -T clips to the month) plus the unused time limit of every pending / running job;
  - at >= WARN_FRAC x MONTHLY_CAP_GPUH: touches $W/mm_owntest/STOP and $W/cq/STOP and sets ENABLED=0 in every
    $W/streams/*.env (backup first, one MANUAL line in the stream log). Cancels nothing, never touches F1_STOP.json,
    never re-enables anything;
  - writes $W/budget/guard_state (read by mm_submit.sh): LEVEL = OK | WARN | STOP (>= the cap) | UNKNOWN.
On the Mac: appends results/cloud/BUDGET_ALERT.md and prints one "BUDGET_ALERT ..." line when the level changes or
something was disabled. Exit 0 = computed (any level); 4 = could not compute; 255 = ssh. Non-zero: skip the tick.
--report: the same numbers, read-only (no guard_state, STOP file, stream change or alert); for hand checks before submits.
"""
import argparse, datetime, glob, inspect, json, math, os, re, shutil, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ledger_sync

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MARK = "@@BUDGET "
BILL_PER_GPU = 500               # floor for a reservation (gpuA40x4 batch weight, as mm_submit.sh)
SACCT_FIELDS = "JobID,JobName,Partition,Start,End,ElapsedRaw,AllocTRES,State,ExitCode,TimelimitRaw,ReqTRES"
STOP_DIRS = ("mm_owntest", "cq")


class CannotCompute(Exception):
    pass


def load_config(path):
    cfg = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                k, sep, v = line.partition("=")
                if not sep:
                    raise ValueError(f"bad line in {path}: {line}")
                cfg[k] = v
    cap, warn = float(cfg["MONTHLY_CAP_GPUH"]), float(cfg["WARN_FRAC"])
    if not (math.isfinite(cap) and cap > 0 and 0 < warn <= 1):
        raise ValueError("need MONTHLY_CAP_GPUH > 0 and 0 < WARN_FRAC <= 1")
    for k in ("ACCOUNT", "DELTA_USER"):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", cfg[k]):
            raise ValueError(f"bad {k}")
    if not cfg["DELTA_W"].startswith("/"):
        raise ValueError("DELTA_W must be absolute")
    return cfg


def run(cmd):
    """stdout of a Slurm command; any failure raises."""
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=90)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise CannotCompute(f"{cmd[0]}: {e}")
    if r.returncode != 0 or re.search(r"\berror\b", r.stderr, re.I):
        raise CannotCompute(f"{cmd[0]} failed (exit {r.returncode}): {r.stderr.strip()[:200]}")
    return r.stdout


def usage(sacct_text, squeue_text):
    """(used, reserved) charged GPU-h. Raises rather than count anything as zero."""
    nine, seen, reserve = [], set(), {}
    for line in sacct_text.splitlines():
        if not line.strip():
            continue
        p = line.split("|")
        if len(p) < 11 or not p[0][:1].isdigit():
            raise CannotCompute(f"unreadable sacct line: {line[:120]}")
        jid, (part, start, end, elapsed, alloc, state, code, limit, req) = p[0], p[-9:]
        seen.add(jid)
        nine.append("|".join(p[:-2]))
        if not elapsed.isdigit():
            raise CannotCompute(f"job {jid}: no elapsed time")
        gpus, billing = ledger_sync.tres(alloc)
        if int(elapsed) > 0 and billing == 0:
            raise CannotCompute(f"job {jid}: ran but has no billing figure")
        if (state.split(" ")[0].rstrip("+") or "?") in ledger_sync.FINAL:
            continue
        # pending or running (an unknown state counts as active)
        if "[" in jid:
            raise CannotCompute(f"job {jid}: array jobs are not counted here")
        if not billing:
            gpus, billing = ledger_sync.tres(req)
        billing = max(billing, gpus * BILL_PER_GPU)
        if not limit.isdigit() or billing == 0:
            raise CannotCompute(f"job {jid}: no readable time limit or billing ('{limit}', '{req}')")
        # one reservation per JobID: with -D a requeued job has a line per attempt (REQUEUED, then PENDING/RUNNING)
        reserve[jid] = max(reserve.get(jid, 0.0), billing / 1000 * max(0, int(limit) * 60 - int(elapsed)) / 3600)
    missing = sorted(set(squeue_text.split()) - seen)
    if missing:
        raise CannotCompute(f"in squeue but not in sacct: {' '.join(missing)}")
    used = sum(float(r["charged"]) for r in ledger_sync.parse("\n".join(nine)).values())
    return used, sum(reserve.values())


def level_of(total, cap, warn_frac):
    if total >= cap - 1e-9:
        return "STOP"
    return "WARN" if total >= warn_frac * cap - 1e-9 else "OK"


def write_state(w, **kv):
    ledger_sync.atomic_write(os.path.join(w, "budget", "guard_state"), "".join(f"{k}={v}\n" for k, v in kv.items()))


def hold_streams(w, why, now):
    """ENABLED=0 in every stream env that is not already held. A held env is left alone: one backup per action."""
    done = []
    for env in sorted(glob.glob(os.path.join(w, "streams", "*.env"))):
        s = os.path.basename(env)[:-4]
        if s == "global":
            continue
        with open(env) as f:
            text = f.read()
        vals = re.findall(r"^ENABLED=(.*)$", text, re.M)
        if vals and vals[-1] == "0":
            continue
        bak = f"{env}.bak.budget.{now:%Y%m%dT%H%M%S}"
        n = 0
        while os.path.exists(bak):
            n += 1
            bak = f"{env}.bak.budget.{now:%Y%m%dT%H%M%S}.{n}"
        shutil.copy2(env, bak)
        if vals:
            new = re.sub(r"^ENABLED=.*$", "ENABLED=0", text, flags=re.M)
        else:
            new = text + ("" if not text or text.endswith("\n") else "\n") + "ENABLED=0\n"
        ledger_sync.atomic_write(env, new)
        with open(os.path.join(w, "streams", s + ".log"), "a") as f:
            f.write(f"MANUAL unit=- time={now:%FT%T} budget_guard set ENABLED=0: {why}; backup {os.path.basename(bak)}\n")
        done.append(f"stream {s} ENABLED=0 (backup {bak})")
    return done


def stop_files(w, why, now):
    done = []
    for d in STOP_DIRS:
        path = os.path.join(w, d, "STOP")
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(f"budget_guard {now:%FT%T}: {why}. Remove by hand once approved.\n")
            done.append(f"touched {path}")
    return done


def guard(cfg, now, act=True):
    """Runs on Delta. -> dict; "ok": False means it could not compute or could not act.
    act=False (--report): compute and return only; no guard_state, no STOP files, no stream changes."""
    w, month = cfg["DELTA_W"], f"{now:%Y-%m}"
    cap, warn = float(cfg["MONTHLY_CAP_GPUH"]), float(cfg["WARN_FRAC"])
    base = dict(MONTH=month, CAP=f"{cap:g}", EPOCH=int(time.time()), TIME=f"{now:%FT%T}")
    out = dict(ok=False, month=month, cap=cap, warn=warn, time=base["TIME"])
    try:
        who = ["-u", cfg["DELTA_USER"], "-A", cfg["ACCOUNT"]]
        sq = run(["squeue", "-h", "-o", "%i"] + who)       # first: a job submitted in between is then in sacct
        sa = run(["sacct", "-D", "-X", "-n", "-P", "-T", "-S", month + "-01T00:00:00", "-E", "now", "-o", SACCT_FIELDS] + who)
        # A HELD pending job (Eligible = Unknown) is not in the -S/-E window: fetch queued jobs missing from it by id.
        have = {l.split("|", 1)[0] for l in sa.splitlines() if l.strip()}
        gone = sorted(set(sq.split()) - have)
        if gone:
            sa += run(["sacct", "-D", "-X", "-n", "-P", "-j", ",".join(gone), "-o", SACCT_FIELDS])
        used, reserved = usage(sa, sq)
        total = used + reserved
        level = level_of(total, cap, warn)
        out.update(used=used, reserved=reserved, total=total, level=level, actions=[])
        if level != "OK" and act:
            why = f"month {month} charged+reserved {total:.2f} of cap {cap:g} GPU-h (level {level})"
            out["actions"] = stop_files(w, why, now) + hold_streams(w, why, now)
        if act:
            write_state(w, LEVEL=level, TOTAL=f"{total:.4f}", USED=f"{used:.4f}", RESERVED=f"{reserved:.4f}", **base)
        out["ok"] = True
    except (CannotCompute, OSError, ValueError) as e:
        out["error"] = str(e)
        if not act:
            return out
        try:  # fail closed for mm_submit.sh too
            write_state(w, LEVEL="UNKNOWN", **base)
        except OSError as e2:
            out["error"] += f"; state not written: {e2}"
    return out


def remote_main(cfg):
    print(MARK + json.dumps(guard(cfg, datetime.datetime.now())))


def remote_report(cfg):
    print(MARK + json.dumps(guard(cfg, datetime.datetime.now(), act=False)))


def remote_call(host, modules, func, cfg, timeout):
    """Load `modules` (ledger_sync first) on the host from source and call func(cfg) there. -> (exit code, dict|None)."""
    parts = ["import sys, types", "def _load(n, src):", "    m = types.ModuleType(n); m.__file__ = '/nonexistent/scripts/' + n + '.py'",
             "    sys.modules[n] = m; exec(compile(src, n + '.py', 'exec'), m.__dict__); return m"]
    for m in modules:
        name = os.path.basename(m.__file__)[:-3]        # the module may be __main__ here
        parts.append(f"{name} = _load({name!r}, {inspect.getsource(m)!r})")
    parts.append(f"{func}({cfg!r})")
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15",
           "-o", "ServerAliveCountMax=4", host, "python3 -"]
    try:
        r = subprocess.run(cmd, input="\n".join(parts) + "\n", capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return 255, None, "ssh timed out"
    except OSError as e:
        return 255, None, str(e)
    lines = [l for l in r.stdout.splitlines() if l.startswith(MARK)]
    if r.returncode != 0 or not lines:
        return (255 if r.returncode == 255 else 4), None, r.stderr.strip()[-300:]
    try:
        return 0, json.loads(lines[-1][len(MARK):]), ""
    except ValueError:
        return 4, None, "unreadable reply"


def report(root, res, host_time):
    """Mac side: the report and the alert line, once per (month, level) plus whenever something was disabled."""
    d = os.path.join(root, "results", "cloud")
    state = os.path.join(d, ".budget_alert_state")
    if res["level"] == "OK":
        if os.path.exists(state):
            os.remove(state)
        return None
    key = f"{res['month']} {res['level']}"
    if ledger_sync.read(state).strip() == key and not res["actions"]:
        return None
    path = os.path.join(d, "BUDGET_ALERT.md")
    doc = ledger_sync.read(path) or "# Delta budget alerts (scripts/budget_guard.py)\n"
    acts = "\n".join(f"- {a}" for a in res["actions"]) or "- nothing new to disable (already held / STOP already there)"
    doc += (f"\n## {host_time} (Delta time) {res['level']}\n\n"
            f"Month {res['month']}: used {res['used']:.3f} + reserved by pending/running jobs {res['reserved']:.3f} = "
            f"**{res['total']:.3f}** charged GPU-h of the {res['cap']:g} cap ({100 * res['total'] / res['cap']:.1f}%; "
            f"warn at {100 * res['warn']:g}%).\n\n{acts}\n\nNothing was cancelled. Nothing is re-enabled automatically, "
            "also after the month rolls over: remove the STOP files and restore ENABLED by hand once approved. While the "
            "level is WARN or STOP, a stream re-enabled by hand is held again at the next check.\n")
    ledger_sync.atomic_write(path, doc)
    ledger_sync.atomic_write(state, key + "\n")
    return (f"BUDGET_ALERT Delta budget {res['level']}: {res['total']:.1f} of {res['cap']:g} GPU-h this month. "
            "Streams held, STOP files set; see results/cloud/BUDGET_ALERT.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--config")
    ap.add_argument("--host", default="delta")
    ap.add_argument("--timeout", type=float, default=150)
    ap.add_argument("--report", action="store_true",
                    help="print the month's numbers only: no guard_state, STOP file, stream change or alert")
    a = ap.parse_args()
    try:
        cfg = load_config(a.config or os.path.join(a.root, "cloud", "delta", "budget.env"))
    except (OSError, KeyError, ValueError) as e:
        print(f"BUDGET cannot compute: bad config: {e}")
        return 4
    func = "budget_guard.remote_report" if a.report else "budget_guard.remote_main"
    rc, res, err = remote_call(a.host, [ledger_sync, sys.modules[__name__]], func, cfg, a.timeout)
    if rc:
        print(f"BUDGET cannot compute (exit {rc}): {err}")
        return rc
    if not res["ok"]:
        print(f"BUDGET cannot compute: {res.get('error')}")
        return 4
    print(f"BUDGET month={res['month']} used={res['used']:.3f} reserved={res['reserved']:.3f} total={res['total']:.3f} "
          f"cap={res['cap']:g} level={res['level']}" + (" (report only: nothing written or held)" if a.report else ""))
    if a.report:
        return 0
    for act in res["actions"]:
        print(f"BUDGET action: {act}")
    line = report(a.root, res, res["time"])
    if line:
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
