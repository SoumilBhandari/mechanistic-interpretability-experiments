#!/usr/bin/env python3
"""Daily reconciliation of the Delta compute ledger, appended to results/cloud/BUDGET_DAILY.md (one section per run).

One read-only ssh (`accounts`, `sreport cluster AccountUtilizationByUser`, billing TRES). sreport is in billing-minutes
(/60000 = charged GPU-h) and is rolled up hourly, so it lags the queue: the ledger is compared over a CLOSED window that
ends at the last midnight (Delta time) at least 2 h old. Other users appear by number, never by login or name.
--once-a-day: do nothing if a run already succeeded on this (Mac) date. Exit 0 = written or skipped; else nothing written.
"""
import argparse, csv, datetime as dt, io, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import budget_guard, ledger_sync

ROOT = budget_guard.ROOT
ISO = "%Y-%m-%dT%H:%M:%S"


def windows(now, alloc_start):
    """now (Delta) -> {name: (start, end)}. cmp_* are closed at a midnight; *_now are live."""
    end = (now - dt.timedelta(hours=2)).replace(hour=0, minute=0, second=0, microsecond=0)
    last = end - dt.timedelta(seconds=1)
    mid = lambda d: d.replace(hour=0, minute=0, second=0, microsecond=0)
    return {"cmp_month": (mid(last.replace(day=1)), end), "cmp_year": (mid(last.replace(month=1, day=1)), end),
            "month_now": (mid(now.replace(day=1)), now), "year_now": (mid(now.replace(month=1, day=1)), now),
            "alloc_now": (dt.datetime.strptime(alloc_start, "%Y-%m-%d"), now)}


def sreport_cmd(account, start, end):
    return ["sreport", "-n", "-P", "-T", "billing", "cluster", "AccountUtilizationByUser", f"accounts={account}",
            f"start={start:{ISO}}", f"end={end:{ISO}}", "-t", "Minutes", "format=Login,TRESName,Used"]


def collect(cfg, now, run=budget_guard.run):
    """Runs on Delta."""
    out = {"ok": False, "now": f"{now:{ISO}}"}
    try:
        out["accounts"] = run(["accounts"])
        for k, (a, b) in windows(now, cfg["ALLOC_START"]).items():
            out[k] = run(sreport_cmd(cfg["ACCOUNT"], a, b)) if b > a else ""
        out["ok"] = True
    except budget_guard.CannotCompute as e:
        out["error"] = str(e)
    return out


def remote_main(cfg):
    print(budget_guard.MARK + json.dumps(collect(cfg, dt.datetime.now())))


def parse_sreport(text):
    """-> (account total, {login: charged GPU-h})."""
    total, users = 0.0, {}
    for line in text.splitlines():
        p = line.strip().split("|")
        if len(p) != 3 or p[1] != "billing":
            if line.strip():
                raise ValueError(f"unexpected sreport line: {line[:100]}")
            continue
        h = float(p[2]) / 60000
        if p[0]:
            users[p[0]] = users.get(p[0], 0) + h
        else:
            total += h
    return total, users


def parse_accounts(text, account):
    for line in text.splitlines():
        p = line.split()
        if len(p) >= 3 and p[0] == account:
            return float(p[1]), float(p[2])
    raise ValueError(f"no {account} line in `accounts` output")


def ledger_charged(rows, start, end):
    """Charged GPU-h of ledger_measured.csv rows that falls in [start, end). Partly inside: pro rata by time."""
    total = 0.0
    for r in rows:
        sec, charged = int(r["elapsed_s"]), float(r["charged"])
        if sec <= 0:
            continue
        a = dt.datetime.strptime(r["start"], ISO)
        try:
            b = dt.datetime.strptime(r["end"], ISO)
        except ValueError:                                  # still running
            b = a + dt.timedelta(seconds=sec)
        if a >= start and b <= end:
            total += charged
        else:
            inside = max(0.0, (min(b, end) - max(a, start)).total_seconds())
            total += charged * min(inside, sec) / sec
    return total


def diff(ours, theirs, pct):
    """(text, flagged): |ours - theirs| relative to sreport; both ~0 is agreement."""
    d = ours - theirs
    if abs(d) < 0.005:
        return "0.000", False
    if theirs <= 0:
        return f"{d:+.3f} (sreport 0)", True
    rel = 100 * d / theirs
    return f"{d:+.3f} ({rel:+.1f}%)", abs(rel) > pct


def section(cfg, data, rows):
    now = dt.datetime.strptime(data["now"], ISO)
    w, me, pct, cap = windows(now, cfg["ALLOC_START"]), cfg["DELTA_USER"], float(cfg["FLAG_PCT"]), float(cfg["MONTHLY_CAP_GPUH"])
    rep = {k: parse_sreport(data[k]) for k in w}
    balance, deposited = parse_accounts(data["accounts"], cfg["ACCOUNT"])
    flags = []
    table = ["| Window (Delta time) | our ledger | sreport, us | ledger - sreport | sreport, others | sreport, account |",
             "|---|---|---|---|---|---|"]
    for k, label in (("cmp_month", "month to date"), ("cmp_year", "year to date")):
        a, b = w[k]
        total, users = rep[k]
        ours, theirs = ledger_charged(rows, a, b), users.get(me, 0.0)
        text, bad = diff(ours, theirs, pct)
        if bad:
            flags.append(f"{label}: our ledger {ours:.3f} vs sreport {theirs:.3f} differ by more than {pct:g}%")
        table.append(f"| {label}: {a:%F} to {b:%F} 00:00 | {ours:.3f} | {theirs:.3f} | {text}{' **FLAG**' if bad else ''} "
                     f"| {total - theirs:.3f} | {total:.3f} |")
    used = deposited - balance
    total_all = rep["alloc_now"][0]
    text, bad = diff(used, total_all, pct)
    if bad:
        flags.append(f"`accounts` used {used:.0f} vs sreport since {cfg['ALLOC_START']} {total_all:.3f} differ by more than "
                     f"{pct:g}% (`accounts` is live and in whole hours; sreport lags by its hourly rollup)")
    mon_total, mon_users = rep["month_now"]
    yr_total, yr_users = rep["year_now"]
    others = sorted((h for u, h in mon_users.items() if u != me), reverse=True)
    others_text = ", ".join(f"other user {i + 1}: {h:.3f}" for i, h in enumerate(others)) or "none"
    months = (dt.datetime.strptime(cfg["HORIZON_END"], "%Y-%m-%d") - now).total_seconds() / 86400 / 30.4375
    rate = balance / months if months > 0 else None
    if rate is None:
        flags.append(f"the horizon {cfg['HORIZON_END']} has passed")
    elif cap > rate:
        flags.append(f"our monthly cap {cap:g} is above the sustainable rate for the WHOLE account, {rate:.1f} GPU-h/month")
    a, b = w["month_now"]
    jobs = {}
    for r in rows:
        c = ledger_charged([r], a, b)
        if c > 0:
            n, h = jobs.get(r.get("job_name", "?"), (0, 0.0))
            jobs[r.get("job_name", "?")] = (n + 1, h + c)
    by_name = ["| Job name (month to date, live, our ledger) | jobs | charged |", "|---|---|---|"]
    by_name += [f"| {k.replace('|', '/')} | {n} | {h:.3f} |" for k, (n, h) in sorted(jobs.items(), key=lambda x: -x[1][1])]
    by_name += [f"| **total** | {sum(n for n, _ in jobs.values())} | **{sum(h for _, h in jobs.values()):.3f}** |"]
    unverified = "" if cfg.get("ALLOC_START_VERIFIED") == "1" else " (ALLOC_START unverified: not shown by Delta)"
    lines = [f"## {now:%F %H:%M} (Delta time)", "",
             "Charged GPU-h. sreport windows below are closed at midnight; the ledger is clipped to the same window.", "",
             *table, "",
             f"- `accounts`: balance **{balance:.0f}** of {deposited:.0f} (used {used:.0f}); sreport since {cfg['ALLOC_START']} "
             f"to now: {total_all:.3f} ({text}){unverified}.",
             f"- Month to date, live (sreport, lags up to about 1 h): us {mon_users.get(me, 0.0):.3f}; {others_text}; "
             f"account {mon_total:.3f}. Our cap: {cap:g}.",
             f"- Year to date, live: us {yr_users.get(me, 0.0):.3f}, others {yr_total - yr_users.get(me, 0.0):.3f}; account {yr_total:.3f}.",
             (f"- Sustainable rate: {balance:.0f} left / {months:.2f} months to {cfg['HORIZON_END']} = **{rate:.1f} GPU-h per "
              "month for everyone on the account**." if rate is not None else "- Sustainable rate: horizon passed."),
             "- Flags: " + ("none." if not flags else "")]
    lines += [f"  - {f}" for f in flags]
    lines += ["", "Every job of our user in sacct counts here, whatever submitted it (streams, mm_submit.sh, cq_submit.sh, "
              "run_p1_chunks.sh, manual sbatch); the monthly guard counts the same jobs.", "", *by_name]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--config")
    ap.add_argument("--host", default="delta")
    ap.add_argument("--timeout", type=float, default=150)
    ap.add_argument("--once-a-day", action="store_true")
    a = ap.parse_args()
    d = os.path.join(a.root, "results", "cloud")
    stamp, today = os.path.join(d, ".budget_daily.stamp"), f"{dt.date.today():%F}"
    if a.once_a_day and ledger_sync.read(stamp).strip() == today:
        return 0
    try:
        cfg = budget_guard.load_config(a.config or os.path.join(a.root, "cloud", "delta", "budget.env"))
        rc, data, err = budget_guard.remote_call(a.host, [ledger_sync, budget_guard, sys.modules[__name__]],
                                                 "budget_reconcile.remote_main", cfg, a.timeout)
        if rc or not data["ok"]:
            print(f"budget_reconcile: not written: {err or data.get('error')}")
            return rc or 4
        csv_path = os.path.join(d, "ledger_measured.csv")
        if not os.path.exists(csv_path):
            raise ValueError(f"no {csv_path}")
        text = section(cfg, data, list(csv.DictReader(io.StringIO(ledger_sync.read(csv_path)))))
    except (OSError, KeyError, ValueError) as e:
        print(f"budget_reconcile: not written: {e}")
        return 4
    path = os.path.join(d, "BUDGET_DAILY.md")
    doc = ledger_sync.read(path) or "# Delta budget, daily reconciliation (scripts/budget_reconcile.py)\n"
    ledger_sync.atomic_write(path, doc + "\n" + text)
    ledger_sync.atomic_write(stamp, today + "\n")
    print(f"budget_reconcile: appended to {path}" + (" (FLAGS)" if "- Flags: none." not in text else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
