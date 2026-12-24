#!/usr/bin/env python3
"""Tests of budget_guard.py, budget_reconcile.py and their use in stream_tick_mac.sh. Strict fake ssh / sacct / squeue /
accounts / sreport / osascript in a temp dir; nothing leaves this machine. Run: python3 scripts/test_budget.py
"""
import datetime as dt, glob, json, os, shutil, subprocess, sys, tempfile, time, unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import budget_guard as bg, budget_reconcile as br, ledger_sync

D = dt.datetime
# Strict fakes (BUILDER_BRIEF.md): each accepts ONLY the argument forms the scripts pass, else exit 1 and a line in
# $F/rejected (tearDown fails on it, so a caller that swallows the error cannot hide it). FIELDS is spelled out here, not
# imported from budget_guard, so a changed call has to be re-modelled. Replay mode ($F/replay = a fixtures folder) serves
# the REAL outputs recorded on Delta for the recorded argv.
FAKE = r"""
import datetime as dt, json, os, re, sys
F, name, argv = os.environ["F"], os.path.basename(sys.argv[0]), sys.argv[1:]
FIELDS = "JobID,JobName,Partition,Start,End,ElapsedRaw,AllocTRES,State,ExitCode,TimelimitRaw,ReqTRES"
ISO = "%Y-%m-%dT%H:%M:%S"
STAMP = r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d"
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4"]
TICK = r"bash -lc 'source /[\w./-]+/cloud/delta/env\.sh && bash \$W/stream_ctl/stream_tick\.sh --all'"

def reject(why="unmodelled arguments"):
    msg = "%s: error: strict fake: %s: %r" % (name, why, argv)
    with open(F + "/rejected", "a") as f:
        f.write(msg + "\n")
    sys.exit(msg)

def read(p, default=""):
    return open(p).read() if os.path.exists(p) else default

def log(p, line):
    with open(F + "/" + p, "a") as f:
        f.write(line + "\n")

def match(*pattern):                    # a str is literal, a compiled regex must match the whole argument
    return len(argv) == len(pattern) and all(p == a if isinstance(p, str) else p.fullmatch(a) for p, a in zip(pattern, argv))

def fail_flag():
    if os.path.exists(F + "/" + name + "_fail"):
        sys.exit(1)

def replay(want_ids=None):
    d = read(F + "/replay").strip()
    if not d:
        return
    for c in json.load(open(d + "/commands.json"))["calls"]:
        rec, text = c["argv"], read(d + "/" + c["file"])
        if rec == [name] + argv and want_ids is None:
            sys.stdout.write(text)
            sys.exit(0)
        if want_ids and rec[0] == name and "-j" in rec and set(want_ids) <= set(rec[rec.index("-j") + 1].split(",")):
            sys.stdout.write("".join(l + "\n" for l in text.splitlines() if l.split("|")[0] in want_ids))
            sys.exit(0)
    reject("no recorded output for this call")

user, account = read(F + "/who", "me acc").split()

if name == "ssh":
    tick = match("-n", *SSH_OPTS, "delta", re.compile(TICK))
    if not (tick or match(*SSH_OPTS, "delta", "python3 -")):
        reject()
    if os.path.exists(F + "/down"):
        sys.stderr.write("Permission denied\n")
        sys.exit(255)
    if tick:
        log("ticks", "tick")
    else:
        log("queries", "q")
        print("motd noise", flush=True)
        os.execvp("python3", ["python3", "-"])

elif name == "squeue":
    if not match("-h", "-o", "%i", "-u", user, "-A", account):
        reject()
    fail_flag()
    replay()
    sys.stdout.write(read(F + "/squeue"))

elif name == "sacct":
    log("sacct_args", " ".join(argv))
    month = re.compile(r"\d{4}-\d\d-01T00:00:00")
    window = match("-D", "-X", "-n", "-P", "-T", "-S", month, "-E", "now", "-o", FIELDS, "-u", user, "-A", account)
    byid = match("-D", "-X", "-n", "-P", "-j", re.compile(r"\d+(,\d+)*"), "-o", FIELDS)
    if not (window or byid):
        reject()
    fail_flag()
    replay(argv[5].split(",") if byid else None)
    rows = read(F + "/sacct").splitlines()
    if byid:                                                # by id: every attempt, whatever its dates, held or not
        ids = argv[5].split(",")
        out = [r for r in rows if r.split("|")[0] in ids]
    else:                                                   # window: not held (Eligible Unknown), not over before -S
        since, held, out = dt.datetime.strptime(argv[6], ISO), read(F + "/held").split(), []
        for r in rows:
            p = r.split("|")
            if len(p) == 11:
                if p[0] in held:
                    continue
                if re.fullmatch(STAMP, p[4]):
                    end = dt.datetime.strptime(p[4], ISO)
                    if end < since:
                        continue
                    if re.fullmatch(STAMP, p[3]) and dt.datetime.strptime(p[3], ISO) < since:     # -T clips
                        p[3] = argv[6]
                        p[5] = str(min(int(p[5]), int((end - since).total_seconds())))
                        r = "|".join(p)
            out.append(r)
    sys.stdout.write("".join(r + "\n" for r in out))

elif name == "accounts":
    if argv:
        reject()
    fail_flag()
    replay()
    sys.stdout.write(read(F + "/accounts"))

elif name == "sreport":
    if not match("-n", "-P", "-T", "billing", "cluster", "AccountUtilizationByUser", "accounts=" + account,
                 re.compile("start=" + STAMP), re.compile("end=" + STAMP), "-t", "Minutes", "format=Login,TRESName,Used"):
        reject()
    if argv[7].split("=")[1] >= argv[8].split("=")[1]:
        reject("end is not after start")
    log("sreport_args", " ".join(argv))
    fail_flag()
    replay()
    sys.stdout.write(read(F + "/sreport"))

elif name == "osascript":
    if not match("-e", re.compile('display notification "[^"]*" with title "Delta streams" sound name "Basso"')):
        reject()
    log("alerts", " ".join(argv))

else:
    reject("unknown tool")
"""
TOOLS = ("ssh", "sacct", "squeue", "accounts", "sreport", "osascript")
FIXTURES = os.path.join(HERE, "..", "tests", "fixtures", "budget")
MONTH_START = f"{dt.date.today():%Y-%m}-01T00:00:00"      # synthetic jobs must fall inside sacct's month window


def job(jid="1", name="cns.a.u", state="COMPLETED", elapsed=0, billing=1000, limit=60, gpus=1, req=None,
        start=MONTH_START, end=None):
    alloc = "" if billing is None else f"billing={billing},cpu=8,gres/gpu={gpus},node=1"
    req = alloc if req is None else req
    end = start[:11] + "01:00:00" if end is None else end
    return "|".join([jid, name, "p", start, end, str(elapsed), alloc, state, "0:0", str(limit), req])


def hours(h, **kw):                       # a finished job of h charged GPU-h
    return job(elapsed=int(round(h * 3600)), **kw)


class Base(unittest.TestCase):
    def setUp(self):
        self.t = os.path.realpath(tempfile.mkdtemp(prefix="budget."))
        self.f, self.w, self.root = (os.path.join(self.t, x) for x in ("f", "w", "root"))
        for d in (self.f, self.w + "/streams", self.root + "/scripts", self.root + "/cloud/delta",
                  self.root + "/results/cloud", self.t + "/bin"):
            os.makedirs(d)
        for n in TOOLS:
            self.put(self.t + "/bin/" + n, f"#!{sys.executable}\n" + FAKE)
            os.chmod(self.t + "/bin/" + n, 0o755)
        for n in ("stream_tick_mac.sh", "budget_guard.py", "budget_reconcile.py", "ledger_sync.py", "main_sync.py"):
            shutil.copy(os.path.join(HERE, n), self.root + "/scripts/" + n)
        self.cfg_path = self.root + "/cloud/delta/budget.env"
        self.config(100)
        self.put(self.f + "/sacct", "")
        self.put(self.f + "/squeue", "")
        self.env = dict(os.environ, F=self.f, PATH=self.t + "/bin:" + os.environ["PATH"])
        self.stream("a", "PARTITION=x\nENABLED=1\nEXPECT_SHA=abc\n")
        self.stream("b", "PARTITION=x\n")                       # no ENABLED line, default 1
        self.stream("held", "PARTITION=x\nENABLED=0\n")
        self.stream("global", "GLOBAL_CAP_GPUH=5\n")

    def tearDown(self):
        bad = self.get(self.f + "/rejected") if os.path.exists(self.f + "/rejected") else ""
        shutil.rmtree(self.t)
        self.assertEqual(bad, "", "a strict fake was called in a form it does not model")

    def put(self, path, text):
        with open(path, "w") as f:
            f.write(text)

    def get(self, path):
        with open(path) as f:
            return f.read()

    def config(self, cap, warn="0.8"):
        self.put(self.cfg_path, f"# c\nMONTHLY_CAP_GPUH={cap}\nWARN_FRAC={warn}\nACCOUNT=acc\nDELTA_USER=me\n"
                 f"DELTA_W={self.w}\nHORIZON_END=2027-11-30\nALLOC_START=2026-01-01\nFLAG_PCT=5\n")

    def stream(self, s, text):
        self.put(f"{self.w}/streams/{s}.env", text)

    def envtext(self, s):
        return self.get(f"{self.w}/streams/{s}.env")

    def baks(self):
        return sorted(os.path.basename(p) for p in glob.glob(self.w + "/streams/*.bak*"))

    def guard(self):
        return subprocess.run([sys.executable, self.root + "/scripts/budget_guard.py"], env=self.env,
                              capture_output=True, text=True)

    def state(self):
        return dict(l.split("=", 1) for l in self.get(self.w + "/budget/guard_state").split())

    def stops(self):
        return [d for d in ("mm_owntest", "cq") if os.path.exists(f"{self.w}/{d}/STOP")]

    def assert_untouched(self):
        self.assertEqual(self.envtext("a"), "PARTITION=x\nENABLED=1\nEXPECT_SHA=abc\n")
        self.assertEqual(self.envtext("b"), "PARTITION=x\n")
        self.assertEqual(self.baks(), [])
        self.assertEqual(self.stops(), [])
        self.assertEqual(glob.glob(self.w + "/streams/*.log"), [])


class Guard(Base):
    def boundary(self, h, level):
        self.put(self.f + "/sacct", hours(h) + "\n")
        r = self.guard()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn(f"level={level}", r.stdout)
        self.assertEqual(self.state()["LEVEL"], level)
        return r

    def test_79_is_ok(self):
        r = self.boundary(79, "OK")
        self.assert_untouched()
        self.assertNotIn("BUDGET_ALERT", r.stdout)
        self.assertFalse(os.path.exists(self.root + "/results/cloud/BUDGET_ALERT.md"))

    def test_just_below_80_is_ok(self):
        self.boundary(79.999, "OK")
        self.assert_untouched()

    def test_80_is_warn_and_holds(self):
        r = self.boundary(80, "WARN")
        self.assertEqual(self.envtext("a"), "PARTITION=x\nENABLED=0\nEXPECT_SHA=abc\n")
        self.assertEqual(self.envtext("b"), "PARTITION=x\nENABLED=0\n")
        self.assertEqual(self.envtext("held"), "PARTITION=x\nENABLED=0\n")
        self.assertEqual(self.envtext("global"), "GLOBAL_CAP_GPUH=5\n")
        baks = self.baks()
        self.assertEqual([b.split(".env")[0] for b in baks], ["a", "b"])       # not the held one, not global
        self.assertEqual(self.get(f"{self.w}/streams/{baks[0]}"), "PARTITION=x\nENABLED=1\nEXPECT_SHA=abc\n")
        for s in ("a", "b"):
            self.assertRegex(self.get(f"{self.w}/streams/{s}.log"), r"^MANUAL unit=- time=\S+ budget_guard set ENABLED=0")
        self.assertFalse(os.path.exists(self.w + "/streams/held.log"))
        self.assertEqual(self.stops(), ["mm_owntest", "cq"])
        self.assertEqual(glob.glob(self.w + "/**/F1_STOP*", recursive=True), [])
        self.assertIn("BUDGET_ALERT Delta budget WARN", r.stdout)
        self.assertIn("80.0%", self.get(self.root + "/results/cloud/BUDGET_ALERT.md"))

    def test_100_is_stop_and_99_999_is_not(self):
        self.boundary(99.999, "WARN")
        r = self.boundary(100, "STOP")
        self.assertIn("BUDGET_ALERT Delta budget STOP", r.stdout)       # a new level alerts again

    def test_no_double_backup_or_alert(self):
        self.boundary(80, "WARN")
        first = (self.baks(), self.get(self.w + "/streams/a.log"), self.get(self.root + "/results/cloud/BUDGET_ALERT.md"),
                 self.get(self.w + "/cq/STOP"))
        r = self.boundary(80, "WARN")
        self.assertEqual(first, (self.baks(), self.get(self.w + "/streams/a.log"),
                                 self.get(self.root + "/results/cloud/BUDGET_ALERT.md"), self.get(self.w + "/cq/STOP")))
        self.assertNotIn("BUDGET_ALERT", r.stdout)
        self.assertNotIn("action:", r.stdout)

    def test_reenabled_stream_is_held_again_with_a_new_backup(self):
        self.boundary(80, "WARN")
        self.stream("a", "PARTITION=x\nENABLED=0\nENABLED=1")                  # last line wins, no newline
        r = self.boundary(80, "WARN")
        self.assertEqual(self.envtext("a"), "PARTITION=x\nENABLED=0\nENABLED=0")
        self.assertEqual(len(self.baks()), 3)
        self.assertIn("BUDGET_ALERT", r.stdout)                             # something was disabled: told again

    def test_back_to_ok_reenables_nothing(self):
        self.boundary(80, "WARN")
        self.boundary(1, "OK")
        self.assertIn("ENABLED=0", self.envtext("a"))
        self.assertEqual(self.stops(), ["mm_owntest", "cq"])
        self.assertFalse(os.path.exists(self.root + "/results/cloud/.budget_alert_state"))

    def test_reservations_count(self):
        # 70 used + pending 8 h x 500 (ReqTRES only) = 4 + running 2 A100 at 4000, 1 h limit, half gone: 2 left (+2 used)
        self.put(self.f + "/sacct", "\n".join([
            hours(70), job("2", state="PENDING", billing=None, limit=480, req="billing=500,gres/gpu=1"),
            job("3", state="RUNNING", billing=4000, gpus=2, elapsed=1800, limit=60)]) + "\n")
        self.put(self.f + "/squeue", "2\n3\n")
        r = self.guard()
        self.assertIn("used=72.000 reserved=6.000 total=78.000", r.stdout, r.stdout + r.stderr)

    def test_reservation_alone_crosses_80(self):
        self.put(self.f + "/sacct", hours(76) + "\n" + job("2", state="PENDING", billing=500, limit=480) + "\n")
        self.assertIn("total=80.000 cap=100 level=WARN", self.guard().stdout)

    def test_reservation_floor_and_unknown_state(self):
        used, res = bg.usage(job("2", state="PENDING", billing=100, gpus=4), "")
        self.assertEqual((used, res), (0, 2.0))                                 # 4 GPUs x 500
        self.assertEqual(bg.usage(job("2", state="NEWSTATE"), "")[1], 1.0)
        self.assertEqual(bg.usage(job("2", state="CANCELLED by 5"), "")[1], 0)

    def test_requeued_attempts_summed(self):
        lines = [hours(2, jid="7", state="FAILED"), hours(3, jid="7", state="COMPLETED")]
        self.assertEqual(bg.usage("\n".join(lines), ""), (5.0, 0.0))

    def test_requeued_job_reserved_once(self):
        # QR 2026-12-23: with -D an earlier attempt shows REQUEUED; its line must not add a second reservation
        lines = [job("8", state="REQUEUED", elapsed=600, limit=60), job("8", state="RUNNING", elapsed=1200, limit=60)]
        used, res = bg.usage("\n".join(lines), "8\n")
        self.assertAlmostEqual(used, 0.5)
        self.assertAlmostEqual(res, 50 / 60)                                    # the larger remainder, once (not 50+40 min)

    def test_report_mode_is_read_only(self):
        self.put(self.f + "/sacct", hours(95) + "\n")
        r = subprocess.run([sys.executable, self.root + "/scripts/budget_guard.py", "--report"], env=self.env,
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("level=WARN (report only", r.stdout)
        self.assertNotIn("BUDGET_ALERT", r.stdout)
        self.assertFalse(os.path.exists(self.w + "/budget/guard_state"))
        self.assertFalse(os.path.exists(self.root + "/results/cloud/BUDGET_ALERT.md"))
        self.assert_untouched()
        self.put(self.f + "/sacct_fail", "")
        r = subprocess.run([sys.executable, self.root + "/scripts/budget_guard.py", "--report"], env=self.env,
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 4)
        self.assertFalse(os.path.exists(self.w + "/budget/guard_state"))

    def test_query(self):
        self.guard()
        args = self.get(self.f + "/sacct_args")
        self.assertIn(f"-D -X -n -P -T -S {dt.date.today():%Y-%m}-01T00:00:00 -E now", args)
        self.assertIn("-u me -A acc", args)

    def failed(self, text=None, flag=None, squeue=""):
        self.put(self.f + "/sacct", hours(95) + "\n" if text is None else text)
        self.put(self.f + "/squeue", squeue)
        if flag:
            self.put(f"{self.f}/{flag}", "")
        r = self.guard()
        self.assertEqual(r.returncode, 4, r.stdout + r.stderr)
        self.assertIn("BUDGET cannot compute", r.stdout)
        self.assertEqual(self.state()["LEVEL"], "UNKNOWN")
        self.assert_untouched()

    def test_sacct_fails(self):
        self.failed(flag="sacct_fail")

    def test_squeue_fails(self):
        self.failed(flag="squeue_fail")

    def test_garbled(self):
        self.failed("oops\n")

    def test_short_line_is_named(self):
        with self.assertRaisesRegex(bg.CannotCompute, "unreadable sacct line"):
            bg.usage("1|x|y", "")

    def test_month_follows_the_clock(self):
        calls, old = [], bg.run
        bg.run = lambda cmd: calls.append(cmd) or ""
        try:
            res = bg.guard(bg.load_config(self.cfg_path), D(2027, 3, 5, 12))
        finally:
            bg.run = old
        self.assertEqual((res["month"], self.state()["MONTH"]), ("2027-03", "2027-03"))
        self.assertIn("2027-03-01T00:00:00", calls[1])

    def test_ran_without_billing(self):
        self.failed(job(elapsed=10, billing=None) + "\n")

    def test_pending_without_limit(self):
        self.failed(job(state="PENDING", limit="UNLIMITED") + "\n")

    def test_pending_without_billing(self):
        self.failed(job(state="PENDING", billing=None) + "\n")

    def test_array(self):
        self.failed(job("5_[1-3]", state="PENDING") + "\n")

    def test_queued_job_missing_from_sacct(self):
        self.failed(squeue="99\n")

    def test_held_job_fetched_by_id(self):
        # a held pending job is outside sacct's -S/-E window; the guard fetches it with -j and reserves its limit
        self.put(self.f + "/sacct", "\n".join([hours(10), job("99", state="PENDING", billing=1000, limit=120,
                                                             start="Unknown", end="Unknown")]) + "\n")
        self.put(self.f + "/held", "99\n")
        self.put(self.f + "/squeue", "99\n")
        r = self.guard()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("-j 99", self.get(self.f + "/sacct_args"))
        self.assertAlmostEqual(float(self.state()["RESERVED"]), 2.0, places=3)

    def test_window_drops_earlier_months_and_clips_a_straddling_job(self):
        first = dt.datetime.strptime(MONTH_START, "%Y-%m-%dT%H:%M:%S")
        before = f"{first - dt.timedelta(hours=2):%Y-%m-%dT%H:%M:%S}"
        ended = f"{first - dt.timedelta(hours=1):%Y-%m-%dT%H:%M:%S}"
        self.put(self.f + "/sacct", "\n".join([
            job("1", elapsed=3600, start=before, end=ended),                               # over before the month: 0
            job("2", elapsed=10800, start=before, end=MONTH_START[:11] + "01:00:00")]) + "\n")   # 1 h of 3 h inside
        r = self.guard()
        self.assertIn("used=1.000 reserved=0.000", r.stdout, r.stdout + r.stderr)

    def test_ssh_down(self):
        self.put(self.f + "/down", "")
        r = self.guard()
        self.assertEqual(r.returncode, 255)
        self.assert_untouched()

    def test_bad_config(self):
        self.config(0)
        self.assertEqual(self.guard().returncode, 4)
        self.config(100, "1.5")
        self.assertEqual(self.guard().returncode, 4)

    def test_frozen_tick_sees_a_guard_held_stream_as_held(self):
        self.stream("a", "PARTITION=x-interactive\nACCOUNT=acc\nGPUS=1\nENABLED=1\n")
        self.boundary(80, "WARN")
        tick = os.path.join(HERE, "..", "cloud", "delta", "stream_tick.sh")
        r = subprocess.run(["/bin/bash", tick, "a"], env=dict(self.env, W=self.w, REPO=self.root),
                           capture_output=True, text=True)
        # EXPECT_SHA etc. are irrelevant: a held stream stops right after the env is read
        self.assertIn("HELD stream=a", r.stdout, r.stdout + r.stderr)


class Reconcile(Base):
    ACC = "Project Summary for User 'me':\n\nAccount Balance(Hours) Deposited(Hours) Project\n----\nacc  2966  3000  x y\n"
    # billing-minutes: me 146235 = 2.437 h, other 1614350 = 26.906 h
    SR = "|billing|1760585\nzzother|billing|1614350\nme|billing|146235\n"
    HEAD = "job_id,job_name,study,partition,start,end,elapsed_s,attempts,gpus,billing,gpu_h,charged,state,exit_code,alloc_tres,final\n"
    CFG = dict(DELTA_USER="me", ACCOUNT="acc", FLAG_PCT="5", MONTHLY_CAP_GPUH="270", HORIZON_END="2027-11-30",
               ALLOC_START="2026-01-01")

    def row(self, start, end, sec, charged):
        return dict(start=start, end=end, elapsed_s=str(sec), charged=str(charged))

    def data(self, now="2026-12-23T17:00:00", sr=None):
        keys = br.windows(D(2026, 12, 23), "2026-01-01")
        return dict({k: sr or self.SR for k in keys}, ok=True, now=now, accounts=self.ACC)

    def test_windows(self):
        w = br.windows(D(2026, 12, 23, 17), "2026-01-01")
        self.assertEqual(w["cmp_month"], (D(2026, 12, 1), D(2026, 12, 23)))
        self.assertEqual(br.windows(D(2026, 12, 23, 1, 59), "2026-01-01")["cmp_month"][1], D(2026, 12, 22))
        jan = br.windows(D(2027, 1, 1, 9), "2026-01-01")
        self.assertEqual(jan["cmp_month"], (D(2026, 12, 1), D(2027, 1, 1)))         # the closing month, whole
        self.assertEqual(jan["cmp_year"], (D(2026, 1, 1), D(2027, 1, 1)))
        self.assertEqual(jan["month_now"][0], D(2027, 1, 1))

    def test_parse(self):
        total, users = br.parse_sreport(self.SR)
        self.assertAlmostEqual(total, 29.34308, 4)
        self.assertAlmostEqual(users["me"], 2.43725)
        with self.assertRaises(ValueError):
            br.parse_sreport("sreport: something\n")
        self.assertEqual(br.parse_accounts(self.ACC, "acc"), (2966, 3000))
        with self.assertRaises(ValueError):
            br.parse_accounts(self.ACC, "nope")

    def test_clip(self):
        s, e = D(2026, 12, 1), D(2026, 12, 23)
        self.assertEqual(br.ledger_charged([self.row("2026-12-22T23:30:00", "2026-12-23T00:30:00", 3600, 2)], s, e), 1.0)
        self.assertEqual(br.ledger_charged([self.row("2026-11-30T23:00:00", "2026-12-01T01:00:00", 7200, 4)], s, e), 2.0)
        self.assertEqual(br.ledger_charged([self.row("2026-12-23T01:00:00", "2026-12-23T02:00:00", 3600, 2)], s, e), 0)
        self.assertEqual(br.ledger_charged([self.row("2026-12-02T01:00:00", "2026-12-02T02:00:00", 3600, 2)], s, e), 2)
        self.assertEqual(br.ledger_charged([self.row("None", "x", 0, 0)], s, e), 0)
        self.assertEqual(br.ledger_charged([self.row("2026-12-22T23:00:00", "Unknown", 7200, 4)], s, e), 2.0)

    def test_flags(self):
        self.assertFalse(br.diff(105, 100, 5)[1])
        self.assertTrue(br.diff(105.1, 100, 5)[1])
        self.assertTrue(br.diff(94.9, 100, 5)[1])
        self.assertFalse(br.diff(0, 0.004, 5)[1])
        self.assertTrue(br.diff(1, 0, 5)[1])

    def test_section(self):
        agree = [self.row("2026-12-02T00:00:00", "2026-12-02T01:00:00", 3600, 2.437)]
        s = br.section(self.CFG, self.data(), agree)
        self.assertIn("| month to date: 2026-12-01 to 2026-12-23 00:00 | 2.437 | 2.437 | 0.000 | 26.906 | 29.343 |", s)
        self.assertNotIn("our ledger 2.437 vs", s)
        self.assertNotIn("zzother", s)
        self.assertIn("other user 1: 26.906", s)
        self.assertNotIn("other user 2", s)
        self.assertIn("balance **2966** of 3000", s)
        self.assertIn("2966 left / 11.21 months to 2027-11-30 = **264.5 GPU-h", s)
        self.assertIn("cap 270 is above the sustainable rate", s)
        self.assertIn("`accounts` used 34 vs sreport since 2026-01-01 29.343 differ", s)
        self.assertIn("(ALLOC_START unverified", s)
        self.assertNotIn("ALLOC_START unverified", br.section(dict(self.CFG, ALLOC_START_VERIFIED="1"), self.data(), agree))
        named = [dict(self.row("2026-12-02T00:00:00", "2026-12-02T01:00:00", 3600, 2), job_name="cq_confirm"),
                 dict(self.row("2026-12-03T00:00:00", "2026-12-03T01:00:00", 3600, 1), job_name="cq_confirm"),
                 dict(self.row("2026-12-04T00:00:00", "2026-12-04T01:00:00", 3600, 0.5), job_name="manual|x"),
                 dict(self.row("2026-11-04T00:00:00", "2026-11-04T01:00:00", 3600, 9), job_name="old")]
        t = br.section(self.CFG, self.data(), named)
        self.assertIn("| cq_confirm | 2 | 3.000 |\n| manual/x | 1 | 0.500 |\n| **total** | 3 | **3.500** |", t)
        self.assertNotIn("| old |", t)
        bad = br.section(self.CFG, self.data(), [self.row("2026-12-02T00:00:00", "2026-12-02T01:00:00", 3600, 6.3)])
        self.assertIn("month to date: our ledger 6.300 vs sreport 2.437 differ by more than 5%", bad)

    def reconcile(self, *args):
        return subprocess.run([sys.executable, self.root + "/scripts/budget_reconcile.py", *args], env=self.env,
                              capture_output=True, text=True)

    def test_end_to_end_once_a_day_and_failure(self):
        self.put(self.f + "/accounts", self.ACC.replace("acc ", "acc "))
        self.put(self.f + "/sreport", self.SR)
        self.put(self.root + "/results/cloud/ledger_measured.csv", self.HEAD)
        out = self.root + "/results/cloud/BUDGET_DAILY.md"
        self.put(self.f + "/accounts_fail", "")
        r = self.reconcile("--once-a-day")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("accounts failed (exit 1)", r.stdout)
        self.assertFalse(os.path.exists(out))
        os.remove(self.f + "/accounts_fail")
        self.assertEqual(self.reconcile("--once-a-day").returncode, 0)     # the failure left no stamp
        first = self.get(out)
        self.assertEqual(first.count("\n## "), 1)
        self.reconcile("--once-a-day")
        self.assertEqual(self.get(out), first)
        self.reconcile()
        self.assertEqual(self.get(out).count("\n## "), 2)
        self.assertTrue(self.get(out).startswith(first))
        self.assertIn("-T billing cluster AccountUtilizationByUser accounts=acc start=", self.get(self.f + "/sreport_args"))


class Strict(Base):
    """The fakes themselves: the modelled forms pass, anything else fails loudly."""
    W = ["-D", "-X", "-n", "-P", "-T", "-S", "2026-12-01T00:00:00", "-E", "now", "-o",
         "JobID,JobName,Partition,Start,End,ElapsedRaw,AllocTRES,State,ExitCode,TimelimitRaw,ReqTRES", "-u", "me", "-A", "acc"]
    J = W[:4] + ["-j", "1,2"] + W[9:11]
    SQ = ["-h", "-o", "%i", "-u", "me", "-A", "acc"]
    SR = br.sreport_cmd("acc", D(2026, 12, 1), D(2026, 12, 23))[1:]
    OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4"]

    def call(self, *cmd):
        return subprocess.run([os.path.join(self.t, "bin", cmd[0]), *cmd[1:]], env=self.env, capture_output=True, text=True,
                              input="")

    def test_modelled_forms_pass(self):
        self.put(self.f + "/sreport", "")
        self.put(self.f + "/accounts", "")
        for cmd in (["sacct", *self.W], ["sacct", *self.J], ["squeue", *self.SQ], ["accounts"], ["sreport", *self.SR]):
            r = self.call(*cmd)
            self.assertEqual(r.returncode, 0, r.stderr)

    def test_anything_else_fails(self):
        W, J, SQ, SR = self.W, self.J, self.SQ, self.SR
        bad = [
            ["sacct"], ["sacct", *W, "--json"], ["sacct", *[a for a in W if a != "-T"]], ["sacct", *[a for a in W if a != "-D"]],
            ["sacct", *W[:6], "2026-12-05T00:00:00", *W[7:]], ["sacct", *W[:10], "JobID,State", *W[11:]],
            ["sacct", *W[:12], "other", *W[13:]], ["sacct", *W[:11]],
            ["sacct", *J[:4], "-S", "2026-12-01T00:00:00", *J[4:]], ["sacct", *J[:5], "", *J[6:]],
            ["squeue"], ["squeue", "-h", "-o", "%j", *SQ[3:]], ["squeue", *SQ[:3]], ["squeue", *SQ, "-t", "PD"],
            ["accounts", "-u", "me"],
            ["sreport", *SR[:-1]], ["sreport", *[a for a in SR if a not in ("-t", "Minutes")]],
            ["sreport", *SR[:6], "accounts=other", *SR[7:]], ["sreport", *SR[:7], SR[8].replace("end", "start"), SR[8], *SR[9:]],
            ["ssh", "delta", "python3 -"], ["ssh", *self.OPTS, "other", "python3 -"],
            ["ssh", *self.OPTS, "delta", "rm -rf x"], ["ssh", "-n", *self.OPTS, "delta", "python3 -"],
            ["osascript", "-e", "beep"],
        ]
        for cmd in bad:
            with self.subTest(cmd=cmd):
                r = self.call(*cmd)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("strict fake", r.stderr)
        self.assertEqual(self.get(self.f + "/rejected").count("\n"), len(bad))
        os.remove(self.f + "/rejected")                      # these rejections are the point of this test


class Replay(Base):
    """The guard and the reconciliation on the outputs recorded on Delta (tests/fixtures/budget/commands.json)."""
    def setUp(self):
        super().setUp()
        self.fx = os.path.join(self.t, "fx")
        shutil.copytree(FIXTURES, self.fx)
        self.now = D.strptime(json.loads(self.get(self.fx + "/commands.json"))["captured_delta_time"], br.ISO)
        self.put(self.f + "/who", "sbhandari6 bkfk-delta-gpu")
        self.put(self.f + "/replay", self.fx)
        self.real = dict(bg.load_config(os.path.join(HERE, "..", "cloud", "delta", "budget.env")),
                         DELTA_W=self.w, MONTHLY_CAP_GPUH="150", WARN_FRAC="0.8", ALLOC_START="2026-01-01")
        self.window = self.get(self.fx + "/sacct_window.txt")

    def parsed(self):
        return ledger_sync.parse("".join("|".join(l.split("|")[:-2]) + "\n" for l in self.window.splitlines()))

    def replayed(self):
        with mock.patch.dict(os.environ, self.env):
            return bg.guard(self.real, self.now, act=False)

    def test_guard_on_recorded_outputs(self):
        res = self.replayed()
        self.assertTrue(res["ok"], res.get("error"))
        self.assertEqual(res["used"], sum(float(r["charged"]) for r in self.parsed().values()))
        self.assertAlmostEqual(res["used"], 379568 / 60000, places=6)      # = what sreport recorded for us
        # the 7 queued jobs at their limits: 0.75 h x (.5+1+1.5+2) + 8 h x .5 x 2 + 1 h x 2
        self.assertAlmostEqual(res["reserved"], 13.75, places=6)
        self.assertEqual(res["level"], "OK")
        self.assertNotIn("-j", self.get(self.f + "/sacct_args").split())

    def test_recorded_job_held_is_fetched_by_id(self):
        # synthetic step on real data: no job was held at capture, so one queued job is taken out of the window output
        kept = [l for l in self.window.splitlines() if not l.startswith("25615723|")]
        self.assertEqual(len(kept), len(self.window.splitlines()) - 1)
        self.put(self.fx + "/sacct_window.txt", "\n".join(kept) + "\n")
        res = self.replayed()
        self.assertTrue(res["ok"], res.get("error"))
        self.assertIn("-j 25615723", self.get(self.f + "/sacct_args"))
        self.assertAlmostEqual(res["reserved"], 13.75, places=6)

    def test_reconcile_on_recorded_outputs(self):
        with mock.patch.dict(os.environ, self.env):
            data = br.collect(self.real, self.now)
        self.assertTrue(data["ok"], data.get("error"))
        self.assertEqual(br.parse_accounts(data["accounts"], "bkfk-delta-gpu"), (2966, 3000))
        total, users = br.parse_sreport(data["month_now"])
        self.assertAlmostEqual(users["sbhandari6"], 379568 / 60000)
        self.assertAlmostEqual(total, 1993918 / 60000)
        out = br.section(self.real, data, list(self.parsed().values()))
        self.assertIn("us 6.326; other user 1: 26.906; account 33.232", out)
        self.assertIn("balance **2966** of 3000", out)
        self.assertNotIn("user2", out)


class Loop(Base):
    def loop(self, cycles=1, **env):
        for p in ("ticks", "alerts"):
            self.put(f"{self.f}/{p}", "")
        r = subprocess.run(["/bin/bash", self.root + "/scripts/stream_tick_mac.sh"], capture_output=True, text=True,
                           env=dict(self.env, **dict(dict(CYCLES=str(cycles), INTERVAL="0", LEDGER_SYNC="0", DAILYPUSH="0"), **env)),
                           timeout=90)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return r.stdout, self.get(self.f + "/ticks").count("tick"), self.get(self.f + "/alerts")

    def test_ok_ticks_and_reconciles_once(self):
        self.put(self.f + "/accounts", Reconcile.ACC)
        self.put(self.f + "/sreport", Reconcile.SR)
        self.put(self.root + "/results/cloud/ledger_measured.csv", Reconcile.HEAD)
        out, ticks, alerts = self.loop(3)
        self.assertEqual((ticks, alerts), (3, ""))
        self.assertEqual(out.count("budget_reconcile: appended"), 1)
        self.assertEqual(out.count("level=OK"), 3)

    def test_failure_skips_the_tick_and_alerts_once(self):
        self.put(self.f + "/sacct_fail", "")
        out, ticks, alerts = self.loop(3)
        self.assertEqual(ticks, 0)
        self.assertEqual(alerts.count("cannot compute"), 1)
        self.assertEqual(out.count("tick skipped"), 3)
        self.assert_untouched()

    def test_ssh_down(self):
        self.put(self.f + "/down", "")
        out, ticks, alerts = self.loop(2)
        self.assertEqual(ticks, 0)
        self.assertEqual(alerts.count("DOWN"), 1)
        self.assert_untouched()

    def test_warn_alert_line_in_the_log_and_tick_still_runs(self):
        self.put(self.f + "/sacct", hours(85) + "\n")
        out, ticks, alerts = self.loop(2)
        self.assertEqual(ticks, 2)                 # the tick still resolves jobs; the streams are held
        self.assertEqual(alerts.count("Delta budget WARN"), 1)
        self.assertIn("ALERT Delta budget WARN", self.get(self.root + "/results/cloud/stream_tick_mac.log"))

    def git(self, *a):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
                               *a], cwd=self.root, capture_output=True, text=True, check=True).stdout.strip()

    def test_daily_push(self):
        remote, led = self.t + "/remote.git", self.root + "/results/cloud/LEDGER.md"
        subprocess.run(["git", "init", "-q", "--bare", remote], check=True)
        self.git("init", "-q", "-b", "main")
        self.git("config", "core.hooksPath", "/dev/null")
        self.git("remote", "add", "origin", remote)
        self.put(led, "old\n")
        self.git("add", "results/cloud/LEDGER.md")
        self.git("commit", "-q", "-m", "init")
        self.git("push", "-q", "origin", "main")
        init = self.git("rev-parse", "HEAD")
        self.git("commit", "-q", "--allow-empty", "-m", "second")
        head = self.git("rev-parse", "HEAD")
        self.put(led, "new\n")
        now = dt.datetime.now()
        if now.minute == 59:                                    # do not straddle the hour the loop compares with
            time.sleep(61 - now.second)
        hour = dt.datetime.now().strftime("%H")
        other = "%02d" % ((int(hour) + 2) % 24)
        sent = lambda: subprocess.run(["git", "ls-remote", remote, "refs/heads/main"], capture_output=True, text=True).stdout.split()[:1]
        self.loop(1, DAILYPUSH="1", PUSH_HOUR=other)
        self.assertEqual(sent(), [init])                        # outside the hour
        _, _, alerts = self.loop(2, DAILYPUSH="1", PUSH_HOUR=hour)
        self.assertEqual((sent(), alerts), ([head], ""))
        self.assertEqual(self.git("rev-parse", "HEAD"), head)   # no commit made, nothing staged, the ledger still changed
        self.assertEqual(self.git("diff", "--cached", "--name-only"), "")
        self.assertEqual(self.git("diff", "--name-only"), "results/cloud/LEDGER.md")
        self.git("commit", "-q", "--allow-empty", "-m", "later")
        self.loop(1, DAILYPUSH="1", PUSH_HOUR=hour)
        self.assertEqual(sent(), [head])                        # once a day
        os.remove(self.root + "/.git/main_sync.stamp")
        # a PR merged on origin meanwhile: taken in, no merge commit, the changed ledger untouched
        other = self.t + "/pr"
        subprocess.run(["git", "clone", "-q", remote, other], check=True)
        self.put(other + "/tool.py", "tool\n")
        for a in (["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "PR"], ["push", "-q"]):
            subprocess.run(["git", "-C", other, *a], check=True, capture_output=True)
        out, _, alerts = self.loop(1, DAILYPUSH="1", PUSH_HOUR=hour)
        self.assertEqual((self.git("log", "--format=%s"), alerts), ("later\nPR\nsecond\ninit", ""))
        self.assertIn("MAIN_SYNC rebased", out)
        self.assertEqual((sent(), self.get(led)), ([self.git("rev-parse", "HEAD")], "new\n"))
        # someone is editing a file the next PR changes: pushed state is fine, the checkout stays, one alert
        self.put(self.root + "/tool.py", "editing\n")
        self.put(other + "/tool.py", "tool 2\n")
        for a in (["pull", "-q", "--ff-only"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "PR 2"], ["push", "-q"]):
            subprocess.run(["git", "-C", other, *a], check=True, capture_output=True)
        os.remove(self.root + "/.git/main_sync.stamp")
        _, _, alerts = self.loop(2, DAILYPUSH="1", PUSH_HOUR=hour)
        self.assertEqual((alerts.count("could not follow"), self.get(self.root + "/tool.py")), (1, "editing\n"))
        os.remove(self.root + "/.git/main_sync.stamp")
        shutil.rmtree(remote)
        _, _, alerts = self.loop(2, DAILYPUSH="1", PUSH_HOUR=hour)
        self.assertEqual(alerts.count("daily push failed"), 1)  # and a failed push is retried: no stamp, one alert
        self.assertFalse(os.path.exists(self.root + "/.git/main_sync.stamp"))


if __name__ == "__main__":
    unittest.main()
