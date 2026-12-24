#!/usr/bin/env python3
"""Delta compute ledger from sacct (NeurIPS "total compute, failed runs included").

Writes results/cloud/ledger_measured.csv (one row per JobID) and rewrites ONLY the text between the two markers in
results/cloud/LEDGER.md. GPU-h = ElapsedRaw * gres/gpu / 3600; charged = billing/1000 * ElapsedRaw / 3600.
sacct runs with -D, so earlier attempts of a requeued job are summed into its one row.
ssh down (or a timeout): exit 0, nothing printed, nothing changed. --min-interval N: at most one attempt per N seconds.
"""
import argparse, contextlib, csv, fcntl, io, os, subprocess, sys, tempfile, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BEGIN, END = "<!-- ledger_sync:begin -->", "<!-- ledger_sync:end -->"
HEADING = "## Measured compute from sacct"
REMOTE = ("sacct -D -X -n -P -u $USER -S 2026-12-01 "
          "-o JobID,JobName,Partition,Start,End,ElapsedRaw,AllocTRES,State,ExitCode")
# (job-name prefix, study); the first match wins
STUDIES = [
    ("cn-p1-", "P1"), ("cns.p1.", "P1"),
    ("cn-pc-", "Paper C"), ("cns.pc", "Paper C"),
    ("cns.em_", "effect map"), ("cn-effect-map", "effect map"),
    ("cns.s1pilot", "flagship: s1 pilot"), ("cn-s1-pilot", "flagship: s1 pilot"),
    ("cn-refeed", "flagship: other"), ("cns.flag", "flagship: other"), ("cn-flag", "flagship: other"),
    ("cn-b3", "B3 precision"),
    ("mm_", "multimodel own-turn"), ("cn-mm-", "multimodel own-turn"),
    ("mech_", "mechanism stage A"), ("cn-mech", "mechanism stage A"),
    ("cn-smoke", "Delta bring-up"), ("cn-phase0", "Delta bring-up"), ("cn-gpu2-test", "Delta bring-up"),
]
FINAL = ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL",
         "DEADLINE", "REVOKED")
FIELDS = ["job_id", "job_name", "study", "partition", "start", "end", "elapsed_s", "attempts", "gpus", "billing",
          "gpu_h", "charged", "state", "exit_code", "alloc_tres", "final"]


def study(name):
    return next((s for p, s in STUDIES if name.startswith(p)), "unmapped")


def tres(s):
    """(gpus, billing) from an AllocTRES string; typed gres (gres/gpu:a40=1) counts only if there is no total."""
    kv = dict(p.split("=", 1) for p in s.split(",") if "=" in p)
    gpus = int(kv["gres/gpu"]) if "gres/gpu" in kv else sum(int(v) for k, v in kv.items() if k.startswith("gres/gpu:"))
    b = kv.get("billing", "0")
    mult = {"K": 1000, "M": 10**6}.get(b[-1:], 1)
    return gpus, int(float(b.rstrip("KM")) * mult)


def parse(text):
    """sacct -P output -> {job_id: row}; several lines of one JobID (requeues) are summed."""
    rows = {}
    for line in text.splitlines():
        p = line.split("|")
        if len(p) < 9 or not p[0][:1].isdigit():
            continue
        jid, name, (part, start, end, elapsed, alloc, state, code) = p[0], "|".join(p[1:-7]), p[-7:]
        sec = int(elapsed or 0)
        gpus, billing = tres(alloc)
        r = dict(job_id=jid, job_name=name, study=study(name), partition=part, start=start, end=end, elapsed_s=sec,
                 attempts=1, gpus=gpus, billing=billing, gpu_h=sec * gpus / 3600, charged=billing / 1000 * sec / 3600,
                 state=state, exit_code=code, alloc_tres=alloc, final=int(state.split(" ")[0].rstrip("+") in FINAL))
        old = rows.get(jid)
        if old:
            for k in ("elapsed_s", "attempts", "gpu_h", "charged"):
                r[k] += old[k]
            if old["start"] not in ("None", "Unknown", ""):
                r["start"] = old["start"]
            r["gpus"], r["billing"] = r["gpus"] or old["gpus"], r["billing"] or old["billing"]
            r["alloc_tres"] = r["alloc_tres"] or old["alloc_tres"]
        rows[jid] = r
    for r in rows.values():
        r["gpu_h"], r["charged"] = f"{r['gpu_h']:.6f}", f"{r['charged']:.6f}"
    return {k: {f: str(v[f]) for f in FIELDS} for k, v in rows.items()}


def merge(old, new):
    """Upsert by JobID. A final row is kept if sacct later reports less for it (purged records)."""
    out = dict(old)
    for jid, r in new.items():
        o = old.get(jid)
        if o and o["final"] == "1" and int(r["elapsed_s"]) < int(o["elapsed_s"]):
            continue
        out[jid] = r
    if new:  # a pending placeholder that vanished (e.g. an array range) never used compute
        for jid in [j for j, r in out.items() if j not in new and r["final"] != "1" and int(r["elapsed_s"]) == 0]:
            del out[jid]
    for r in out.values():
        r["study"] = study(r["job_name"])  # a changed prefix map applies to old rows too
    return out


def order(rows):
    return sorted(rows.values(), key=lambda r: (int(r["job_id"].split("_")[0].split("+")[0]), r["job_id"]))


def md_table(head, body):
    esc = lambda x: str(x).replace("|", "\\|")
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(esc(c) for c in row) + " |" for row in body])


def render(rows):
    rs = order(rows)
    g = lambda s, k: sum(float(r[k]) for r in s)

    def totals(key, label):
        groups = {}
        for r in rs:
            groups.setdefault(r[key], []).append(r)
        body = [[n, len(s), f"{g(s, 'gpu_h'):.3f}", f"{g(s, 'charged'):.3f}"] for n, s in sorted(groups.items())]
        return md_table([label, "Jobs", "GPU-h", "Charged"], body)

    live = sum(r["final"] != "1" for r in rs)
    body = [[r["job_id"], r["job_name"], r["partition"], r["start"], r["elapsed_s"], r["attempts"], r["gpus"],
             f"{float(r['gpu_h']):.3f}", r["billing"], f"{float(r['charged']):.3f}", f"{r['state']} {r['exit_code']}"] for r in rs]
    body.append(["**total**", "", "", "", "", "", "", f"**{g(rs, 'gpu_h'):.3f}**", "", f"**{g(rs, 'charged'):.3f}**", ""])
    return "\n\n".join([
        HEADING + " (generated by scripts/ledger_sync.py; do not edit between the markers)",
        "All of our Delta jobs since 2026-12-01, failed and cancelled included. GPU-h = ElapsedRaw × allocated GPUs / "
        "3600. Charged = billing/1000 × ElapsedRaw / 3600. Requeued attempts are summed (sacct -D). Machine-readable "
        "copy: results/cloud/ledger_measured.csv. Source: `" + REMOTE + "`.",
        f"**Overall: {len(rs)} jobs, {g(rs, 'gpu_h'):.3f} GPU-h, {g(rs, 'charged'):.3f} charged.** "
        f"Not yet final: {live} (their time so far is included).",
        totals("study", "Study"), totals("partition", "Partition"),
        md_table(["JobID", "Name", "Partition", "Start", "Elapsed s", "Attempts", "GPUs", "GPU-h", "Billing", "Charged",
                  "State"], body)])


def splice(doc, section, begin=BEGIN, end=END, heading=HEADING):
    """Replace the marked block. Without markers, convert the `heading` section (up to the next '## ' or EOF), or append."""
    block = f"{begin}\n{section}\n{end}"
    nb, ne = doc.count(begin), doc.count(end)
    if (nb, ne) == (1, 1) and doc.index(begin) < doc.index(end):
        a, b = doc.index(begin), doc.index(end) + len(end)
        return doc[:a] + block + doc[b:]
    if nb or ne:
        raise ValueError(f"bad markers ({nb} begin, {ne} end); file left unchanged")
    a = 0 if doc.startswith(heading) else doc.find("\n" + heading) + 1
    if a == 0 and not doc.startswith(heading):
        return doc + ("" if not doc or doc.endswith("\n") else "\n") + block + "\n"
    b = doc.find("\n## ", a + len(heading))
    return doc[:a] + block + "\n" + ("" if b < 0 else doc[b:])


def read(path):
    try:
        with open(path, encoding="utf-8", newline="") as f:
            return f.read()
    except FileNotFoundError:
        return ""


def atomic_write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mode = os.stat(path).st_mode & 0o777 if os.path.exists(path) else 0o644
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".ledger.tmp.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def update_marked(path, section, **kw):
    """Splice into the file as it is now; retry if someone else edits it meanwhile."""
    for _ in range(5):
        before = os.stat(path).st_mtime_ns if os.path.exists(path) else None
        doc = read(path)
        new = splice(doc, section, **kw)
        if new == doc:
            return False
        if (os.stat(path).st_mtime_ns if os.path.exists(path) else None) == before:
            atomic_write(path, new)
            return True
    raise RuntimeError(f"{path} keeps changing; not written")


def to_csv(fields, rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fields, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


@contextlib.contextmanager
def locked(root):
    d = os.path.join(root, "results", "cloud")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, ".ledger.lock"), "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield d


def fetch(host, timeout):
    """sacct text, or None if it could not be had."""
    cmd = ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, REMOTE]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (subprocess.TimeoutExpired, OSError):
        return None
    if r.returncode != 0:
        if r.returncode != 255:  # 255 = ssh itself
            print(f"ledger_sync: sacct failed (exit {r.returncode}): {r.stderr.strip()[:300]}", file=sys.stderr)
        return None
    return r.stdout


def sync(root, text):
    """Fold one sacct output into the CSV and LEDGER.md under `root` (call inside locked()). True if anything changed."""
    path = os.path.join(root, "results", "cloud", "ledger_measured.csv")
    old = {r["job_id"]: r for r in csv.DictReader(io.StringIO(read(path)))}
    rows = merge(old, parse(text))
    if not rows:
        return False
    out, changed = to_csv(FIELDS, order(rows)), False
    if out != read(path):
        atomic_write(path, out)
        changed = True
    return update_marked(os.path.join(root, "results", "cloud", "LEDGER.md"), render(rows)) or changed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--min-interval", type=float, default=0, help="seconds between attempts (shared by all callers)")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--host", default="delta")
    ap.add_argument("--timeout", type=float, default=60)
    ap.add_argument("--input", help="read sacct -P output from this file instead of ssh")
    a = ap.parse_args()
    with locked(a.root) as d:
        stamp = os.path.join(d, ".ledger_sync.stamp")
        if a.min_interval and os.path.exists(stamp) and time.time() - os.path.getmtime(stamp) < a.min_interval:
            return
        open(stamp, "w").close()
        text = read(a.input) if a.input else fetch(a.host, a.timeout)
        if text is not None and sync(a.root, text):
            print(f"{time.strftime('%FT%T')} ledger_sync: ledger updated")


if __name__ == "__main__":
    main()
