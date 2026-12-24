#!/usr/bin/env python3
"""Disk hygiene: classify large items, free space by policy, log every action to docs/DISK_LOG.md.

Classes:
  ACTIVE       used by a pending/held job spec, a pinned file, or a model a current line uses (kept)
  DONE         confirmed finished in docs/DISK_POLICY.json (moved to the archive tier, or deleted if reproducible)
  REGENERABLE  tool caches that re-fetch themselves (deleted)
  UNKNOWN      everything else (left alone and reported)
Items under results/, data/ and the model cache are never DONE or REGENERABLE by inference: they need an entry in
docs/DISK_POLICY.json (a folder, a model, or single files), which the main session confirms. --apply acts on a
policy entry only when it carries "approved" (who said yes, and when): permanent deletion needs Soumil's own yes.
Models are removed with the repo's `hf cache rm`, so their weights in the shared blob store go too; a failure stops. papers/, data/paper_c/private/ and .venv are never touched.

  disk_hygiene.py                    classified list, no changes
  disk_hygiene.py --apply [--archive DIR]   act on approved policy entries and log it
  disk_hygiene.py --apply --caches          also clear tool caches (uv, pip, Homebrew, Playwright)
  disk_hygiene.py --check            exit 1 and notify when free space is below the floor
"""
import argparse, datetime, json, os, re, shutil, subprocess, sys

HOME = os.path.expanduser("~")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # collusion-neurons/
POLICY = os.path.join(ROOT, "docs", "DISK_POLICY.json")
LOG = os.path.join(ROOT, "docs", "DISK_LOG.md")
HUB = os.path.join(HOME, ".cache", "huggingface", "hub")
FLOOR_GB = 40
MIN_BYTES = 500 * 2**20
NEVER = ("papers", "data/paper_c/private", ".venv")
PROTECTED_MODELS = ("Qwen--Qwen3-4B", "Qwen--Qwen3-8B", "Llama-3.1-8B", "OLMo")   # lines in progress
CACHES = [os.path.join(HOME, p) for p in (".cache/uv", ".cache/pip", "Library/Caches/pip",
                                          "Library/Caches/Homebrew", "Library/Caches/ms-playwright")]


def du(path):
    tot = 0
    for dp, _, fs in os.walk(path):
        for f in fs:
            try:
                tot += os.lstat(os.path.join(dp, f)).st_size
            except OSError:
                pass
    return tot


def reclaimable(path):
    """Bytes deleting `path` actually frees: files whose every hard link lies inside it, counted by allocated blocks.
    (APFS clones can't be seen from userspace, so a cloned file still counts; the log records free space before and after.)"""
    inodes = {}
    for dp, _, fs in os.walk(path):
        for f in fs:
            try:
                st = os.lstat(os.path.join(dp, f))
            except OSError:
                continue
            seen = inodes.setdefault((st.st_dev, st.st_ino), [0, st.st_nlink, st.st_blocks * 512])
            seen[0] += 1
    return sum(b for n, nlink, b in inodes.values() if n >= nlink)


def model_reclaimable(d, others):
    """Blob bytes only this model links to (blobs shared with another model stay)."""
    mine = {os.path.realpath(os.path.join(dp, f)) for dp, _, fs in os.walk(d) for f in fs}
    return sum(os.stat(r).st_blocks * 512 for r in mine - others if os.path.exists(r))


def model_size(d):
    """Bytes a model uses, following snapshot links into its own or the shared blob store."""
    seen, tot = set(), 0
    for dp, _, fs in os.walk(d):
        for f in fs:
            p = os.path.join(dp, f)
            r = os.path.realpath(p)
            if r in seen:
                continue
            seen.add(r)
            try:
                tot += os.stat(r).st_size
            except OSError:
                pass
    return tot


def short(p):
    if p.startswith(ROOT + "/"):
        return p[len(ROOT) + 1:]
    return p.replace(HOME, "~", 1)


def references():
    """Text the repo uses to pin or schedule things: pending/held job specs and the pinned set."""
    chunks = []
    for sub in ("queue/pending", "queue/held"):
        q = os.path.join(ROOT, sub)
        for dp, _, fs in os.walk(q):
            for f in fs:
                try:
                    chunks.append(open(os.path.join(dp, f), errors="ignore").read())
                except OSError:
                    pass
    try:
        chunks.append(open(os.path.join(ROOT, "docs", "PINNED_SET.txt")).read())
    except OSError:
        pass
    return "\n".join(chunks)


def candidates():
    items = []
    for c in CACHES:
        if os.path.isdir(c):
            items.append(("cache", c, du(c)))
    if os.path.isdir(HUB):
        for d in sorted(os.listdir(HUB)):
            if d.startswith(("models--", "datasets--")):
                items.append(("model", os.path.join(HUB, d), model_size(os.path.join(HUB, d))))
    for top in ("results", "data"):
        base = os.path.join(ROOT, top)
        for d in sorted(os.listdir(base)) if os.path.isdir(base) else []:
            p = os.path.join(base, d)
            if os.path.isdir(p) and not any(short(p) == n or short(p).startswith(n + "/") for n in NEVER):
                items.append(("repo", p, du(p)))
    links = {}
    for kind, p, _ in items:
        if kind == "model":
            links[p] = {os.path.realpath(os.path.join(dp, f)) for dp, _, fs in os.walk(p) for f in fs}
    out = []
    for kind, p, size in items:
        if size < MIN_BYTES:
            continue
        if kind == "model":
            others = set().union(*(v for k, v in links.items() if k != p)) if len(links) > 1 else set()
            free = model_reclaimable(p, others)
        else:
            free = reclaimable(p)
        out.append((kind, p, size, free))
    return out


def classify(kind, path, refs, policy):
    s = short(path)
    if any(s == n or s.startswith(n + "/") for n in NEVER):
        return "NEVER", "protected path"
    if s in policy:
        e = policy[s]
        return e["class"], e.get("reason", "confirmed in DISK_POLICY.json")
    if kind == "cache":
        return "REGENERABLE", "tool cache, re-fetched on demand"
    if kind == "model":
        name = os.path.basename(path)
        if any(m in name for m in PROTECTED_MODELS):
            return "ACTIVE", "model of a line in progress"
        repo = name.split("--", 1)[1].replace("--", "/")
        if repo in refs:
            return "ACTIVE", "named in a pending or held job"
        return "UNKNOWN", "re-downloadable; needs main to confirm no line uses it"
    if re.search(re.escape(s) + r"(/|\b)", refs):
        return "ACTIVE", "named in a pending/held job or the pinned set"
    return "UNKNOWN", "needs main to confirm it is done"


def act_on(p, act, dest, free, size, cls, why, entry=None):
    """Delete or move one item and return its log row, with the measured change in free space."""
    entry = entry or {}
    before = free_bytes()
    if act == "moved":   # copy, check the copy's sha256 (and any committed hash), only then remove the original
        if os.path.isdir(p):
            raise SystemExit(f"archive moves are per file: {short(p)} is a folder")
        rel = short(p)
        dst = os.path.join(DISK_ARCHIVE_DIR[0], "archive", datetime.date.today().strftime("%Y-%m"), rel.lstrip("/~"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        want = entry.get("sha256") or committed_hash(p)
        h = sha256(p)
        if want and h != want:
            raise SystemExit(f"{rel} does not match its recorded sha256; nothing moved")
        shutil.copy2(p, dst)
        if sha256(dst) != h:
            os.remove(dst); raise SystemExit(f"copy of {rel} failed its sha256 check; original kept")
        man = os.path.join(DISK_ARCHIVE_DIR[0], "archive", "MANIFEST.tsv")
        if not os.path.exists(man):
            open(man, "w").write(MANIFEST_HEAD)
        with open(man, "a") as m:
            m.write("\t".join([rel, h, str(size), datetime.date.today().isoformat(), why]) + "\n")
        os.remove(p)
        dest = os.path.relpath(dst, DISK_ARCHIVE_DIR[0]) + f" (sha256 {h})"
    elif entry.get("hf"):
        hf = os.path.join(ROOT, ".venv", "bin", "hf")
        subprocess.run([hf, "cache", "rm", "--yes", entry["hf"]], check=True)
    elif os.path.isdir(p):
        shutil.rmtree(p)
    else:
        os.remove(p)
    gained = max(0, free_bytes() - before)
    return [datetime.date.today().isoformat(), short(p), f"{gb(free)} of {gb(size)}", cls,
            f"{act} (df +{gb(gained)})", why, dest]


DISK_ARCHIVE_DIR = [None]
DRIVE_BUDGET_GB = {"models": 80, "activations": 80, "delta-mirror": 40, "transcripts": 20, "archive": 60}  # docs/STORAGE.md
RETAIN_DAYS = 183
MANIFEST_HEAD = "path\tsha256\tsize\tdate\treason\n"


def drive_report(drive):
    """Per-folder use against its budget, plus archive items past the 6-month retention (reported, never deleted here)."""
    lines, over = [], []
    for folder, budget in DRIVE_BUDGET_GB.items():
        p = os.path.join(drive, folder)
        os.makedirs(p, exist_ok=True)
        man = os.path.join(p, "MANIFEST.tsv")
        if not os.path.exists(man):
            open(man, "w").write(MANIFEST_HEAD)
        used = du(p)
        flag = "OVER" if used > budget * 2**30 else "ok"
        if flag == "OVER":
            over.append(folder)
        lines.append(f"{folder:<14}{gb(used):>10} of {budget} GB  {flag}")
    cutoff = datetime.date.today() - datetime.timedelta(days=RETAIN_DAYS)
    man = os.path.join(drive, "archive", "MANIFEST.tsv")
    for row in open(man).read().splitlines()[1:]:
        f = row.split("\t")
        if len(f) >= 4 and f[3] < cutoff.isoformat():
            lines.append(f"retention: {f[0]} archived {f[3]} is past 6 months; may be deleted if its result is registered")
    return lines, over


def committed_hash(p):
    """sha256 recorded for p in a sibling *_arrays.json (name -> hash, or name -> {sha256: ...}), if any."""
    d = os.path.dirname(p)
    for f in os.listdir(d):
        if f.endswith("_arrays.json"):
            try:
                v = json.load(open(os.path.join(d, f))).get(os.path.basename(p))
            except (OSError, ValueError, AttributeError):
                continue
            if isinstance(v, dict):
                v = v.get("sha256")
            if isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v):
                return v
    return None


def sha256(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gb(b):
    return f"{b / 2**30:.1f} GB"


def log(rows):
    new = not os.path.exists(LOG)
    with open(LOG, "a") as f:
        if new:
            f.write("# Disk log\n\nEvery deletion or move made by `scripts/disk_hygiene.py`.\n\n"
                    "| date | path | size | class | action | reason | went to |\n|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write("| " + " | ".join(r) + " |\n")


def free_bytes():
    return shutil.disk_usage(HOME).free


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true"); ap.add_argument("--check", action="store_true")
    ap.add_argument("--drive", action="store_true", help="report archive-drive folder budgets and retention")
    ap.add_argument("--caches", action="store_true", help="also clear tool caches (needs its own yes)")
    ap.add_argument("--archive", default=os.environ.get("DISK_ARCHIVE", "/Volumes/Research Archive"))
    a = ap.parse_args(argv)
    DISK_ARCHIVE_DIR[0] = a.archive
    if a.drive:
        if not (a.archive and os.path.ismount(a.archive)):
            print("archive drive not mounted", file=sys.stderr); return 1
        lines, over = drive_report(a.archive)
        print(*lines, sep="\n")
        return 1 if over else 0
    if a.check:
        f = free_bytes()
        if f < FLOOR_GB * 2**30:
            msg = f"Disk free {gb(f)} is under the {FLOOR_GB} GB floor; run disk_hygiene.py"
            print(msg, file=sys.stderr)
            subprocess.run(["osascript", "-e", f'display notification "{msg}" with title "Disk hygiene"'],
                           capture_output=True)
            return 1
        print(f"free {gb(f)} (floor {FLOOR_GB} GB)"); return 0
    policy = json.load(open(POLICY)) if os.path.exists(POLICY) else {}
    refs = references()
    rows, done = [], []
    for kind, p, size, free in sorted(candidates(), key=lambda i: -i[3]):
        cls, why = classify(kind, p, refs, policy)
        rows.append((cls, gb(free), gb(size), short(p), why))
        if not a.apply:
            continue
        if kind == "cache" and cls == "REGENERABLE" and a.caches:
            done.append(act_on(p, "deleted", "-", free, size, cls, why))
    if a.apply:
        for path, e in policy.items():
            if e.get("class") != "DONE" or not e.get("approved"):
                continue
            full = os.path.expanduser(path) if path.startswith("~") else os.path.join(ROOT, path)
            mounted = bool(a.archive) and os.path.ismount(a.archive)
            if e.get("archive_only") and not mounted:
                print(f"refused: {path} is archive-only and the archive drive is not mounted", file=sys.stderr)
                continue
            if not os.path.exists(full):
                continue
            size = model_size(full) if e.get("hf") else du(full) if os.path.isdir(full) else os.path.getsize(full)
            src = e.get("source", "-") + (f", sha256 {e['sha256']}" if e.get("sha256") else "")
            if not path.startswith("~") and classify("repo", full, refs, {})[0] in ("NEVER", "ACTIVE"):
                print(f"refused: {path} is protected or still named by a job or the pinned set", file=sys.stderr)
                continue
            if mounted and not e.get("hf"):
                done.append(act_on(full, "moved", "archive drive", size, size, "DONE", e.get("reason", ""), e))
            elif e.get("reproducible") and not e.get("archive_only"):
                done.append(act_on(full, "deleted", src, size, size, "DONE", e.get("reason", ""), e))
    print(f"{'class':<12}{'frees':>9}{'apparent':>10}  path")
    for r in rows:
        print(f"{r[0]:<12}{r[1]:>9}{r[2]:>10}  {r[3]}  ({r[4]})")
    print(f"free {gb(free_bytes())}, floor {FLOOR_GB} GB")
    if done:
        log(done)
        print(f"{len(done)} actions logged to docs/DISK_LOG.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
