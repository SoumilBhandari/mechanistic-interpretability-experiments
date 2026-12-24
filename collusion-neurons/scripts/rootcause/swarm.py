#!/usr/bin/env python3
"""Shared swarm state: sessions READ each other's current state instead of applying relayed messages (ROOTCAUSE C12).

Why: today's coordination failures (crossed corrections, "tell me when final" after the commit, work built on a superseded
ruling, a reviewer thinking a verify was pending) share one root: each session's picture of the others is the sum of
unversioned messages it happened to receive. The one coordination step that worked was a FILE + hook (PUSH_PAUSED).

Model: one JSON file per session, written ONLY by its owner (no write conflicts), in the shared notes folder (outside the
repo: no commit noise). Each file has a version that bumps on every write, and items with stable ids:
  {"session": "main", "version": 17, "updated": "...", "items": {
      "f1-chunk2": {"kind": "open|done|decision|waiting|blocked|offer", "text": "...", "updated": "...",
                    "supersedes": "advisor:ruling-12" (optional), "waits_on": "advisor:ruling-14" (optional),
                    "ref": "commit 57895d1 / file path" (optional)}}}
A message then carries a pointer, e.g. "see main@17 f1-chunk2", and the receiver reads the state, never a copy.

  swarm.py set SESSION ITEM KIND TEXT [--supersedes S:I] [--waits-on S:I] [--ref R]   (owner only; atomic; bumps version)
  swarm.py done SESSION ITEM [--ref R]
  swarm.py show [--session S]                 one table of every session's live items (the shared status board)
  swarm.py check                              coordination faults, exit 1 if any:
     S1 waits_on an item that is already done/superseded (a stale wait: act now, or the wait is moot)
     S2 waits_on an item that does not exist (a lost message / never-recorded decision)
     S3 an item superseded by another session's decision but still open (a decision not propagated)
     S4 an open/waiting item untouched for more than --stale-h hours (default 12)
     S5 two sessions hold OPEN items with the same id (duplicated work)
  swarm.py stale "session@N"                  exit 1 if the session is now past version N (a message built on old state)
Files: $SWARM_DIR or --dir (default: the advisor's side-session notes folder, swarm/ under it).
"""
import argparse, datetime, json, os, sys, tempfile

DEFAULT_DIR = os.path.expanduser("~/Library/Application Support/Claude/side-session-notes/"
                                 "local_af145beb-02ec-4890-a696-017d8487ce4e/swarm")
KINDS = ("open", "done", "decision", "waiting", "blocked", "offer", "superseded")
LIVE = ("open", "waiting", "blocked", "offer")


def now():
    return datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(timespec="seconds")


def path(d, s):
    if not s.replace("-", "").replace("_", "").isalnum():
        sys.exit(f"bad session name {s!r}")
    return os.path.join(d, f"{s}.json")


def load(d, s):
    p = path(d, s)
    if not os.path.exists(p):
        return {"session": s, "version": 0, "updated": None, "items": {}}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save(d, st):
    os.makedirs(d, exist_ok=True)
    st["version"] += 1; st["updated"] = now()
    fd, tmp = tempfile.mkstemp(dir=d, prefix=f".{st['session']}.")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path(d, st["session"]))
    return st["version"]


def all_states(d):
    if not os.path.isdir(d):
        return {}
    return {f[:-5]: load(d, f[:-5]) for f in sorted(os.listdir(d)) if f.endswith(".json") and not f.startswith(".")}


def ref_item(states, ref):
    s, _, i = ref.partition(":")
    return states.get(s, {}).get("items", {}).get(i)


def check(states, stale_h=12.0, at=None):
    out = []
    t_now = at or datetime.datetime.now(datetime.timezone.utc)
    superseded = {}
    for s, st in states.items():
        for i, it in st["items"].items():
            if it.get("supersedes") and it["supersedes"] != f"{s}:{i}":   # self-reference = updated in place
                superseded[it["supersedes"]] = f"{s}:{i}"
    for s, st in states.items():
        for i, it in st["items"].items():
            me = f"{s}:{i}"
            w = it.get("waits_on")
            if w and it["kind"] in LIVE:
                tgt = ref_item(states, w)
                if tgt is None:
                    out.append(("S2", me, f"waits on {w}, which no session has recorded (lost or never written)"))
                elif tgt["kind"] in ("done", "superseded") or w in superseded:
                    out.append(("S1", me, f"waits on {w}, which is already {tgt['kind'] if w not in superseded else 'superseded by ' + superseded[w]}"))
            if me in superseded and it["kind"] in LIVE:
                out.append(("S3", me, f"still {it['kind']}, but {superseded[me]} supersedes it"))
            if it["kind"] in ("open", "waiting") and it.get("updated"):
                age = (t_now - datetime.datetime.fromisoformat(it["updated"])).total_seconds() / 3600
                if age > stale_h:
                    out.append(("S4", me, f"{it['kind']} for {age:.0f} h with no update"))
    owners = {}
    for s, st in states.items():
        for i, it in st["items"].items():
            if it["kind"] == "open":
                owners.setdefault(i, []).append(s)
    for i, ss in owners.items():
        if len(ss) > 1:
            out.append(("S5", i, f"open in {len(ss)} sessions: {', '.join(ss)} (duplicated work?)"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.environ.get("SWARM_DIR", DEFAULT_DIR))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("set"); p.add_argument("session"); p.add_argument("item"); p.add_argument("kind", choices=KINDS)
    p.add_argument("text"); p.add_argument("--supersedes"); p.add_argument("--waits-on"); p.add_argument("--ref")
    p = sub.add_parser("done"); p.add_argument("session"); p.add_argument("item"); p.add_argument("--ref")
    p = sub.add_parser("show"); p.add_argument("--session")
    p = sub.add_parser("check"); p.add_argument("--stale-h", type=float, default=12.0)
    p = sub.add_parser("stale"); p.add_argument("pointer")
    a = ap.parse_args(argv)
    if a.cmd in ("set", "done"):
        st = load(a.dir, a.session)
        if a.cmd == "done":
            if a.item not in st["items"]:
                sys.exit(f"{a.session} has no item {a.item}")
            it = st["items"][a.item]; it["kind"] = "done"
        else:
            it = st["items"].setdefault(a.item, {}); it.update(kind=a.kind, text=a.text)
            for k in ("supersedes", "waits_on"):
                v = getattr(a, k)
                if v == f"{a.session}:{a.item}":
                    print(f"note: {a.item} names itself; an item is replaced in place by `set`, no --{k.replace('_', '-')} needed")
                    continue
                if v:
                    if ":" not in v:
                        sys.exit(f"--{k.replace('_', '-')} takes SESSION:ITEM")
                    it[k] = v
        if a.ref:
            it["ref"] = a.ref
        it["updated"] = now()
        print(f"{a.session}@{save(a.dir, st)} {a.item}")
        return 0
    states = all_states(a.dir)
    if a.cmd == "show":
        for s, st in states.items():
            if a.session and s != a.session:
                continue
            print(f"## {s}@{st['version']} (updated {st['updated']})")
            for i, it in sorted(st["items"].items(), key=lambda kv: (kv[1]["kind"] not in LIVE, kv[0])):
                extra = "".join(f" [{k} {it[k]}]" for k in ("waits_on", "supersedes", "ref") if it.get(k))
                print(f"- {it['kind']:10} {i}: {it['text']}{extra}")
        return 0
    if a.cmd == "stale":
        s, _, v = a.pointer.partition("@")
        cur = states.get(s, {}).get("version", 0)
        if not v.isdigit():
            sys.exit("pointer is SESSION@VERSION")
        if cur > int(v):
            print(f"STALE: {s} is at version {cur}; the message was built on {v}. Read `swarm.py show --session {s}` first.")
            return 1
        print(f"current: {s}@{cur}")
        return 0
    res = check(states, a.stale_h)
    for code, who, msg in res:
        print(f"{code} {who}: {msg}")
    print(f"{len(res)} coordination fault(s) across {len(states)} session(s)")
    return 1 if res else 0


if __name__ == "__main__":
    sys.exit(main())
