#!/usr/bin/env python3
"""Delta drain detection for scripts/delta_drain_mac.sh (INEFFICIENCIES E8). Reads `sinfo -h -o '%P|%t|%D'` text; no ssh.

  delta_drain.py partitions                      comma list of every PARTITION= in cloud/delta/streams_*/*.env
  delta_drain.py update --sinfo F --state S      write S (JSON, atomic); print one line per change of a partition's flag:
                                                 DRAIN <partition> X Y   /   CLEAR <partition> X Y

A partition is flagged when draining nodes X are >= --pct percent of its nodes Y. Draining = state drng, drain, maint,
down or resv, with or without a suffix (drng@, drain*, down~ ...). mix@ / alloc@ / boot are not counted. The previous
flags are read from S, so one episode gives one DRAIN line, also across loop restarts. A used partition that sinfo does
not list keeps its previous entry (no CLEAR on missing data).
"""
import argparse, glob, json, os, re, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ENVS = os.path.join(ROOT, "cloud", "delta", "streams_*", "*.env")
DRAINING = {"drng", "draining", "drain", "drained", "maint", "down", "resv", "reserved"}
NAME = re.compile(r"[A-Za-z0-9_-]+")   # names go into a remote shell command


def partitions(pattern=ENVS):
    out = set()
    for path in glob.glob(pattern):
        with open(path) as f:
            for line in f:
                if line.startswith("PARTITION="):
                    p = line.split("=", 1)[1].strip()
                    if NAME.fullmatch(p):
                        out.add(p)
    return sorted(out)


def parse(text):
    """{partition: {state: nodes}}; other lines (markers, warnings) are ignored. '*' marks the default partition."""
    out = {}
    for line in text.splitlines():
        f = line.strip().split("|")
        if len(f) != 3 or not f[2].isdigit():
            continue
        part, state = f[0].rstrip("*"), f[1]
        states = out.setdefault(part, {})
        states[state] = states.get(state, 0) + int(f[2])
    return out


def draining(state):
    m = re.match(r"[a-z]+", state.lower())
    return bool(m) and m.group(0) in DRAINING


def update(seen, used, old, pct):
    """-> (new per-partition dict, [(kind, partition, X, Y)])"""
    new, changes = {}, []
    for p in used:
        prev = old.get(p)
        states = seen.get(p)
        total = sum(states.values()) if states else 0
        if total == 0:
            if prev:
                new[p] = dict(prev, stale=True)
            continue
        n = sum(c for s, c in states.items() if draining(s))
        flag = n * 100 >= pct * total
        was = bool(prev and prev.get("flag"))
        if flag != was:
            changes.append(("DRAIN" if flag else "CLEAR", p, n, total))
        new[p] = dict(nodes=total, draining=n, states=states, flag=flag)
    return new, changes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["partitions", "update"])
    ap.add_argument("--envs", default=ENVS)
    ap.add_argument("--sinfo")
    ap.add_argument("--state")
    ap.add_argument("--pct", type=float, default=50)
    a = ap.parse_args()
    used = partitions(a.envs)
    if a.what == "partitions":
        print(",".join(used))
        return
    with open(a.sinfo) as f:
        seen = parse(f.read())
    try:
        with open(a.state) as f:
            old = json.load(f)["partitions"]
    except (OSError, ValueError, KeyError):
        old = {}
    new, changes = update(seen, used, old, a.pct)
    rec = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), threshold_pct=a.pct,
               flag=any(v.get("flag") for v in new.values()), partitions=new)
    os.makedirs(os.path.dirname(os.path.abspath(a.state)), exist_ok=True)
    with open(a.state + ".tmp", "w") as f:
        json.dump(rec, f, indent=2)
        f.write("\n")
    os.replace(a.state + ".tmp", a.state)
    for c in changes:
        print(*c)


if __name__ == "__main__":
    main()
