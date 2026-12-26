#!/usr/bin/env python3
"""Launch-inputs check (ROOTCAUSE C10: numbers assumed, not measured). F1 found two in one day: a context limit taken
from a different workload, and a cost table on assumed cache reuse that the prereg said to re-project and nobody did.

One JSON file per stream lists every number its launch depends on, with where each came from. This reads that file,
prints each failure, exits 1 if any, and changes nothing. Paths in the file are relative to the project root.

{
  "stream": "f1-stage0", "workload": "<the workload this stream runs>", "cap_gpu_h": 46,
  "partition": "<queue the stream runs on, e.g. an interactive or batch partition>",
  "required": ["context_limit", "cache_reuse", ...],             every name here must be in inputs, and so must
                                                                billing_rate (charged GPU-h per wall hour) and
                                                                chunk_hours (job length), both for that partition
  "inputs": {
    "<name>": {"kind": "measured",  "value": 0.655 | "low": .., "high": .., "job": "25615568", "log": "<path>",
               "workload": "<where it was measured>", "carries_over": "<why, if that workload is not this one>"},
    "<name>": {"kind": "simulated", "value"|"low"/"high", "script": "<path>", "output": "<path>", "workload": "..."},
    "<name>": {"kind": "published", "value": 1.0, "source": "<URL or saved copy>", "retrieved": "YYYY-MM-DD",
               "copy": "<path of the saved page or command output, e.g. scontrol show partition>"},
    "<name>": {"kind": "assumed",   "low": .., "high": .., "expensive": "low"|"high", "ruling": "<session>@<N> <item>"}
  },
  "limits": {"queue": "<the stream's .queue file>", "unit": "<unit id in it>", "gpu_h_share": 20,
             "used": {"chunks": 1, "seconds": 3600, "source": "<state file or log the counts come from>"}},
  "draws": [{"file": "<item file the stream reads>", "id_field": "task_id", "other_source": "<optional>",
             "code_field": "<optional: field of code the stream scores>", "code_ruling": "<session@N item, optional>"}],
                                                                [] if it draws no tasks; required either way
  "projection": {"script": "<path>", "output": "<path>", "high_gpu_h": 61, "inputs_stamp": "<stamp>",
                 "evaluated_at": {"<assumed name>": <value used>, ...}}
}
Rules:
  measured   job id and log file present; workload must equal the stream's unless carries_over says why
  simulated  script and saved output present; workload must equal the stream's
  published  a number the provider states (e.g. a partition's billing weight): source, retrieval date and a saved
             copy on disk, so it can be re-read when the provider changes it
  assumed    low <= high, which end is expensive, and a ruling cited as session@version item
  any range  low < high, whatever its kind, must name its expensive end, and the projection must record that it
             used that end (evaluated_at); billing inputs included, since the job limits are computed from them
  projection script and output present; high_gpu_h finite and above 0; high_gpu_h appears in the output; inputs_stamp equals stamp() of today's inputs
             (an input changed after the projection ran means it is stale); every assumed input evaluated at its
             expensive end; high_gpu_h <= cap_gpu_h
  limits     the projection's expensive end must fit under the smallest of (a) (chunk cap - chunks used) x chunk_hours
             x billing_rate, (b) (seconds cap - seconds used) / 3600 x billing_rate, (c) gpu_h_share; the caps are
             fields 4 and 5 of the unit's line in the queue file; billing inputs are read at their expensive end
  draws      every listed item file is read and its task ids passed to sealed_check.py (pool file is the record of
             what is sealed for Paper C): a sealed id, an id not in the pool without other_source, or an unreadable
             file fails. With code_field, that code is compared with the sealed-code hashes (code_match.py): any
             match fails unless code_ruling cites a ruling as session@N item. Only counts are printed.
A projection script reads its rates with rates(spec) (assumed inputs at the expensive end, others at value, or the
end of their range named by `end`) and records stamp(spec), so the projection and this file cannot disagree.
Usage: launch_inputs.py STREAM.json [--root DIR]
"""
import argparse, hashlib, json, math, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
KINDS = ("measured", "simulated", "published", "assumed")
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
RULING = re.compile(r"^[\w-]+@\d+ \S+")
ALWAYS = ("billing_rate", "chunk_hours")            # every cost depends on them; they were a silent assumption in F1


def stamp(spec):
    """Hash of the inputs block (canonical JSON). Any change to any input changes it."""
    return hashlib.sha256(json.dumps(spec.get("inputs", {}), sort_keys=True).encode()).hexdigest()[:16]


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _ranged(e):
    """A true range (low < high): its expensive end must be named and used, whatever its kind."""
    r = _range(e)
    return r is not None and r[0] < r[1]


def _range(e):
    if _num(e.get("value")):
        return e["value"], e["value"]
    if _num(e.get("low")) and _num(e.get("high")):
        return e["low"], e["high"]
    return None


def rates(spec, end="high"):
    """name -> number for a projection. An input that names its expensive end (every assumed one must) is read at that
    end; other ranges at `end`; single values as they are."""
    out = {}
    for n, e in spec.get("inputs", {}).items():
        if not isinstance(e, dict):
            continue
        r = _range(e)
        if r is not None:
            out[n] = r[1] if e.get("expensive", end) == "high" else r[0]
    return out


def _item_ids(path, field):
    """Task ids from a .json/.jsonl/.csv item file (optionally .gz); only `field` is kept."""
    import csv, gzip, io
    op = (lambda: io.TextIOWrapper(gzip.open(path), encoding="utf-8")) if path.endswith(".gz") else \
         (lambda: open(path, encoding="utf-8", newline=""))
    base = path[:-3] if path.endswith(".gz") else path
    with op() as f:
        if base.endswith(".jsonl"):
            rows = (json.loads(l) for l in f if l.strip())
            return [r[field] for r in rows]
        if base.endswith(".csv"):
            return [r[field] for r in csv.DictReader(f)]
        d = json.load(f)
    if isinstance(d, dict):
        d = next((d[k] for k in ("items", "tasks", "rows") if isinstance(d.get(k), list)), None)
    if not isinstance(d, list):
        raise ValueError("no list of items (top level, or under items/tasks/rows)")
    return [r[field] if isinstance(r, dict) else r for r in d]


def _draws(spec, root):
    import sealed_check as SC
    draws = spec.get("draws")
    if draws is None:
        return ["missing draws: list each item file the stream reads ([] if it draws no tasks)"]
    if not isinstance(draws, list):
        return ["draws must be a list"]
    fails = []
    pool = os.path.join(root, os.path.relpath(SC.POOL, SC.ROOT))
    alloc = os.path.join(root, os.path.relpath(SC.ALLOC, SC.ROOT))
    for i, d in enumerate(draws):
        if not isinstance(d, dict) or not d.get("file") or not d.get("id_field"):
            fails.append(f"draws[{i}]: needs file and id_field"); continue
        path = os.path.join(root, d["file"])
        try:
            ids = _item_ids(path, d["id_field"])
        except (OSError, ValueError, KeyError) as e:
            fails.append(f"draws[{i}] {d['file']}: cannot read ids ({type(e).__name__})"); continue
        ok, lines = SC.check(ids, d.get("other_source"), pool=pool, alloc=alloc)
        if not ok:
            fails.append(f"draws[{i}] {d['file']}: " + "; ".join(l for l in lines if l))
        if d.get("code_field"):
            fails += _code_draw(i, d, path, root)
    return fails


def _code_draw(i, d, path, root):
    import code_match as CM
    try:
        codes = CM.read_codes(path, d["code_field"])
    except (OSError, ValueError, KeyError) as e:
        return [f"draws[{i}] {d['file']}: cannot read code ({type(e).__name__})"]
    ok, lines = CM.check_codes(codes, os.path.join(root, os.path.relpath(CM.HASHES, CM.ROOT)))
    if ok:
        return []
    matched = any(l.startswith("FAIL ") and "same code" in l for l in lines)
    if matched and RULING.match(str(d.get("code_ruling") or "")):
        return []
    return [f"draws[{i}] {d['file']}: " + "; ".join(lines)]


def check(spec, root=ROOT):
    fails = _draws(spec, root)
    exists = lambda p: isinstance(p, str) and p and os.path.isfile(os.path.join(root, p))
    for k in ("stream", "workload", "partition"):
        if not spec.get(k):
            fails.append(f"missing {k}")
    cap = spec.get("cap_gpu_h")
    if not _num(cap):
        fails.append("missing cap_gpu_h")
    inputs = spec.get("inputs") or {}
    if not isinstance(inputs, dict):
        return fails + ["inputs must be an object of name -> entry"]
    for n in [n for n, e in inputs.items() if not isinstance(e, dict)]:
        fails.append(f"input {n}: must be an object with a kind and a value or range, not {type(inputs[n]).__name__}")
    inputs = {n: e for n, e in inputs.items() if isinstance(e, dict)}
    for n in dict.fromkeys([*(spec.get("required") or []), *ALWAYS]):
        if n not in inputs:
            fails.append(f"input {n}: required but missing" + (" (needed by every cost projection, for the "
                         f"partition used)" if n in ALWAYS else ""))
        elif n in ALWAYS and inputs[n].get("partition") != spec.get("partition"):
            fails.append(f"input {n}: given for partition {inputs[n].get('partition')!r}, not this stream's")
    if not spec.get("required"):
        fails.append("required list is empty")
    for n, e in inputs.items():
        kind = e.get("kind")
        if kind not in KINDS:
            fails.append(f"input {n}: kind must be one of {', '.join(KINDS)}"); continue
        r = _range(e)
        if r is None:
            fails.append(f"input {n}: needs a finite value or a finite low/high range")
        elif r[0] > r[1]:
            fails.append(f"input {n}: low is above high")
        elif r[0] < r[1] and kind != "assumed" and e.get("expensive") not in ("low", "high"):
            fails.append(f"input {n}: a {kind} range must say which end is expensive")
        if kind == "measured":
            if not str(e.get("job", "")).strip():
                fails.append(f"input {n}: measured but no job id")
            if not exists(e.get("log")):
                fails.append(f"input {n}: log file missing ({e.get('log') or 'none given'})")
            if e.get("workload") != spec.get("workload") and not str(e.get("carries_over", "")).strip():
                fails.append(f"input {n}: measured on workload {e.get('workload')!r}, not this stream's; "
                             f"say why it carries over or measure it here")
        elif kind == "simulated":
            for f in ("script", "output"):
                if not exists(e.get(f)):
                    fails.append(f"input {n}: simulation {f} missing ({e.get(f) or 'none given'})")
            if e.get("workload") != spec.get("workload"):
                fails.append(f"input {n}: simulated on workload {e.get('workload')!r}, not this stream's")
        elif kind == "published":
            if not str(e.get("source", "")).strip():
                fails.append(f"input {n}: published but no source")
            if not DATE.match(str(e.get("retrieved", ""))):
                fails.append(f"input {n}: published but no retrieval date (YYYY-MM-DD)")
            if not exists(e.get("copy")):
                fails.append(f"input {n}: saved copy of the published source missing ({e.get('copy') or 'none given'})")
        else:
            if "value" in e:
                fails.append(f"input {n}: assumed inputs take a low-high range, not a single value")
            if e.get("expensive") not in ("low", "high"):
                fails.append(f"input {n}: assumed but which end is expensive is not given")
            if not RULING.match(str(e.get("ruling", ""))):
                fails.append(f"input {n}: assumed with no ruling accepting it (cite session@version item)")
    p = spec.get("projection")
    if not isinstance(p, dict):
        fails.append("no cost projection on file"); return fails
    for f in ("script", "output"):
        if not exists(p.get(f)):
            fails.append(f"projection {f} missing ({p.get(f) or 'none given'})")
    hi = p.get("high_gpu_h")
    if not _num(hi) or hi <= 0:
        fails.append("projection high_gpu_h must be a finite number above 0")
        hi = None
    else:
        if exists(p.get("output")):
            txt = open(os.path.join(root, p["output"]), encoding="utf-8", errors="replace").read()
            if not re.search(rf"(?<![\d.]){re.escape(f'{hi:g}')}(?![\d])", txt):
                fails.append(f"projection high_gpu_h {hi:g} does not appear in its saved output")
        if _num(cap) and hi > cap:
            fails.append(f"projection expensive end {hi:g} GPU-h is over the cap of {cap:g}")
    if hi is not None:
        fails += _limits(dict(spec, inputs=inputs), hi, root)
    if p.get("inputs_stamp") != stamp(spec):
        fails.append("projection is stale: inputs changed since it ran (or it never recorded stamp())")
    ev = p.get("evaluated_at") or {}
    for n, e in inputs.items():
        if not (e.get("kind") == "assumed" or _ranged(e)) or _range(e) is None or e.get("expensive") not in ("low", "high"):
            continue
        want = _range(e)[1 if e["expensive"] == "high" else 0]
        what = "assumed input" if e.get("kind") == "assumed" else f"{e.get('kind')} range"
        if n not in ev:
            fails.append(f"projection does not say what value it used for {what} {n}")
        elif ev[n] != want:
            fails.append(f"projection used {ev[n]} for {what} {n}; its expensive end is {want}")
    return fails


def _queue_caps(path, unit):
    for ln in open(path, encoding="utf-8"):
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        f = ln.rstrip("\n").split("\t")
        if f[0] == unit:
            if len(f) != 7 or not (f[3].isdigit() and f[4].isdigit()):
                raise ValueError(f"queue line for {unit} is not 7 TAB fields with integer caps")
            return int(f[3]), int(f[4])
    raise LookupError(unit)


def _limits(spec, hi, root):
    lim = spec.get("limits")
    if not isinstance(lim, dict):
        return ["no job limits on file (limits: queue, unit, used, gpu_h_share)"]
    fails = []
    q, unit, used, share = lim.get("queue"), lim.get("unit"), lim.get("used") or {}, lim.get("gpu_h_share")
    if not (isinstance(q, str) and os.path.isfile(os.path.join(root, q))):
        return fails + [f"limits: queue file missing ({q or 'none given'})"]
    try:
        cap_n, cap_s = _queue_caps(os.path.join(root, q), unit)
    except LookupError:
        return fails + [f"limits: unit {unit!r} not in {q}"]
    except ValueError as e:
        return fails + [f"limits: {e}"]
    if not (isinstance(used.get("chunks"), int) and isinstance(used.get("seconds"), int)
            and used["chunks"] >= 0 and used["seconds"] >= 0):
        fails.append("limits: used chunks and seconds must be given as whole numbers")
    if not str(used.get("source", "")).strip():
        fails.append("limits: used counts cite no source")
    if not _num(share) or share <= 0:
        fails.append("limits: gpu_h_share must be a positive number")
    r = rates(spec)
    if fails or "billing_rate" not in r or "chunk_hours" not in r:
        return fails
    room = {"chunk cap": (cap_n - used["chunks"]) * r["chunk_hours"] * r["billing_rate"],
            "seconds cap": (cap_s - used["seconds"]) / 3600 * r["billing_rate"],
            "GPU-h share": share}
    name, lo = min(room.items(), key=lambda kv: kv[1])
    if hi > lo + 1e-9:
        fails.append(f"projection expensive end {hi:g} GPU-h is over the {name} for unit {unit} ({lo:.4g} GPU-h left)")
    return fails


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("spec"); ap.add_argument("--root", default=ROOT)
    a = ap.parse_args(argv)
    try:
        spec = json.load(open(a.spec, encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"FAIL cannot read {a.spec}: {type(e).__name__}"); return 1
    fails = check(spec, a.root)
    for f in fails:
        print(f"FAIL {f}")
    print(f"{spec.get('stream', '?')}: {'not ready' if fails else 'ready'} ({len(fails)} failure(s))")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
