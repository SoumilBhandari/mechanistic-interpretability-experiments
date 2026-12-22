"""Put the rung-0 robustness control beside every row of a P1 fp32 read (advisor ruling, PINS_P1.md). Post-processing only: it
never writes to its inputs and computes nothing. Same sidecar pattern as scripts/p1_mark_not_read.py.

The control is the A26 sham (results/p1_rung1_sham_{m}_fp32.json, scripts/p1_rung1_check.py --mode sham); the A21 wiring check
(--mode wiring) is reported in the same label. Each comes with a status file holding the script's exit code: 0 pass, 1 ran and
failed. A missing file, another code, a code that disagrees with the JSON, a control run on another CSV, or a control made by
another version of scripts/p1_rung1_check.py than the one beside this script (the read job pins it) is refused.

Writes <out-stem>.control.json (the input JSON unchanged plus one top-level record, "control_A26", with the label of every row:
each entry of every result block in BLOCKS and MORE, or the block itself when it is a single row) and <out-stem>.control.txt
(every non-empty line of the input text prefixed with the label). The read job passes the .superseded files as input, so the
sidecars carry the A23.1 labels too.

--check-only validates the control files and writes nothing; the read job runs it before the analyzer, so that a missing
control cannot use up the one read.

Usage: .venv/bin/python scripts/p1_mark_control.py --csv FP32.csv --sham S.json --sham-status S.status
           --wiring W.json --wiring-status W.status (--check-only | --json IN.json --text IN.txt --out-stem STEM)
"""
import argparse, hashlib, json, os, sys

NAME = "rung-0 robustness control"
BLOCKS = ("hypotheses", "family_C", "family_D")                                   # required rows
MORE = ("descriptive", "interactions", "anchors", "saturation", "sdt", "title_rule", "D_dir", "Q1_prime",
        "kill_rule_triggered", "paired_8b_minus_4b")                              # labelled too if present
RUNG1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "p1_rung1_check.py")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_control(path, status_path, csv_sha, mode):
    for p in (path, status_path):
        if not os.path.exists(p):
            sys.exit(f"refusing: {p} does not exist")
    with open(status_path) as fh:
        status = fh.read().strip()
    if status not in ("0", "1"):
        sys.exit(f"refusing: {status_path} holds {status!r}, not 0 (pass) or 1 (ran and failed)")
    with open(path) as fh:
        d = json.load(fh)
    if (d.get("mode") == "sham") != (mode == "sham"):
        sys.exit(f"refusing: {path} is not a {mode} result")
    if d.get("pass") is not (status == "0"):
        sys.exit(f"refusing: {path} says pass={d.get('pass')} but {status_path} holds {status}")
    if d.get("synthetic") is not False or d.get("sha256", {}).get("input_csv") != csv_sha:
        sys.exit(f"refusing: {path} was not run on the CSV this read uses")
    if d["sha256"].get("script") != sha256(RUNG1):
        sys.exit(f"refusing: {path} was not made by the pinned scripts/p1_rung1_check.py")
    return d


def row_keys(data):
    """Every labelled row: block/entry for a block of rows (a dict of dicts), else the block itself."""
    out = []
    for b in BLOCKS + MORE:
        if b not in data:
            continue
        v = data[b]
        if isinstance(v, dict) and v and all(isinstance(x, dict) for x in v.values()):
            out += [f"{b}/{n}" for n in v]
        else:
            out.append(b)
    return out


def sham_failures(d):
    bars, out = d["bars"], []
    for name, a in d["analyzers"].items():
        p, n = a["planted"], a["null"]
        if p["mean_abs_error"] > p["mean_abs_error_max"]:
            out.append(f"{name} planted mean |error| {p['mean_abs_error']:.3f} > {p['mean_abs_error_max']:.3f}")
        for variant, row in (("planted", p), ("null", n)):
            if row["n_covered"] < bars["min_covered"]:
                out.append(f"{name} {variant} coverage {row['n_covered']}/20 < {bars['min_covered']}")
        if n["n_p_flags"] > bars["null_max_p_flags"]:
            out.append(f"{name} null p <= 0.05/3 in {n['n_p_flags']}/20 > {bars['null_max_p_flags']}")
    return out


def wiring_failures(d):
    return [f"{name} {sum(not r['pass'] for r in a['rows'].values())} of {len(a['rows'])} rows"
            for name, a in d["analyzers"].items() if not a["pass"]]


def label_of(sham, wiring):
    parts = []
    for name, d, why in ((NAME, sham, sham_failures), ("wiring check", wiring, wiring_failures)):
        if d["pass"]:
            parts.append(f"{name}: PASS")
        else:
            reasons = why(d)
            if not reasons:
                sys.exit(f"refusing: the {name} result says FAIL but no bar in it is missed")
            parts.append(f"{name}: FAIL ({'; '.join(reasons)})")
    return "; ".join(parts)


def main(argv=None):
    ap = argparse.ArgumentParser()
    for f in ("--csv", "--sham", "--sham-status", "--wiring", "--wiring-status"):
        ap.add_argument(f, required=True)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--text")
    ap.add_argument("--out-stem")
    a = ap.parse_args(argv)
    csv_sha = sha256(a.csv)
    sham = load_control(a.sham, a.sham_status, csv_sha, "sham")
    wiring = load_control(a.wiring, a.wiring_status, csv_sha, "wiring")
    label = label_of(sham, wiring)
    if a.check_only:
        print("control files ok")
        return
    if not (a.json and a.text and a.out_stem):
        ap.error("--json, --text and --out-stem are needed to write the sidecars")
    dests = [f"{a.out_stem}.control.json", f"{a.out_stem}.control.txt"]
    for d in dests:
        if os.path.exists(d):
            sys.exit(f"refusing: {d} already exists")
    with open(a.json) as fh:
        data = json.load(fh)
    with open(a.text) as fh:
        lines = fh.read().split("\n")
    missing = [b for b in BLOCKS if not data.get(b)]
    if missing:
        sys.exit(f"refusing: not the P1 readout's output, missing {missing}")
    rows = {k: label for k in row_keys(data)}
    record = dict(label=label, rows=rows, source_json=a.json, source_json_sha256=sha256(a.json), source_text=a.text,
                  source_text_sha256=sha256(a.text), sham_json_sha256=sha256(a.sham), wiring_json_sha256=sha256(a.wiring))
    head = f"Labelled copy of {a.text}. {label}. The original is unchanged."
    with open(dests[0], "x") as fh:
        json.dump(dict(data, control_A26=record), fh, indent=1)
    with open(dests[1], "x") as fh:
        fh.write(head + "\n" + "\n".join(f"[{label}] {l}" if l.strip() else l for l in lines))
    print(f"labelled {len(rows)} rows -> {dests[0]}, {dests[1]}")     # no rows or values printed here


if __name__ == "__main__":
    main()
