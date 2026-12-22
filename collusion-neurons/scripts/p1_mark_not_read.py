"""Label the frozen order readout's outputs "not read (A20)" (order rows descriptive, B_adj not read). Post-processing only: it never writes to the input files
and computes nothing. Same sidecar pattern as scripts/p1_mark_superseded.py (headline mode), which is left unchanged because the
headline spec pins its sha.

Writes <json stem>.not_read.json (the input JSON unchanged plus one top-level record naming the labelled paths and the input
sha256s) and <text stem>.not_read.txt (every non-empty line of the text prefixed with the label), and prints the labelled text.
It refuses to overwrite, and refuses if the input is not the readout's output.

Usage: .venv/bin/python scripts/p1_mark_not_read.py --json results/analysis_order_p1_8b.json --text results/analysis_order_p1_8b.txt
"""
import argparse, hashlib, json, os, sys

LABEL = ("not read (A20): order rows descriptive only, instrument failed review; B_adj not read; Q1_desc descriptive, "
         "v4.2 reason sentences failed naturalness; rung 0")      # A20 items 1-3, A23.4, A25
PATHS = ("delta_order", "b_adj", "q1_desc")
ROWS = ("1. Delta_order =", "2. B_adj =")


def sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--text", required=True)
    a = ap.parse_args(argv)
    dests = [f"{os.path.splitext(p)[0]}.not_read{os.path.splitext(p)[1]}" for p in (a.json, a.text)]
    for d in dests:
        if os.path.exists(d):
            sys.exit(f"refusing: {d} already exists")
    with open(a.json) as fh:
        data = json.load(fh)
    with open(a.text) as fh:
        lines = fh.read().split("\n")
    missing = [k for k in PATHS if k not in data] + [r for r in ROWS if not any(l.startswith(r) for l in lines)]
    if missing:
        sys.exit(f"refusing: not the order readout's output, missing {missing}")
    record = dict(label=LABEL, paths=list(PATHS), source_json=a.json, source_json_sha256=sha256(a.json),
                  source_text=a.text, source_text_sha256=sha256(a.text))
    head = f"Labelled copy of {a.text}. {LABEL}. The original is unchanged."
    text = head + "\n" + "\n".join(f"[{LABEL}] {l}" if l.strip() else l for l in lines)
    with open(dests[0], "x") as fh:
        json.dump(dict(data, not_read_A20=record), fh, indent=1)
    with open(dests[1], "x") as fh:
        fh.write(text)
    print(text)
    print(f"labelled {len(PATHS)} JSON paths -> {dests[0]}, {dests[1]}")


if __name__ == "__main__":
    main()
