"""Add the 8B rung-0 robustness-control and wiring-check status to the headline job's .not_read sidecar (advisor rulings,
PINS_P1.md).

The sidecar (results/headline_p1_fp32.not_read.json/.txt, written by scripts/p1_mark_superseded.py headline, which is not
changed) gets one top-level record, "control_A26", and every non-empty line of its text the label as a prefix. The frozen
headline_p1_fp32.json/.txt are not touched: only paths ending in .not_read.json / .not_read.txt are accepted. The status logic
is scripts/p1_mark_control.py's (load_control, label_of), unchanged, so the label is the one beside every row of the fp32 read:
the 8B sham and wiring JSONs plus their status files, made on the fp32 8B CSV by the scripts/p1_rung1_check.py beside this
script. Both sidecars are written to temporary files first and then moved into place; a text already carrying the label is
refused, so a partial earlier run cannot be labelled twice.

Usage: .venv/bin/python scripts/p1_mark_headline_control.py --csv FP32.csv --sham S.json --sham-status S.status
           --wiring W.json --wiring-status W.status (--check-only | --json X.not_read.json --text X.not_read.txt)
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1_mark_control as MC


def write_tmp(path, text):
    tmp = path + ".tmp"
    with open(tmp, "x") as fh:
        fh.write(text)
    return tmp


def main(argv=None):
    ap = argparse.ArgumentParser()
    for f in ("--csv", "--sham", "--sham-status", "--wiring", "--wiring-status"):
        ap.add_argument(f, required=True)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--text")
    a = ap.parse_args(argv)
    csv_sha = MC.sha256(a.csv)
    sham = MC.load_control(a.sham, a.sham_status, csv_sha, "sham")
    wiring = MC.load_control(a.wiring, a.wiring_status, csv_sha, "wiring")
    label = MC.label_of(sham, wiring)
    if a.check_only:
        print("control files ok")
        return
    if not (a.json and a.text and a.json.endswith(".not_read.json") and a.text.endswith(".not_read.txt")):
        sys.exit("refusing: --json and --text must be the .not_read sidecars")
    with open(a.json) as fh:
        data = json.load(fh)
    with open(a.text) as fh:
        lines = fh.read().split("\n")
    if "not_read_A20" not in data:
        sys.exit("refusing: not the headline's .not_read sidecar")
    if "control_A26" in data or any(l.startswith(f"[{MC.NAME}") for l in lines):
        sys.exit(f"refusing: {a.json} or {a.text} already carries a control status")
    data["control_A26"] = dict(label=label, sham_json=a.sham, sham_json_sha256=MC.sha256(a.sham),
                               wiring_json=a.wiring, wiring_json_sha256=MC.sha256(a.wiring))
    tmp_t = write_tmp(a.text, "\n".join(f"[{label}] {l}" if l.strip() else l for l in lines))
    tmp_j = write_tmp(a.json, json.dumps(data, indent=1))
    os.replace(tmp_t, a.text)
    os.replace(tmp_j, a.json)
    print(f"{label} -> added to {a.json}, {a.text}")


if __name__ == "__main__":
    main()
