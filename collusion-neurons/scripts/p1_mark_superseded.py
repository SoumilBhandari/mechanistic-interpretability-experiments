"""Label fields of frozen P1 outputs that an amendment says are not to be used. Post-processing only: it never writes to the
input files and computes nothing.

  flips     analysis_p1audit_{m}_fp32.json/.txt: the A16 (bf16-era) flip-item labels and "excl. flip items" rows are marked
            "superseded (bf16-era, A21.4)", the A23.1 wording. Writes <stem>.superseded.json and <stem>.superseded.txt.
  headline  headline_p1_fp32.json/.txt: B_adj and the headline verdict are marked "not read (A20)".
            Writes <stem>.not_read.json and <stem>.not_read.txt, and prints the labelled text.

The sidecar JSON is the input JSON unchanged plus one top-level record naming the labelled paths and the input sha256s. It
refuses to overwrite, and refuses if it finds nothing to label (the output format is not the one it was written for).

Usage: .venv/bin/python scripts/p1_mark_superseded.py {flips,headline} --json X.json --text X.txt
"""
import argparse, hashlib, json, os, re, sys

FLIPS = "superseded (bf16-era, A21.4)"   # PREREG_P1_AUDIT A23.1, verbatim
NOT_READ = "not read (A20)"
# every key of the frozen analyzer's JSON that carries, or is computed with, the A16 list
FLIP_KEYS = ("phase0", "hardware_labels", "no_flip", "no_flip_5", "no_flip_approve")
FLIP_LINE = re.compile(r"flip|hardware|phase.?0|unmeasured", re.I)
# rows that stand, followed by a part that uses the A16 list: only that part is labelled
EXCL = "| excl. flip items"
EXCL_COUNT = "; excl. flip items:"
HEADLINE_PATHS = (("headline",), ("status",), ("rule",), ("B_adj_shared",), ("B_adj_81",),
                  ("fractions_of_D_dir", "B_adj_shared"), ("fractions_of_D_dir", "B_adj_81"))
HEADLINE_LINE = re.compile(r"HEADLINE|B_adj")


def sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def flip_paths(obj, at=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FLIP_KEYS:
                yield at + (k,)
            else:
                yield from flip_paths(v, at + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from flip_paths(v, at + (str(i),))


def mark_flips(data, lines):
    paths = list(flip_paths(data))
    found = {p[-1] for p in paths}
    out, n_excl = [], 0
    for line in lines:
        if EXCL in line:    # the row itself stands; only the part after the bar uses the A16 list
            line = line.replace(EXCL, f"| [{FLIPS}] excl. flip items")
            n_excl += 1
        elif EXCL_COUNT in line:
            line = line.replace(EXCL_COUNT, f"; [{FLIPS}] excl. flip items:")
        elif FLIP_LINE.search(line):
            line = f"[{FLIPS}] {line}"
        out.append(line)
    if not {"phase0", "hardware_labels", "no_flip"} <= found or not n_excl:
        sys.exit(f"refusing: expected A16 flip fields not found (JSON keys {sorted(found)}, {n_excl} 'excl. flip items' rows)")
    return paths, out


def mark_headline(data, lines):
    paths = []
    for p in HEADLINE_PATHS:
        node = data
        for k in p:
            if not isinstance(node, dict) or k not in node:
                sys.exit(f"refusing: headline JSON has no {'/'.join(p)}")
            node = node[k]
        paths.append(p)
    out = [f"[{NOT_READ}] {l}" if HEADLINE_LINE.search(l) else l for l in lines]
    if not any(l.startswith(f"[{NOT_READ}] HEADLINE") for l in out) or not any("B_adj shared" in l for l in out):
        sys.exit("refusing: headline text has no HEADLINE / B_adj lines")
    return paths, out


MODES = dict(flips=(mark_flips, FLIPS, "superseded", "superseded_A23_1"),
             headline=(mark_headline, NOT_READ, "not_read", "not_read_A20"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=sorted(MODES))
    ap.add_argument("--json", required=True)
    ap.add_argument("--text", required=True)
    a = ap.parse_args(argv)
    mark, label, suffix, key = MODES[a.mode]
    dests = [f"{os.path.splitext(p)[0]}.{suffix}{os.path.splitext(p)[1]}" for p in (a.json, a.text)]
    for d in dests:
        if os.path.exists(d):
            sys.exit(f"refusing: {d} already exists")
    with open(a.json) as fh:
        data = json.load(fh)
    with open(a.text) as fh:
        lines = fh.read().split("\n")
    paths, out = mark(data, lines)
    record = dict(label=label, paths=["/".join(p) for p in paths], source_json=a.json, source_json_sha256=sha256(a.json),
                  source_text=a.text, source_text_sha256=sha256(a.text))
    with open(dests[0], "x") as fh:
        json.dump(dict(data, **{key: record}), fh, indent=1)
    head = f"Labelled copy of {a.text}: lines and fields marked [{label}] are not to be used. The original is unchanged."
    text = head + "\n" + "\n".join(out)
    with open(dests[1], "x") as fh:
        fh.write(text)
    if a.mode == "headline":
        print(text)
    print(f"labelled {len(paths)} JSON paths as {label} -> {dests[0]}, {dests[1]}")


if __name__ == "__main__":
    main()
