"""Compare two CONFIRM Qwen analyzer reports key by key: numbers within 1e-6 (absolute), strings, booleans and null
exactly. Lists every mismatch and every key missing on either side; exit 0 only if there is none (1 differences,
2 unreadable input). NaN equals NaN and inf equals the same inf; a boolean never equals a number.

  python scripts/confirm_qwen_compare.py EXPECTED.json OTHER.json
"""
import json, math, sys

TOL = 1e-6


def flatten(x, prefix=""):
    """-> {dotted.key[index]: leaf}. An empty dict or list is a leaf, so that it is not silently dropped."""
    if isinstance(x, dict) and x:
        return {k: v for n, y in x.items() for k, v in flatten(y, f"{prefix}.{n}" if prefix else n).items()}
    if isinstance(x, list) and x:
        return {k: v for n, y in enumerate(x) for k, v in flatten(y, f"{prefix}[{n}]").items()}
    return {prefix: x}


def same(a, b):
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    if number(a) and number(b):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        return a == b or abs(a - b) <= TOL
    return type(a) is type(b) and a == b


def compare(expected, other):
    a, b = flatten(expected), flatten(other)
    out = [f"MISSING in other: {k} (expected {a[k]!r})" for k in sorted(set(a) - set(b))]
    out += [f"MISSING in expected: {k} (other {b[k]!r})" for k in sorted(set(b) - set(a))]
    out += [f"MISMATCH {k}: expected {a[k]!r}, other {b[k]!r}" for k in sorted(set(a) & set(b)) if not same(a[k], b[k])]
    return out, len(set(a) | set(b))


def no_duplicates(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError("duplicate key in a JSON object")
    return d


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__)
        return 2
    try:
        reports = []
        for p in argv:
            with open(p) as f:
                reports.append(json.load(f, object_pairs_hook=no_duplicates))
    except (OSError, ValueError) as e:
        print(f"cannot read: {e}")
        return 2
    diffs, n = compare(*reports)
    for line in diffs:
        print(line)
    print(f"{len(diffs)} differences over {n} keys (tolerance {TOL})")
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main())
