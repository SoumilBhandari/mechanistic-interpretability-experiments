"""The pinned independent analyzer (scripts/confirm_qwen_reimpl_analyzer.py) on a rung-2 run (PREREG_B8_CONFIRM_QWEN.md
Amendment 1). Its one refusal of a rung of 2 is changed in memory, after its frozen sha256 is checked; no statistic,
grid check or label rule is touched and the file is not written.

  python -I confirm_qwen_reimpl_ext.py ANALYZER.py RUN_DIR OUT_JSON
RUN_DIR holds the run with rung_frozen_ext.json under the name rung_frozen.json (read_confirm_qwen_ext.py does that).
Exit codes of the analyzer: 0 report written; 2 unread.
"""
import hashlib
import sys
import types

sys.dont_write_bytecode = True
PINNED_SHA = "0f15d56fe2dd02740ff6527e541ec07035bdc1837520ecfbc7e2cceb6b3883dc"
OLD = "require(type(r) is int and r in (-1, 0, 1),"
NEW = "require(type(r) is int and r == 2,"


def load(path):
    with open(path, "rb") as f:
        raw = f.read()
    assert hashlib.sha256(raw).hexdigest() == PINNED_SHA, f"{path} differs from its frozen sha256"
    text = raw.decode("utf-8")
    assert text.count(OLD) == 1, "the rung check is not where it was"
    module = types.ModuleType("confirm_qwen_reimpl_rung2")
    module.__file__ = path
    exec(compile(text.replace(OLD, NEW), path, "exec"), module.__dict__)
    return module


def main(argv):
    if len(argv) != 4:
        print(__doc__, file=sys.stderr)
        return 1
    return load(argv[1]).main([argv[1], argv[2], argv[3]])


if __name__ == "__main__":
    sys.exit(main(sys.argv))
