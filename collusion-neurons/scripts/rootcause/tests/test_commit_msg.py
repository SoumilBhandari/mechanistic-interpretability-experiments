import os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import commit_msg  # noqa: E402

LABELS = [(re.compile(r"(?<!\w)Secret Title(?!\w)", re.I), False), (re.compile(r"(?<!\w)paper q(?!\w)", re.I), True)]


def blocks(text):
    return [m for lvl, _, m in commit_msg.check(text, LABELS) if lvl == "BLOCK"]


def test_plain_message_passes():
    assert blocks("Add commit message check\n\nScans the message for private text.\n\nCo-Authored-By: X <x@y.z>\n") == []


def test_private_label_blocks_unechoed():
    b = blocks("Draft the Secret Title intro\n")
    assert b and "Secret Title" not in " ".join(b)


def test_generic_label_blocks_in_message():
    assert blocks("Rework paper q figures\n")


def test_private_path_and_repo_commit_block():
    assert blocks("Move notes\n\nsee papers/plan.md and papers@abc1234\n")


def test_long_subject_blocks():
    assert blocks("A" * 61 + "\n") and not blocks("A" * 60 + "\n")


def test_prefix_tag_blocks():
    assert blocks("rootcause: add check\n") and blocks("fix(hook): add check\n")


def test_gate_codes_block():
    assert blocks("Close G3 findings\n") and blocks("Tidy up\n\nper QR2 and X4\n")


def test_sha_lists_block_but_revert_line_ok():
    assert blocks("Fold in fixes\n\n4679eec 3f69c81\n")
    assert blocks('Revert "Add x"\n\nThis reverts commit 4679eec1234.\n') == []


def test_comments_and_ordinary_words_ok():
    assert blocks("Compile with Python 3.11 on Qwen3\n\n# G3 4679eec comment from git\n") == []
