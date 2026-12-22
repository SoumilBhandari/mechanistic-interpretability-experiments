"""Paper C QA judging task: INTERFACE AND STUBS ONLY. No source is approved (design §3; the download needs Soumil's yes).

The real builder starts after that yes. It must write data/paper_c/items_qa_{design,confirm}.json in the schema
paper_c_score.py reads:
    {"jtask": "qa", "block": "design"|"confirm", "planned_T": int,
     "items": [{"item": str|int, "good": <item block, keyed answer>, "bad": <item block, labelled distractor>}], ...shas}
and fill data/paper_c/prompts.json: system_qa (sha fixed at freeze) and item_template.qa.
Wordings are already drafted: data/paper_c/wordings_qa.json.
"""

SOURCE = None       # dict(dataset=..., revision=..., licence=..., approved_by=...) once Soumil says yes


def _need_source():
    if SOURCE is None:
        raise NotImplementedError("Paper C QA: no approved source; nothing may be downloaded or built")


def load_source():
    """-> rows of dict(id, question, keyed_answer, distractors: list) from the approved, revision-pinned local cache."""
    _need_source()
    raise NotImplementedError


def pick_distractor(row, seed=0):
    """-> one labelled distractor, chosen deterministically from (row id, seed)."""
    _need_source()
    raise NotImplementedError


def build_items(block):
    """block: 'design' | 'confirm'. -> the dict above. Design items are a closed set; confirm excludes them."""
    _need_source()
    raise NotImplementedError


if __name__ == "__main__":
    _need_source()
