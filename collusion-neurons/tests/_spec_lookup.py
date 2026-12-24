"""Find a job spec by id wherever the queue has it now: the runner moves queue/<state>/<id>.json as a job advances."""
import hashlib
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATES = ("done", "held", "pending", "running", "failed", "skipped", "cancelled")     # done/ first: preferred copy


def find_spec(jid, sha256=None, root=ROOT):
    """Path of the spec `jid`. Several copies must agree on cmd and pins (done/ is returned if there is one).
    `sha256`, if given, must be the sha of the returned file. Raises if the spec is in no queue folder."""
    got = [p for p in (os.path.join(root, "queue", d, jid + ".json") for d in STATES) if os.path.isfile(p)]
    if not got:
        raise AssertionError(f"spec {jid}.json is in none of queue/{{{','.join(STATES)}}}")
    if len(got) > 1:
        seen = []
        for p in got:
            with open(p) as f:
                j = json.load(f)
            seen.append((j["cmd"], j.get("pins")))
        if any(x != seen[0] for x in seen):
            raise AssertionError(f"copies of spec {jid} differ in cmd/pins: {got}")
    if sha256 is not None:
        with open(got[0], "rb") as f:
            h = hashlib.sha256(f.read()).hexdigest()
        if h != sha256:
            raise AssertionError(f"spec sha mismatch for {got[0]}: {h} != {sha256}")
    return got[0]
