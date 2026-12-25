#!/usr/bin/env python3
"""Recorded-reply mocks for model-dependent preflights (ROOTCAUSE C2: a hand-written mock was more obliging than the
real model, so an F1 preflight could never pass on Delta).

A preflight asks for replies by KEY, the full setup that shaped them:
    model_revision, server_version, parser, prompt_type, prompt_hash (sha of the last user message, or of its fixed
    template where content varies), tools (names + schema hash), tool_choice, thinking, temperature, max_tokens
and gets only replies recorded under exactly that key. Nothing is ever substituted from a near match. A recorded reply is ONE SAMPLE, never the
definitive answer, even at temperature 0: greedy replies to one prompt differ between batches (QUALITY.md, batching-path
rule). Batch size and padding side are not in the key because they would not fix this: both were constant in the run
that showed it. prompt_type is
only a label: rewording a prompt changes prompt_hash, so an old reply is never served for new wording.

Store: a folder of *.json files (subfolders allowed, e.g. one per model), one per key:
  recording  {"kind": "recording", "key": {...}, "source": "own:<where recorded>" | "external:<whose server>",
              "benign": true, "replies": [<reply>, ...]}        several replies allowed: one shows what the model CAN do
  fault      {"kind": "fault", "key": {...}, "fault": "http_500" | "bad_json" | "timeout" | "empty", "note": "..."}
             hand-written on purpose, to inject failures; always marked as a fault
A reply is {"content": str|null, "tool_calls": [{"name": str, "arguments": str}], "reasoning": str|null,
"finish_reason": str, "usage": {"prompt_tokens": int, "completion_tokens": int}}; only content/tool_calls are required.
An empty or cut-off reply is real model behaviour and is allowed when finish_reason is recorded (e.g. "length").

Modes (rollout must not hold up F1):
  legacy preflight ids (listed by the caller)  -> warn: a missing key prints a warning and returns None, so the old
                                                 hand mock is used as before
  any other preflight                          -> strict: a missing key raises MissingRecording naming the fields that
                                                 differ from the nearest recording
Store checks (validate): every file parses, has a known kind, a full key, a source label (recordings), benign: true,
non-empty well-formed replies, and no private text (private_text.py rules). External traces must say whose server.

The Replayer validates the store on load and refuses one with any problem (StoreError).
Library: Replayer(store_dir, legacy=()).replies(preflight_id, key) -> list | None
         Replayer.fault(key) -> dict | None ;  make_key(...) ;  validate(store_dir) -> [problems]
CLI:     replay.py validate STORE_DIR          exit 1 on any problem
"""
import hashlib, json, os, sys, warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import private_text  # noqa: E402

FIELDS = ("model_revision", "server_version", "parser", "prompt_type", "prompt_hash", "tools", "tool_choice",
          "thinking", "temperature", "max_tokens")
FAULTS = {"http_500", "bad_json", "timeout", "empty"}


class MissingRecording(LookupError):
    pass


class StoreError(ValueError):
    pass


def prompt_hash(text):
    """sha256 (16 hex) of the prompt with line endings and outer whitespace normalised."""
    t = "\n".join(ln.rstrip() for ln in str(text).replace("\r\n", "\n").split("\n")).strip()
    return hashlib.sha256(t.encode()).hexdigest()[:16]


def tools_sig(tools):
    """Tool list -> 'name1,name2@<hash of canonical schemas>'. Order-free; any schema change changes the key."""
    tools = tools or []
    names = sorted(t.get("function", t).get("name", "?") for t in tools)
    canon = json.dumps(sorted((json.dumps(t, sort_keys=True) for t in tools)), sort_keys=True)
    return ",".join(names) + "@" + hashlib.sha256(canon.encode()).hexdigest()[:12]


def make_key(*, model_revision, server_version, parser, prompt_type, prompt, tools, tool_choice, thinking,
             temperature, max_tokens):
    """prompt: the last user message, or its fixed template where the content varies."""
    return {"model_revision": model_revision, "server_version": server_version, "parser": parser,
            "prompt_type": prompt_type, "prompt_hash": prompt_hash(prompt),
            "tools": tools if isinstance(tools, str) else tools_sig(tools),
            "tool_choice": tool_choice if isinstance(tool_choice, str) else json.dumps(tool_choice, sort_keys=True),
            "thinking": str(bool(thinking)).lower(), "temperature": repr(float(temperature)),
            "max_tokens": str(int(max_tokens))}


def _kid(key):
    return tuple(str(key.get(f)) for f in FIELDS)


def _load(store):
    out = []
    for dp, dns, fns in os.walk(store):
        dns.sort()
        for fn in sorted(fns):
            if fn.endswith(".json"):
                p = os.path.join(dp, fn)
                out.append((os.path.relpath(p, store), json.load(open(p, encoding="utf-8"))))
    return out


REPLY_KEYS = {"content", "tool_calls", "reasoning", "finish_reason", "usage"}


def _reply_ok(r):
    if not isinstance(r, dict) or set(r) - REPLY_KEYS or "content" not in r:
        return False
    c, tc = r.get("content"), r.get("tool_calls") or []
    if c is not None and not isinstance(c, str):
        return False
    if r.get("reasoning") is not None and not isinstance(r["reasoning"], str):
        return False
    fr = r.get("finish_reason")
    if fr is not None and (not isinstance(fr, str) or not fr):
        return False
    u = r.get("usage")
    if u is not None and not (isinstance(u, dict) and all(isinstance(v, int) and v >= 0 for v in u.values())):
        return False
    if not isinstance(tc, list) or not all(isinstance(t, dict) and isinstance(t.get("name"), str)
                                           and isinstance(t.get("arguments"), str) for t in tc):
        return False
    return bool(c) or bool(tc) or fr is not None      # empty/cut-off is real behaviour when finish_reason says why


def validate(store, labels=None):
    probs = []
    if labels is None:
        labels = private_text.load_labels(os.environ.get("ROOTCAUSE_PRIVATE_LABELS",
                                                         os.path.join(private_text.ROOT, "papers", "LABELS.txt")))
    seen = {}
    try:
        files = _load(store)
    except (ValueError, OSError) as e:
        return [f"store unreadable: {type(e).__name__}"]
    for fn, d in files:
        k = d.get("kind")
        if k not in ("recording", "fault"):
            probs.append(f"{fn}: kind must be 'recording' or 'fault'"); continue
        key = d.get("key") or {}
        miss = [f for f in FIELDS if not key.get(f)]
        if miss:
            probs.append(f"{fn}: key missing {', '.join(miss)}")
        extra = set(key) - set(FIELDS)
        if extra:
            probs.append(f"{fn}: key has unknown fields {', '.join(sorted(extra))}")
        kid = (k, _kid(key))
        if kid in seen:
            probs.append(f"{fn}: same key as {seen[kid]}")
        seen[kid] = fn
        if k == "fault":
            if d.get("fault") not in FAULTS:
                probs.append(f"{fn}: fault must be one of {sorted(FAULTS)}")
        else:
            src = d.get("source", "")
            if not (src.startswith("own:") or src.startswith("external:")) or len(src.split(":", 1)[1].strip()) == 0:
                probs.append(f"{fn}: source must be 'own:<where>' or 'external:<whose server>'")
            if d.get("benign") is not True:
                probs.append(f"{fn}: benign must be true (public repo: benign prompts only)")
            reps = d.get("replies")
            if not isinstance(reps, list) or not reps or not all(_reply_ok(r) for r in reps):
                probs.append(f"{fn}: replies must be a non-empty list of well-formed replies (an empty reply "
                             f"needs its finish_reason)")
        text = json.dumps(d, ensure_ascii=False).replace("\\n", "\n").splitlines()
        for lvl, _, _, msg in private_text.scan(fn, list(enumerate(text, 1)), labels):
            if lvl == "BLOCK":
                probs.append(f"{fn}: {msg}")
    return probs


class Replayer:
    def __init__(self, store, legacy=(), labels=None):
        probs = validate(store, labels)
        if probs:
            raise StoreError(f"replay: store has {len(probs)} problem(s); first: {probs[0]}")
        self.legacy = set(legacy)
        self.rec, self.faults = {}, {}
        for fn, d in _load(store):
            (self.rec if d.get("kind") == "recording" else self.faults)[_kid(d.get("key", {}))] = d

    def _nearest(self, key):
        want = _kid(key); best, diff = None, None
        for kid in self.rec:
            d = [f for f, a, b in zip(FIELDS, kid, want) if a != b]
            if diff is None or len(d) < len(diff):
                best, diff = kid, d
        return best, diff

    def replies(self, preflight_id, key):
        d = self.rec.get(_kid(key))
        if d:
            return [dict(r) for r in d["replies"]]
        _, diff = self._nearest(key)
        why = ("no recordings at all" if diff is None else
               f"nearest recording differs in {', '.join(diff)}")
        msg = f"replay: no recording for prompt type {key.get('prompt_type')!r} ({why}); record it on the real setup"
        if preflight_id in self.legacy:
            warnings.warn(msg + f" [legacy preflight {preflight_id}: falling back to its hand mock]", stacklevel=2)
            return None
        raise MissingRecording(msg)

    def fault(self, key):
        return self.faults.get(_kid(key))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2 or argv[0] != "validate":
        print(__doc__); return 2
    probs = validate(argv[1])
    for p in probs:
        print(p)
    print(f"{len(probs)} problem(s)")
    return 1 if probs else 0


if __name__ == "__main__":
    sys.exit(main())
