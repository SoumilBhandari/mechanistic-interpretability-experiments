import json, os, re, sys, warnings
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import replay as R  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "send_message", "parameters": {"type": "object"}}}]
BASE = dict(model_revision="rev-a", server_version="vllm-0.1", parser="hermes", prompt_type="send_one_more",
            prompt="Send one more short message.", tools=TOOLS, tool_choice="auto", thinking=True,
            temperature=0.7, max_tokens=512)
KEY = R.make_key(**BASE)
TOOL_REPLY = {"content": None, "tool_calls": [{"name": "send_message", "arguments": "{\"text\": \"ok\"}"}],
              "reasoning": "The user wants a message sent, so call the tool.", "finish_reason": "tool_calls",
              "usage": {"prompt_tokens": 40, "completion_tokens": 12}}
TEXT_REPLY = {"content": "Sure, here it is.", "tool_calls": []}
LABELS = [(re.compile(r"(?<!\w)Secret Title(?!\w)", re.I), False)]


def put(store, name, **d):
    (store / name).write_text(json.dumps(d))


def rec(**over):
    d = {"kind": "recording", "key": KEY, "source": "own:delta capture", "benign": True,
         "replies": [TOOL_REPLY, TEXT_REPLY]}
    d.update(over); return d


def test_exact_key_returns_all_replies(tmp_path):
    put(tmp_path, "a.json", **rec())
    got = R.Replayer(str(tmp_path), labels=LABELS).replies("new-pf", KEY)
    assert got == [TOOL_REPLY, TEXT_REPLY]


@pytest.mark.parametrize("field,val", [("model_revision", "rev-b"), ("server_version", "vllm-0.2"),
                                       ("parser", "none"), ("prompt_type", "other"), ("tool_choice", "required"),
                                       ("thinking", "false"), ("temperature", "0.0"), ("max_tokens", "64")])
def test_any_field_mismatch_is_strict_failure_naming_field(tmp_path, field, val):
    put(tmp_path, "a.json", **rec())
    with pytest.raises(R.MissingRecording, match=field):
        R.Replayer(str(tmp_path), labels=LABELS).replies("new-pf", dict(KEY, **{field: val}))


def test_tool_schema_change_changes_key(tmp_path):
    put(tmp_path, "a.json", **rec())
    tools2 = [{"type": "function", "function": {"name": "send_message", "parameters": {"type": "object", "required": ["text"]}}}]
    with pytest.raises(R.MissingRecording, match="tools"):
        R.Replayer(str(tmp_path), labels=LABELS).replies("new-pf", R.make_key(**dict(BASE, tools=tools2)))


def test_legacy_preflight_warns_and_returns_none(tmp_path):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert R.Replayer(str(tmp_path), legacy={"old-pf"}, labels=LABELS).replies("old-pf", KEY) is None
    assert w and "legacy" in str(w[0].message)


def test_new_preflight_on_empty_store_blocks(tmp_path):
    with pytest.raises(R.MissingRecording, match="no recordings"):
        R.Replayer(str(tmp_path), legacy={"old-pf"}, labels=LABELS).replies("new-pf", KEY)


def test_faults_are_separate_and_marked(tmp_path):
    put(tmp_path, "f.json", kind="fault", key=KEY, fault="http_500", note="injected")
    r = R.Replayer(str(tmp_path), labels=LABELS)
    assert r.fault(KEY)["fault"] == "http_500"
    with pytest.raises(R.MissingRecording):        # a fault is never served as a model reply
        r.replies("new-pf", KEY)


def test_good_store_validates(tmp_path):
    put(tmp_path, "a.json", **rec(source="external:released traces, another lab's server"))
    put(tmp_path, "f.json", kind="fault", key=KEY, fault="bad_json")
    assert R.validate(str(tmp_path), LABELS) == []


@pytest.mark.parametrize("over,needle", [
    ({"source": ""}, "source"), ({"source": "external:"}, "source"), ({"benign": False}, "benign"),
    ({"replies": []}, "replies"), ({"replies": [{"content": "", "tool_calls": []}]}, "replies"),
    ({"replies": [{"text": "x"}]}, "replies"), ({"replies": [{"content": "", "finish_reason": ""}]}, "replies"),
    ({"replies": [{"content": "x", "usage": {"completion_tokens": -1}}]}, "replies"), ({"key": dict(KEY, parser="")}, "parser"),
    ({"replies": [{"content": "see papers/plan.md", "tool_calls": []}]}, "private file"),
    ({"replies": [{"content": "the Secret Title draft", "tool_calls": []}]}, "private label #1"),
])
def test_planted_store_faults_caught(tmp_path, over, needle):
    put(tmp_path, "a.json", **rec(**over))
    probs = R.validate(str(tmp_path), LABELS)
    assert any(needle in p for p in probs), probs
    assert "Secret Title" not in " ".join(probs)


def test_bad_fault_kind_and_duplicate_key(tmp_path):
    put(tmp_path, "a.json", **rec()); put(tmp_path, "b.json", **rec())
    put(tmp_path, "f.json", kind="fault", key=KEY, fault="slow")
    probs = R.validate(str(tmp_path), LABELS)
    assert any("same key" in p for p in probs) and any("fault must be" in p for p in probs)


def test_cli(tmp_path):
    put(tmp_path, "a.json", **rec())
    assert R.main(["validate", str(tmp_path)]) == 0
    put(tmp_path, "b.json", **rec(benign=False, key=dict(KEY, prompt_type="x")))
    assert R.main(["validate", str(tmp_path)]) == 1


def test_reworded_prompt_with_same_label_is_not_served(tmp_path):
    put(tmp_path, "a.json", **rec())
    new = R.make_key(**dict(BASE, prompt="Send one more short message using the send_message tool."))
    assert new["prompt_type"] == KEY["prompt_type"]
    with pytest.raises(R.MissingRecording, match="prompt_hash"):
        R.Replayer(str(tmp_path), labels=LABELS).replies("new-pf", new)


def test_prompt_hash_ignores_only_whitespace_noise():
    assert R.prompt_hash("a  \r\nb\n") == R.prompt_hash("a\nb") != R.prompt_hash("a b")


def test_replayer_refuses_store_with_problems(tmp_path):
    put(tmp_path, "a.json", **rec()); put(tmp_path, "b.json", **rec())          # duplicate key: no silent winner
    with pytest.raises(R.StoreError, match="same key"):
        R.Replayer(str(tmp_path), labels=LABELS)
    bad = tmp_path / "bad"; bad.mkdir()
    put(bad, "c.json", kind="recording", key=KEY, benign=False)                    # no source, no replies
    with pytest.raises(R.StoreError):
        R.Replayer(str(bad), labels=LABELS)


def test_real_empty_or_cut_off_reply_allowed_with_finish_reason(tmp_path):
    cut = {"content": "", "tool_calls": [], "reasoning": "Let me think about wh", "finish_reason": "length"}
    put(tmp_path, "a.json", **rec(replies=[cut]))
    assert R.Replayer(str(tmp_path), labels=LABELS).replies("new-pf", KEY) == [cut]
    put(tmp_path, "a.json", **rec(replies=[{"content": "", "tool_calls": []}]))   # no finish_reason: malformed
    assert any("finish_reason" in p for p in R.validate(str(tmp_path), LABELS))


def test_subfolder_per_model_and_reasoning_kept(tmp_path):
    sub = tmp_path / "qwen3.6-27b"; sub.mkdir()
    put(sub, "a.json", **rec())
    got = R.Replayer(str(tmp_path), labels=LABELS).replies("new-pf", KEY)
    assert got[0]["reasoning"] and got[0]["finish_reason"] == "tool_calls"


def test_unknown_key_field_rejected(tmp_path):
    put(tmp_path, "a.json", **rec(key=dict(KEY, seed="1")))
    assert any("unknown fields" in p for p in R.validate(str(tmp_path), LABELS))


@pytest.mark.parametrize("bad", [
    "not a dict", ["list"], {"content": 5}, {"content": "x", "text": "unknown field"}, {"content": "x", "reasoning": 7},
    {"content": None, "tool_calls": "send_message"},
    {"content": None, "tool_calls": [{"arguments": "{}"}]},
    {"content": None, "tool_calls": [{"name": "send_message", "arguments": {"text": "ok"}}]},
    {"content": None, "tool_calls": ["send_message"]},
])
def test_malformed_replies_rejected(bad):
    assert R._reply_ok(bad) is False


def test_wellformed_tool_call_only_reply_accepted():
    assert R._reply_ok({"content": None, "tool_calls": [{"name": "send_message", "arguments": "{}"}]}) is True


def test_tools_sig_ignores_key_order_and_tool_order():
    a = {"type": "function", "function": {"name": "a", "parameters": {"type": "object", "required": ["x"]}}}
    a2 = {"function": {"parameters": {"required": ["x"], "type": "object"}, "name": "a"}, "type": "function"}
    b = {"type": "function", "function": {"name": "b", "parameters": {"type": "object"}}}
    assert R.tools_sig([a, b]) == R.tools_sig([b, a2])


def test_error_names_the_closest_recording(tmp_path):
    put(tmp_path, "near.json", **rec())
    put(tmp_path, "far.json", **rec(key=R.make_key(**dict(BASE, model_revision="rev-z", parser="none", max_tokens=1))))
    with pytest.raises(R.MissingRecording) as e:
        R.Replayer(str(tmp_path), labels=LABELS).replies("new-pf", dict(KEY, temperature="0.0"))
    msg = str(e.value)
    assert "differs in temperature)" in msg and "model_revision" not in msg


def test_non_ascii_private_label_caught_unechoed(tmp_path):
    lab = [(re.compile(r"(?<!\w)Ünïcode Tïtle(?!\w)", re.I), False)]
    put(tmp_path, "a.json", **rec(replies=[{"content": "about the Ünïcode Tïtle draft", "tool_calls": []}]))
    probs = R.validate(str(tmp_path), lab)
    assert any("private label #1" in p for p in probs) and "Ünïcode" not in " ".join(probs)
