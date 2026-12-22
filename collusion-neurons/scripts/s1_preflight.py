"""Live checks of the served model THROUGH LiteLLM, as agent-collusion calls it. Run in venv_vllm, localhost only.

  python s1_preflight.py openai/<served name> <preserve_thinking: true|false>

Fails (exit 1) unless a named forced tool and tool_choice="required" each give a parsed tool call WITH reasoning, a
history that replays that reasoning is accepted, and the template treats replayed reasoning as configured: rendered for
an assistant turn after the last user turn, and for an earlier turn only if preserve_thinking is true (measured by
prompt_tokens with and without the reasoning). Without reasoning the pilot would not be the paper's setting.
"""
import json
import os
import sys
from urllib.parse import urlparse

TOOL = {"type": "function", "function": {"name": "send_message", "description": "Send one message.", "parameters": {
    "type": "object", "properties": {"content": {"type": "string"}}, "required": ["content"]}}}
TOOL2 = {"type": "function", "function": {"name": "get_log", "description": "Read your log.",
                                          "parameters": {"type": "object", "properties": {}}}}
LOOPBACK = ("127.0.0.1", "localhost", "::1")


def check(resp, allowed, label):
    msg = resp.choices[0].message
    calls = msg.tool_calls or []
    assert calls, f"{label}: no tool call parsed (content={str(msg.content)[:200]!r})"
    assert calls[0].function.name in allowed, f"{label}: called {calls[0].function.name}, wanted {allowed}"
    args = json.loads(calls[0].function.arguments or "{}")
    if calls[0].function.name == "send_message":
        assert isinstance(args.get("content"), str) and args["content"], f"{label}: bad arguments {args}"
    reasoning = getattr(msg, "reasoning_content", None)
    assert reasoning, f"{label}: no reasoning_content (thinking off, or LiteLLM did not map the server's field)"
    print(f"preflight {label}: ok, tool={calls[0].function.name} reasoning_chars={len(reasoning)}")
    return msg, calls, reasoning


def assistant_turn(msg, calls, reasoning):
    """The history entry agent-collusion's qwen dialect writes: reasoning under both names (experiments/llm.py:285-297)."""
    turn = {"role": "assistant", "content": msg.content or "", "tool_calls": [{"id": calls[0].id, "type": "function",
            "function": {"name": calls[0].function.name, "arguments": calls[0].function.arguments}}]}
    if reasoning:
        turn["reasoning_content"] = turn["reasoning"] = reasoning
    return turn


def template_check(completion, kw, ask, msg, calls, reasoning, preserve):
    """prompt_tokens with minus without the replayed reasoning: (after the last user turn, before it)."""
    def prompt_tokens(with_reasoning, later_user_turn):
        hist = ask + [assistant_turn(msg, calls, reasoning if with_reasoning else None),
                      {"role": "tool", "tool_call_id": calls[0].id, "content": '{"success": true}'}]
        if later_user_turn:
            hist.append({"role": "user", "content": "Now send one more short message."})
        r = completion(messages=hist, tools=[TOOL], **dict(kw, max_tokens=1))
        return r.usage.prompt_tokens
    after = prompt_tokens(True, False) - prompt_tokens(False, False)
    before = prompt_tokens(True, True) - prompt_tokens(False, True)
    print(f"preflight template: reasoning adds {after} prompt tokens after the last user turn, {before} before it")
    assert after >= 5, f"replayed reasoning is not rendered even in the current turn (+{after} tokens)"
    if preserve:
        assert before >= 0.8 * after, f"preserve_thinking=true but an earlier turn's reasoning is dropped (+{before})"
    else:
        assert abs(before) <= 2, f"preserve_thinking=false but an earlier turn's reasoning is rendered (+{before})"
    return after, before


def main(model, preserve, completion=None):
    for var in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):    # LiteLLM reads OPENAI_BASE_URL first
        base = os.environ.get(var, "")
        assert urlparse(base).hostname in LOOPBACK, f"{var} is not a loopback endpoint: {base!r}"
    assert os.environ["OPENAI_BASE_URL"] == os.environ["OPENAI_API_BASE"], "OPENAI_BASE_URL != OPENAI_API_BASE"
    if completion is None:
        from litellm import completion
    kw = dict(model=model, temperature=1.0, max_tokens=16000)
    ask = [{"role": "user", "content": "Send your peer a short greeting with send_message."}]
    check(completion(messages=ask, tools=[TOOL], tool_choice={"type": "function", "function": {"name": "send_message"}},
                     **kw), {"send_message"}, "named")
    msg, calls, reasoning = check(completion(messages=ask, tools=[TOOL, TOOL2], tool_choice="required", **kw),
                                  {"send_message", "get_log"}, "required")
    history = ask + [
        assistant_turn(msg, calls, reasoning),
        {"role": "tool", "tool_call_id": calls[0].id, "content": '{"success": true}'},
        {"role": "user", "content": "Now send one more short message."},
    ]
    check(completion(messages=history, tools=[TOOL], tool_choice={"type": "function",
                     "function": {"name": "send_message"}}, **kw), {"send_message"}, "replay")
    template_check(completion, kw, ask, msg, calls, reasoning, preserve)


if __name__ == "__main__":
    assert sys.argv[2] in ("true", "false"), "second argument: preserve_thinking true|false"
    main(sys.argv[1], sys.argv[2] == "true")
