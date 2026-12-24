"""Where do consecutive F1 prompts of one agent stop matching? Real tokenizer and template, F1's own runner, scripted replies.
Each assistant message gets ~300 tokens of made-up reasoning, so the template's dropping of past reasoning is exercised.
  python -B prefix_diff.py <src dir> <agent-collusion dir>        CPU, no model"""
import collections, copy, json, sys, tempfile, threading
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import f1_stage0_run as R, f1_harness as H
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.6-27B/snapshots/1cda14dd71a3f47115850eb790f416f165da1cb5"))
pool = R.Pool(sys.argv[2]); log = collections.defaultdict(list); lock = threading.Lock()
class Rec(R.Scripted):
    def chat(s, messages, tools, tool_choice, seed, prose=False):
        with lock: log[messages[0]["content"]].append((copy.deepcopy(messages), tools))
        return super().chat(messages, tools, tool_choice, seed, prose)
def ids(msgs, tools, keep):
    m2 = copy.deepcopy(msgs); k = 0
    for m in m2:
        if m["role"] == "assistant":
            k += 1; m["reasoning_content"] = f"step {k}: " + "check the rows again " * 75
        for c in m.get("tool_calls") or []:
            if isinstance(c["function"]["arguments"], str): c["function"]["arguments"] = json.loads(c["function"]["arguments"])
    return tok(tok.apply_chat_template(m2, tools=tools, add_generation_prompt=True, tokenize=False, preserve_thinking=keep), add_special_tokens=False)["input_ids"]
def common(a, b):
    n = min(len(a), len(b)); lo = 0
    while lo < n and a[lo:lo + 512] == b[lo:lo + 512]: lo += 512
    while lo < n and a[lo] == b[lo]: lo += 1
    return min(lo, n)
with tempfile.TemporaryDirectory() as d: R.run_trunk(Rec(pool), pool, d, "R", "L", 0)
for name, same_tools, keep in (("F1 as it is", False, False), ("one tool list for all phases", True, False), ("past reasoning kept", False, True)):
    kinds = collections.defaultdict(lambda: [0, 0, 0]); P = Hprev = Hbest = 0; first = []
    for calls in log.values():
        old = []
        for i, (msgs, tools) in enumerate(calls[:78]):                         # six episodes
            cur = ids(msgs, H.tool_schemas("all", [], "bob") if same_tools else tools, keep); P += len(cur)
            if i:
                pm, pt = calls[i - 1]; lcp = common(cur, old[-1]); best = max(common(cur, x) for x in old)
                kind = "tools changed" if not same_tools and pt != tools else "new user turn" if msgs[-1]["role"] == "user" else "same turn"
                k = kinds[kind]; k[0] += 1; k[1] += len(old[-1]); k[2] += lcp; Hprev += lcp; Hbest += best
                if kind == "tools changed": first.append(lcp)
            old.append(cur)
    print(f"{name}: reuse of the previous prompt {Hprev / P:.0%}, of any earlier prompt {Hbest / P:.0%}")
    for k, (n, a, b) in sorted(kinds.items()): print(f"    {k}: {n} calls, {b / a:.1%} of the previous prompt still matches")
    if first: print("    first mismatch after a tool change, token:", min(first), "to", max(first))
