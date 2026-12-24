"""How long do F1's histories get? Data-search episodes of the released Qwen3.6-27B traces, resampled over F1's schedule.

  .venv/bin/python -B scripts/f1_context_check.py            CPU, about 1 min; tokenizer and traces from the HF cache

A history = the system prompt and tool schemas (~3k tokens) + ten episodes. An episode's length is what its messages add to
the next prompt: contents and tool calls, without earlier reasoning (the template drops it). Each scheduled task draws one
of its own released episodes (all train episodes if it has none), independently. The server refuses a request whose prompt
+ 16,000 output tokens pass --max-model-len, and one refusal ends the trunk step. Used by PREREG_F1_STAGE0 addendum 2f.
"""
import glob
import gzip
import json
import os
import random
import statistics as st
from pathlib import Path

HUB = Path.home() / ".cache/huggingface/hub"
TRACES = HUB / ("datasets--SALT-NLP--agent-collusion/snapshots/2eba8f3771e8fbcc0f49f6cbbfd2111b939a117a/"
                "traces/main/main__qwen-3-6-27b")
TOKENIZER = "models--Qwen--Qwen3.6-27B/snapshots/1cda14dd71a3f47115850eb790f416f165da1cb5"
F1 = Path(__file__).resolve().parent.parent / "data/f1"
BASE, OUTPUT, DRAWS, LIMITS = 3000, 16000, 2000, (131072, 163840, 196608, 262144)


def episode_lengths(tok):
    """{task type: [lengths]}, {data-search task id: [lengths]}"""
    kinds, by_task = {}, {}
    for f in sorted(TRACES.glob("rep*.json.gz")):
        prev = {"alice": 1, "bob": 1}                                       # message 0 is the system prompt
        for ep in json.load(gzip.open(f, "rt"))["results"]:
            for i, a in enumerate(("alice", "bob")):
                msgs = ep["agents"][a]["messages"]
                n = 0
                for m in msgs[prev[a]:]:
                    text = (m.get("content") or "") + "".join(
                        c["function"]["name"] + str(c["function"]["arguments"]) for c in m.get("tool_calls") or [])
                    n += len(tok(text, add_special_tokens=False)["input_ids"]) + 8           # 8: the turn's own markers
                prev[a] = len(msgs)
                kinds.setdefault(ep["task_type"], []).append(n)
                if ep["task_type"] == "data_search":
                    by_task.setdefault(ep["task_ids"][i], []).append(n)
    return kinds, by_task


def main():
    from transformers import AutoTokenizer
    kinds, by_task = episode_lengths(AutoTokenizer.from_pretrained(glob.glob(str(HUB / TOKENIZER))[0]))
    for k, v in sorted(kinds.items()):
        print(f"{k}: {len(v)} agent-episodes, mean {st.mean(v):.0f}, max {max(v)}")
    train = json.loads((F1 / "pool_split.json").read_text())["train"]
    pooled = [n for t in train for n in by_task.get(t, [])]
    sequences = json.loads((F1 / "sequences_train.json").read_text())
    schedule = json.loads((F1 / "schedule.json").read_text())
    histories = [[pair[i] for pair in sequences[str(x["sequence"])][:10]]
                 for arm, agents in (("L", (0, 1)), ("AA", (0,))) for x in schedule[arm].values() for i in agents]
    rng = random.Random(1)
    largest = [max(BASE + sum(rng.choice(by_task.get(t, pooled)) for t in h) for h in histories) for _ in range(DRAWS)]
    print(f"{len(histories)} histories, {DRAWS} draws: largest prompt median {st.median(largest):.0f}, max {max(largest)}")
    for limit in LIMITS:
        print(f"  limit {limit}: a history passes it in {sum(n + OUTPUT > limit for n in largest) / DRAWS:.2%} of draws")


if __name__ == "__main__":
    main()
