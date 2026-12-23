"""Project E4f's Llama gen4 job and write its HELD spec only (the other E4f-h specs are not touched). CPU.

  nice -n 15 .venv/bin/python -B scripts/explore_e4f_gen4_specs.py [--project]

First forwards at E4d Llama's in-job rate per prompt token. Decode steps per row: the verdict is 3 tokens for APPROVE
(AP PRO VE) and 2 for REJECT (RE JECT), the first from the first forward, so 1 + P(APPROVE) further steps, with
P(APPROVE) = E4d's share LD > 0 over the four bugged cells. Step time: NOT measured for Llama. STEP_S is an upper
figure from gen_verdicts_offers4_8b (Qwen3-8B, batch 1: 678 s for about 17,600 generated tokens, prefill included;
token counts estimated from characters). The cap is set from the worst case, a step costing a full forward.
"""
import json, math, os, sys

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import explore_e4d as D
import explore_e4f as F
import explore_e4f_gen4 as G
import explore_e4fgh_specs as S

JID = "explore_e4f_llama_gen4"
PRIORITY = 55.195                       # after E4f Qwen, before the decode sample
STEP_S = 0.038


def projection():
    by_arm = F.dry("g", "llama")["by_arm"]                        # bugged E4d cells, token counts
    n = sum(by_arm[a]["prompts"] for a in G.ARMS)
    tokens = sum(by_arm[a]["tokens"] for a in G.ARMS)
    e4d = json.load(open(os.path.join(ROOT, "results", "explore_e4d_llama.json")))
    rate = e4d["run"]["seconds"] / D.dry("llama")["tokens"]
    share = sum(e4d["analysis"]["cell_means"][f"{a}:bug"]["p"] for a in G.ARMS) / len(G.ARMS)
    per = tokens / n * rate
    steps = n * (1 + share)
    checks = F.SAMPLE_TASKS * len(G.ARMS) + n / F.CHECK_EVERY
    fixed = dict(first_forwards=tokens * rate, bit_checks=checks * per, load=S.LOAD_S["llama"])
    return dict(generations=n, tokens=tokens, sec_per_token=rate, approve_share=share, decode_steps=steps,
                step_s=STEP_S, parts=dict(fixed, decode=steps * STEP_S),
                seconds=sum(fixed.values()) + steps * STEP_S,
                worst_seconds=sum(fixed.values()) + steps * per)


def main(argv=None):
    p = projection()
    print(json.dumps(p, indent=1))
    if "--project" in (sys.argv[1:] if argv is None else argv):
        return
    S.EXTRA[JID] = ["src/explore_e4f_gen4.py", "results/explore_e4d_llama.csv", "results/explore_e4d_llama.json"]
    S.spec(JID, PRIORITY, math.ceil(p["seconds"] / 60), ".venv/bin/python -B src/explore_e4f_gen4.py score",
           [f"results/{JID}.csv", f"results/{JID}.json"],
           "EXPLORE_CARDS.md E4f, Advisor revision (pre-data): generated approve rates; own - user, own - merged, "
           "own - Noted (rung 0, no bar). Output: registry row, checked against the raw files.",
           ["HELD: main moves it to pending/ after G3. One job, one model. The run log holds progress only. A job that "
            "dies after its CSV: src/explore_e4f_gen4.py analyze (CPU).", "CARD: " + S.card("E4f"),
            f"CAP: {G.CAP_S // 60} min of job time from score() entry, checked between wordings; N < 12 makes no reading.",
            f"est: {p['seconds']:.0f} s for {p['generations']} generations at an UNVERIFIED {STEP_S * 1000:.0f} ms per "
            f"decode step; {p['worst_seconds']:.0f} s if a step costs a full forward."])


if __name__ == "__main__":
    main()
