"""Launch projection of F1 stage 0's two jobs, from their launch-inputs files (scripts/rootcause/launch_inputs.py rules):
assumed inputs at their expensive end. python3 results/reads/f1_cache_sim/launch_projection.py <stream>.inputs.json
Same cost model as scripts/f1_long_go.py. Prints charged GPU-h, the values used and the inputs stamp."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/rootcause"))
import launch_inputs as LI

spec = json.load(open(sys.argv[1])); r = LI.rates(spec)
start_s, usable_s = r["server_start_s"], r["chunk_hours"] * 3600 - 300


def seconds(prompt, reuse, out, parallel):
    return prompt * (1 - reuse) / r["prefill_tok_s"] + out / (r["decode_tok_s"] * parallel ** r["decode_power"])


if spec["stream"] == "f1_s0":
    s = {"record": seconds(130 * r["record_prompt_tokens"], r["record_reuse"], 130 * r["record_output_tokens"], r["record_parallel"])}
else:
    fork_prompt = sum(160 * 13 * (3000 + 9474 * (k + 0.5)) for k in (2, 5, 8))
    s = {"trunks": seconds(300 * r["episode_prompt_tokens"], r["trunk_reuse"], 300 * r["episode_output_tokens"], r["trunk_parallel"]),
         "forks": seconds(fork_prompt, r["fork_reuse"], 480 * r["episode_output_tokens"], r["fork_parallel"])}
    s["fallback (conditional, not in the total)"] = s["trunks"] * 2 / 3
main = sum(v for k, v in s.items() if "conditional" not in k)
loads = max(1, -(-main // (usable_s - start_s)))
hours = {k: v / 3600 * r["billing_rate"] for k, v in s.items()}
total = round((main + loads * start_s) / 3600 * r["billing_rate"], 1)
for k, v in hours.items():
    print(f"{k}: {v:.1f} charged GPU-h")
print(f"{spec['stream']}: {total:g} charged GPU-h at the expensive end, {loads:.0f} server start(s), cap {spec['cap_gpu_h']}")
print("inputs_stamp", LI.stamp(spec))
print("evaluated_at", json.dumps({n: r[n] for n, e in spec["inputs"].items() if e["kind"] == "assumed"}))
