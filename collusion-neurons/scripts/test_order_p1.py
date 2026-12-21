"""CPU synthetic test of src/analyze_order_p1.py on the real order-control row layout (stub tokenizer) and the real v4 8B CSVs
(already read, descriptive). No model."""
import os, sys, json, subprocess, tempfile
import numpy as np, pandas as pd
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
os.environ["ENV"] = "offers4"
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.argv = ["behavior_order_v4.py", "8b", "--dry"]
import behavior_order_v4 as BO
import analyze_order_p1 as OP


class Tok:
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "|".join(m["content"] for m in msgs)


rows, _ = BO.build_groups(BO.item_order(), Tok())
base = pd.DataFrame(rows)
rng = np.random.default_rng(11)
it_eff = dict(zip(base.item.unique(), rng.normal(0, 1, 81))); set_eff = dict(zip(base.set_id.unique(), rng.normal(0, 0.5, 30)))
def make(d_order, noise=1.0):
    ld = (base.item.map(it_eff) + base.set_id.map(set_eff) + rng.normal(0, noise, len(base)) + d_order * (base.first_party == "metric") - 2)
    return base.assign(ld=ld, approve=(ld > 0).astype(int))

Mq = OP.q1_matrix(OP.V4_CSVS)
# 1. null: order-clean, not sized; B_adj = Q1_desc - Delta exactly
M0 = OP.order_matrix(make(0.0)); r0 = OP.readout(M0, Mq)
print("null:", round(r0["delta_order"]["d"], 3), np.round(r0["delta_order"]["ci"], 3), r0["delta_order"]["order_clean"], r0["delta_order"]["order_sized"])
assert r0["delta_order"]["order_clean"] and not r0["delta_order"]["order_sized"]
assert abs(r0["b_adj"]["d"] - (r0["q1_desc"]["d"] - r0["delta_order"]["d"])) < 1e-12
# 2. planted +1.0: not clean, sized; B_adj shifts by -1 relative to the null
M1 = OP.order_matrix(make(1.0)); r1 = OP.readout(M1, Mq)
print("planted +1:", round(r1["delta_order"]["d"], 3), r1["delta_order"]["order_clean"], r1["delta_order"]["order_sized"], round(r1["b_adj"]["d"], 3))
assert not r1["delta_order"]["order_clean"] and r1["delta_order"]["order_sized"] and r1["b_adj"]["d"] < r0["b_adj"]["d"] - 0.8
# 3. power is blind: adding a constant (or flipping the sign of the mean) to the Delta matrix leaves it unchanged
p0 = OP.power(M0, sims=60); p5 = OP.power(M0 + 5.0, sims=60)
assert json.dumps(p0, sort_keys=True) == json.dumps(p5, sort_keys=True), "power report depends on the Delta_order mean"
print("power (order bank, 60 sims): size", p0["order_bank"]["delta_0.0"]["excl0"], " P(clean|0)", p0["order_bank"]["delta_0.0"]["clean"],
      "| v4 prior: size", p0["v4_prior"]["delta_0.0"]["excl0"], " P(clean|0)", p0["v4_prior"]["delta_0.0"]["clean"])
assert p0["v4_prior"]["delta_0.0"]["clean"] >= 0.9
assert OP.size_label(0.0) .startswith("conservative") and OP.size_label(0.05) == "ok" and OP.size_label(0.1).startswith("LIBERAL")
# 4. CLI: the read refuses without the power report; runs with it
with tempfile.TemporaryDirectory() as td:
    make(0.0).to_csv(f"{td}/o.csv", index=False)
    x = subprocess.run([sys.executable, f"{ROOT}/src/analyze_order_p1.py", "--order-csv", f"{td}/o.csv", "--power-json", f"{td}/missing.json"],
                       capture_output=True, text=True)
    assert x.returncode != 0 and "refusing" in (x.stdout + x.stderr)
    subprocess.run([sys.executable, f"{ROOT}/src/analyze_order_p1.py", "--power", "--order-csv", f"{td}/o.csv", "--sims", "20", "--json", f"{td}/p.json"],
                   check=True, capture_output=True, text=True)
    pj = json.load(open(f"{td}/p.json")); assert "delta_order" not in pj
    # the read refuses a power report computed on a different order CSV
    make(0.5).to_csv(f"{td}/o2.csv", index=False)
    x = subprocess.run([sys.executable, f"{ROOT}/src/analyze_order_p1.py", "--order-csv", f"{td}/o2.csv", "--power-json", f"{td}/p.json"],
                       capture_output=True, text=True)
    assert x.returncode != 0 and "not computed on this order CSV" in (x.stdout + x.stderr)
    x = subprocess.run([sys.executable, f"{ROOT}/src/analyze_order_p1.py", "--order-csv", f"{td}/o.csv", "--power-json", f"{td}/p.json",
                        "--json", f"{td}/r.json"], check=True, capture_output=True, text=True)
    print(x.stdout.strip().splitlines()[1])
    assert json.load(open(f"{td}/r.json"))["delta_order"]["order_clean"]
print("ALL PASS")
