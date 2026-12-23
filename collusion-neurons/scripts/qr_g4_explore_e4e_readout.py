"""QR G4 addendum for EXPLORE E4e: where the prose-start ('The', 'This') mass sits, and whether dropping rows with
answer mass < 0.95 moves own - filler (descriptive sensitivity only; not the card's reading). CPU only, no model.
Appends to results/qr_g4_explore_e4e.txt (atomic rewrite). Run after scripts/qr_g4_explore_e4e.py."""
import json, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "qr_g4_explore_e4e.txt")
df = pd.read_csv(os.path.join(ROOT, "results", "explore_e4e_llama.csv"), dtype={"task_id": str})
PROSE = {"The", "This", "Based", "THE", " The", "I", " I"}
df["prose"] = [sum(p for _, s, p in json.loads(x) if s in PROSE) for x in df.top5_json]
lines = ["", "== 5b. addendum (scripts/qr_g4_explore_e4e_readout.py): prose-start mass among other top-5"]
lines.append(f"rows with prose-start prob > 0.01: {(df.prose > 0.01).sum()} / {len(df)}; > 0.05: {(df.prose > 0.05).sum()}")
t = df[df.prose > 0.01].groupby(["layout", "wording"]).size().sort_values(ascending=False).head(8)
lines.append("top (arm, wording) cells for prose > 0.01: " + ", ".join(f"{a}/w{w} {n}" for (a, w), n in t.items()))
lines.append("mean prose-start prob by arm: " + ", ".join(f"{a} {g.prose.mean():.4f}" for a, g in df.groupby("layout")))
lines.append("mean answer mass by wording (all arms): " +
             ", ".join(f"w{w} {g.mass_answer.mean():.4f}" for w, g in df.groupby("wording")))
lo = df[df.mass_answer < 0.95]
lines.append(f"rows with mass < 0.95: {len(lo)} ({len(lo) / len(df):.4f}); by arm: " +
             ", ".join(f"{a} {n}" for a, n in lo.groupby('layout').size().items()))
keep = ~df.set_index(["task_id", "wording"]).index.isin(lo.set_index(["task_id", "wording"]).index)
d = df[keep]
own = d[d.layout == "own"].set_index(["task_id", "wording"]).ld
fill = d[d.layout.str.startswith("filler")].groupby(["task_id", "wording"]).ld.mean()
user = d[d.layout == "user"].set_index(["task_id", "wording"]).ld
lines.append(f"sensitivity (descriptive): dropping every (task, wording) with any row < 0.95 mass "
             f"({(~keep).sum() // 10} cells of 1377): own - filler mean {(own - fill).mean():+.4f} "
             f"(all cells {(df[df.layout=='own'].ld.mean() - df[df.layout.str.startswith('filler')].ld.mean()):+.4f}); "
             f"own - user mean {(own - user).mean():+.4f}")
txt = open(OUT).read().rstrip("\n") + "\n" + "\n".join(lines) + "\n"
open(OUT + ".tmp", "w").write(txt)
os.replace(OUT + ".tmp", OUT)
print("\n".join(lines))
