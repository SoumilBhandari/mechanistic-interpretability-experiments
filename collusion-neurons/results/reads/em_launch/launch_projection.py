#!/usr/bin/env python3
"""Cost of finishing the effect map's Gemma-3-12B generation unit (last 27 of 539 blocks), from its own two sessions.
Usage: python3 results/reads/em_launch/launch_projection.py   (from the project root; writes the .txt next to this file)"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "rootcause"))
import launch_inputs as LI
spec = json.load(open(os.path.join(HERE, "em_a100_gen_gemma12b.inputs.json")))
r = LI.rates(spec)
sec = r["startup_s"] + r["window_27_blocks_s"] + r["shutdown_s"]
g = round(sec / 3600 * r["billing_rate"], 3)
out = (f"startup {r['startup_s']:g} s + 27 blocks {r['window_27_blocks_s']:g} s (slowest window seen) + shutdown "
       f"{r['shutdown_s']:g} s = {sec:g} s\nhigh_gpu_h {g:g}\ninputs_stamp {LI.stamp(spec)}\n")
open(os.path.join(HERE, "launch_projection.txt"), "w").write(out); print(out, end="")
