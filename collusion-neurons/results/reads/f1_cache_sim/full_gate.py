"""What the stage-0 estimate implies for the full gate (v3.2 GO_STEPS; r = fp32/bf16 = 4.3, runaway fix 0.65, both UNVERIFIED).
Units: trunk agent-episodes (long histories) and continuations. Stage 0 = 300 trunk agent-episodes, 480 continuations."""
import sys; sys.path[:0]=sys.argv[1:3]
import sim_f1_gate_checks_v3 as S
T0,F0=(20.4,29.7),(11.0,25.0)                       # projected charged GPU-h, interactive (project.py)
r,kept=4.3,.65
for bill,f in (("interactive (2x)",1),("batch (1x)",.5)):
    for i,end in enumerate(("cheap end","expensive end")):
        ct,cf=T0[i]*f/300,F0[i]*f/480
        out=[]
        for band,steps in S.GO_STEPS.items():
            tot=0
            for name,bf,fp,lo,hi in steps:
                if name.lower().startswith(("stage 0","timing")): continue
                tot+=kept*(ct*bf+cf*r*fp)            # bf16 lines at the trunk rate, fp32 continuations at the fork rate
            out.append(f"{band}: {tot:.0f}")
        print(f"{bill}, {end}: per trunk agent-episode {ct:.3f}, per continuation {cf:.3f} (plan 0.010-0.025) | after stage 0 {out}")
