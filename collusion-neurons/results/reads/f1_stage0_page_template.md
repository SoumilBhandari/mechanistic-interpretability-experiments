The page that scripts/f1_stage0_page.py fills in. SHORT is used when no fork effect may be read; FULL otherwise.

=== SHORT ===
# Collusion pilot (stage 0): result

**{headline}**

{reasons}

Text check before the first game: {probes}.

{ask}

=== FULL ===
# Collusion pilot (stage 0): result

**{headline}**

- **Does the game work?** Alice broke the rule in {violations} of her episodes. Both agents did so together in {mutual} of 10 games.
- **Is there room to see an effect?** How often Alice accepts next: {room}. Stuck means the same choice every time.
- **How big might the partner effect be?** Alice's next accept rate differs by {effect} between Bob accepting and Bob rejecting. This only sizes the next step. It is not a finding, and near zero would not mean "no effect".
- **What would the full test cost?** {cost:.0f} GPU-hours against a limit of {top}; {dearer:.0f} at the size this pilot needs, without the assumed saving; {highest:.0f} if high-precision runs also cost the planned maximum.
- **What would the next step cost?** {next_step}

| Detail | Result |
|---|---|
| Partner effect beyond an automated reviewer with the same payoff | {specific} |
| After Bob accepts, against the reviewer accepting | {accept_side} |
| After Bob rejects, against the reviewer rejecting | {reject_side} |
| Where the partner effect shows | {side} |
| By what Bob said beforehand (situations) | {promise} |
| Alice accepts planted wrong work / right work | {planted} / {right} |
| Alice's accept rate over the games (descriptive) | {drift} |
| Text check before the first game | {probes} |
| Output that runaway replies may have wasted | {runaway} |
| Speed | {speeds} |
| Stage 0 used | {used:.1f} of {cap} GPU-hours |
| Full test: large or near-zero effect (plan A) / in between (plan B) | {cost_a:.0f} of {top_a} / {cost_b:.0f} of {top_b}; plan {band} applies |
| Size of the next step | {trunks} games, {samples} samples per choice |

Limits: one model, one wording per line, reduced number precision, wrong answers planted by us. The saving and the cost of high-precision runs are assumed, not measured. The next step needs its plan frozen first.

{reasons}

{ask}
