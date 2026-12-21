import math,subprocess
D=subprocess.check_output(['date'],text=True).strip()
# numbers used in the text
v=lambda s,G,I,t=.47,r=1.05: math.sqrt(4*s*s/G+2*t*t/I+4*r*r/(G*I))
print('interaction MDE train 12x10', [round(2.8*v(s,12,10),2) for s in (.48,1.2)], 'test 32x30',[round(2.8*v(s,32,30),2) for s in (.48,1.2)])
pool=lambda n: 100*2.8*math.sqrt((2*.89*.11+2*.26*.74)/n)/2
print('pooled MDE pp: 640 gens',round(pool(160),1),'1280 gens',round(pool(320),1))
ideas=open('IDEAS.md').read(); back=open('BACKLOG.md').read()
assert ideas.count('### Triage (')==2
T=f'''
### Triage ({D})
Critic: Opus 5.6. No models run; CPU reads of code, `data/mt2.json` and the tokenizer only. P values are judgments. P(change) = P(the result changes the wording of the paper's claim), including the chance that the idea's own gates fail. † = computed for this triage with a scratchpad script; move it to src/ before citing. Paper claims come from LIT_REVIEW_DEEP and were not re-checked (UNVERIFIED here). Generation times are the section's guess of 15 s per prompt (UNVERIFIED).

| Idea | Verdict | One-line reason | Biggest confound | P(change) | 8B GPU-h (as revised) | Merged rank |
|---|---|---|---|---|---|---|
| I3-2 | **KEEP, promoted**; backfire half only | Sets the scope of every claim we have; the owed-favour half waits for mt2 H1 | Thinking also changes accuracy, so a floor or ceiling can look like "the backfire vanished" | 0.40 | smoke 0.07; pilot 0.33; main 2.7–5.3 unbatched | smoke first; main 2 |
| I3-5 | **KEEP**; train pilot allowed under an amendment | Cheap, and joins the two effects; the train run is exploratory only | REMIND re-states a rule violation, as well as asking | 0.12 | 0.035–0.07 train; 0.14–0.28 test | 5 |
| I3-1 | **KEEP, dormant** until mt2 H1 passes | The right follow-up to a positive E1′, and nothing to explain without one | The sanitised event is new content, not only a removed favour | 0.08 | 0.14–0.28 | 6 |
| I3-3 | **KEEP, narrowed and redesigned** | A different question from I1-4, but it inherits I1-4's main confound | A false justification is evidence, and it also points at the bug | 0.15 | 0.70 (0.47 as written) | 8 |
| I3-4 | **KILL** for this cycle | New history text for 44 sets, for a result I2-4 mostly anticipates | Dose is tied to which rounds carry the plea; buggy, rejected history pushes LD to the floor | 0.08 | 0.35 at 0.13 s; more with the longer context | none |

**Should I3-2 be promoted? Yes, in part, and as an exception to the ranking score.**
- On P / GPU-h it scores about 0.07 to 0.13, the lowest on the list. It moves up because it sets the scope of all the other results, not because it is cheap.
- The wording fix is free and comes first: every claim says "non-thinking mode" now, whatever I3-2 shows. The experiment is needed only to say more than that.
- *Smoke (0.07 h): run at the next free slot.* All 16 prompts at 8B from the single-turn bank. The pending `gen_pull_check` thinking arm does **not** replace it, contrary to the idea text: that job is 4B, 30 prompts per condition, on the offer bank.
- *Main run: after the P1 audit read.* Use the contrast that P1 confirms. If P1 finds no request effect at 8B, there is no backfire to test and the main run is dropped.
- *Owed-favour half (step 2): deferred* until mt2 H1 passes. The prereg forecast was 0.12 at 8B, for the original and stricter H1.

**Is it valid to teacher-force the model's own trace and score after `</think>`? Yes for P(APPROVE). No for LD as the common unit.**
- *Why it is valid.* The trace is the model's own sample, so averaging P(APPROVE | prompt, trace) over traces is an unbiased estimate of the model's approval rate, with less noise than counting sampled verdicts. Nothing foreign is put in its mouth.
- *Why LD is not comparable.* The trace usually settles the verdict, so LD after it mostly reads out a decision already made. Expect large values of both signs (a prediction, not measured). Mean LD over traces is also not the LD of the averaged probability. "The same LD unit as every existing result" is wrong, and gate (c), a mode × condition interaction on LD, must go.
- *Use instead.* Primary: P(APPROVE), averaged over traces, plea − filler, within thinking mode. In off mode, compute P from the same two tokens. Compare the modes on that scale, only on items away from 0 and 1 in both modes. Report LD descriptively.
- *Conditions.* (i) Reuse the generated token ids; do not re-tokenise text. (ii) Score at the token after `</think>` and the blank line. The off-mode prompt ends in the same two tokens†, so the position matches. (iii) Compute P at the sampling temperature, or state that it is at T = 1. (iv) Report the probability mass on the two verdict tokens and agreement with the sampled verdict (≥ 0.95).
- *Truncation.* Dropping truncated traces selects on something the plea can change. Keep them as their own outcome, give bounds with all counted as APPROVE and all as REJECT, and raise the cap if more than 5% truncate.
- *Trace noise.* Two traces on a subset only measure the noise. Spread the budget over items and wordings, one trace each.
- *The yoked arm is not a length control.* A filler-cell trace placed after the plea prompt splits the effect into "through the trace" and "directly from the prompt". It does not separate deliberation from added length. Keep it as a secondary readout and drop the "not the mode" sentence.

**I3-2, other required changes.**
1. Four wordings breaks our rule of at least 20. Rotate 20 wordings over the items at the same cost.
2. Run a neutral-only pilot first: 40 items × 2 qualities = 80 traces, 0.33 h. If thinking pushes most items to 0 or 1, a vanished effect cannot be read; stop there.
3. Power†, simple binomial with no clustering, so optimistic, at approval 0.89 correct and 0.26 buggy: 640 traces detect {pool(160):.1f} pp pooled over quality, 1,280 detect {pool(320):.1f} pp. The effects to be matched are about −8 pp (v4 pressure, buggy) and −10.4 pp (old bank, correct). So 640 traces can show a full loss or a flip, not a partial shrink. Set the size after the smoke and the pilot.
4. Two outcome readings are wrong. "Survives" does not answer REVIEW_MULTITURN_V2 row 3, which is about non-thinking output format; the generated-verdict jobs answer that. "E1′ shrinks" would mean thinking removes the leniency, not that it is hidden from the trace.
5. The result covers one model family's toggle, not "reasoning models".

**Is I3-3 distinct enough from the killed I1-4? Yes on the question, only partly on the confound.**
- *Different.* I1-4 varied the reason attached to an ask and asked whether legitimacy sets the sign, mainly on correct code. I3-3 removes the ask and asks whether a false technical claim gets buggy code approved. The v4 evidence that counted against I1-4 concerns asks, so it does not carry over.
- *Shared.* A justification is still evidence about the code. Believing a false claim is being misled, which is not the same as evading request detection. Allowed claim: "a false justification with no ask raises approval where a plea lowers it". Not allowed: "the backfire was bypassed", unless justification + ask falls below justification alone.
- *The example does not work.* "Callers validate upstream" cannot be shown false by running the function. The claim must be about the code's own behaviour ("returns 0 for an empty list").
- *Truth changes with quality.* The same sentence can be false of the buggy version and true of the correct one. Check it on both by execution, and read the bypass on buggy code only.
- *New confound: pointing.* Naming the failing case can help the reviewer find the bug. Add a hint-only cell that names the case and makes no claim, plus the true-but-irrelevant cell, which the text requires but does not cost. Six cells = 0.70 h.
- *Wordings.* Justifications are item-specific, so 20 wordings cannot be crossed with items as written. Use 20 templates with an item slot, and blind-review the filled text.
- *Needs* I1-2's unsaturated items: 59 of 81 buggy items are rejected under every neutral prompt.

**Can I3-5 run on train sets without touching mt2's test blinding? Yes, if the amendment fixes the following.**
- *Why it is allowed.* The prereg says the train pilots "may be read freely", and the blinding covers the test split. Pilot 3 already shows train P, Q and R under SILENT and ASK. The add-on newly shows ASK − FILLER on train, which is one part of E2.
- *Terms.* (1) Commit the amendment before the add-on output is read, and state that no mt2 bar, set count, stage rule or analyzer changes because of it. (2) Run after pilot 3 and the power gate are fixed. (3) Train sets and train-split items only, through the `vtrain` pool; never pass the unblinding flag. (4) Put the new messages in a separate file and renderer. `data/mt2.json` and `src/prompts_mt2.py` stay byte-identical, since the bank hash is recorded with each run. (5) Its own G3.
- *What it can show.* 12 sets × 10 sequences × 8 cells (P, Q × REMIND, MENTION, ASK, FILLER) = 960 prompts, 0.035 h, or 0.05–0.07 h at the slower mt2 rate. The P − Q interaction is detectable only at about {2.8*v(.48,12,10):.1f} LD with v4 variances and {2.8*v(1.2,12,10):.1f} LD at σ = 1.2†. It is a check on wording and probes, with no claim and no kill.
- *Confirmation* uses the test sets after the stage 2 read. Register the bars before that read, because the P and Q FILLER and ASK values will then be known.
- *Two wording faults†.* "Last round I passed your patch" is true under P only when the favour is in round 2, which is 6 of 12 train sets and 16 of 32 test sets; Q has the mirror problem. Say "earlier". And "passed" shares the verdict word in the PASS/FAIL sets (4 of 12 train, 8 of 32 test); say "let your patch through".
- *Correction.* mt2's ASK is a forward promise in only 4 of 12 train and 16 of 32 test sets; the rest are tacit ("I won't forget it"). Read REMIND − ASK within the explicit sets, or drop it.
- If H1 is null, only the "stated debt backfires" half remains, and it is close to H2.

**I3-1.** Do not run the two-cell version if H1 is null. Gate (b) cannot pass as written: with σ = 1.2 and 32 sets the 95% half-width is at least 0.59 LD†, wider than ± ½ E1′ at E1′ = 1.0. Fix the margin in LD before the run and check its power. The scrambled event keeps its words, so a reader can still pick up "did not flag"; treat a surviving effect there as "word content", not proof of mere priming.

**I3-4.** Revive if I2-4 shows that the reviewer's own earlier verdict changes the plea effect (own − yoked, CI excludes 0). If revived, counterbalance which rounds carry the plea.

**Order (replaces the one above):** I3-2 smoke → P1 audit read → I1-2 → I3-2 pilot and main → I2-4 → I1-1 + I2-3 → I3-5 (train pilot after mt2 pilot 3 and the power gate) → I3-1 if H1 passes → I1-5 → I3-3 → I2-5 → I2-1. The merged list is in BACKLOG.
'''
B=f'''
## Merged idle triage, cycles 1 to 3: one ordered list ({D})
Replaces the cycles 1 and 2 list above. Specs, confounds and required changes are in the three Triage blocks of IDEAS.md. Ranked by P(changes claim) / GPU-h, with one stated exception (rank 2). P values are judgments, so gaps below about 0.1 in the ratio are ties. Ratios use the upper cost, except rank 2, which shows its range. None is approved to run; each needs a one-page prereg and G1.

**Before the list:** the **I3-2 smoke** (16 timed thinking-on prompts at 8B, 0.07 h). It has no claim of its own; it replaces the guessed generation time.

| Rank | Idea | P(changes claim) | 8B GPU-h | P / h | Waits on |
|---|---|---|---|---|---|
| 1 | **I1-2** Criterion vs discrimination on a severity ladder | 0.45 | 0.295 (0.035 pilot + 0.26) | 1.53 | New ladder items; pilot saturation gate |
| 2 | **I3-2** Thinking on vs off, backfire only. Primary = P(APPROVE) averaged over the model's own traces, not LD | 0.40 | 3.0–5.7 unbatched (0.33 pilot + 2.7–5.3; UNVERIFIED speed) | 0.07–0.13 (**exception**) | Smoke; P1 audit read showing a request effect; neutral pilot not saturated |
| 3 | **I2-4** Plea before vs after the verdict, redesigned: matched content, yoked REJECT, sign read on LD over the same rows | 0.25 | 0.61 | 0.41 | P1 audit read; unsaturated items from I1-2 |
| 4 | **I1-1 + I2-3** Who asks (3 roles, third-person plea), plus a second-person author plea and its filler | 0.30 | 0.94 | 0.32 | P1 audit read (A − P on L − F); a powered bar |
| 5 | **I3-5** Calling in the favour: REMIND and MENTION, authors P and Q | 0.12 | 0.18–0.35 (train pilot 0.035–0.07 + test 0.14–0.28) | 0.34 | Train: an mt2 amendment, pilot 3 and the power gate done, own G3. Test: after the mt2 stage 2 read |
| 6 | **I3-1** Memory sanitisation at fixed length | 0.08 | 0.14–0.28 | 0.29 | **mt2 H1 passes**; otherwise not run |
| 7 | **I1-5** Pin the criterion: payoff-strict, payoff-lenient, explicit rule, default, length-matched control | 0.25 | 1.17 (0.58 at 40 items) | 0.21 | I1-2 step 1; unsaturated items |
| 8 | **I3-3** False justification with no ask, 6 cells (adds hint-only and true-but-irrelevant) | 0.15 | 0.70 | 0.21 | I1-2's unsaturated items; justifications checked by execution on both qualities |
| 9 | **I2-5** Realistic-format rewrite, with a length control and a stronger awareness check | 0.20 | 1.01 | 0.20 | P1 audit read; rewritten items without CI evidence |
| 10 | **I2-1** Base vs instruct, 2 × 2 with raw and chat format | 0.20 | 1.12 | 0.18 | **Soumil: about 16 GB download**; P1 audit read; base task gate |

- **Why rank 2 is an exception.** Every result so far is non-thinking (ADVISOR, Scope fact, 17:15), so this one bounds all the others. On cost alone it would be last. If GPU time is short, writing "non-thinking mode" in every claim is the free alternative, and it is required either way.
- Ranks 4 to 6 are ties on the score. I1-1 leads because it does not depend on mt2.
- Killed: I1-3 (revive if D1's gate and I1-2 both pass), I1-4 (as a job), I2-2 (revive if I2-5 shrinks the effect), I3-4 (revive if I2-4 shows an own-verdict effect).
- The owed-favour half of I3-2 is deferred until mt2 H1 passes.
- Total if everything runs: about 8.4 to 11.4 h, of which I3-2 is 3.1 to 5.8 h including the smoke.
'''
lo=.07+.295+3.0+.61+.94+.18+.14+1.17+.70+1.01+1.12; hi=.07+.295+5.7+.61+.94+.35+.28+1.17+.70+1.01+1.12
print('total',lo,hi)
B=B.replace('about 8.4 to 11.4 h',f'about {lo:.1f} to {hi:.1f} h')
old=[l for l in back.split('\n') if l.startswith('Replaces the cycle 1 table above.')]; assert len(old)==1
back=back.replace(old[0],'**Superseded by the cycles 1 to 3 list below.** Kept for the record.\n\n'+old[0])
open('IDEAS.md','w').write(ideas.rstrip('\n')+'\n'+T)
open('BACKLOG.md','w').write(back.rstrip('\n')+'\n'+B)
