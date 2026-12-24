# Novelty audit: the B8′ line (own-turn / role leniency in code-review judges)

Researcher, 2026-12-23. No model was run.
- **Method:** step 0 grep (lit_E_RESULTS.md and lit_B8_SELFCOLLUSION.md were the base); a Haiku sweep (32 queries: mech-interp, safety/refusal, prompt-injection and judge-bias vocabularies, plus citation searches on 2603.04582, 2507.02778, 2611.03198, 2610.16717 and 2611.40519); two Sonnet full-text waves (14 papers); the paper-plan session's full reads of 2610.16717 and 2612.27167 (shared note paperA_reads_paperplan.md); and an opus-critic adversarial pass (13 searches of its own, every id fetched).
- **Scope:** "OPEN" means not found in these. Google Scholar was not searched.

## Verdict: NARROWED

**Surviving claim** (conditional on mechanism stages A and B):
> For a fixed bugged code sample in Qwen3-8B, changing only the role in its message header raises the first-token APPROVE − REJECT logit difference. Single-block patches at that header and at the code tokens each restore and remove part of this gap, beyond norm-matched random patches, with much of the lift shared by a system header.

**Not ours to claim:**
- the role-only, fixed-boundary contrast with causal edits (2610.16717);
- own-turn placement raising code approval (2603.04582);
- merged and "Noted." baselines (2611.40519);
- header/template tokens as causal sites in general (2502.13946);
- "the decomposition is new". Say "this combination, on code".

## Components
| Component | Status | Decisive citation |
|---|---|---|
| Role-only swap, fixed boundaries, causal edits | TAKEN | 2610.16717 (assistant/user/system message, removal and installation edits, random controls; outcome is authorship; edits "never on the role header") |
| Own turn raises approval of bad code | TAKEN as behaviour; PARTLY for the one-token version | 2603.04582 (layouts differ); 2507.02778 ("only the role header differs", but its internal arm continues the turn) |
| Patching template/header tokens | PARTLY | 2502.13946 App. B (every layer × final template positions; harmful vs harmless, so the header text is identical in both runs; no random control) |
| Patching the header whose role was swapped | OPEN | none found |
| Code-position patch for a role effect | PARTLY | 2507.02778 (role direction at the last error token, Llama-3.1-8B and Qwen2.5-7B); 2610.16717 edits message text |
| APPROVE−REJECT readout under a role swap, with patching | OPEN | 2612.27167 has the readout with no role contrast |
| System / "Noted." / merged / empty baselines | PARTLY | 2611.40519 (merged, "Noted.", boundary-only; API models; behaviour only); 2610.16717 (system). Open: the combination on code, and the empty arm |
| Qwen3-8B + Llama-3.1-8B | PARTLY | 2611.03198 patches a one-token (answer) swap layer by layer in both models |

## Problems inside our own claim (from the critic, checked against repo results)
1. **"Beats shuffled controls" is false at the header.**
   - E7 forward real − shuffled is +0.02 (CI covers 0); E7d reverse is +0.002 [−0.027, +0.027].
   - The header site therefore carries a task-general state. At code@19, forward beats shuffled by +0.41.
2. **Patching the header is near-tautological.** It is the only input that differs, so an embedding patch must restore 1 (E7b's gate). The 0.64 at block 10 may only mean "not yet read out".
3. **Llama has no patching data.** Its header is 4 tokens. The Qwen patches are rung 0, bf16, 3 wordings.
4. **The decomposition cuts against "own turn".**
   - Qwen: system − user is 65% of the lift.
   - Llama: own − system covers 0 (+0.18 [−0.01, +0.42]), and own is *below* filler (−0.96 [−1.42, −0.50]).
5. **The frozen CONFIRM is Qwen-only and has no empty arm.** Do not edit it; drop "empty" from confirmatory wording.

## Design changes for DESIGN_MECH_RUNGUP (need a ruling)
1. **Report the header's full layer curve** from the embedding (= 1) downward, as in 2611.03198. The finding is where the effect moves from header to code.
2. **Add Li's closing-token site and the following message.** In 2610.16717 Table D.18, closing tokens dominate removal (−0.73/−0.69/−0.77), while installation there is weak.
3. **Add the 2502.13946 comparison:** patch the request-message header and the final generation header. This tests "the swapped header" against "any template token".
4. **Patch header and code jointly**, and the header with code states frozen. Removals sum to 1.43, so the sites are not additive.
5. **Use a system-header donor as the specificity control.** Shuffled tests task-generality only.
6. **Report answer-first compliance and hooked decodes.** 2610.00054 shows first-token readouts can distort audits; Qwen3-8B leads with a verdict on only 50.6% of pairs in one setting.

## Most dangerous papers
1. **2610.16717 (Li et al.).** Expected review: "Li already isolates the role header with fixed boundaries and edits its effect both ways in more models; this swaps in APPROVE/REJECT, and patching the only differing input is tautological." Our answer: items 1, 3 and 5 above.
2. **2502.13946** for "template tokens are causal".
3. **2603.04582** for the behaviour.
4. **2611.40519** for the baselines.

## Also read (lower threat)
- 2611.03198: one *answer* token swapped and patched.
- 2605.12991: unmatched layouts; the effect depends on the readout.
- 2612.28125: filler "Noted." layout, behaviour only; arXiv stamp vs id mismatch, check before citing.
- 2510.18081: probes on the assistant header, no patching.
- 2603.12277: role probes, tag tokens excluded.
- 2507.11878: template tokens removed; refusal.
- 2510.01228: system vs user conflicts, final-token steering.
- 2601.10387: Assistant Axis.
- 2606.20093: self-preference weak in revision.
- 2607.09803: unreliable.
- 2603.12123: separate review sessions.
- NeurIPS 2026 workshop "Reducing Role Confusion via Activation Steering": abstract only, UNVERIFIED.

## Misses found by this audit
2502.13946 (Feb 2025) should have been caught at the mechanism-design stage. Cause: the refusal/safety vocabulary ("template region") was not searched. Logged in lit_MISSES.md.
