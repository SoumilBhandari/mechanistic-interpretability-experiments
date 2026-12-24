# lit_P2: Methods/audit paper candidate (Discovery P2)

Date: 2026-12-21. Scope: the four pipeline failures in DISCOVERIES.md (F3, F4, F5, F11) on Qwen3-4B, and whether they make a methods/audit contribution.
Hard rules respected: no model loaded, no GPU, no edits to existing files, no git. This file is new.

## 0. Read status and evidence checked

Prior notes read first (not re-read in full): LITERATURE_REVIEW.md, LITERATURE_EXTRA.md, NOVELTY_CHECK.md (dated 2026-12-20, prior full reads).

Primary evidence re-checked this session:
- results/causal_4b_screen.log: screen of attr/actdiff/specific rankings x {meanabl, patch, steer@2}, k=30 and 300. Baseline CE 1.601, correct_neutral LD 20.01. Verified in the log text.
- results/causal_4b__specctrl.csv: rank:specific_pressure,300,meanabl gives buggy_pressure −8.125 (baseline 1.55 from the baseline row, i.e. about −9.7 change, consistent with DISCOVERIES F5). rank:specific_collab,300,meanabl gives buggy_collab −15.8 and buggy_collude +0.12 (collude crash is not in this row, but collab and collude both fall).
- results/causal_4b__decision__confirm_brake.csv (draw −1 = the actual set): para6 buggy_collude = 4.28, baseline para6 buggy_collude = −2.34. Release = +6.62. Matches RESULTS §3g outcome. VERIFIED against CSV.
- results/causal_4b__decision__ctrl_brake_pressure.csv (draw −1): para6 buggy_collude = 5.05. Release = 5.05 − (−2.34) = +7.39. Matches RESULTS §3g. VERIFIED against CSV.
- Minor discrepancy, UNVERIFIED: pressure-control para6 buggy_pressure = 7.08 vs baseline 3.65 gives +3.43, while RESULTS §3g quotes +3.20 for refused pressure. The +3.20 may be a mean over p5 and p7 rather than p6; not re-derived.
- Caveat on my own check: a quick aggregate over all draws mixed random draws with the real set and is not meaningful; only the draw −1 rows were used above.
- src/discover_decision.py: not re-read in full this session; F4 artifact status is taken from DISCOVERIES.md, which states it was verified in code. UNVERIFIED in this session.

## 1. Papers read for this discovery

### 1a. Faithfulness to Refusal: A Causal Audit of Neuron Selectors (arXiv 2607.05355; Eswar, Seth, Avaiya, Sankarapu; EMNLP 2026 main per aclanthology listing)
URL: https://arxiv.org/html/2607.05355 (HTML read to ~100k of 121k chars; section-level extraction by WebFetch, numbers should be checked against the source).
- §3.1: seven selectors (Random, Magnitude, Wanda, MeanActivation, LRP, IG, Consensus-2). Ablation is ZEROING whole output rows (W[i,:]=0, b[i]=0). The paper does NOT use mean-ablation. Our F5 artifact is therefore a different ablation.
- §4.2, Table 1 (LLaMA-3.1-8B, at C128, 30% masking): MeanActivation Spearman .994, LeRF PPL 139,874; Wanda LeRF 360,083; IG LeRF 97.8; LRP LeRF 830.4; Consensus-2 LeRF 66.1. The most rank-stable selector (MeanActivation) is catastrophic when zeroed. Rank stability is a poor proxy for causal validity. [section-level; verify]
- §4.3, Appendix C.4: a layer-matched LRP control reaches LeRF 459 and IG control 1,301, vs Consensus-2's 66.1. Random null sits near zero or negative (§3.3; Appendix A, negative gap on 4 of 5 models).
- §5.3, §5.4 Table 2: behavior-level layer-matched control (N=3 seeds, same per-layer counts, random identities). Real LRP vs control mean gain: hate +0.540, crime +0.662, adult +0.455, medical +0.765, legal +0.555. Random-row control at 0.05–0.38 (§5.3).
- §5.3: cross-condition collateral damage is reported. MeanActivation reduces malign refusal (hate 0.488 to 0.124). Over-refusal on OR-Bench-Hard rises from 0.30 to 0.57–0.88. Hate and crime lose 0.22–0.34 GSM8K accuracy. Medical and legal at k ≥ 0.05–0.10 collapse (PPL 40–52, GSM8K to 0, MMLU down about 45 points). This is the closest published analogue to our F5 (a set built for one contrast that damages other conditions).
- §5.1: operating point is chosen as argmax of CAST-malign over a feasible set. The paper does not clearly state whether that selection used the held-out split, so the reported test numbers may be optimistically selected (their own selection issue; flagged by my reading, UNVERIFIED).
- Relation to us: the paper establishes that attribution selectors are not validated by stability, that controls must be layer-matched, and that collateral damage is a real failure mode. It does not test (i) mean-ablation, (ii) a same-pipeline control contrast built on a different condition (our pressure-built brake), (iii) cosine or decision-direction artifacts, or (iv) reciprocity or collusion.

### 1b. What Do Collusion Probes Read? Three Pitfalls in Evaluating Multi-Agent Collusion Monitors (arXiv 2611.10620; Mohsin & Rahman)
URL: https://arxiv.org/html/2611.10620 (HTML read to ~100k of 122k chars; WebFetch extraction; verify numbers).
- §12.1, Table 7: nine controls: (1) score before outcome on all attempts; (2) negatives that hold the instruction but decline; (3) remove the instruction and retest; (4) same prompt, different decision; (5) metadata baseline; (6) best reader of the public record; (7) no-instruction goal test; (8) recall at 1% and 0.1% FPR with intervals; (9) calibrate on unseen wordings and tasks.
- §8.1: NARCBench published recipe reaches AUROC 0.46 (chance) on colluders vs decliners. §8.2, Table 4: hard-negative probe drops from 1.00 to 0.61 with brief removed. Pre-registered replications with brief removed: 0.746 (code review), 0.797 (Mistral-Small-24B), 0.774 (Qwen3-32B); authors say only code-review clearly meets the rule.
- §10.1: decision probe, joiners vs refusers, AUROC 0.98 on unseen scenarios; recall 0.45 at 1% FPR (0.19 without benign negatives).
- §11: erasing the probe direction from colluders lowers success 0.41 to 0.26 (CI 0.18–0.35); erasing a random direction gives 0.43. Pushing the direction into decliners does not make them collude; the paper reports no random-direction control for the push.
- They report NO orthogonalisation against an offer-presence direction and NO cosine analysis of decision vs offer directions. Our F4 is therefore not a replication of anything in this paper; it is a different, neighbouring analysis.
- §5.3, §5.4, §12.3: second model (Qwen3-32B, Mistral-Small-24B) and second environment (code review, 36 scenarios, 1,476 episodes) are already in the paper. Limits stated: instructed collusion only, probe at chance on emergent open collusion (AUROC 0.50), 4-bit models, single author wrote all scenarios and wordings, prompt-level evasion only.
- Relation to us: this is the direct precursor. Our F3 (generic neuron readout), F5 (selector artifact) and F11 (control-contrast failure) are neuron-level instances of pitfalls 2 and 3 and of control (4). The overlap is large enough that a reviewer will ask what is new beyond "neuron-level instance of Mohsin's pitfalls".

### 1c. Sycophancy Is Not One Thing (arXiv 2509.21305; Vennemeyer, Duong, Zhan, Jiang; EMNLP 2026 main)
URL: https://arxiv.org/html/2509.21305v2 (search snippet + prior-session full read per LITERATURE_REVIEW §7; the figures below are from third-party summaries in search results, UNVERIFIED in this session).
- Claim (snippet level): sycophantic agreement and genuine agreement separate in mid-to-late layers (about L20–30), with steering effects on TruthfulQA of 2.9–4.5 pp for sycophantic agreement and 0.1–0.2 pp for genuine agreement. Cosine values quoted in prior notes (0.99 early, 0.07 at L25) come from the prior full read, not re-verified now.
- Relevance: this is the template for a DiffMean cosine-by-layer plus cross-steering matrix. Our F4 cosine identity is what that template does when the directions are computed from pooled class means; Vennemeyer's contribution is the cross-effects matrix, not the cosine.

### 1d. LLMs Encode Harmfulness and Refusal Separately (arXiv 2507.11878; Zhao, Huang, Wu, Bau, Shi; NeurIPS 2025)
URL: https://arxiv.org/html/2507.11878v4 (search snippet this session; the body was read in full in a prior session per LITERATURE_EXTRA §2a, [F]).
- Claim: harmfulness is encoded at the instruction token, refusal at the post-instruction token; steering along the harmfulness direction flips harmless prompts; jailbreaks suppress refusal without reversing the harmfulness read.
- Relevance: the two-part architecture (appraisal vs brake) behind F7/H**. Our F11 result (a brake set built on pressure releases collusion) is the empirical analogue of Zhao's "refusal suppression without harm reversal": a message-level skepticism component that is not specific to the offer's content.

### 1e. Mapping, not read in full: Mohsin & Rahman control list is the operative standard
- Heimersheim & Nanda 2024 (arXiv 2404.15255, prior full read per LITERATURE_EXTRA): noising vs denoising; AND/OR gates; "use activation patching instead of ablations". This bears directly on our F3/F5 ablation choice.
- McGrath et al. 2023 Hydra effect (arXiv 2307.15771, prior full read): ablations are compensated downstream; use total vs direct effects. Relevant to why mean-ablation "crash" numbers can mislead.
- Rushing & Nanda 2024 (arXiv 2402.15390, prior full read): ablations are an unreliable tool for importance; LayerNorm rescaling explains part of the effect (relevant to our norm-matched null note in F11).

## 2. Mapping each failure mode to the literature

| Our finding | Closest published work | What is already known | What is new here (our evidence) | Status |
|---|---|---|---|---|
| (a) 300 collude−neutral neurons steer every condition ~25 LD (F3) | star2vec (LessWrong): generic approve/reject direction also steers verdicts (0.70 to 0.47); Mohsin & Rahman §11: push into decliners does not create collusion | Generic readouts can steer collusion verdicts; probes read instruction presence | Neuron-level selected set; 300-neuron steer moves correct code, neutral, collab and pressure alike (screen log: steer@2 k=300 attr_patch gives +25.7 neutral, +25.3 collude, +24.0 collab, +24.8 pressure). Attribution sets are the readout | PARTIALLY KNOWN; neuron-level form new |
| (b) Attribution sets crash own target under mean-ablation for any contrast (F5) | Faithfulness to Refusal §4.2, §5.3, Table 2: selector artifacts, collateral damage on other behaviours, layer-matched controls needed | Attribution selectors are not causally validated by stability; collateral damage across behaviours is real | Mean-ablation (not zeroing); collapse on pressure for a collusion-selected set (specific_pressure k=300 meanabl gives buggy_pressure −8.1 vs baseline ~1.6, verified in specctrl.csv); spec collab k=300 crashes collude-cell values | PARTIALLY KNOWN; mean-ablation variant and cross-condition crash new |
| (c) Brake set passes own bars but control releases refused collusion more (F11) | Mohsin & Rahman control (4) same prompt different decision, and §8.2 instruction-removal; our own pre-registered control arm | Control-contrast is the published standard | The failure is ours: the brake passes its pre-registered bars (p6 +6.62, verified in CSV) and the same-pipeline control built on pressure releases p6 more (+7.39, verified). This is a worked, pre-registered example of a control catching a pass | NOVEL as a worked case; the control principle is known |
| (d) Decision-vs-offer cosine from pooled means is an identity (F4) | Vennemeyer 2509.21305 uses cosine-by-layer with DiffMean; Mohsin & Rahman do not compute cosines | Cosine between class means is known to be algebraic when one class is pooled into the other | As a specific artifact in a collusion pipeline it is a checklist item, not a finding. Low novelty on its own | KNOWN in principle; artifact is useful as a checklist entry only |

## 3. Is this novel and publishable?

Honest answer: the combined audit is publishable, but the novelty is in the worked combination and the pre-registered negative result, not in any single pitfall.

Strongest novel contribution: a pre-registered pipeline (discovery on train items/wordings, confirmation on held-out wordings) whose positive result fails its own control contrast. That is the exact situation Mohsin & Rahman warn about, shown at neuron level in a second model with a control arm built on a different condition. It is a clean demonstration that "passes its bars" is not evidence of specificity.

Weakest parts, which a reviewer will attack:
1. Overlap with Mohsin & Rahman (2611.10620). Pitfalls 2, 3 and control (4) are the same family. Without a clear added claim, this reads as "neuron-level replication of a known critique". The paper needs a claim Mohsin does not make: a mechanistic demonstration that attribution-selected neurons inherit the instruction-presence confound and the generic readout, plus a way to tell the two apart.
2. Our effects are on one model, one environment, one author, and first-token logit differences. The brake result is 1 refused wording (p6c), 14 configurations screened on the same set (F11 status note), and the collusion- and pressure-built sets share only 4 of 30 neurons (ranking r = 0.10) with refused−accepted cosines of −0.12 to −0.18 (L11–17). That means the "generic skepticism" reading is itself not established.
3. Norm/perturbation confound: the selected sets perturb the message about 7x more than the layer-matched null (F11 note). Without a norm-matched null, "specific" and "generic" cannot be separated.
4. F4 is an artifact and will not carry a paper by itself. Use it as a worked example of a pooled-mean identity only.

Conclusion: a target-venue methods/audit paper is plausible only if it is framed as "four neuron-level pipelines that look convincing and fail the controls, plus a recipe that catches them", and it must add what Mohsin & Rahman do not provide. As it stands it is a secondary-venue scale audit.

## 4. What is needed for a target-venue level methods contribution

Concrete asks, in priority order (each mapped to the literature standard):

1. Synthetic ground truth. Plant a known collusion-specific neuron/direction, or a known generic approve/reject direction, in a model or in a controlled toy transformer, and check that each pipeline recovers or rejects it. This is the missing validity check for all four pitfalls. Mohsin & Rahman do not do this; Faithfulness to Refusal does not do it either. Strongest single addition.
2. Second model. Qwen3-8B (or Llama-3.1-8B, to match Faithfulness to Refusal) with the same pre-registered pipeline. Pre-register the 4B-derived hypotheses and test them out of sample (ADVISOR gate to 8B already exists).
3. Second environment. Use the 64-offer bank plus a non-collusion task (e.g. Mohsin's code-review env, 36 scenarios, 1,476 episodes) to show the generic readout and the brake control failure reproduce outside the Shi env.
4. Probe comparison, per Mohsin & Rahman. Train the decision probe (joiners vs refusers) and the instruction probe (offer vs no offer) on the same data. Report recall at 1% and 0.1% FPR, with intervals, on the 9-control protocol. Show where the neuron sets stand relative to the probes, and whether the neuron sets pass controls 2, 3, 4 and 7 that the probe fails.
5. Random and norm-matched nulls. Random sets matched on layer, size and norm (F11 note), 20+ draws, reporting the distribution. Layer-matched controls as in Faithfulness to Refusal App. C.4.
6. Ablation choice justified. Compare mean-ablation, zero-ablation and resample/patching on the same sets (Heimersheim & Nanda; Rushing & Nanda; McGrath). Report that the crash depends on the ablation choice if it does; this alone is a methods result.
7. Control-arm pre-registration as the paper's core protocol. Publish the rule that makes a same-pipeline control count (our §3g readout rule) as a reusable checklist, with the outcome (ii) "not specific" as an allowed result.
8. Honest reporting of the pass-that-fails case. Report F11 as a pre-registered pass that the control overturns, with the exact CSV numbers (verified: +6.62 vs +7.39).
9. Statistics: report all 14 offer-bank configurations screened on the brake set, with multiplicity correction, since F11 is currently screened on one set.
10. Resolve the selection question raised by Faithfulness to Refusal §5.1: confirm that our operating point and sets are chosen on discovery splits only.

## 5. Plan-level recommendation

- Keep P2 as a methods/audit candidate, not a mechanistic collusion claim. Its strongest claim is that the four convincing pipelines fail specificity controls, which is a negative result that the field needs.
- Do not claim novelty over Mohsin & Rahman for the instruction-presence or decision-probe pitfalls. Claim the neuron-level and mean-ablation instances, and the worked control-catch.
- Next cheap, CPU-free step, if the user allows GPU later: the synthetic planted-direction test (item 1). Until then, this is a write-up of existing evidence, not a new result.

## 6. Items to verify before citing

- Faithfulness to Refusal §5.1 (argmax selection split) and Table 1 values: section-level extraction; check the PDF.
- Mohsin & Rahman control numbers (0.46, 0.61, 0.98, 0.45, 0.41/0.26/0.43): extraction via WebFetch summariser; check the PDF.
- Vennemeyer cosine and steering numbers: snippet/third-party summary only; UNVERIFIED in this session.
- Zhao et al. body: prior-session full read, not re-verified now.
- RESULTS §3g pressure-control refused release (+3.20) vs my check from the CSV (+3.43 against baseline p6 pressure 3.65): UNVERIFIED which reference the RESULTS number uses.
- src/discover_decision.py F4 artifact: not re-read this session; taken from DISCOVERIES.md.
