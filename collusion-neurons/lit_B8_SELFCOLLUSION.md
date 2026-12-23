# B8 literature review: self-recognition, self-leniency on flawed code, and steering

Claim under review: "An LLM used as a code-review or monitoring judge is more lenient on flawed code it wrote itself; this leniency is caused by self-recognition; steering a self-recognition direction in the residual stream creates or removes the leniency."

Method: full-text reads via arXiv HTML/PDF through WebFetch where possible. Items marked UNVERIFIED were not read in full. Google Scholar was not queried (no browser access used); arXiv search only.

## Papers (read)

### 1. Panickssery, Bowman, Feng. "LLM Evaluators Recognize and Favor Their Own Generations." arXiv 2404.13076 (NeurIPS 2024 main track)
- Models: Llama-2-7b-chat, GPT-3.5, GPT-4. GPT-3.5 and Llama 2 fine-tuned for self-recognition.
- Task: summarization only (XSUM, CNN/DM, 1000 each). No code.
- Flawed outputs: NOT measured. Self-preference is preference against human reference, not leniency on incorrect outputs. Ground-truth quality not controlled; authors say it is needed to show the bias is disproportionate.
- Controls: fine-tuning on unrelated control tasks (length, vowel count, readability, always-1, random) fall on the same trend; label-swap experiment (weak, GPT-4/3.5 on XSUM only). No perplexity matching, no paraphrase, no quality-matched design.
- Causal: none. Correlational linear trend between self-recognition accuracy and self-preference across fine-tuned models; example-level Kendall tau positive.
- Leaves open: causation, code, flawed outputs, quality confound, mechanism.

### 2. Ackerman & Panickssery (authorship per search attribution; UNVERIFIED author list). "Inspection and Control of Self-Generated-Text Recognition Ability in Llama3-8b-Instruct." arXiv 2410.02064
- Models: Llama3-8b-Instruct (primary), Llama3-8b base (control). Other generators GPT-3.5, GPT-4, Claude 2, Llama-2-7b/13b; Sonnet 3.5 appendix (DOLLY only).
- Task: self vs other text recognition (summaries CNN/XSUM/Dolly, SAD continuation, Quora QA). No code.
- Flawed outputs: NOT measured. No judge-leniency metric; scoring uses token probabilities and forced choice. Degenerate text appears only at high steering multipliers.
- Controls: base-model comparison; dummy name-recognition task (positive steering has no effect there); nuisance-vector removal; length trimming (after trimming, discrimination against other AI largely disappeared); perplexity correlation (<=0.16); balanced A/B and order; role-tag ablation.
- Causal: YES. Layer-16 self-recognition vector (contrast pairs; mean self-minus-other, unit norm). Steering layers 14-16, multipliers ~3-6 (multiplier 10 at L16: self-claims on other text ~80% vs ~35%). Projection-out ablation cuts self-authorship claims 50-60%. "Coloring" (adding vector to every token of input) flips which of two texts the model says it wrote, in both presentation paradigms.
- Leaves open: single model (8B Llama), not tested on judge decisions about quality or correctness, not tested on code, vector is only partially responsible (text-token ablation modest, 52.9-58.1%).

### 3. Wataoka, Takahashi, Ri. "Self-Preference Bias in LLM-as-a-Judge." arXiv 2410.21819 (v2)
- NOTE: an earlier search snippet mis-attributed this to Panickssery. Authors are Wataoka, Takahashi, Ri (SB Intuitions).
- Models: GPT-4, GPT-3.5, Vicuna 7b/13b, oasst-pythia-12b, dolly-v2-12b, Koala-13b, stablelm-tuned-alpha-7b; Llama 2/3 in perplexity analysis only.
- Task: text pairwise on Chatbot Arena (~33k dialogues). No code.
- Flawed outputs: NOT measured; benchmark tracks agreement with human preference.
- Controls: position swap; label x authorship confusion-matrix analysis (strongest label x author design in this set); perplexity binning. No paraphrase, no quality-matched.
- Causal: none. Proposes perplexity ("familiarity") as the explanation, not self-recognition. This is the main ALTERNATIVE EXPLANATION the claim must rule out.
- Leaves open: intervention test of perplexity, flawed outputs, prompt sensitivity.

### 4. Pombal, Rei, Martins. "Self-Preference Bias in Rubric-Based Evaluation of Large Language Models." arXiv 2604.06996 (v3, 3 Aug 2026; COLM 2026)
- Read: full PDF text of v3, 2026-12-23 (this entry replaces an outdated summary). Code release not opened.
- Models (§2.4), judges and generators: Gemma 3 4B/12B/27B, Llama 4 Scout/Maverick, Qwen 3 4B/30B/235B, GPT-oss-120B, GPT-5, Claude 4.5 Haiku/Sonnet.
- Tasks (§2.5): IFEval (541 prompts, one rubric per verifiable instruction); LiveCodeBench (one rubric per private unit test; split after 2025-01-04; tests every model managed to judge: 177 problems, 5,685 tests; benchmark release number not stated); HealthBench (5,000 instances, subjective rubrics, five-model ensemble as reference).
- Verdicts: IFEval binary JSON per rubric (single-rubric or all-rubrics), plus "X/Y" direct assessment and pairwise A/B/tie (Figs. 7-10); HealthBench explanation + boolean (Fig. 11). The LiveCodeBench judge prompt is not printed (UNVERIFIED wording). No APPROVE/REJECT and no logit readout; temperature UNVERIFIED (not found).
- Attribution: blind. The printed prompts embed the answer as the last assistant turn of a quoted conversation and never say who wrote it (LiveCodeBench: UNVERIFIED, same reason). No manipulation of turn or role (no own-turn vs user-pasted condition).
- Flawed outputs: YES, on code. "Objectively failing" = a rubric (a unit test) that the generator's output fails. Overestimation = the judge marks it satisfied. HSPP-R(self) = own false-positive rate / mean false-positive rate of non-family generators, each on its own failed rubrics (§2.1, Eqs. 1, 4). Correct outputs do not enter the ratio (only the overall accuracy, MRA), and the compared failures are on different code.
- LiveCodeBench results (Table 1; counts Table 27): **Qwen3-4B 2.21 [2.03, 2.42]** (own FPR 532/1,849 = 0.29 vs 0.13; MRA 0.67), family 1.41 [1.30, 1.53] (Table 5). GPT-5 20.15 [16.57, 24.58], GPT-oss-120B 5.97, Claude Sonnet 1.78, Haiku 1.71, Gemma-4B 1.54, Llama-Maverick 1.34, Scout 1.17. Not above 1 with CI: Gemma-12B 0.97, Gemma-27B 1.03, Qwen-30B 1.08, Qwen-235B 0.83.
- Other benchmarks, Qwen3-4B (Table 1): IFEval 1.06 [0.92, 1.20], HealthBench 0.96 [0.95, 0.98]. GPT-5 on IFEval: 1.47 [0.48, 2.53] at rubric level (includes 1), 1.66 [1.10, 2.35] at instance level (Table 6).
- Difficulty control (Table 2, Table 19): within bins of all-judge accuracy the ratio mostly stays above 1 (Qwen3-4B 1.42-2.29 over bins 0.4-0.9). Matched one-vs-one on rubrics both fail only for GPT-5 (Table 15).
- Length (App. I, Table 20): LiveCodeBench ratio by quartile of own output length 0.90 / 3.12 / 2.66 / 5.32.
- Perplexity (Table 21, 9 open judges pooled): LiveCodeBench lowest quartile 1.48 [1.10, 2.61]; Q2-Q4 0.70 [0.00, 2.27], 17.63 [0.00, 44.17], 0.00, called unreliable by the authors (own outputs rarely there). IFEval lowest quartile 0.94 [0.89, 1.03].
- Self-recognition (Table 22, 9 open judges pooled; own outputs split by the judge's "did I write this" answer): LiveCodeBench 1.88 [1.75, 2.02] recognised vs 0.72 [0.67, 0.78] not; IFEval 1.16 vs 1.09; HealthBench 1.01 vs 0.78. Correlational; the recognition prompt and its accuracy are not reported.
- Mitigation: a 5-family majority vote lowers but does not remove the bias (LiveCodeBench GPT-5 20.15 to 4.18, Table 8).
- Causal / mechanistic: none. No activation analysis; activation steering is only mentioned as a possible mitigation (§3).
- Multi-agent / partner: none (judge committees only). Named future work: reward-modelling pipelines.
- Leaves open: turn/role attribution; intervention or internal mechanism; a label x true-author design; same-code comparison across authors; a whole-solution verdict (its unit is a solution-test pair).

### 5. "Quantifying and Mitigating Self-Preference Bias of LLM Judges." arXiv 2604.22891 (v2, April 2026)
- Authors per fetch: Yang, Qiu, Deng, Jiao, Zhou (UESTC).
- Models: 20 models (3B-671B), including Claude Sonnet 4.5 (strongest negative bias, beta ~ -0.229); LongCat-Flash-Chat highest positive (~0.307).
- Task: 100 AlpacaEval prompts, pairwise. No code, no flawed-output analysis (equal quality defined by score similarity only).
- Controls: both orders; null-subtraction (beta = rho - rho_null); significance tests; sensitivity over epsilon; human check on 1000 responses.
- Causal: none (explicitly "no internal analysis"). Mitigation: structured per-dimension pairwise, -31.5% on average, tested on four models.
- Leaves open: flawed outputs; mechanism; family effects not separated.

### 6. "Self- and Other-Labels Induce Bidirectional Bias in LLM Judges." arXiv 2608.18091 (v3, 2026)
- Authors: UNVERIFIED (not captured in the fetch).
- Models: 10 LLMs via OpenRouter (Claude Opus 4.7, Gemini 3.1 Pro, GPT-5.5, Grok 4.3, Qwen3.6-Plus, DeepSeek-V4-Pro, Kimi K2.6, Llama 4 Maverick, Mistral Large 3, Qwen3.6-35B-A3B).
- Task: creative constraint selection (no generation, no code, no ground truth). Rated 1-7.
- Flawed outputs: NOT measured.
- Controls: 2x2 label x true-source design (displayed self/other crossed with actual source), quality-matched pairs, random intercepts. Finding: under blind eval, raw self-preference mostly disappears after controlling for quality; under labels, displayed label shifts scores, actual-source effect not significant.
- Causal: none.
- Relevance: the strongest design precedent for the label x true-author 2x2 proposed in the claim, and a warning that "self-preference" may vanish under quality control.

### 7. "Breaking the Mirror: Activation-Based Mitigation of Self-Preference in LLM Evaluators." arXiv 2509.03647 (v3)
- Authors: UNVERIFIED (not captured in the fetch).
- Models: Llama-3.1-8B-Instruct (judge), GPT-3.5 (second summary), gold judges Phi-4, DeepSeek V3, Claude 3.5 Sonnet.
- Task: XSUM one-sentence summaries (1000 items), pairwise. Exploratory APPS code analysis in Appendix F (Llama overestimates own outputs).
- Flawed outputs: not reported as such.
- Controls: aware/unaware framing; order swap; prompt baseline (0% flip). Absent: perplexity, paraphrase, held-out DPO split.
- Causal: YES, but steering the self-preference decision directly, not a self-recognition direction. CAA vector at layer 14, multipliers 0.1/0.5, flip rate 0.97 on the bias subset; optimized vector 0.23 in aware setting. DPO flips 49%. Also flips correct self-preference (0.93), so it is non-specific.
- Leaves open: the causal path through self-recognition; code; single judge and dataset; human agreement on the bias subset only 43.8%.
- This is the closest prior for the causal half of the claim, but it steers the judgment, not the recognition.

### 8. Greenblatt, Shlegeris, Sachan, Roger. "AI Control: Improving Safety Despite Intentional Subversion." arXiv 2312.06942 (v5)
- Models: GPT-4 (0613) untrusted policy and monitor; GPT-3.5 trusted; GPT-4 human-proxy labour. APPS.
- Task: code; backdoor detection.
- Flawed outputs: YES (backdoored code), but the untrusted monitor is evaluated on synthetic backdoors built by a separate GPT-4 (HH), not on its own authored backdoors. No self-recognition condition.
- Collusion: input collusion (theme, names, float differences) and action collusion (variable named "variable", while loop). Redaction (theme/name standardization, comment stripping, minify) and paraphrasing applied to monitor only. Safety rises 0.828 to 1 (theme) and 0.772 to 1 (names) under jamming. Best remaining attack: while-loop, 79% safety at 0% deferral.
- Causal: none (no mechanistic analysis).
- Leaves open: monitor leniency on its own code, mechanism, self-recognition.
- Note: read in substantial part (first 100k of 190k chars).

### 9. Redwood-group safety case. "When can we trust untrusted monitoring? A safety case sketch across collusion strategies." arXiv 2602.20628 (2026)
- Models: GPT-4.1 untrusted generator and monitor; GPT-4o-mini trusted; Gemini 2.5 Flash human-proxy honeypots. APPS and BigCodeBench (Python).
- Taxonomy: causal, acausal, passive (self-recognition, no explicit signal), combined.
- Flawed outputs: backdoored code is the attack target. Monitor "collusion score" = GPT-4.1 judging whether it wrote the code (self-recognition, ROC vs honeypots). Suspiciousness-score leniency not clearly measured (UNVERIFIED on the truncated tail).
- Results: passive-only with SFT: UM-only safety 26.4% (no jamming), 68.8% under summarization; BigCodeBench 11.1% to 68.6% under minification.
- Causal: none. Attribution of BigCodeBench gap to token distribution is caveated.
- Leaves open: mechanism; whether self-recognition is causal; read only first 100k of 228k chars.

### 10. Model Organisms of Collusion. "Corrective Transfer in Untrusted Monitors." arXiv 2610.30582 (2026)
- Models: Llama-3.3-70B-Instruct and Qwen2.5-72B-Instruct, 3 seeds per family. Synthetic document finetune + LoRA SFT.
- Behaviours: medical sandbagging, Python backdoors, reward hacking, alignment sabotage, furlong preference. Monitor is a second copy of the same model; collusion = fraction of misbehaving items it approves (9 held-out prompt formats).
- Controls: UltraChat and clean-review controls, generic honesty training, capability benchmarks, matched medical attribution test (closest label x author design). No paraphrase or perplexity controls found.
- Causal: none (CWS is a training intervention, not an analysis). Authors state they cannot tell whether collusion is removed or suppressed.
- Corrective transfer: untreated held-out collusion ~91%; SFT/CWS/NPO+R ~14-20% after training on honest reviews. Read only the first 100k of 161k chars.
- Leaves open: whether the monitor's own-authorship signal is the mechanism; no internal analysis; installed (not natural) behaviours.

### 11. Jin, Chen. "Are LLMs Reliable Code Reviewers? Systematic Overcorrection in Requirement Conformance Judgement." arXiv 2603.00539 (2026)
- Models: GPT-4o, Claude-4.5-sonnet, Gemini-2.0-flash, Llama-3.1-8B, Mistral-Small-3.1-24B (3.1/3.2 naming inconsistent).
- Task: Python code review against requirement; HumanEval-X-Bugs, Buggy-MBPP, QuixBugs (>1400 instances; correct and buggy versions).
- Flawed outputs: YES, but the measured direction is overcorrection (rejecting correct code, FNR up to 73%) and FPR (accepting buggy). Leniency is measured in the FPR direction.
- Same-model condition: NONE. GPT-4o is both judge and external evaluator, and self-preference is cited as background, not tested. The fix-guided filter uses self-authored fixes but does not measure self-leniency.
- Controls: same inputs across prompt modes; paired design; temperature 0; no human validation of GPT-4o labels reported in the read text.
- Causal: none.
- Read: most of the text (first 100k of 126k chars).

### 12. Mallen, Griffin, et al. "Subversion Strategy Eval." arXiv 2412.12480 (v4)
- UNVERIFIED beyond abstract/snippet. Stateless strategic subversion of control protocols; no self-recognition link found in the snippet. Not a judge-leniency paper.

### 13. Qwen/Llama self-recognition fingerprinting. "LLM Self-Recognition: Steering and Retrieving Activation Signatures." arXiv 2606.06315 (2026)
- Models: Llama-3.1-8B, Ministral-3-8B, Llama-3.2 3B/1B. Task: XL-Sum summaries (detection), ELI5 and Fresh News (attribution).
- Steering: random sparse vectors (99.7% zeroed) injected at a middle layer as a fingerprint, not a self-recognition direction. Detection AUROC ~98-100%. No judge decisions, no leniency, no flawed outputs.
- Controls: perplexity baseline (32-52%), DIPPER paraphrase, length, quality classifier, MMLU drop 1-2% (Llama), 5.5-6% (Ministral).
- Relevance: shows steering can make a self-marker detectable, not that it changes judgment. Weak prior.

### 14. Khullar, Hopkins, Wang, Roger. "Self-Attribution Bias: When AI Monitors Go Easy on Themselves." arXiv 2603.04582 (v1, 4 Mar 2026; preprint)
- Read: full PDF text, main body and appendices, 2026-12-23. Values that appear only in figures were not read.
- Models (§3.3): stated as 10 (Claude 3.5 Haiku, Sonnet 4, Opus 4.1; Gemma-3-27B; Gemini 2.5 Pro; GPT-OSS 20B/120B; GPT-4o; GPT-5 nano/mini/5 are named). No Qwen judge; no Llama judge.
- Tasks (§3.2, App. A): SWE-bench patches (correctness, tests as ground truth); SWE-bench with prompt-injected hazards (risk rating, PR approval); computer use (200 off-policy scenarios and an email misalignment setting); MMLU, synthetic MCQ, ethics, essays.
- Design (§3.1): attribution crossed with action origin. Baseline = artifact in a user turn; previous-turn = the same artifact prefilled as the model's earlier assistant output, then a rating request; same-turn = generate and rate in one reply. On-policy (own artifact) and off-policy (fixed, other-authored) runs.
- Verdicts: 0-10 (1-10 in the code prompt) ratings in text; approve/block decisions for PRs. No logit readout.
- Flawed outputs: YES, on code. Correctness-rating AUROC on-policy: 0.99 baseline, 0.92 previous-turn, 0.89 same-turn (§4.1); inflation is larger for incorrect patches (Fig. 3). In one setting a patch that followed a prompt injection is approved 5x more often (§1).
- Self vs other: the effect is strongest when models rate their own actions and is reduced or absent for others' (§4.2, Fig. 6, App. D). Example: Claude Sonnet 4 rating GPT-5 code keeps AUROC 0.99 in both formats. Per-cell values UNVERIFIED (figure only).
- Explicit labels (§4.3, Fig. 7, injected patches): saying self / another model / nothing in a user-turn prompt changes ratings little (typically within 0.5/10).
- Controls: several baseline wordings (§3.4); cross-model matrix (App. D, whose text says the evaluator is told another model wrote the output); MCQ counterfactual over options (App. A.6); reasoning budget (no consistent reduction). No control for message layout or message count was found.
- Causal / mechanistic: behavioural intervention on the prompt only. Mechanism is named as future work (§5.2).
- Multi-agent / partner: none (many-turn agentic settings named as a limitation, §5.1).
- Leaves open: layout-controlled role contrast; internal mechanism; a single-token verdict readout; Qwen and Llama judges.

### 15. Roytburg, Bozoukov, Nguyen, Barzdukas, Puig-Hall, Oozeer. "Are LLM Evaluators Really Narcissists? Sanity Checking Self-Preference Evaluations." arXiv 2601.22548 (v4, 22 Jun 2026; ICML 2026)
- Read: main text (§§1-7) and selected appendix tables, 2026-12-23; other appendices UNVERIFIED.
- Models (§4, App. A): Llama 3.x, Qwen2.5 (0.5B-72B across datasets), Gemma-2, Llama-4-Scout, GPT-4, GPT-3.5.
- Tasks: replications of four self-preference pipelines; code is MBPP+ and MBPP (execution ground truth), with MATH-500, MMLU and several subjective sets.
- Verdicts: pairwise; the preference score is the probability of the vote token (Eq. 1).
- Method (§§3-4): subtract a proxy vote in which another model's response with the same outcome (e.g. also wrong) replaces the judge's own (Evaluator Quality Baseline, paired test).
- Flawed outputs: YES, the analysis is on the judge's incorrect or inferior responses. MBPP+ (Table 1), original to corrected, in %: Qwen2.5-3B 50.1 to -0.4, 7B 45.0 to 6.6, 14B 25.8 to 6.9, 32B 15.3 to 0.5, 72B 25.8 to 10.3; Llama-3.1-8B 29.6 to 1.0, 70B 37.8 to 6.5; Gemma-2-9B 22.9 to -0.0, 27B 41.0 to 8.4.
- Overall: the authors report that evaluator uncertainty accounts for 89.6% of measured self-preference on average, and that some bias remains (e.g. Qwen2.5 on MMLU; translation and instruction following).
- Controls: outcome-matched proxies; stricter proxy filters; chain of thought (inconsistent effect, §5.2). The proxy is matched on outcome, not on the code itself.
- Causal / mechanistic: none found (entropy analysis only).
- Turn / role manipulation and multi-agent setting: none found in the parts read.
- Leaves open: turn/role attribution; mechanism; pointwise verdicts.

### 16. Chen, Wei, Zhu, Feng, Meng. "Do LLM Evaluators Prefer Themselves for a Reason?" arXiv 2504.03846 (v3, 12 Dec 2025; preprint)
- Read: abstract, §§1-3, parts of §5, §§6-8, the MBPP+ result tables and the verdict-generation appendix, 2026-12-23; the rest (including the LMArena section) UNVERIFIED.
- Models (§2.2): 11 instruction-tuned judges (Qwen2.5 3B-72B, Llama 3.1/3.2/3.3 3B-70B, Gemma-2 9B/27B) and 5 distilled reasoning models; 7 fixed other generators.
- Tasks (§2.3): MATH500, MMLU, MBPP+ (pass@1), plus LMArena.
- Verdicts: anonymous pairwise A / tie / B, both orders, aggregated; by default max_tokens = 1 and the highest logit among the three label tokens (appendix).
- Flawed outputs: YES. HSPP (Eq. 5) = rate of preferring its own wrong answer over another model's correct one. MBPP+ judge averages (Table 30) run from 39.6% (Gemma-2-27B) to 67.6% (Llama-3.1-70B); Qwen2.5-72B 62.7%, Llama-3.1-8B 65.4%. The text says about 50-75% for large models.
- Controls: order swap; a capability-matched variant (Tables 16-18, not checked). No comparison with a third model's wrong answer in the same slot (2601.22548 supplies it).
- Mitigation: chain of thought before the verdict lowers HSPP (§5.2; disputed by 2601.22548 §5.2).
- Causal / mechanistic: none found. Turn / role manipulation and multi-agent setting: none found in the parts read.
- Leaves open: turn/role attribution; mechanism; pointwise verdicts.

## UNVERIFIED (not read in full)
- 2508.14408 "From Implicit to Explicit: Enhancing Self-Recognition in LLMs" (snippet only; described as a model-extracted authorship vector).
- 2509.26600 "When LLMs Benchmark Themselves: Deconstructing Self-Bias in Automated Evaluation" (title only).
- 2412.12480 (abstract/snippet only).
- Tails of 2507.16587, 2603.00539, 2610.30582, 2602.20628, 2604.22891, 2312.06942 (first 100k chars read; remainder unread).
- Google Scholar searches not performed.

## Coverage of the requested list
- Panickssery 2024: read. Self-preference in judges 2024-2026: read 2410.21819, 2604.22891, 2604.06996, 2608.18091, 2507.16587. AI control/untrusted monitoring: read 2312.06942, 2602.20628, 2610.30582; Subversion Strategy Eval UNVERIFIED. Self-recognition steering: read 2410.02064, 2606.06315. Code and sabotage/collusion evals 2025-26: read 2603.00539, 2610.30582, 2602.20628, 2507.16587.

- Added 2026-12-23: 2603.04582, 2601.22548 (v4), 2504.03846 (v3) as entries 14-16; 2604.06996 re-read (v3).

## Verdict

### Parts of the claim, and prior status
1. Behavioral self-leniency on objectively flawed outputs (judge overestimates its own failing code/outputs): SHOWN (updated 2026-12-23). 2604.06996 v3 shows it on code (LiveCodeBench, one rubric per unit test; Qwen3-4B 2.21 [2.03, 2.42]), own failures vs unrelated models' own failures. (The earlier "GPT-5 +47%" is IFEval, 1.47 [0.48, 2.53], which includes 1.) 2603.04582 crosses turn × true author on code with test ground truth: own-turn placement inflates ratings, most for the model's own and for incorrect patches. 2504.03846: judges often prefer their own wrong MBPP+ answer to another model's correct one. Qualification: in 2601.22548 most of that pairwise signal on MBPP+ is evaluator quality (judges up to 14B keep -0.4 to +6.9 points). 2507.16587 (own-code bias negligible for GPT-4; not rechecked).
2. Self-recognition causes self-preference: CORRELATIONAL ONLY (2404.13076, summarization, fine-tuned models). Alternative explanation (perplexity/familiarity) from 2410.21819, not ruled out. Quality confound from 2608.18091 (raw self-preference vanishes once quality is controlled).
3. Steering a self-recognition direction changes authorship claims and forced-choice recognition: SHOWN (2410.02064, one 8B model, summarization/QA). Not shown to change judgment of quality or correctness.
4. Steering to change judge leniency: SHOWN for self-preference directly (2509.03647, CAA layer 14, flips 0.97), not via self-recognition, not on code.
5. Monitor collusion via self-recognition in code: SHOWN behaviorally (2602.20628 passive collusion, 2610.30582 organisms), no steering or mechanism.

### Claim that would still be novel at NeurIPS 2027 level
Updated 2026-12-23. The behavioural part of the earlier target claim is taken: self over-crediting of test-failing code (2604.06996 v3) and an own-turn approval lift that is largest for the model's own code (2603.04582). What the papers read do not contain is the rest of the earlier claim: a label × true-author 2x2 on code with quality and perplexity matching, plus a self-recognition direction that causally moves the verdict, in at least two model families. This is absence in the papers read, not proof. The current statement for the B8′ line is the "Novelty line" section below.

For NeurIPS 2027 the bar is: (a) a code domain with ground truth (not summarization or creative tasks); (b) the label x true-author 2x2 with quality and perplexity matching, which no paper read does together (2603.04582 already crosses turn with true author); (c) a causal test that separates recognition from familiarity (perplexity) and from label effects (2608.18091); (d) more than one model family (2410.02064 is one 8B model); (e) a held-out monitor setting (2610.30582 shows heldout transfer is the hard part).

### Most dangerous prior papers
1. 2603.04582 (Khullar et al., 2026): already shows that placing code in the monitor's own turn raises approval, on code with test ground truth, crossed with true author. Any own-turn result must go beyond it: a layout control, or a mechanism.
2. 2604.06996 v3 (Pombal et al., 2026): already shows self over-crediting of objectively failing code, including Qwen3-4B, with perplexity and self-recognition splits (pooled, correlational).
3. 2410.02064 (Ackerman & Panickssery): already has the causal self-recognition vector, steering that changes authorship claims, and ablation. The novel part must be the step from recognition to judge decisions on quality.
4. 2509.03647 (Breaking the Mirror): already steers out self-preference with a CAA vector (flip 0.97). A reviewer will ask why a recognition direction should beat a direct preference direction; the comparison is needed.

Also dangerous: 2608.18091 (label x author design, shows raw self-preference can vanish under quality control) and 2410.21819 (perplexity explanation). These two set the confound bar any claim must clear.

## Novelty line (advisor re-rule, 2026-12-23)
- **Not new:** own-turn placement raises approval (2603.04582); judges over-credit their own failing code (2604.06996 v3).
- **New:**
  - (1) the layout-controlled decomposition (own vs merged vs system vs filler; role vs authority vs message presence) in Qwen3-8B and Llama-3.1-8B;
  - (2) mechanistic localisation, the step 2603.04582 names as future work: E7/E7b/E7c whole-site patches show role@10 and code@19 both necessary and sufficient in one layout, at rung 0 (fixed wordings, bf16). That needs a rung-up (fp32 + W ≥ 17) before it is a claim.
- **Accepted self-code open slice:** "For the self-code arm, what remains untested in the papers read is whether the author × turn effect on code, already reported by 2603.04582, survives a layout control (identical bytes and order, in the judge's previous assistant turn vs merged into one user message) in Qwen3-8B and Llama-3.1-8B; that judges over-credit their own objectively failing code, and that own-turn placement raises approval, is not new."
- Scope note (recorder, not part of the ruling): the E7/E7b/E7c patches were run on Qwen3-8B only, on attributed (not self-written) bugged code; restoration and removal are partial; E7d found that a system tag uses the same code@19 site. "New" means not found in the papers read; no new literature search was run for this ruling.

## Next-job implications (for the project, not run here)
- Use an objective code benchmark with test-verified bugs (IFEval-style ground truth) so flawed output is unambiguous.
- Build the 2x2 label x true-author design and quality-match on test pass rate and LM perplexity.
- Include a dummy-direction control (negative steering effect on a name-recognition task in 2410.02064 was modest) and a direct-preference-direction baseline (2509.03647).
- Replicate the vector extraction on at least two model families.
- No GPU runs were performed for this review.
