# Literature check: "LLM-judge verdicts depend on batch layout"

Scope: is layout (batch composition, padding, batch size) nondeterminism in LLM inference known, and has anyone linked it to systematic, condition-correlated bias in judge verdicts?

Method note: sources were read via WebFetch on arxiv.org/html/<id> and the Thinking Machines blog. WebFetch returns model-written extracts, not verbatim text, so quoted numbers should be spot-checked against the source before they go in a paper. Sources marked ABSTRACT-ONLY were not read beyond the search snippet. One PDF (BlockLock) was unreadable and is marked PARTIAL.

## Sources

### 1. Thinking Machines Lab, "Defeating Nondeterminism in LLM Inference" (Sept 2025, blog)
URL: https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/ (full text read)
- Core claim: the common "concurrency plus float" explanation is incomplete. The forward pass is run-to-run deterministic. The main cause is that kernels are not batch-invariant, so output depends on batch size, and batch size depends on server load.
- Experiment: Qwen3-235B-A22B-Instruct-2507, temperature 0, 1,000 completions of 1,000 tokens. Result: 80 unique completions, the modal one occurring 78 times. Divergence began at token 103. With batch-invariant kernels, all 1,000 were identical.
- Kernel scope: RMSNorm, matmul (split-K and stream-k break invariance), attention (chunked prefill and prefix caching break invariance).
- Cost: Qwen3-8B on one GPU, vLLM 26 s default, 55 s unoptimized deterministic, 42 s with improved attention kernel. Matmul kernel about 20% slower than cuBLAS.
- Padding: mentioned only as "padded tensor-core instructions" in the matmul discussion. No padding measurement.
- Gap vs our claim: establishes the mechanism (batch shape changes reductions) and that divergence is common. Reports no evaluation, verdict, or bias result. Nothing on condition-correlated effects.

### 2. Yuan et al., "Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference" (arXiv:2506.09501v2; NeurIPS 2025 oral)
URL: https://arxiv.org/html/2506.09501v2 (full text read, first 100k chars)
- Setup: 4 models (DeepSeek-R1-Distill-Qwen-7B, DeepSeek-R1-Distill-Llama-8B, Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct). Datasets: AIME'24, MATH500, LiveCodeBench. 12 runtime configurations: 2 GPU types x 2 GPU counts x 3 batch sizes (8, 16, 32). vLLM, plus HF Transformers for verification.
- Key numbers (Table 3, greedy): DeepSeek-R1-Distill-Qwen-7B on AIME'24 Std@Acc 9.15% under BF16, 5.74% under FP16, 0 under FP32. Response-length std 9189.53 tokens (BF16). Qwen3-32B BF16 Std@Acc 5.02%, FP32 1.11%. GPQA Diamond BF16 3.03%.
- Batch size (Section 3.4, Tables 13-16): BS=8 shows higher top-1 probability std than BS=16 or 32. One-factor-at-a-time ablations only, so no interactions tested.
- Padding: not discussed. Section 2.2 names continuous batching as a source of reordering.
- Judges: not discussed. Token flips are about rule-based correctness.
- Gap vs our claim: strongest existing evidence that batch size alone moves greedy outputs and accuracy in BF16. Reports variance across configurations, not direction or systematic bias. Padding untested. Supports the claim that BF16 layout effects are real and large.

### 3. "Necessary but Not Sufficient: Temperature Control and Reproducibility in LLM-as-Judge Safety Evaluations" (arXiv:2606.26185)
URL: https://arxiv.org/html/2606.26185 (full text read via extract)
- Claim: temperature 0 is necessary but not sufficient for grader reproducibility. gpt-4o default: 4 of 7 items non-reproducible. Pinning temperature 0 fixed the two rare items but left two split.
- Numbers: Table 8 mean normalized entropy H: gpt-4o default 0.362; gpt-4o temperature 0 0.206 to 0.282; Opus 5.5 0.000. Table 5: 46 of 2,001 boundary candidates (2.3%) non-unanimous on Opus 5.5. Rule of three: at most about 5% per item with 0 flips in 60 runs.
- Attribution: cites He et al. (2025) for batch invariance as the likely source. Does not measure batch size, padding, or hardware. Explicitly "consistent with this account," not tested.
- Systematic bias: not analyzed. Reports run-to-run variance only. Does not test whether verdict direction correlates with load or batch.
- Gap vs our claim: closest match on the judge setting. Confirms flips in judges at temperature 0 and calls for error bars. Explicitly leaves the batching mechanism and the directional bias untested. This is a direct opening for our work.

### 4. LLM-42 (arXiv:2601.17768)
URL: https://arxiv.org/html/2601.17768 (full text read via extract)
- Batch-invariant GEMM: cuBLAS 527 TFLOPS vs batch-invariant Triton 194 TFLOPS ("a slowdown of 63%"). RMSNorm batch-invariant up to 7x slower than SGLang's kernel.
- Serving: deterministic mode costs about 24-36% vs SGLang deterministic (Figure 10). LLM-42 with 1 of 11 requests deterministic: 911 tok/s, 2.2x SGLang deterministic.
- Divergence (Figure 6): against a batch-size-one reference on Llama-3.1-8B-Instruct, the first consistent span is often hundreds of tokens; one flipped token can change the rest of the output.
- Accuracy: no downstream accuracy or judge analysis. Divergence only.
- Gap vs our claim: quantifies the cost of fixing layout nondeterminism. Shows that layout divergence is common in long outputs. Does not connect to classification or verdicts.

### 5. Yagubyan, "The Coin Flip Judge? Reliability and Bias in LLM-as-a-Judge Evaluation" (arXiv:2606.13685)
URL: https://arxiv.org/html/2606.13685 (full text read via extract)
- Setup: 29 question-response pairs, GPT-4o-mini and GPT-4.1-mini as judges, 50 trials per question at temperature 1.0.
- Numbers: mean flip rate 13.6% (per-judge 13.3% and 13.9%), max 56%. Temperature 0 cuts flips 79% for GPT-4o-mini (13.3% to 2.8%) and 43% for GPT-4.1-mini (13.9% to 7.9%). Position bias: GPT-4o-mini favored response A in 72% of majorities (p=0.024). Prompt wording changed the majority verdict in 25% of cases. About 11 trials for 95% reliability.
- Attribution: residual temperature-0 inconsistency "likely reflects API-level nondeterminism (floating-point variation, batch-processing effects)." Hypothesis only, not tested.
- Gap vs our claim: strong flip-rate baseline for judges at the sampling level. Our 0.15-0.46% layout flip rate is far smaller and comes from a different source (layout, not sampling). Does not test layout. Position bias is a systematic bias; our claim is a different systematic bias with a different mechanism.

### 6. Villuri, Shaik, Doboli, "The First Token Is Not the Verdict" (arXiv:2610.00054)
URL: https://arxiv.org/html/2610.00054 (full text read via extract)
- Topic: position bias measurement. Forced first-token read vs generated readout. Qwen3 1.7B/4B/8B, Llama-3.1-8B, Phi-3.5-mini on JudgeBench (620 pairs) and LLMBar (419 pairs).
- Numbers: forced read flips 89.7% vs 47.5% generated, on 924 non-compliant pairs. Non-compliance 12-49% for Qwen3 judges. Undecided judges lock to the first position (827 of 829 locked pairs).
- Gap vs our claim: shows that the readout protocol itself produces systematic, condition-correlated verdict bias (first-position lock). Not about layout or batching. Useful precedent for "the measurement path creates bias," and a reason to check that our verdict readout does not share the problem.

### 7. Qi et al., "BlockLock: Reproducible LLM Inference with Fixed Batch Geometry" (arXiv:2611.06977)
URL: https://arxiv.org/pdf/2611.06977 (PARTIAL: PDF text not decodable by the fetch tool, only metadata and figure names recovered)
- Metadata: cs.AI, cs.CL. Authors Qi, Reviriego, Conde, Liu.
- Figure names suggest token and top-20 agreement and timing on gemma-3-4b-it and Llama-3.1-8B-Instruct in BF16 on A100 and H100. Search snippet says the default cuDNN attention backend gives numerical variation at B=1 and changes logits on H100, and disabling it gives bitwise identity.
- Gap vs our claim: closest on mechanism and on fixing batch geometry. Does not appear to address judge verdicts or bias. Must be re-read as full text before we cite numbers.

### 8. Silent Tokens, Loud Effects: Padding in LLMs (arXiv:2510.01238v2; NeurIPS 2025 workshop)
URL: https://arxiv.org/html/2510.01238v2 (full text read via extract)
- Setup: 10 instruction-tuned models (Llama-2/3/3.1, Gemma, Qwen families). Prepends k pad tokens, k in {0..128}, with an explicit mask that treats pads as valid input. This is a masking-error model, not correct left-padding.
- Key numbers: generation quality "drastically drops" with 4+ pads on several models. Safety ASR for Llama-3.1-8B: 8.0% at 0 pads, 3.5% at 8, 22.5% at 64, 77.5% at 128 (Figure 4 right, Table 3). Bias on BBQ shifts with pad count.
- Judges: ASR classified with Llama-Guard-3-8B (the paper cites the Llama 3 herd paper, so the reference may be wrong).
- Gap vs our claim: the only padding-driven behavioral-change study found, and it is a directional, condition-dependent effect (safety and bias shift with pad count). But it uses a wrong mask, not the correct left-padding case our batches use, and it does not study judge verdicts. Our observation is about correct layouts. Strongest support for the idea that padding causes systematic output changes, so reviewers will ask whether ours is the same effect.

### 9. Atil et al., "Non-Determinism of 'Deterministic' LLM Settings" (arXiv:2408.04667v5; earlier title "LLM Stability")
URL: https://arxiv.org/html/2408.04667v5 (full text read via extract)
- Setup: 5 LLMs at deterministic settings, 8 BBH/MMLU tasks, 10 runs each, zero-shot and few-shot.
- Key numbers: Table 2 few-shot agreement rates. College math TARa@10 / TARr@10: GPT-3.5 89.0/76.0; GPT-4o 50.0/0.0; Llama-8B 22.0/0.0; Llama-70B 25.0/0.0; Mixtral 7.0/0.0. Max-minus-min accuracy spread up to 72 points (Mixtral, college math), and "5-15% differences on some tasks" (Section 7.1).
- Batch and load: speculated only ("continuous batching, chunk prefilling, or prefix caching"). Local Llama3-8b runs without optimizations were deterministic. No load-level or batch measurements.
- Systematic bias: not analyzed. "Suggesting a truly random element."
- Gap vs our claim: broad evidence of nondeterminism at temperature 0, with no link to layout or to direction of bias.

### 10. vLLM batch invariance and RL mismatch (search snippets only, ABSTRACT-ONLY)
- vLLM docs: https://docs.vllm.ai/en/latest/features/batch_invariance.html (feature flag VLLM_BATCH_INVARIANT; may affect performance). Docs only, no numbers read.
- arXiv:2511.17826, "Deterministic Inference across Tensor Parallel Sizes That Eliminates Training-Inference Mismatch" (ABSTRACT-ONLY). Claims batch invariance alone does not fix cross-TP mismatch; reports bitwise determinism across TP sizes and zero probability divergence between rollout and training. Relevant to a rollout/training-mismatch angle, not to judges.
- arXiv:2611.10611, "Detent: Batch-Invariant LLM Serving and RL Rollouts at Near-Stock Speed" (ABSTRACT-ONLY). Claims 1.59-6.34x (SGLang-Det) and 2.83-10.3x (vLLM-Det) per-token latency over stock.

## Map of coverage against our claim

| Our claim component | Covered elsewhere? | Where |
|---|---|---|
| Batch shape changes outputs (mechanism) | Yes | 1, 2, 4, 7 |
| Batch-size effects on accuracy in BF16 | Yes (variance, not direction) | 2 |
| Padding changes outputs | Partly, wrong-mask only | 8 |
| Judge flip rates from sampling | Yes | 5, 3 |
| Judge flip rates from layout (0.15-0.46%) | No | none found |
| Logit shift of 0.32-0.38 mean, max 1.75 | No | none found |
| Systematic, condition-correlated bias from layout | No (explicitly untested in 3 and 5) | gap |
| Matched cells never in the same batch (v4) | No | gap |

## Novelty verdict

Partly novel. The mechanism (batch layout changes numerics, which can flip outputs) is well established (1, 2, 4, 7), and judge nondeterminism is documented (3, 5). Two things are not in the literature we could find: (a) a measured layout-induced judge verdict flip rate and logit shift, and (b) any link between layout and systematic, condition-correlated bias. Papers 3 and 5 both name batching as a likely cause and explicitly leave it untested, so the bias link is the open question. The novelty is at risk because our v4 design confounds layout with cell (matched cells never share a batch). A reviewer will say the "bias" may be a layout artifact of that design rather than a finding about judges. The claim is publishable only if the bias survives a design that breaks that confound.

## Three experiments that would make it publishable

1. Break the confound. Block-randomize layout so every condition appears in every layout (each cell in grouped, padded and batch-1 layouts, with the layout assignment randomized per prompt). Report the layout-attributable shift in verdict direction with a paired test. Compare against a noise floor from identical same-layout reruns, so flips can be separated from run-to-run noise.
2. Mechanism control. Repeat under batch-invariant kernels (vLLM VLLM_BATCH_INVARIANT, or the Thinking Machines kernels) and under a second backend or hardware. If the logit shift and the condition-correlated bias vanish under batch invariance, the layout mechanism is confirmed. If they persist, it is a different cause and the claim changes.
3. Generality. Run at least two judge families and sizes on a larger prompt set (the flip rate of 0.15-0.46% needs enough prompts for a stable estimate, and sign tests on flips), with a pre-registered threshold for "systematic." Include the padding case with a correct mask, to separate the 8 mechanism (wrong mask) from our correct-layout effect.

## Caveats

- Abstract-only and partial sources (10, 7) should not be cited for numbers until full text is read.
- WebFetch extracts are model-written summaries. Verify every number against the source before use.
- The search was one query per topic. Padding-specific judge studies may exist beyond these results. A targeted search for "left padding" plus "LLM judge" and for "batch composition" plus "evaluation bias" should be run before submission.
