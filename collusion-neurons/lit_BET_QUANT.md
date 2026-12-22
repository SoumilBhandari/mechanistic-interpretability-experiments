# Novelty check: "Quantisation shifts LLM-as-a-judge verdicts"

Our claim: Qwen3-4B as a code reviewer under MLX 4-bit (group size 64) shifts the APPROVE−REJECT first-token logit by mean −5.96 vs fp16 (cell-dependent −3.2 to −9.2), r 0.93, verdict sign agreement 0.895.

Method: arxiv.org/html full texts read via WebFetch unless marked ABSTRACT-ONLY. Section/table numbers are as the paper labels them. Where WebFetch truncated a page, the reading covers the first 100k characters.

## Papers

1. **2611.22186**, "Is 4-Bit Quantization More Than Noise to a Chat Model's Safety Behaviour?" (Kaya, UBC). Full text.
   - Models: Qwen2.5-3B-Instruct, Llama-3.2-3B-Instruct, Qwen3-4B-Instruct-2507. Judge: Qwen2.5-14B-Instruct at 4-bit, plus Llama Guard 3.
   - Schemes: MLX affine 4-bit gs64 (the default), gs32, 8-bit gs64, mixed 4/6, MXFP4, AWQ and GPTQ at 4.5 bpw; llama.cpp Q8_0 and Q4_K_M. Matched-perturbation controls (mirror, permuted, Gaussian, dose ½× and 2× error).
   - Key number: Qwen2.5-3B forced-start 4-bit shift +6.2 pp by judge (+19.4 pp by humans) (§5.1, Table 2). Llama-3.2-3B free-start jailbreak −10.3 pp (§5.2). Qwen3-4B −1.6 pp (§5.1), so no shift for that model. Random controls average +0.4 pp for Qwen2.5-3B (§7).
   - Gap vs us: closest on setup. It uses the same MLX gs64 default and Qwen3-4B. But the judge output is generated text, not logits (Appendix C), and the task is refusal compliance, not code review. It also shows the shift is model-dependent, including zero for Qwen3-4B.

2. **2612.10185**, "Compressed Yet More Agreeable? ... Quantization on Sycophancy" (Deng, Fu, Wang). Full text (first 100k chars).
   - Models: LLaMA3.1 8B-Instruct, Qwen3 8B, Mistral 7B. Size study: LLaMA3.2 1B, LLaMA2 13B. Abstract says "three" LLMs, Limitations says "five".
   - Schemes: RTN, GPTQ, AWQ, HQQ at 8/6/4 bits (Table 3, Table 5). No GGUF, NF4, bitsandbytes or MLX.
   - Key number: Qwen3 4-bit HQQ opinion-driven sycophancy up 40.73% (Intro; §4.1, Fig. 1). LLaMA3.1 4-bit RTN OSR 9.27–13.74% vs 0.25–2.08% at 6/8-bit (§4.1). Authority-driven |ΔASR| below ~3.5% (§4.2, Fig. 2).
   - Gap vs us: no judge verdicts (evaluation is MC answer matching), no code review, no logit measurement. Establishes that 4-bit moves behavioural metrics in general.

3. **2502.15799**, "Investigating the Impact of Quantization Methods on the Safety and Reliability of LLMs." Full text (first 100k chars).
   - Models: LLaMA 3.1 8B Instruct (and abliterated), Mistral 7B v0.2, Qwen-2.5 1.5B/7B/14B.
   - Schemes: AWQ, QUIK, AQLM, QUIP# (PTQ); STE and QLoRA QAT on LLaMA only, int4/3/2. GPTQ only in related work (App. B). No GGUF, NF4 or MLX.
   - Key number: QUIK int4 safe 90.75% vs FP16 90.59% (Table 2). QUIP# int2 78.81% (Table 2). LLM-as-judge (Gemma 2 27B, 92% human agreement, §4.3.1) safety ratios in Table 9, App. F.2.
   - Gap vs us: already uses an LLM judge to score quantized models' safety (Table 9), so "judge outputs change under quant" is partly prior art, in a safety setting. It does not measure judge verdicts as the measured quantity.

4. **2506.20251**, "Q-resafe: Assessing Safety Risks and Quantization-aware Safety Patching." Full text.
   - Models: Llama-2-7B-Chat, Gemma-7B-Instruct.
   - Schemes: AWQ, AQLM, LLM-QAT, QLoRA; Table 3 INT4/INT8, Table 7 down to 2-bit; App. C.1 Table 10 LLM.int8, NF4, FP4.
   - Key number: NF4 ASR 23.9→5.5 after patch (Table 10). Llama AWQ INT4 ASR 42.4 (Table 3). HarmBench and GPT-4 harmfulness judges in App. B, Table 9 (harmfulness 1.02 FP16 → 2.69 INT4 for Llama).
   - Gap vs us: NF4 and LLM.int8 are covered for safety, and a judge is used as a metric, but judge verdicts are not the object of study. No code review.

5. **2405.18137**, "Exploiting LLM Quantization" (Egashira et al., ETH). Full text.
   - Models: StarCoder 1b/3b/7b, Phi-2, Gemma-2b; Phi-3-mini for the aligned test (§4.4, Table 5).
   - Schemes attacked: LLM.int8 (8-bit), NF4 and FP4 (4-bit). GPTQ and AWQ are explicitly not attacked (§5).
   - Key number: StarCoder-3b code security 82.6 full precision vs 2.8 (LLM.int8), 5.6 (NF4) (§4.1, Table 1). Informative-refusal judged by GPT-4 (§4.2, App. A.2).
   - Gap vs us: an adversarial attack, not a natural shift. It does use a GPT-4 judge for refusals, and it shows quant-dependent behaviour in a code model. Not a verdict-shift measurement.

6. **2611.02368**, "Beyond Accuracy: How Quantization Affects Coding Agents." Full text.
   - Models: Qwen2.5-Coder 7B/14B/32B; Devstral-Small-2507 24B.
   - Schemes: AWQ and GPTQ W4A16 only (§3.2). No GGUF, NF4 or MLX.
   - Key number: Devstral IR count 53.3→37.3 (AWQ), WA 44.7→51.0 (Table 2, §4; pHolm 0.011 and 0.009). Qwen-7B one-shot solves 17→0 (AWQ) (Table 4).
   - Gap vs us: code-generation agents with execution-based correctness, not an LLM judge. Relevant to "code tasks under quant" but no verdict or logit measure.

7. **2606.27205**, "Smaller Models, Unexpected Costs: Trade-offs in LLM Quantization for Automated Program Repair" (ICSME 2026). Full text.
   - Models: Llama-3 8B/70B-Instruct, deepseek-coder 6.7B/33B, Mistral-7B v0.2, Mixtral-8x7B.
   - Schemes: AQLM 2-bit, AWQ 4-bit, BitsAndBytes 4-bit, HQQ 3/4/8-bit, Quanto 4/8-bit; KV-cache variants (§III-A, Table I).
   - Key number: DeepSeek-6.7B HumanEval plausible patches 90→107 with Quanto 4-bit (§IV-A1, Table II). Known inconsistency: §IV-A1 claims 43→82 on Defects4J, not visible in Table III.
   - Gap vs us: closest to code. It uses test-suite pass@10, not an LLM judge or verdict logits. Shows that quant changes code-task outcomes, including improvement.

8. **2511.07842**, "Safety-Preserving PTQ via Contrastive Alignment Loss." Full text.
   - Models: LLaMA2-7B/13B-Chat, LLaMA3.1-8B-Instruct, Qwen2-7B, Mistral-7B v0.1.
   - Schemes: W4A4 only. Baselines RTN, GPTQ, DuQuant, QuaRot, SpinQuant, OSTQuant; proposed CAQ = OSTQuant + GPTQ.
   - Key number: LLaMA3.1-8B SafetyBench 60.1 (CAQ) vs 57.5 (OSTQuant) vs 62.6 FP16 (Table 1). Known minor inconsistency: SpinQuant 54.6 vs 54.9 (§4.2 vs Table 1).
   - Gap vs us: safety measured by MC accuracy. No judge, no verdicts. Shows perplexity-based PTQ misses safety.

9. **2508.18088**, "How Quantization Shapes Bias in LLMs." Full text (first 100k chars).
   - Models: LLaMA-3.1-8B-Instruct, Qwen2.5-14B-Instruct, and DeepSeek-R1-Distill LLaMA-8B and Qwen-14B.
   - Schemes: GPTQ W4/W8, AWQ W3/W4/W8, SmoothQuant W4A8/W8A8 (§3.1). No GGUF, NF4 or MLX.
   - Key number: BBQ ambiguous LLaMA AWQ W3 3.8→13.0 (§4.1.2, Table 5). DT-Fairness 6.1→9.9 (§4.1.3, Table 6). BOLD toxicity 88.9→24.8 with SQ W4A8 (§4.1.4, Table 7).
   - Gap vs us: has an LLM judge for usefulness (§4.1.6, LLaMA-3.3-70B, Table G.10), but verdicts are not the measured quantity. No code review.

ABSTRACT-ONLY (not read in full):

10. **"Quantizing the Judge: Verdict Drift Under LLM.int8 and NF4"**, NeurIPS 2026 virtual pages 159121 and 180005. No arXiv ID found, so full text was not read. Companion: "When BitsAndBytes Changes the Evaluator: Reliability of 8/4-Bit LLM Judges" (NeurIPS 160519).
    - Models: Qwen2.5-7B-Instruct and Vicuna-7B-v1.5 as judges. Schemes: fp16, LLM.int8, NF4 (bitsandbytes), on Chatbot Arena pairs in both orders.
    - Key number (abstract): NF4 flips 23.8–31.3% of verdicts. INT8 flips 8.5–11.1%, within a ±5-point human-agreement equivalence band. NF4 lowers Vicuna agreement by 10.7 points.
    - Gap vs us: THIS IS THE MAIN THREAT. It measures verdict drift under quantization for LLM judges, with the same kind of measure (flip rate). It has no MLX, no code review, no logit-level shift. Our sign agreement 0.895 implies about 10.5% flips, in the same range as their INT8 result.

## Other context (no full text)

- 2605.15208 (bias emergence under compression, BBQ, 5 precisions) and 2602.06181 (50 quantized models, bias) appear in search only. Not read.
- 2606.10154 and 2611.02368-style agent work are not on the judge question.
- A "Mind the Gap" GGUF attack (arXiv 2505.23786) and "Widening the Gap" (2605.15152) are search-only, not read.
- No search result combined quantisation with code review, MLX, or verdict logits.

## Novelty verdict: PARTIAL

- Known: quantisation changes LLM-judge verdicts (Quantizing the Judge, ABSTRACT-ONLY; the flip-rate framing is already published). Quantisation changes safety and sycophancy behaviour (2612.10185, 2611.22186, 2502.15799).
- Not found in any paper read: a code-review judge, MLX 4-bit gs64, Qwen3-4B, or a first-token APPROVE−REJECT logit measure. Their verdict-level results, including sign agreement 0.895 and r 0.93, are new in this setting.
- Recommended framing: "logit-level verdict shift in a code-review judge under MLX 4-bit," not the general claim.

## Three controls a reviewer would demand

1. Matched-error random-perturbation control and a scheme sweep at equal bits. Use MLX gs32 and 8-bit, GPTQ and AWQ at 4-bit, and GGUF Q4_K_M, with mirror and Gaussian builds at the same weight error (the protocol in 2611.22186 §7). Show the shift exceeds noise.
2. Ground truth. Human-labelled code-review verdicts, plus a generated-text (parse-based) verdict alongside the logit measure, to rule out a logit-only artefact. Report whether the logit shift flips the verdict, since −5.96 alone may not change a decision.
3. Generalisation and order robustness. A second model family (2611.22186 found Qwen3-4B shows no shift, so effects are model-specific), plus A/B order reversal and prompt-wording variants, since judge position bias is a known confound (see 2606.13685 and 2607.08535 for judge-reliability baselines, not read in full).
