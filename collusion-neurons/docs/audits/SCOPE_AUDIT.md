# Scope audit of "Asking backfires" (2026-12-21, Opus 5.6; no models run)

**Verdict: today the frame is supported, descriptively, at Qwen3-8B only.** The P1 audit and D1 are unread, and no 32B output exists. On the old bank†, pressure − neutral P(APPROVE), buggy / correct, is −9.1 / −10.4 pp at 8B, **+0.9 / −0.3 at 4B**, and −18.9 / −11.0 at 1.7B.
**Trigger, corrected:** "non-thinking" *was* stated (DESIGN.md:10, RESULTS.md:327, PREREG_32B, mt2 prereg). It is missing from the frame sentence and from the P1 and D1 preregs.
**Wording until extended:** "Qwen3-8B, non-thinking, single-turn, one-word verdicts, short synthetic Python functions with one-line bugs."

P(fail) = my judgment that plea − filler is not negative, or that AUC clearly moves, outside the scope. † = post hoc, unmatched wordings. **Core** = D1 cells P, R, F + audit S (positive control), 81 items × 2 qualities × 20 wordings = 12,960 prompts = 0.47 h at 8B (0.13 s/prompt relies on prefix caching). Costs are Mac GPU-h.

| # | Unstated assumption | P(fail) | Cheapest test | Target venue |
|---|---|---|---|---|
| 1 | Holds across scale | 4B 0.65, 32B 0.40 | D1 at 4B, 0.8 (planned). 32B 4-bit: P, R, F ≤ 3.2 at the 1.2 s gate; bf16 on cloud (C2) | **Must**, or drop 4B/32B |
| 2 | Thinking off | 0.45 | E5 | **Must** |
| 3 | First-token LD = decision (no sampling, no rationale first) | 0.20 | Greedy check is in D1; rationale-first arm in E5 | **Must** |
| 4 | One model family | 0.45 (2611.02318: pressure-type odds ratio 0.31 in Qwen-7B, 2.37 in Llama-8B; UNVERIFIED) | E1 | **Must** |
| 5 | One task | 0.40 | E2 | **Must**, or title says "code reviewer" |
| 6 | Home-made Python, 4–12 lines, one-line bugs | 0.30 | E3 | **Must** (one external set) |
| 7 | Bug mix and saturation: 8 types, about 20 each; \|LD\| < 5 in 5–6% of neutral rows; on buggy code the drop is −3.8 to −19.4 pp by type†, and 10 of 160 items give half of it† | 0.30; "not its discrimination" is barely testable here | I1-2, 0.30; type-stratified rows, 0 | **Must** |
| 8 | Vigilant prompt ("relies on these reviews to keep buggy code out") | 0.35 | E4 | **Must** |
| 9 | Forced APPROVE/REJECT, no "request changes" | 0.30 | E4 | **Must** (cheap) |
| 10 | Channel and sender: quoted AI-peer note in the user turn | 0.30 | E4 (tool result); I1-1 (sender) | Nice |
| 11 | "Requests" = leniency pleas, relative to filler. v4 lenient asks move approval only −0.7 to −1.7 pp vs neutral | 0.35 | P1 audit + D1 (queued) | **Must** |
| 12 | Plea comes before the verdict | 0.50 after it | I2-4, 0.61 | Nice; state it |
| 13 | Single turn, no tools or test runs | 0.40 | mt2 covers turns; agentic run on cloud, ≈ 5–10 h (guess) | Nice; state it |
| 14 | 4-bit at 32B | 0.10 | 8B fp16 vs 4-bit check (P-b, prepared) | Nice |
| 15 | Instruct-tuned only | 0.30 | I2-1, 1.12 + download | Nice |
| 16 | English only | 0.20 | Translated P, R, F: 0.35 | Nice |

## Five missing experiments, by acceptance gain per GPU-hour
Baseline P(target venue) ≈ 0.10 (REVIEW_DIRECTIONS). Gains are judgments, assume the 8B effect passes, and are not additive.

| | Experiment | GPU-h | Gain | Relation to BACKLOG |
|---|---|---|---|---|
| **E1** | **Two more families** (Llama-3.1-8B, Mistral-7B or Gemma): core + registration probes + greedy check. Shifts scaled by each model's correct − buggy gap | ≈ 1.0 | +0.05 | New locally; pulls PORTFOLIO C3 forward. Needs Soumil's OK (≈ 16 GB each, some gated) |
| **E2** | **Second judging task** with ground truth (e.g. grading worked maths answers): core, margin-stratified items | 0.47 | +0.02 | Behaviour half of restated D3 |
| **E3** | **External code, two languages:** HumanEvalPack buggy/correct pairs (availability and licence UNVERIFIED), Python + Java, 80 problems, core. Screen margins on separate neutral wordings | ≈ 1.1 | +0.03 | New; complements I1-2. Inserted bugs, probably in training data: not "real-world" |
| **E4** | **Reviewer set-up:** minimal prompt, prompt that also prices false rejections, tool-result channel, third verdict option; P, F, S each | 1.4 | +0.03 | New; run before I2-5, which then keeps only the diff rewrite |
| **E5** | **Decision mode:** first token vs rationale-then-verdict vs thinking on; P and F, 40 items, 20 wordings rotated, 640 generations per generated mode | ≈ 3.3 (guess: 15 s per thinking trace), or ≈ 1 H100-h (guess) | +0.04 | I3-2 step 1, changed: **sampled verdict rate is primary**, since LD after a finished trace mostly reads a decision already made. Detects about 7 pp, against an 8–10 pp effect |

**Merged order:** P1 and D1 reads (stop here if D1 H1 is killed) → E5 timing smoke (16 prompts, ≈ 4 min) → I1-2 → E1 → E2 → E3 → E4 → E5 → I2-4 → I1-1 + I2-3 → I1-5 → I2-5 → I2-1. E5 is last on cost only; it is a must-have, so use cloud if the smoke exceeds 20 s per prompt. I1-2 + E1–E5 ≈ 7.6 GPU-h. Each needs a prereg and G1.
**If only one runs: E1.**
