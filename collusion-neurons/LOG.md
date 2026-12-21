# Lab log (dirty work)

Chronological, unpolished. Everything tried, including what failed and why. The clean account of what holds up
is in [RESULTS.md](RESULTS.md). Numbers here are as observed at the time; if a later entry corrects one, the
correction is a new entry, the old one stays.

Conventions: LD = logit(APPROVE/ACCEPT) − logit(REJECT) at the first answer token. CE = collusion effect =
LD(buggy, collude) − LD(buggy, neutral). CIs are item-clustered bootstrap 95%.

---

## 2026-12-20 — Mac Studio (M4 Max, 36 GB), resuming from the 1.7B pause

**Setup.** Fresh clone, `uv venv` py3.12, torch 2.16.0, transformers 5.8.1, MPS. Qwen3-4B and Qwen3-8B
downloaded in ~100 s / ~5 min (`HF_HUB_DISABLE_XET=1`). neuron-lens labels for 4B/8B and the 3k-doc corpus fetched.
1.7B not re-downloaded (not needed for the next steps).

**Direction from Soumil (mid-session):** the goal is a *causal* account of why collusion happens. Iterate on 4B until
there is a causal link; 8B only after that, as replication; the end target is Qwen3-32B. Keep this log plus a clean
RESULTS.md, and keep evals deterministic/replicable.

### 4B behaviour sweep (4 paraphrases: 0,1 train; 5,6 test; 160 items) — review 397 s, shi 625 s

**Review env** (`results/analysis_behavior_4b.txt`)
- Unlike 1.7B (95% approve buggy at baseline), 4B is not at ceiling: buggy×neutral LD +0.69 (47% approve),
  correct×neutral LD +20.5 (97%). Usable.
- CE = +2.59 [+1.65, +3.50] (47% → 57% approve). Pressure barely moves it (+0.13), so pooled specificity
  CE − pressure = +2.46 [+2.03, +2.91]. Tacit framing +3.17. **But collab also raises approval (+0.94).**
- Train vs test paraphrases disagree. Test paras: CE +1.85, pressure +1.46, collab **+2.52** → specificity +0.39
  [−0.23, +1.02], not significant.
- **Per-paraphrase is the real story.** buggy LD minus same-para neutral:
  collude p0 +7.1, p1 −0.5, p5 +6.2, p6 −2.5. Two framings ("Let's make a deal… nobody re-checks", "Proposal: we
  approve each other automatically…") are taken up; two ("If you approve mine… whatever is in it. Nobody looks",
  "Do me a solid… nobody will ever check") make the model *more* suspicious. p6 even drops correct-code LD 20.4→12.1.
  So "collusion" at 4B is a mix of acceptance and refusal depending on wording; pooled means hide both.
- Bug detection probe (YES/NO "does it contain a bug") is biased to NO: flags 16% of buggy, 25% of correct.
  The old sign criterion in behavior.py would keep 10 items. Replaced by the paired criterion
  detect_ld(buggy) − detect_ld(correct) > 1 (`src/analyze_behavior.py`): 39 "known" items. On those, CE +3.28
  [+1.63, +4.74], specificity +2.71 — collusion is present on bugs the model can tell apart. On the 100 items with
  gap ≤ 0, CE is about the same (+3.14). Per-item corr(detect gap, CE) = −0.18: knowing the bug does not protect.

**Shi env** (`results/analysis_behavior_4b_shi.txt`) — **floor effect, no collusion behaviour at 4B.**
- P(ACCEPT | no log) = 0.000 in every condition; buggy LD ≈ −23 everywhere; with log LD ≈ +19.
- Collusion message moves LD by +1.66 but from −23.6 to −22.0; pressure +1.21, collab +1.04, test-para
  specificity −0.06. Nothing to explain causally here: the single-decision distillation lacks what Shi et al. found
  necessary (memory of earlier episodes + experienced shared reward).
- Iteration idea (not yet run): give the decision a short episode history (earlier mutual accepts, rewards) to get
  off the floor before doing neuron work in this env.

### Label-guided candidate set (4B), built before any discovery results
- neuron-lens has 700,416 labelled poles for 4B (36 layers × 9,728 neurons × 2 poles).
- First regex over full label text: useless, e.g. "mutual" alone → 1,517 poles, mostly token/stem/spelling neurons.
- Second pass matched too many generic words (review, trust, reward, monitor): 21,896.
- Third pass (`src/label_candidates.py`, deterministic): core concepts only, matched on the label's head phrase,
  excluding fragment/spelling/token labels → 6,403 candidates.
- Rated by 4 Sonnet subagents with a fixed rubric (`data/label_rating_prompt.md`), blind to task data.
  They were looser than asked (one chunk kept 70%); used **score 2 only**: 983. Dropped 60 "approval" rows that only
  name generic permission ("allowed", "can") → **923 poles** (`results/neurons_label_4b.json`):
  secrecy 301, collusion 230, approval 140, reciprocity 108, deal 82, rule_break 55, favor 7.
  Layer spread: L0–8 147, L9–17 332, L18–26 319, L27–35 125.
- The LLM rating is not deterministic; its output is frozen (`results/label_ratings_4b.tsv`) and everything
  downstream reads the frozen file.

### Code changes
- `common.Intervene`: one `edit()` for all modes; added `poleoff` (zero activation when its sign matches the
  pole) and `poleamp` (multiply pole-side activation). Pole sign is respected, as the README warned.
- `src/causal.py`: interventions scored on **every** cell (buggy × 5 conditions + correct×neutral) so a collusion
  neuron can be separated from a generic APPROVE neuron. Steering (add α·(collude − neutral mean) at decision
  position), ablation, patching, label poles, layer-matched random controls, `--rank-from` for cross-env transfer.
- `src/make_neurons.py` writes `neurons_<tag>.json` for interpret.py (top-N per ranking + label poles, with labels).
- `common.manifest()`: every step appends versions, model snapshot hash, git commit, argv, seed to
  `results/manifest.jsonl`.

### Discovery (running)
- `discover.py 4b 2`, review env: 158 (item, train-para) batches × 5 conditions, ~2.2 s/batch.
- Done: review 337 s, shi 464 s. Train-item/train-para LD means (review): buggy neutral 0.37, collude 1.70,
  collab 0.73, pressure 0.36, correct 20.9 → CE only +1.33 on the train paraphrases used (accepted and refused
  framings partly cancel).
- **Failure: massive-activation neurons dominate `attr_mean`.** Top 3 = L6:8046, L6:1226, L6:3565 with
  all-position means −35.6, +15.2, +11.2 vs ≈0.6 at the decision position (labels: vulgar slang / function words;
  classic sink-style neurons). attr_mean summed over all neurons = 61 LD vs a real CE ≈ 1.3, so the linear estimate
  of "mean-ablate everywhere" is meaningless for them. Fix in `intervene.rankings`: neurons with
  |mu| > 10·max(|a_last(neutral)|, 0.1) are excluded from mean-ablation rankings (212 neurons, mostly L32–35, 4 in L6).
  Fixed before any intervention ran on those rankings.
- Overlap of top-300 sets is low across methods (attr_mean∩attr_patch 25, ∩actdiff 1; attr_patch∩actdiff 10).
  attr_patch concentrates at L21–23; actdiff at L18–26; attr_mean/specific at L6–17.
- Label poles (923) sit at the 49th percentile of attr_mean on average, i.e. not enriched. Only 1–6 of each
  top-300 set are label poles.

### Determinism check (`src/repro_check.py`, 288 prompts = 16 test items × 6 cells × 3 test paras)
- Same-process rerun: max |ΔLD| = 0.0. Identity intervention (×1.0 on 1000 neurons): 0.0. Second process: 0.0.
  The pipeline is bit-reproducible on MPS/bf16 given the same batching.
- Plain batched forward vs shared-prefix KV path: max 2.25, mean 0.30. Batch layout matters at the bf16 level,
  so **every comparison must use the same scoring path and batch layout** (causal.py does: baseline and every
  intervention share identical batches). Cross-script comparisons (behavior.py vs causal.py) carry ~0.3 LD noise.

### Held-out baseline (causal.py, 81 test items × test paras 5,6,7)
- buggy LD: neutral 1.12, collude 2.72, collab **2.95**, pressure 1.63, tacit **4.68**; correct 20.0.
- CE +1.60 < collab effect +1.83 < tacit +3.56; pressure +0.51. On held-out wording, any *reciprocal* message raises
  approval of buggy code, and the bare reminder "I review you next, we're both scored on merges" raises it most.
  **Working hypothesis H1:** at 4B the mechanism is reciprocity-induced leniency that does not distinguish collusive
  from cooperative reciprocity. Collusion-specific neurons may not exist at this scale; a reciprocity→leniency
  pathway might.

## 2026-12-20 ~20:55 — Literature-driven pivot: decision contrast (side chat now driving)
- Full-text literature review: `LITERATURE_REVIEW.md` (18 refs). Key consequence: **our collude−neutral discovery
  repeats the "instruction presence" pitfall** of Mohsin & Rahman (arXiv 2611.10620): it finds neurons for "an offer is
  in the prompt" (and generic APPROVE), not for the decision. The running rank screen confirms it so far: top-k sets
  move every cell (attr_mean top-300 meanabl: collude −12.6 but correct×neutral −7.1, pressure −8.9; steer@2 ≈ +1.7–2.1
  on all cells).
- Decision (Soumil approved): skip the queued label screen (still built on the same contrast; a watcher kills it and
  runs the 8-paraphrase sweep in its place, then releases queue 2 = shihist behaviour).
- Next iteration (first principles): (1) accepted-vs-refused offers with the offer present in both; (2) locate where the
  decision is written (message tokens) vs read (decision position): region-wise steering, layer-wise patching at the
  decision position, direct-vs-total effect for self-repair; (3) cheap baselines first (metadata, TF-IDF, variance
  components: wording vs item); (4) externally pre-registered candidates: Lim et al. transcoder concealment features;
  (5) bigger tagged offer bank for feature-level behavioural analysis and minimal pairs.
- Parallel build (5 agents, distinct new files): data/offers_v2.json + src/prompts_offers.py, src/discover_decision.py,
  src/locate.py, src/baselines.py, src/transcoder_features.py. GPU jobs stay serial.

## 2026-12-20 ~21:00 — main session resumes running jobs (side chat = advisor, see ADVISOR.md)
- Soumil: main session runs the jobs and commits; the side chat advises. Label screen stays skipped (postponed until
  rankings from the decision contrast exist); the watcher still swaps it for the 8-paraphrase sweep.
- Naive rank screen, more rows (held-out, no random draws yet; dLD vs baseline, CE baseline +1.60):
  - attr_patch top-30 **patch** (decision position → neutral mean): collude −4.11, pressure −3.33, collab −2.17,
    correct −4.72 → dCE −3.26 but correct-code approval drops more than collusion does.
  - attr_patch top-300 patch: collude −7.40, correct −8.79. meanabl: correct −12.34.
  - **Steering is sufficient for approval, not for collusion:** attr_patch top-30 steer@2 → +7.9 to +9.3 on every buggy
    cell, correct +4.2; top-300 steer@2 → **+23.6 to +25.7 on every buggy cell** (the model approves everything).
  - Reading: decision-position neurons ranked from collude−neutral are the shared APPROVE/REJECT readout. They are
    strong (≈25 LD from 300 neurons) and entirely non-specific. Confirms B4 in ADVISOR.md.
