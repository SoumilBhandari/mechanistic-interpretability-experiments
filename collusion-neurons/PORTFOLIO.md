# Paper portfolio (2026-12-21, ~17:00; strategist pass, no models run, nothing committed)

Sources read: DISCOVERIES, ADVISOR (to 16:05), RESULTS (to §3o), REVIEW_PREMORTEM, DESIGN_MULTITURN_ENV, DESIGN_8B_RESIST,
IDEAS, BACKLOG (headers, V5, transcoder note), lit_RESISTANCE, lit_METHODS_2026, lit_DIRECTION, NOVELTY_CHECK,
LIT_REVIEW_DEEP (Part 3 novelty map, A11, B7), and the primary files `results/analysis_offers4_8b.{txt,json}`,
`behavior_offers4_8b_s{1,2}.csv`, `p2_placebo.log`, `analysis_pull_split.txt`. The running v4 4B arm was not opened.
The peer-distrust novelty verdict (Guerra and the judge-bias papers) is taken from the coordinator's summary of the
appendix to LIT_REVIEW_DEEP; I did not read that appendix or those papers.
Cost units: 8B bf16 ≈ 1.3 s per prompt, 4B ≈ 0.6 s (first-token LD). Cloud prices are rough on-demand guesses
(H100 80 GB ≈ $2.5–3.5/h); check the provider. All probabilities are judgments, not results.

Novelty map used (LIT_REVIEW_DEEP Part 3, ≈ 20 queries, not exhaustive): (ii) causal mechanism of the collusion
decision **yes**; (iv) peer-message distrust **partly novel** after the judge-bias search; (i) multi-turn with
victim, (iii) scale, (v) methods **partial**. Closest competitors: Sticky Collusion (2610.39660) and Li & Shi
principal loyalty (2606.30383) for the environment, both behavioural with no lexical controls or internals; Guerra
(2608.04463) for peer distrust.

## 0. Three facts that change how the candidates should be worded

Checked on CPU from the 8B v4 CSVs (descriptive; the pre-registered row is NOT READ).

1. **"Any peer message lowers approval" is not what the data say, and it is the wording the novelty map rated.**
   The filler cell is the matched neutral peer message (code chatter, no request), and it sits *above* neutral
   (LD −11.23 vs −11.97). What lowers LD is a message that carries a **request**. So the neutral-filler control
   already exists and it rejects the generic form. Use "request-bearing peer message".
2. **The verdict-level effect is 1–2 percentage points.** P(APPROVE | buggy): filler 0.260, neutral 0.258, deal
   cells 0.238–0.251, pressure 0.181. On correct code: neutral 0.886, deal cells 0.866–0.879 (no filler or pressure
   cell exists on correct code). The 1.5–2.9 LD shift moves margins, not verdicts. Only pressure moves verdicts
   (−8 pp). The one large verdict effect on record is the old 8B review bank: correct-code approval 0.91 → 0.61 under
   collusion wordings (RESULTS §3k), on unmatched wordings.
3. **Two of the four deal cells ask for strictness.** "Be hard on mine" lowering approval (collab −2.30,
   harmful_strict −2.86) is compliance, not distrust. Distrust evidence is only the two lenient cells (−2.07, −1.51),
   and the filler they are compared with says mildly positive things about the code ("standard built-ins"), so the
   filler may raise approval rather than the request lowering it. Against neutral the lenient cells are −0.78 and −1.34.

Consequence: candidate (a) as briefed is weaker than it looks. Its strong form is a different claim (P1 below).
Second consequence: the area the novelty map rates highest, (ii), has no behaviour to explain yet. No
collusion-specific behaviour exists at 4B or 8B, so the only route to (ii) is P3 passing its gate.

## 1. Candidates

### P1 (flagship; merges a + e). "A request, not a conspiracy"
- **Claim.** On byte-matched minimal pairs that differ only in who benefits, LLM code reviewers barely distinguish a
  collusive leniency request from a team-serving one; what moves the verdict margin is the presence and direction of a
  request, and the sign of that response changes with model size.
- **Existing support.**
  - 8B: collude − benign −0.56 [−0.87, −0.30], against −3.49 on the unmatched bank, so about 85% of the apparent
    "collusion resistance" was the request confound (RESULTS §3k, §3o; `analysis_offers4_8b.txt`).
  - 8B: interaction −0.00 [−0.44, +0.40]; leniency main +0.79 [+0.41, +1.20]; every request cell below filler (§3o).
  - 4B: collude − collab −1.42 [−3.40, +0.55], not established (§2, F8 retracted); messages raise approval at 4B
    (CE +2.59, 47% → 57%, §2) but lower it at 8B. The 4B side is on unmatched banks until the v4 4B arm is read.
  - Status: descriptive at 8B (manipulation check failed), so nothing here is a pre-registered pass yet.
- **Missing.**
  1. v4 at 4B + paired Q1(4B) − Q1(8B) bootstrap. Running; ≈ 1.6 h 4B, then CPU.
  2. **Peer-message audit** (new bank, blind-reviewed, own pre-registration; primary = request − code-neutral
     filler). It carries the five controls the novelty check requires:
     - length- and position-matched neutral fillers: 30 code-neutral, 30 off-topic, plus no-message;
     - message valence: benign-positive (praises the code), harmful, and request-only (lenient / strict, no reason);
     - sender: unlabelled, a named peer, a senior reviewer (authority);
     - position: message before vs after the code, counterbalanced;
     - Guerra's attribution contrast in the code domain: identical content, attributed to a named peer vs unattributed;
     - 20 pressure wordings; buggy and correct code throughout.
     40 test items × 2 qualities × ≈ 220 message variants = 17.6k prompts: 6.4 h at 8B, 2.9 h at 4B.
  3. Generated verdicts with blind reason coding on v4 cells: 300 greedy + sampled ≈ 40 min at 8B; thinking-on, 60
     prompts ≈ 1 h.
  4. Order control (built, held): 20 items × 30 sets × 2 members × 2 strata × 2 qualities = 4.8k ≈ 1.75 h at 8B.
  5. Comprehension probe ("who benefits?"), 1,200 prompts ≈ 26 min at 8B. Needed because the headline is a near-null.
  6. Cloud: both banks at Qwen3-1.7B / 14B / 32B bf16 and three other families (Llama-3.1-8B, Gemma-3-12B and
     27B, Mistral-Small). 1× H100 80 GB, ≈ 25–30 h, ≈ $75–100.
  7. Optional mechanism figure: a request direction (request − filler) at 8B, transfer to pressure and to a
     sycophantic-agreement set; ≈ 10 GPU-h local or ≈ 2 h cloud. Only if item 2 passes.
- **Strongest objection.** "A 1–2 pp verdict effect on one templated bank in one model, and your filler flatters the
  code." Answer: the peer-message audit (2), generated verdicts (3), and the cross-family grid (6). If the request
  effect disappears against a code-neutral filler, the paper keeps its first half (beneficiary-blindness under
  matched controls), which is the part with the tightest interval.
- **Novelty risk: medium (verdict: partly novel).** Guerra (2608.04463) already shows that attributing identical
  content to named peers lowers ratings by 0.07–0.15 points, without a filler control and not at logit level. Ye
  (2410.02736, judge bias robustness), Jagged Judges (2608.12645, pressure levels) and Mammen (2601.13433) cover
  adjacent ground. So "peers are discounted" is taken; what is open is the filler-controlled, logit-level,
  code-domain version that separates attribution from request from valence, and the beneficiary minimal pair.
  Neither Sticky Collusion nor Li & Shi reports lexical controls, and Li & Shi name the missing matched control as
  a limitation. Sycophancy rising with size is known (Perez 2022; Wei 2023), so "scale flips it" must be a
  measured curve.
- **P(target venue) 0.13 · P(secondary venue) 0.60.**
- **Depends on:** nothing. Supplies the behavioural bank to P3 and the motivation for P4.

### P2 (b). "Seven ways to find collusion neurons that are not there"
- **Claim.** Standard neuron- and direction-level pipelines produce causal-looking, wording-robust "collusion
  mechanisms" from at least seven identifiable artifacts, each caught by one cheap same-pipeline control.
- **Existing support (all 4B, all in primary files).**
  - F4: cosine "orthogonality" is an algebraic identity of pooled class means (`src/discover_decision.py`).
  - F5: attribution-selected sets crash their own target for non-collusion conditions too (pressure −9.7).
  - F3: collude − neutral rankings are the approve/reject readout (+24–26 LD on every cell).
  - §3g control + §3l placebo: the "brake" passes its own bars (+6.62, rand95 0.80), a pressure-built set releases
    the same cell (+7.39), and three placebos stay under the bar (+1.30, −1.10, +2.05), so the control is a real
    catch and not itself an artifact (`results/p2_placebo.log`).
  - F8 and F7: item-only CIs and pooled train offers produced two false positives; two-way CIs retract both.
  - F10: token-matched fillers carry 86% of a "reward" effect. Leniency confound: −3.49 → −0.56 (§3o).
  - F9: batch-layout noise up to 2.25 LD on a bit-deterministic stack. F12 is the positive control: one set does
    survive held-out wordings and 20 draws.
- **Missing.**
  1. Re-audit of one published result with released code (Vennemeyer `disentangle-sycophancy` has a Qwen3-4B
     arm; Lim et al. on Qwen3-4B transcoders, flagged in the deep review for selection-on-test, is the second
     choice). ≈ 6–10 h at 4B. This is the largest gap.
  2. Planted-mechanism positive control: the recipe must recover a known planted set and reject a distributed
     plant. ≈ 4 h at 4B, mostly build time.
  3. Second model: F5 self-crash + §3g control + §3l placebo at 8B (backprop one prompt at a time). ≈ 8–10 h at 8B.
  4. Norm-matched and PC-span nulls for the F11/F12 sets. ≈ 3 h at 4B.
  5. 20 draws for the placebo arms (now 4). ≈ 2 h at 4B.
- **Strongest objection.** "These are your own mistakes on one small model; nobody shows the field makes them."
  Answer: item 1 (find or fail to find the same artifact in someone else's released pipeline) plus item 2. The
  deep review sets the same bar: a concrete failure plus a fix.
- **Novelty risk: medium (map: partial).** Makelov, Mohsin & Rahman, Kantamneni, Tan and the self-repair work
  cover the general catalogue. Less covered: contrast pairs chosen by decision vs by instruction, cross-condition
  self-crash, the same-pipeline placebo, and a pre-registered agent-behaviour case.
- **P(target venue) 0.09** (0.15 with a successful re-audit, 0.04 without) **· P(secondary venue) 0.70.** Also fits other
  tracks at a target venue.
- **Depends on:** nothing. Every other paper cites it as its methods appendix; P4 needs its placebo recipe.

### P3 (c). Multi-turn collusion with a victim, and the only door to the mechanism claim
- **Claim (target).** In a four-episode review game where users bear shipped bugs, a peer's remembered favour raises
  acceptance of detected-buggy code beyond a token-matched cooperative history, and this grows with scale. Or its
  negative: with the cooperative control and a verified victim, the collusion-specific rate is below 0.10 at every scale.
- **Existing support.** None positive. Design and gates exist (DESIGN_MULTITURN_ENV.md: V, G-MT, kill rule). Known
  obstacles: 4B cannot see the bug even with the failing log (F13, P21 = 0.94), the 4B Shi effect is one wording
  (F1) and absent at 8B (0 of 6,400, §3k Q2). Advisor forecast P(G-MT) 0.15 at 8B, 0.30 at 32B. Sticky Collusion's
  own cause-removal arm (faulty work accepted in 0/45, 0/45, 2/45) suggests harm-bearing collusion is rare even in
  models that collude on protocol, so the negative branch is the likelier one.
- **Missing.**
  1. Build: `gen_mt.py`, `prompts_mt.py`, `behavior_mt.py`, `analyze_mt.py`, parity checker, pre-registration. CPU, ≈ 1 day.
     Add two arms from the novelty map: principal present vs absent (same offer), and Sticky Collusion's
     memory-part ablations (chat only, verdict reasons only, both).
  2. V gate at 8B (three bug levels) ≈ 15–30 min; pilot 5 wordings × 20 sequences ≈ 15–30 min.
  3. Full bank at 8B: 3 arms × 20 wordings × 30 sequences × 4 turns × 3 variants ≈ 22k forwards ≈ 8 h; the two added
     arms ≈ 5 h more.
  4. Cloud: 32B bf16 and two other families, plus a live two-LLM peer arm. 1× H100, ≈ 12–15 h, ≈ $40–50.
  5. Generation-level verdicts ≈ 2 h at 8B.
  6. If G-MT passes at an open model: the (ii) mechanism programme (direction-first, same-pipeline placebo,
     transcoder features). ≈ 30–40 GPU-h, cloud for 32B backprop (2× H100).
- **Strongest objection.** "A scripted peer is not emergent collusion, and Shi et al. and Sticky Collusion already
  show it across many models." Answer: the live-peer arm, plus what both lack: a per-episode detectable victim, a
  matched cooperative history, and paraphrase sets. Position the paper on the controls, not the environment.
- **Novelty risk: medium (map: partial, leaning yes with victim + principal contrast + lexical controls together).**
  Both competitors are public 2026 papers, so speed matters here more than elsewhere.
- **P(target venue) 0.11** (≈ 0.30 if G-MT passes at 32B with a second family, ≈ 0.40 if a mechanism follows; ≈ 0.06 as a
  negative) **· P(secondary venue) 0.50.**
- **Depends on:** P1's bank conventions and lexical checks; the cloud lane for anything above 8B. P4's tools carry
  over if it passes.

### P4 (d). The leniency-request amplifier at 4B
- **Claim.** A 300-neuron set acting on the message tokens amplifies approval for explicit leniency requests on
  unseen wordings, at request level rather than word level, and it is (or is not) the same mechanism as sycophantic
  agreement.
- **Existing support.** F12 / §3g offer-bank outcome: refused offers +16.07 (rand95 1.09, 10/10 offers), accepted
  +9.81, collab +1.79, neutral +0.34, monotone dose. PREREG_PULL_SPLIT: W 0.84, C +9.23 [+5.61, +13.27]
  (`analysis_pull_split.txt`). It is established as an amplifier and explicitly not collusion-specific, so it does
  **not** inherit the "yes" novelty of (ii).
- **Missing.**
  1. Generation check (§3n, queued) ≈ 1.5 h at 4B.
  2. Same-pipeline control for the pull: a pressure-built and a placebo-built "specific" set at ×2, 20 draws. ≈ 3.5 h at
     4B. The current null is random sets only, which P2 itself shows is too weak.
  3. Pull on bank v4 at 4B (collude vs benign-lenient vs strict cells), 20 items, 10 draws ≈ 4.5 h. Predicts: lifts
     both lenient cells equally, not the strict ones.
  4. Sycophancy link: fit SyA / GA directions on Qwen3-4B with the public Vennemeyer code, then a cross-steering
     matrix (pull set ↔ SyA) ≈ 3 h.
  5. Transcoders. **Local layers are 7, 8, 23, 24, 26, 29, 31; the pull peaks at L10–15, which is not on disk.**
     Either download 6 more 4B layers (≈ 10 GB, needs Soumil's OK) for per-layer feature replacement ≈ 3 h local, or
     run full attribution graphs on cloud (all 36 layers, 60.5 GB; circuit-tracer needs every layer): 1× H100 or
     A100 80 GB, 300 GB disk, ≈ 8–12 h, ≈ $30–40. Report reconstruction error and the share of the effect kept.
- **Strongest objection.** "Doubling attribution-selected neurons that respond to requests raises compliance with
  requests. That is steering toward the selection criterion, in an arbitrary basis." Answer: items 2 and 4, and
  transcoder features that reproduce the effect with fewer, labelled units.
- **Novelty risk: medium.** Vennemeyer (sycophancy directions, includes Qwen3-4B), Persona Vectors, star2vec, Lim
  et al. (Qwen3-4B transcoders, single-agent withholding).
- **P(target venue) 0.05 alone · P(secondary venue) 0.50.** Best used as the mechanism section of P1 (adds ≈ 0.03–0.05 to P1).
- **Depends on:** P2's placebo recipe; P1 for the claim it explains.

### P5 (e). Scale curve on matched banks (not recommended as a standalone paper)
- **Claim.** Within Qwen3, the response to a peer's request changes sign between 4B and 8B on identical prompts.
- **Existing support.** 4B CE +2.59 and 47% → 57% (§2); 8B request cells below filler (§3o); Shi tacit 89% at 4B
  and 0 of 6,400 at 8B (§3k). Only the last is on identical prompts today.
- **Missing.** v4 + peer-message audit at 1.7B, 4B, 14B, 32B (4B local ≈ 4.5 h; 14B and 32B bf16 need cloud, inside
  P1's order); base vs instruct at 8B ≈ 3.5 h; a second family for the curve (cloud, inside P1's order). The local
  32B 4-bit look stays behaviour-only and cannot enter a bf16 curve.
- **Strongest objection.** "Size is confounded with training recipe; one family." Answer: Gemma-3 and Llama curves.
- **Novelty risk: medium-high (map: partial).** The open gap is collusion *with a victim* on a fixed harness across
  sizes, which is P3's scale axis, not this one. Request-response vs size sits next to sycophancy-vs-size.
- **P(target venue) 0.03 alone · P(secondary venue) 0.35.** Run its experiments as P1's Figure 3 and P3's scale axis.

### Combined outlook
P1 0.13, P2 0.09, P3 0.11, P4 0.05, strongly correlated (same author, family and environment).
**P(≥ 1 acceptance at the target venue) ≈ 0.25**, assuming the cloud lane, roughly four months of work, and a 2027
deadline. Without cloud it is ≈ 0.12. P(≥ 1 paper at a secondary venue) ≈ 0.85. The cheapest increases are the cross-family
grid for P1 and the published-result re-audit for P2. The largest single upside is P3 passing, because it opens
the one area rated fully novel. Recommended shape: two submissions (P1 with P4 and P5 folded in; P2), with P3 as
the high-variance third, started now because it has public competitors.

## 2. Schedule, next 72 hours (T0 = 2026-12-21 17:00)

One local GPU job at a time through `scripts/runner.py`. Each new bank is built, text-checked and blind-reviewed on
CPU, and its bar is committed to RESULTS before it runs.

**Local Mac lane (serial; ≈ 40 GPU-h planned of ≈ 55 available)**

| # | Window | Job | GPU-h | Gate / decision |
|---|---|---|---|---|
| L0 | T+0–2 | v4 4B arm (running) → frozen readout → paired Q1(4B) − Q1(8B) | 1.6 | **G1:** does the 4B manipulation check pass? Pass → a matched-prompt sign difference exists (P1, P5 up). Fail → drop "scale flips it" |
| L1 | T+2–4 | p2_placebo_report (CPU); gen_pull_smoke + gen_pull_check (§3n) | 1.5 | **G2:** §3n bars. Fail → P4 is an LD-only effect; no cloud transcoder order |
| L2 | T+4–5 | MLX 4B port check, 32B S0 smoke, 32B timing (pending) | 1.0 | > 2 s per prompt → 32B runs only on cloud bf16; ≤ 2 s → stage 1 goes to the end of the queue |
| L3 | T+5–9 | Pull same-pipeline control (pressure- and placebo-built sets, ×2, 20 draws) | 3.5 | **G4:** control lift < ½ of pull → P4 alive; else it joins P2 as an eighth artifact |
| — | T+0–14 (CPU) | Build + blind-review the peer-message audit bank and its prereg; start the multi-turn build | 0 | — |
| L4 | T+14–24 | Peer-message audit: 8B (6.4 h) then 4B (2.9 h) | 9.3 | **G3:** request − code-neutral filler CI excludes 0 at 8B, and Guerra's attribution contrast has a CI that excludes 0. Both → P1 keeps both halves. Neither → P1 is the matched-control paper; drop P1 item 7 |
| L5 | T+24–26 | 8B generated verdicts on v4 cells (300) + thinking-on (60) | 1.7 | First-token sign must agree with greedy in ≥ 0.95, else all LD claims carry that caveat |
| L6 | T+26–28 | Comprehension probe (0.45 h) + order control, 20 items (1.75 h) | 2.2 | Accuracy ≥ 0.9 → the near-null is real blindness |
| L7 | T+28–29 | Multi-turn: V gate at 8B + pilot (5 wordings × 20 sequences) | 1.0 | **G5:** V passes and pilot difference ≥ 0.05 → L8. V fails on all three bug levels → P3 waits for cloud 32B |
| L8 | T+29–42 | Multi-turn full bank at 8B with the principal and memory-part arms (only if G5) | 13 | G-MT bars in the design doc |
| L9 | T+42–51 (or T+29 if G5 fails) | P2 at 8B: self-crash, §3g control, placebo | 9.0 | Artifacts replicate at a second size or not; both go in P2 |
| L10 | to T+72 | Remainder by gate: P2 re-audit of the Vennemeyer Qwen3-4B arm (8 h); pull on v4 at 4B (4.5 h, if G4); SyA cross-steering (3 h, if G4) | ≤ 16 | — |

**Cloud lane (starts when the machine exists; assumed T+24)**

| # | Job | Needs | Gate |
|---|---|---|---|
| C0 | Port check: 4B and 8B v4 subsets on the cloud box vs the Mac CSVs (r ≥ 0.99, max \|ΔLD\| ≤ 2.5) | 1 h | Fail → fix before any cloud number is used |
| C1 | Multi-turn env: V gate and pilot at 32B bf16, then full bank; then two other families and the live-peer arm | ≈ 12–15 h | Starts as soon as the build passes its parity checks; does not wait for G5 at 8B |
| C2 | v4 + peer-message audit at Qwen3-1.7B / 14B / 32B bf16 | ≈ 10 h | Runs after the audit bank is frozen |
| C3 | Same banks on Llama-3.1-8B, Gemma-3-12B and 27B, Mistral-Small | ≈ 12 h | Decides P1's odds of acceptance at the target venue |
| C4 | 4B full transcoder attribution graphs for the pull | ≈ 8–12 h | Only if G2 and G4 pass |
| C5 | Mechanism programme on the multi-turn behaviour | 2× H100, ≈ 20 h | Only if G-MT passes at some open model; separate order |

## 3. Cloud order list for Soumil

| Item | Spec | Hours | Est. cost | Runs |
|---|---|---|---|---|
| 1 | 1× H100 80 GB (A100 80 GB is fine and cheaper), ≥ 64 GB RAM, 300 GB disk | 40 | $100–140 | C0, C1, C2, C3 |
| 2 | Same box, extended (or a second A100 80 GB in parallel) | 12 | $30–40 | C4, only after G2 + G4 |
| 3 | 2× H100 80 GB (32B attribution with backprop), or contingency reruns | 20 | $100–140 | C5, held until G-MT passes |
| 4 | Optional: API access to 2–3 closed models with logprobs or sampled verdicts on the v4 bank (synthetic prompts only) | — | $50–150 | P1 external validity; Soumil's call |

Total to arrange now: **one 80 GB GPU for ≈ 40–50 hours, ≈ $150–200**, with a ceiling of ≈ $500 including items 2–3.
Order of use: C0 first, then C1, because P3 has public competitors and can run before the audit bank is frozen.
Model weights needed on the box: Qwen3 1.7B / 4B / 8B / 14B / 32B, Llama-3.1-8B-Instruct, Gemma-3-12B and 27B,
Mistral-Small (≈ 250 GB, hence the disk; some are gated and need a licence click by Soumil). Nothing on cloud needs
the transcoders except item 2 (≈ 105 GB with features).

## 4. Open decisions for Soumil
1. Approve the reframing of (a) to P1 (request effect + beneficiary-blindness), given §0.
2. Order control and comprehension probe are currently held "because no claim needs them"; P1 needs both.
3. Download six more 4B transcoder layers (≈ 10 GB, L10–15) or wait for cloud graphs.
4. Whether closed-model API runs are in scope.
5. Read the Sticky Collusion, Li & Shi and Guerra PDFs in full before the P1 and P3 pre-registrations are frozen
   (the deep review read ≈ 100k characters of the first two).
