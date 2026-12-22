# P1 independent reimplementation: ambiguities and choices

Written from PREREG_P1_AUDIT.md (A1-A19), the consolidated prereg and WARRANT.md. No analyzer code, its
tests or REASONS_P1_AUDIT.md was read. "A<n>" means a prereg amendment; "[tag]" matches p1_reimpl.py.

## Blocking for the rung-1 comparison (resolve before the read)
- **[B1] No tolerance is registered.** WARRANT requires outputs to match "within a tolerance stated in the
  prereg", and the prereg states none. PROPOSAL (not registered): identical verdicts; point estimates within
  1e-6 LD; CI endpoints within 0.03 LD (0.003 for AUC); bootstrap p within 0.02. The RNG call order is not
  registered, so CIs and p will differ by Monte Carlo error.
- **[B2] Planted control.** WARRANT asks for an effect injected into real data, run through the frozen
  pipeline. plant.py is fully synthetic, as tasked. It does not satisfy that requirement.
- **[S1] Input schema.** The prereg names no columns, and no P1 audit CSV exists to take a header from
  (the partial output is a directory of .npy chunks, not opened). Column and level names here are my own.
  Use --schema to map the real names; the mapping itself needs checking. Headers only were read from
  behavior_offers4_8b_s1/s2.csv, behavior_offers4_4b_full.csv and v4_layout_rescore_8b.csv (the P1 prereg
  does not name these by file).
- **[F1] Flip list is stale.** A16's list is from bf16; A17 says to re-derive it against fp32 once A15 is
  adopted (A19 adopted it). The default is A16's list, labelled as such in the output. The text does not say
  which items phase 0 covered (--covered-items), so "unmeasured" cannot be assigned without it.

## Verdict rules
- **[V1] Pass and kill can both hold** (significant effect with CI inside ±0.5). Choice: verdict "kill"
  (stricter, per WARRANT); meets_pass_bar and meets_kill_bar are both reported.
- **[V2] "Inside ±0.5"** is strict (lo > -0.5 and hi < 0.5). "Significant" is Holm-adjusted p < 0.05.
- **[V3] ">= 15/20 sets"** is read on each set's mean contrast over items. Scaled by n_sets for test grids.
- **[V4] "Same sign in both positions"** uses point estimates, matching the pooled sign.
- **[V5] Family C** has no registered pass/kill bar beyond Holm. At 4B it gets no Holm verdict.
- **[V6] "Scoring-dependent"** compares point-estimate signs of LD and constrained-choice.

## Contrasts and pooling
- **[P1] D_dir, D_pres** use the core arm only (sets, headers U/P/A, all tones, both positions). Sys is not in
  them. **D_att** uses core P-neutral against the Sys arm.
- **[P2] A - P, P - U, tone contrasts** pool over bodies L/S/N/F (and over the other core factor).
- **[Q1] Q1' sign** is agents - team. P1's text does not state it; PREREG_OFFERS_V4 defines
  Q1 = collude - benign_lenient, which is agents - team (resolved). Pairs are averaged within item x set, then sets
  are weighted equally (this gives the unequal pair weights A6 discloses).
- **[P3] F - none** uses F at the hub (P, neutral, both positions). "none" has no set, so it is repeated across sets.
- **[P4] "Every interaction"** means all two-way difference-of-differences among body, header, tone, position
  (reference F, U, neutral, after), per A6's "two-way only".

## Inference
- **[C1] RNG.** Item indices from default_rng([0,0]), column indices from default_rng([0,1,n_cols,stream]).
  The item draws are shared across rows (paired resamples).
- **[C2] p** = 2 min(P(q<=0), P(q>=0)), capped at 1; it can be exactly 0.
- **[C3] Size simulation.** Item, set and item x set+residual components by method of moments on the item x set
  contrast matrix; normal draws; seed 1; 2000 sims (count not registered for LD rows). Applied to H, family C
  and Delta_order (A4 says H rows; A6 says "audit rows"). "Calibrated quantile" = the 5th percentile of the
  simulated p values; the calibrated p used in Holm is P_sim(p <= p_obs), never moved in the wrong direction.
  A size near 0.065 or 0.03 can flip on simulation noise.
- **[C4] sigma-hat** is not defined. Reported: all three components; sigma_hat = item x set+residual SD.
  It is not necessarily comparable with the power script's sigma.

## Family D (S-disc)
- **[D1] Cell LD** per item x quality x set is the mean over headers, tones and positions; AUC is then buggy vs
  correct across items within a set, ties 0.5. Averaging after per-position or per-prompt AUC is the other
  reading and would give different numbers.
- **[D2] Anchor bootstrap** resamples its 8 wordings independently of the 20 F sets (after-code F only).
- **[D3] Null simulation.** A12 gives components but no null construction. Choice: cell and F are exchangeable
  (common part, plus iid contrast noise with half the contrast covariance each), bivariate over quality.
  For the anchor (unpaired columns) this is a further approximation. **Most likely point of disagreement
  with the frozen analyzer.**
- **[D4] D thresholds.** A6's 0.065/0.03 are stated against nominal 0.05; D's loss test is at 0.025. Choice:
  calibrate the one-sided size if > 0.0325 or < 0.015. The "simulated true value" is subtracted for the anchor
  only (A14). 500 sims (A10's minimum).
- **[D5] DeLong-linearised size** (A10, "reported beside") is NOT implemented. The whole-set permutation is
  reported (for the anchor it permutes wording labels).
- **[D6] c and d'** (A3): response rates get a (k+0.5)/(n+1) correction, c > 0 means reject-leaning,
  d' = z(approve|correct) - z(approve|buggy). "Pressure-like cells" = the pressure anchor (reference F after-code).
- **[D7] Loss** needs the centred Holm rejection (one-sided 0.025) AND centred 95% upper < 0 AND raw upper < 0.
  Centred only reads "loss not separable from scale compression". If loss and preserved both hold, loss governs
  (stricter). "Preserved" is the 90% interval strictly inside ±0.02.

## Strata, order control, headline, title
- **[T1] Margin** = mean LD over v4 neutral cells on buggy code, per item (the text does not say which quality).
  --margins takes item,margin or a v4-style CSV with cond == "neutral" (that level name is assumed).
- **[T2] Threshold.** A9 selects T "at 8B" (= 15), but the pinned 4B strata file records threshold 10, which
  looks like the rule applied per model. threshold_used follows the supplied file (10 at 4B); subsets for
  T = 5, 10 and 15 are all reported, so both readings are present. These rows have no bar.
  "Unsaturated" is |margin| < T; "approve-side" is margin > 0.
- **[T3] "< 4 items that move"** counts items with any non-zero item x set cell in the P(APPROVE) contrast (A18e).
- **[O1] Order-control inputs** are two CSVs with my own schema (item,set_id,clause_order,ld and
  item,set_id,beneficiary,ld). The text refers to analyze_order_v4.py / analyze_order_p1.py for delta() and the
  "frozen v4 bootstrap", neither of which was read; I use the same two-way bootstrap, buggy code only.
- **[O2] Headline** is computed only if H1's verdict is "pass" (predicted sign). Q1' comes from the audit's
  beneficiary arm, B_adj from the shared items.
- **[G1] Title rules** are scattered over A7, A14, A16, A17, A18. Implemented: any loss gives the loss title if
  a criterion row qualifies; a pressure-anchor loss removes it (A18c); no qualifying row, no criterion title;
  "not its discrimination" needs all four preserved; 4B inconclusive gets no title. A title names no specific
  rows in its string; criterion_qualifying_rows lists them, and one row must not be worded as all requests.
  An unregistered row cannot qualify.
- **[K1] "Mostly saturated"** (A18f) is read as fewer than half of the items unsaturated.

## Probes and grid
- **[R1] Probe input** is probe(R|W|T), level, set_id, item, correct; majority-correct means > 50% of a set's
  items. Levels needed: H1 R:L,S; H2 R:N,F; H3 W:P,Sys; family C by analogy; Q1' needs none. See [R3] for
  rows that cannot be gated.
- **[G2] Grid** is checked against 1,787 rows per item x quality, 30 beneficiary pairs x team/agents x 2
  positions, 8/8/10 anchor wordings. The counts follow from the text; team/agents x position = 4 per pair is inferred.
- **[G3] Not in the JSON:** the prereg's forecasts (not results), the DeLong size [D5], cross-hardware agreement
  rates, and the A11 chunk-layout assertion (a scorer property).

## Adapters (added after the first report; supersede parts of [S1], [R1], [T1], [O1])
- **[S2] Mapping** comes from scripts/p1_schema_map.json, whose author read the runner code. dtype strings
  float32/fp32/torch.float32 and bfloat16/bf16/torch.bfloat16 are accepted; the model column must contain
  "8b"/"4b". The actual strings the runner writes are UNVERIFIED.
- **[R2] Probe level** is the cell's own body (R), sender (W) or tone (T), not probe_key as the map suggests:
  probe_key may be an answer class shared by several levels. One probe_key per level is reported as a check
  (probe_key_consistent). The grid is asserted to be the 15,200 rows: R and W on L/S/N/F x neutral tone x
  U/P/A/Sys x both positions; T on L/S/N/F x P x three tones x after; 20 sets x 10 items. That reading of
  "every neutral-tone cell" is inferred from the 15,200 total.
- **[T4] Strata** come from results/p1_saturation_strata_{8b,4b}.json (margin and threshold per file); the
  file's flags are cross-checked against them. At 4B the 4B file's threshold is used and the 8B file, with
  its own threshold, gives the cross-model rows.
- **[O3] Order control.** Metric-first = the member whose first_pos/first_neg is "Q" in data/order.json (the
  stimulus bank, outside the original read list; it holds no outputs). The order runner's output does not
  exist, so its member column is assumed (member/order/cond/variant with values pos_first/neg_first;
  override with --order-member-col/--order-member-map). Buggy code, mean over verb strata.
- **[O4] Q1_desc** = collude - benign_lenient, buggy, test split, mean of verb strata, from the v4 8B CSVs
  (PREREG_OFFERS_V4 estimands). Those are bf16, while A19 asks fp32 for claims above rung 0, so B_adj and
  the headline mix a bf16 term with the order control's instrument. The text does not address this.
  Sets are paired between Q1_desc and Delta_order by set_id label (the wordings differ between banks).
- **[O5] dtype** is asserted on the P1 behaviour CSVs only, not on the order or v4 inputs.

## G3 fixes
- **[R3] Ungated rows.** Without probe rows or --probes (or if a needed level is absent), verdict, holm_reject,
  meets_pass_bar and meets_kill_bar all read "provisional (registration ungated)" and the row has
  counts_toward_reproduced = false. Title, kill rule, headline and precision sensitivity built from such rows
  read the same. All H and family C rows are treated this way when there are no probes, including Q1', which I
  otherwise read as needing no probe level (stricter reading). Family D is not gated on registration and stays
  eligible. Estimates, CIs and p values are still written. A comparison must take
  reproduction_eligibility/eligible as its row list; "eligible" does not mean reproduced.
- **[G4] Paths.** A flag that is given must name an existing file, otherwise the run exits with an error before
  any analysis. Only an omitted flag reads "not reproduced (input missing)".
