<!-- Public copy (2026-12-22) of the frozen card (private repo commit 0a2685a, frozen 19:10:44 EST before job A); a line naming the paper it serves was removed; no rule or amendment changed. -->
# EXPLORE card: case-12 factorial (advisor-approved idle-slot Mac job, 2026-12-22 18:41 EST)
1. **Question / design:** which factor moves first-token LD on Qwen3-8B (MPS bf16)? Use the 30 E4b bugged prompts × 3 arms (own, user, merged) and a full factorial:
   - batch size {1, 8, 13, 20};
   - prefix path {batch-1 prefix KV, shared batched prefix KV};
   - padding {right-pad, unpadded / equal length}.

   The reference is batch 1, no cache, run twice for the run-to-run floor. One run in fp32 at batch 1 and at 20 anchors precision.
2. **Read-out (descriptive, rung 0, no bar):** per cell, the max and mean |ΔLD| per prompt and the max change in per-cell contrast (own − merged, own − user), each against the reference and the floor. Each factor's main effect and its 2-way interactions are reported as a table, and the prediction is pre-stated: "batch 1 vs batched > padding > prefix path; batched sizes equal". **Kill/stop:** if the run-to-run floor is > 0, stop and report.
3. **Cost:** ≤ 2 Mac GPU-h (≈ 30 × 3 × 16 cells × 1 prompt). Run through main's queue. Output: results/case12_factorial.json plus the per-prompt CSV.

**Amendment 1 (2026-12-22 18:52 EST, before any run; in response to G3's notes):**
- (a) **fp32 anchor dropped.** It cannot fit in MPS memory on this Mac (37.7 GB needed vs 30.15 GB available). The precision factor is out of scope, and case 12 says so. No Delta job.
- (b) **The paired reading decides.** Each factor's levels are compared with the other two held fixed; prefix is compared at batch > 1 only (G3's prediction.paired). The reading against the no-cache reference is reported beside it, descriptive only.
- (c) **LEFT padding is added as a third padding level** {none, right, left}, because it is the source of layout_check_8b's 1.50. This is about +50% cost (≈ 1.5 h); if the slot cannot fit it, run right/none first and left in the next idle slot.

**Amendment 2 (2026-12-22 19:00 EST, before job B runs or any result is read): how multi-level factors enter the ordering.**
- **One rule for every factor.** A factor's effect size is the **largest of its pairwise paired contrasts**, with the other factors held fixed. The statistic is the max over cells of |Δ per-cell contrast|, with max and mean |ΔLD| per prompt beside it.
  - Batch size: 6 pairs.
  - Padding: 3 pairs, none/right/left.
  - Prefix path: 1 pair, at batch > 1.
- **Why one rule:** the same rule for all three factors keeps the ordering like-for-like. Using max-over-pairs slightly favours factors with more levels, so it is stated here, and the mean over pairs is reported beside it.
- **Padding pairs:** all three are reported. **Left vs none** is named the case-12-relevant pair, since it mirrors layout_check_8b.
- **If job B stops** (cross-process bit-equality fails, or the output is non-finite), padding has 2 levels from job A only. The prediction is then read on A alone, and the stop is reported as a finding about MPS reproducibility.

**Amendment 3 (2026-12-22 19:04 EST, before any result is read): rulings on G3 questions (a)–(d).**
- **(a) Contrasts.** Each contrast, own − merged and own − user, gets its own ordering reading. The max over the two is reported as a summary only. The prediction counts as holding if it holds for **both** contrasts; holding for one is "partial".
- **(b) Job B's 60-min cap.** If B hits the cap, that counts as a stop: the reading is on job A alone, and the partial B output is reported descriptively with its row count. No merged file is written.
- **(c) Not a replication of layout_check_8b.** Job B is not a replication of layout_check_8b's 1.50: that check was a full forward over 8 different prompts with a bf16 read-out, while job B uses a prefix KV, copies of one prompt and an fp32 read-out. Case 12 calls B "a related, narrower probe of left padding", and the 1.50 stays as layout_check's own number.
- **(d) What left vs none changes.** The left-vs-none pair changes padding AND the masked-attention path, from no mask to an explicit mask, together. It is labelled "left padding + attention mask", and no padding-only effect is claimed from it. The clean padding-only pair is right vs none (job A).

**Amendment 4 (2026-12-22 19:07 EST, before job A runs): the second clause counts.**
- **The prediction has two clauses, each read separately:**
  - (i) **ordering**: holds / partial / fails, per Amendment 3;
  - (ii) **batched sizes equal**: holds if, for both contrasts, the max |Δ per-cell contrast| among batch sizes {8, 13, 20} is ≤ the run-to-run floor, with the other factors held fixed. Otherwise it fails. The floor is 0 if the floor test passes.
- **Overall verdict:**
  - "prediction holds" only if (i) holds AND (ii) holds;
  - "partial" if exactly one of (i) and (ii) holds, or if (i) is partial;
  - "fails" otherwise.
- The per-clause results are always reported.
- (ii) also tests registry row 233's clause "no change among batches of 13–23", which is reported against the 13 vs 20 pair specifically.

**Amendment 5 (2026-12-22 19:10 EST, before job A runs): add a named null outcome.**
- **"null":** checked first. It applies if no factor's effect, in either contrast, exceeds the run-to-run floor. A null means batching produced no LD change in this setup, which itself contradicts the earlier observations and is reported as such.
- **Otherwise:**
  - "holds": (i) and (ii) both hold;
  - "partial": exactly one of (i) and (ii) holds, or (i) is partial;
  - "fails": otherwise.
- Case 12 always quotes both clauses, as well as the overall word.

**FROZEN (2026-12-22 19:10 EST, advisor):** no further amendments. Any interpretation question is answered descriptively in the write-up, labelled post hoc.
