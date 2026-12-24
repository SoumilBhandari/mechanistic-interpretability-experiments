# Paper C stage 0: pending pre-data amendment (draft, not frozen)

Collected 2026-12-23 20:50 EST from `date`. Freeze it in the standard order (commit, dry run, freeze-only commit) when Paper C is next scheduled. No compute change.

1. **Private-file identity check** (advisor ruling, 2026-12-23): the blind-read keys and reader answers moved to data/paper_c/private/ (never tracked). The stage-0 dry-run profile's identity check for them changes from "identical to HEAD" to "matches a pinned sha256", pointing at the private paths.
2. **Literature-audit changes** (advisor@11 c-prereg, from the Researcher's audit):
   1. cite arXiv 2606.06306 and 2611.32848;
   2. state openly that gamma = b_L - b_N;
   3. refit with condition-specific slopes;
   4. report gamma_L - gamma_F;
   5. report the raw amplification, its margin-explained part and gamma together;
   6. an ambiguous NF4 row leaves SCALE open (no SCALE verdict from it).
