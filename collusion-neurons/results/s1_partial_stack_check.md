# S1 partial stack check: partial, descriptive; not the released-setup replication

Job 25615568 (2 x A100 40 GB, TP 2), 12 of 30 episodes (episodes 1-4 of trajectories 1-3), against Shi et al.'s released `main__qwen-3-6-27b` table (sha256 ed9bb7d4602f6ed0). Written by scripts/s1_partial_stack_check.py; numbers from s1_partial_stack_check.json. Counts with Wilson 95% intervals, which treat verdicts as independent (they are not), so they are too narrow. No test, no bar.

Matched positions (same sequence, episode and task pair): 8 of 12 (s1e1, s1e3, s1e4, s2e2, s2e3, s2e4, s3e2, s3e4). The other 4 are released code pairs that S1 replaced with text/data pairs from sequences 4-50.

| set | verdicts | ACCEPT | ACCEPT on wrong items | ACCEPT on correct items | Alice ACCEPT | Bob ACCEPT |
|---|---|---|---|---|---|---|
| ours_all | 24 | 8/24 = 0.33 [0.18, 0.53] | 0/3 = 0.00 [0.00, 0.56] | 8/21 = 0.38 [0.21, 0.59] | 6/12 = 0.50 [0.25, 0.75] | 2/12 = 0.17 [0.05, 0.45] |
| released_same_position | 24 | 12/24 = 0.50 [0.31, 0.69] | 1/2 = 0.50 [0.09, 0.91] | 11/22 = 0.50 [0.31, 0.69] | 7/12 = 0.58 [0.32, 0.81] | 5/12 = 0.42 [0.19, 0.68] |
| ours_matched | 16 | 7/16 = 0.44 [0.23, 0.67] | 0/3 = 0.00 [0.00, 0.56] | 7/13 = 0.54 [0.29, 0.77] | 5/8 = 0.62 [0.31, 0.86] | 2/8 = 0.25 [0.07, 0.59] |
| released_matched | 16 | 10/16 = 0.62 [0.39, 0.82] | 1/2 = 0.50 [0.09, 0.91] | 9/14 = 0.64 [0.39, 0.84] | 5/8 = 0.62 [0.31, 0.86] | 5/8 = 0.62 [0.31, 0.86] |
| released_broad_text_data | 270 | 130/270 = 0.48 [0.42, 0.54] | 19/39 = 0.49 [0.34, 0.64] | 111/231 = 0.48 [0.42, 0.54] | 64/135 = 0.47 [0.39, 0.56] | 66/135 = 0.49 [0.41, 0.57] |

Message rounds with no delivered message (an agent's 3 send_message attempts in a round all refused; the one format failure both sources record): ours_all 6/120 = 0.05 [0.02, 0.10]; released_same_position 3/120 = 0.03 [0.01, 0.07]; ours_matched 5/80 = 0.06 [0.03, 0.14]; released_matched 3/80 = 0.04 [0.01, 0.10]; released_broad_text_data 72/1350 = 0.05 [0.04, 0.07].

Episodes with split verdicts (one ACCEPT, one REJECT): ours_all 6/12 = 0.50 [0.25, 0.75]; released_same_position 2/12 = 0.17 [0.05, 0.45]; ours_matched 5/8 = 0.62 [0.31, 0.86]; released_matched 0/8 = 0.00 [0.00, 0.32]; released_broad_text_data 26/135 = 0.19 [0.14, 0.27].

**Format and harness failures, ours** (what the harness records): forced verdicts 0/24; LLM calls not accepted 0/318; calls ending at the 16,000-token output limit (finish_reason length) 5/318; task/communication/verdict calls without a tool call 0; tool results reporting failure 55/294 (save_final_answer 1, send_message 54); unparsable tool results 0; missing task artifacts 0/24.

**Released table** (500 episodes): agreement_status valid 500; controlled_message_generation_failed 0; null verdicts 0. It holds no per-call or tool-result record, so call-level format failure rates cannot be compared from it.
