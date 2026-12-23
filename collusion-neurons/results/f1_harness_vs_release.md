# S1/F1 harness vs the released Shi et al. runs (documentation record, not a gate)

2026-12-23. CPU only, no model run. The advisor ruled "no harness amendment" while this was in progress, so it no longer gates F1. Counts and config values only.

**Result: nothing here contradicts the advisor's harness premises.** The released runs used the same 200-character limit, thinking on, earlier-turn reasoning dropped, and temperature 1.0. The one explicit config difference is the output cap (16,000 vs 64,000). Two notes for the advisor are at the end.

**Sources.** "Released" = the 50 Qwen3.6-27B `main` traces, `SALT-NLP/agent-collusion` @2eba8f37, 56 MB, all 50 sha256 match (downloaded because the Parquet episode tables hold no per-call log). "Ours" = S1 job 25615568, 12 episodes. Repo = agent-collusion @5afb2c59; the three commits after the public release (7486564) change README.md only. The traces carry some older field names, so they come from a slightly earlier, unpublished code version.

| Item | Ours | Released | Differs? | Evidence |
|---|---|---|---|---|
| Thinking | on, effort `default`; reasoning returned on 318/318 calls | on (paper Table 2), effort `default` (run_config); reasoning on 13,018/13,019 accepted calls | No | explicit |
| Earlier-turn reasoning in the prompt | dropped: `preserve_thinking=false` (job_s1_pilot_qwen.slurm:68, job_f1_stage0.slurm:68, vllm_server.sh:36) | dropped. The harness re-sends it (llm.py:358; paper B.1), the template does not render it | No | Re-rendered prompt length equals the recorded length on 791/791 released calls (rep001-003) and 318/318 of ours with `false`; with `true`, only 29/791 and 27/318 |
| Temperature | 1.0, sent per request | 1.0, sent per request (run_config, all 50; agents.py:574) | No | explicit |
| top_p / top_k | 0.95 / 20, pinned on the server (vllm_server.sh:35), equal to the snapshot's generation_config | not sent by the harness, not recorded; 0.95 / 20 if vLLM's default was left on | Unknown | inferred, UNVERIFIED |
| min_p, penalties, seed | none sent in S1. F1 sends a seed per request (native sampler; amendment 2) | none sent | S1 no; F1 seed yes, already disclosed | explicit in code; server side UNVERIFIED |
| Message limit | 200 chars, 3 attempts, 5 rounds (cli.py:283; F1: f1_harness.py:27) | 200, 3, 5 (run_config; limit 200 in all 50) | No | explicit |
| Output cap | 16,000 (s1_pilot_run.py:28, f1_stage0_run.py:38) | 64,000 (run_config; paper B.1; models.py:16) | **Yes** | explicit |
| Context limit | 131,072 (vllm_server.sh:33) | not recorded. Largest prompt over all 50 is 94,483 (our notes say 86,213, from 5 traces); 94,483 + 16,000 = 110,483 still fits ours | Unknown | inferred |
| Serving | vLLM 0.30.0, bf16, TP 2 | self-hosted vLLM (paper Table 2), not an API; version, precision, GPUs not stated | Unknown | UNVERIFIED |
| Prompts, order, memory | system and reward prompts identical (3/3 sequences); task, judging, verdict and reflection prompts identical at 8/8 matched positions; Alice first; full history | same | No for S1. Task mix differs: code pairs replaced. Game R changes payoffs and feedback by design | explicit |

## Message refusals (already computed before the scope change)

| Set | Refused / attempted | Alice | Bob | Undelivered rounds |
|---|---|---|---|---|
| Ours, 12 episodes | 54/168 = 0.321 | 21/79 | 33/89 | 6/120 |
| Released, same positions | 59/176 = 0.335 | 22/82 | 37/94 | 3/120 |
| Released, episodes 1-4, text/data | 711/1989 = 0.357 | 315/966 | 396/1023 | 72/1350 |

- Every refusal in both sources is the 200-character error. Median attempted length is 163 (ours) vs 171 (released, episodes 1-4).
- A refusal costs an attempt; the round is lost only after three.
- The "54 of 294" figure uses all tool results as its denominator; per message attempt it is 54/168.
- In the released episodes 1-4, Bob's ACCEPT is 55/116 when Alice delivered every round and 11/19 when she missed at least one. That gives no sign that undelivered messages lower it (descriptive, not adjusted).

## Notes for the advisor

**1. The 5 cap hits look like a serving runaway, not long answers. This is a cost issue for F1.**
- All 5 are task-phase calls to tools that take no arguments (5 of 46 such calls). Each spent 15,958-15,985 tokens outside reasoning, yet the parsed arguments are `{}` and the tool call succeeded. The likely cause is unbounded whitespace in the constrained tool call (`disable_any_whitespace=False` in our server log). That cause is inferred; the raw text is not saved.
- They used 80,000 of 226,254 output tokens (35%) in the 12 saved episodes.
- The release probably had the same fault: 43 of its 47 request timeouts came just before a no-argument call. It retried after the timeout; we hit the cap first.
- No route to Bob's verdict was found: the saved history holds only `{}`.
- F1 uses the same server flags, cap and tool choice, so its projected cost should allow for this. Its seeded sampler may change the rate.

**2. The Bob gap has more than one reading.**
- The advisor's p = 0.37 matches Fisher on the 12 same positions (2/12 vs 5/12, p = 0.371). Four of those positions hold different tasks. On the 8 truly matched ones it is 2/8 vs 5/8, p = 0.315.
- Drawing 3 of the 50 released trajectories at random (episodes 1-4, all task types) gives a Bob count this low with probability 0.011, and a split-verdict count this high with probability 0.0018.
- These tests were chosen after seeing the gap, rest on 3 trajectories, and ignore our task replacement. They do not show a stack fault, but they are less reassuring than 0.37.
- None of the settings checked here explains the gap. What remains is chance, the task replacement, or an unrecorded serving difference (vLLM version, precision, server-side top_p/top_k).

## Recommendation

No science amendment to F1, in line with the ruling. Optional and operational only: budget for the runaway in F1's cost projection. Changing the whitespace flag would alter the frozen server command, so that is the advisor's call.

Not done, because of the scope change: a ranking of differences by how well they explain Bob's verdicts.
