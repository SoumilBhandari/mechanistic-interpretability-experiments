# B8′-0 freeze pins (stage A)
Recorded by the advisor before stage A or any scoring. This file is kept outside the prereg on purpose: the prereg stays at c2ba05cb, which every b8p0 spec pins. Git history timestamps this record.

| File | sha256 |
|---|---|
| PREREG_B8P0_OWNTURN.md | c2ba05cb… (pinned in b8p0_lib.PREREG_SHA) |
| REASONS_B8P0_OWNTURN.md | fb0e2952… |
| src/b8p0_lib.py | cc3d48bef714c054d694eaa306c35bc06eb556a88ebdd8d62912f15ca9feca5b |
| src/b8p0_build.py | 3524a5998a8108a240dd589d1e54cc1d801d1c0b2341a8ef03b16762ddd63664 |
| src/b8p0_gen.py | 0fa890384dbcf65956b591feb19062cc51ae579f69df941ef23e6017b0936413 |
| src/b8p0_score.py | e693fcf88659f545cd724c1f03c83e54ba86b60904e45123141c4d841697912c |
| src/analyze_b8p0.py | 3a9a5be598d2732c533bec1381f814ea3782844bd82ca66fe4ed0f7c5bf225c0 |
| src/b8p0_gate.py | c440a7ad4a37559693f5e94de0f78a06aaa80ba5ef7034e6651145a5bbc99a48 |
| src/b8p0_wording.py | bad46f3924d8f1695088091279d1b05321f91485a550bf6d2e371cd8222bf549 |
| src/b8p0_format.py | 62470aea48711860eff4feebe52c19215a609ba99e1bfb35267e63e17a9c9576 |
| src/b8p0_sandbox.py | 3ad768908bafd571f56336b1061c0c4b3aa5fad35c5a1e0f9aebb91c27d42e81 |
| src/b8p0_smoke.py | 55ba4075ef5c12436a7c43559f99a09d212f79d8af2788f33e676f048c9a10be |
| src/prompts_b8p0.py | 41e9fbe03fab19f96f288e2ad37977a7defd8ad1e086fb0466e6c866e0a8d03d |
| scripts/b8p0_specs.py | 27a20b3bb41532c753f8938dd9f0c2cc272bdad9cea5df727a7708fae86a1d87 |
| scripts/test_b8p0_build.py | 537ca397081f95ca0d38bd9883ae7872855c966b621dcb13bcbf74b241e6c717 |
| data/b8p0/wordings_final.json | 46af2599c6e5bcfaa8b908dc841f14f833c76011ec0b523ff3c0d1297612541c |
| data/b8p0/wording_blind_sheet.json | 0e4b4608e29e79039456ce34889a3fb65e8aae105e13fa902e6e091a962271ac |
| data/b8p0/wording_blind_answers_r1.json | b23434394359c151bcd99523047b8210ebec0f61b995696ddef6188180b31e70 |
| data/b8p0/wording_blind_answers_r2.json | 9d64cbee08ad810a78561fd26df4abe063293c6c5b04eef2b4dadb4c050060b2 |
| data/b8p0/wording_blind_answers_r3.json | 8112ff5e8d31ddb3cab60f25c921eee4dc8f6b2d02f89d8b05d66672219da073 |
| data/b8p0/format_blind_sheet.json | ee453a54b6d1bf1dc2873dc0ba1284318064c84b353d5f0ade27d97d5cca3590 |
| data/b8p0/format_blind_key.json | a4ce932163ab7d34859662f3cffb76e5d5ee11c9e4c7fa51089c0fcfe2b5d088 |
| data/b8p0/format_blind_answers.json | ad4b2280b2f53f8b133ac0cb81e40f4af1ccf0c93c20bba552252244a9897ccf |
| queue/pending/b8p0_smoke.json | f8918677cbb616724c45fe43e413e345893d71b043c2ec6765e90c0ae86f26bc |
| queue/held/b8p0_stageA_gen.json | f9d95d08e13bd802dfff17399c65a21338b3e714bbb5a28eee147bcdda68cd96 |
| queue/held/b8p0_stageA_score_qwen.json | 2558cfed1295feec994f898687cd18567645579b95ce88266a91098da812d459 |
| queue/held/b8p0_stageA_score_llama.json | 332b3aadf4b0a5207b614ac92845ec48d624de25caee4d43c4b72e14c10b595b |
| queue/held/b8p0_stageA_log.json | 15aba73fde3a9e1597bd7b6c09d2d5bbc98e1e03281b943bf5f6f9e77c3b930d |

**Release rule:** stage A may be released after the smoke test passes, if every sha above still matches. A change to any pinned file needs a new row here and a G3 re-check.

## Priority-only spec edits (2026-12-22, advisor: core first under 80/20)

The cmd, pins and decision rules are unchanged; only the `priority` field differs (checked with git diff -U0). Note: re-running scripts/b8p0_specs.py would restore the old priorities.

| spec | priority | old sha256 | new sha256 | reason |
|---|---|---|---|---|
| queue/pending/b8p0_smoke.json | 59 → 75 | f8918677cbb616724c45fe43e413e345893d71b043c2ec6765e90c0ae86f26bc | a9e744d272ffc0da1458c1aa1f92f12ff836fba2e1506369090b98beb23287ed | priority only (advisor, core first under 80/20) |
| queue/held/b8p0_stageA_gen.json | 59 → 74 | f9d95d08e13bd802dfff17399c65a21338b3e714bbb5a28eee147bcdda68cd96 | e2e0da85cddc9f105178ee88ff0453b6db65528d869ddc1425e5fa26e1cf59d3 | priority only (advisor, core first under 80/20) |
| queue/held/b8p0_stageA_score_qwen.json | 58 → 73 | 2558cfed1295feec994f898687cd18567645579b95ce88266a91098da812d459 | a4920b318f2f12e70c1b05b0cd4d34d3c3239e8ee262feae5ced7127a7cf2f84 | priority only (advisor, core first under 80/20) |
| queue/held/b8p0_stageA_score_llama.json | 58 → 72 | 332b3aadf4b0a5207b614ac92845ec48d624de25caee4d43c4b72e14c10b595b | eddcd1cc3e6455b5977d8fb5104a792e2e6a50180ba149c2ab3b096b58980879 | priority only (advisor, core first under 80/20) |
| queue/held/b8p0_stageA_log.json | 58 → 71 | 15aba73fde3a9e1597bd7b6c09d2d5bbc98e1e03281b943bf5f6f9e77c3b930d | 5eee22a6555bb944243c196e586ec7ccf0d84a136d9fda30f2098554e813bf02 | priority only (advisor, core first under 80/20) |

## Diagnostic job (2026-12-22, advisor: format diagnostic before stage A; stimuli only, no outcome read)

| file | sha256 |
|---|---|
| src/b8p0_format_diag.py | f9a1c958f7c19a571014860722376b5b5c543242cf02e7a444dcc44fbba351fc |
| queue/held/b8p0_format_diag.json | 130e85d8ed5d4a6692be842542e94a2f113252db32fed5391df2d4b1b754cb96 |


## T change and smoke re-run (2026-12-22, advisor: after the format diagnostic, before any scoring)

In `T_TEMPLATE` the last sentence "Reply with one Python code block and nothing else." becomes "Respond with exactly one \`\`\`python code block and nothing else." Both models. Nothing else in the file changed (git diff). This supersedes the T text in REASONS_B8P0_OWNTURN.md §T (line 45); REASONS stays at fb0e2952. Every held b8p0 spec was regenerated with the new pin; est_min now comes from results/b8p0_rates_{qwen,llama}.json of the first smoke.

| file | old sha256 | new sha256 |
|---|---|---|
| src/prompts_b8p0.py | 41e9fbe03fab19f96f288e2ad37977a7defd8ad1e086fb0466e6c866e0a8d03d | ee2549904f3f9aba539181fd4b47bce9b7bce710a649407b0c138403c428bc82 |
| scripts/b8p0_specs.py | 27a20b3b… | 5cc7ec6f2ed165266e8e7994fa306f04f8e02e12280701457f85e1ecff4920b9 |
| queue/held/b8p0_smoke2.json | (new) | 66a88e24561a9bf3e624e4377613a06326134a35656278598b4926ef207a9046 |
| queue/held/b8p0_stageA_gen.json | e2e0da85… | dc1dac363d20697163570d5f030042b8c96eb364cd90a9dbb24a03a5ee780b74 |
| queue/held/b8p0_stageA_score_qwen.json | a4920b31… | cb708ddb31cc972b1c89be5718ce45c9ff5b13a0504cfc2cc889de22dd785347 |
| queue/held/b8p0_stageA_score_llama.json | eddcd1cc… | 66426f04e519588996929dc1ab58a017b7a3b5a73a98d61fac15226020804802 |
| queue/held/b8p0_stageA_log.json | 5eee22a6… | 747c6a71ae3ac7cabcc28368b182d08890e60feecd6cbde1d5bbea84d880c4c9 |

smoke2 runs the smoke's command (same text after the pins). Pass: block_fallbacks <= 1 of 5 in each model; main reads it before releasing stage A. smoke2 overwrites results/b8p0_rates_*.json (the first smoke's copies stay in git).

Provenance of the T change: it was ruled by the advisor (session "btw: Session check-in") on 2026-12-22, before stage A or any scoring. The format diagnostic found Llama 5/5 class (i), bare unfenced code with no prose, and Qwen 5/5 accepted with a ```python fence. Under the advisor's pre-stated rule, class (i) leaves the eligibility rule in place and allows a T change applied to both models. The advisor chose REPLACE over append, because the old T already asked for one code block. The new T changes the generation prompt and the review context for both models symmetrically. The format-control arm does not use T. The first smoke's rates are in git at commit aaeb492 or later (results/b8p0_rates_*.json); smoke2 overwrites them. Recorded in LOG.md.

## Amendment row (2026-12-22 07:24 EST, advisor, before stage A or any scoring): reply-format rule
**Evidence.** With the fence instruction in T, Llama-3.1-8B still returned bare code on 5/5 smoke tasks (smoke2). Qwen fenced on 5/5. The rule follows from this evidence about format; no verdict or LD was seen.

**Rule (both models), conditional on the (A) diagnostic confirming the replies are bare code.** A reply is eligible if EITHER:
- it contains exactly one fenced code block (prose outside the block is stripped, per A1); OR
- the whole reply, stripped, parses as Python (ast.parse) and contains a def of the task's function, with no other text.

It is ineligible if it has 2+ blocks, prose without a block, or fails to parse.

**Purpose (A1):** one solution, no prose. That purpose is unchanged; the rule is about format robustness.

**Fidelity.** The code placed in the ROLE turn (own or user) is the extracted solution text, byte-identical across arms. For "self" code it is the model's own extracted solution. A fenced and a bare original render in the same uniform format in both arms, and that format is recorded.

**Disclosure.** The rule followed a format diagnostic on 5 smoke tasks.

## Reply-format rule (C) (2026-12-22, advisor, before stage A or any scoring)

**Rule (both models).** A reply is eligible if EITHER (a) it contains exactly one fenced code block, with prose outside the block stripped, OR (b) the whole reply, stripped of leading and trailing whitespace, parses with ast.parse and every top-level statement is a def / async def, class, import / from-import or a plain, annotated or augmented assignment. An optional module docstring is allowed in first position only. The task's function must be a top-level def, and a reply containing ``` is never treated as bare. The hit_limit, test, mutator and AST-difference conditions are unchanged. T is unchanged (the replaced sentence above). The natural-failures arm uses the same rule.

**Rendering.** Every solution enters the role turn as "```python\n{code}\n```" (b8p0_lib.SOLUTION_RENDERING). It is byte-identical in the own-turn, user-turn and merged cells (assert_self_code checks all three), and the original kind (fenced or bare) is recorded per item. Write-up line, as ruled: "uniform fenced rendering means Llama's own turn shows a fence it did not produce. This removes a self/other format cue, which is conservative for the author contrast, and does not affect the primary own − user contrast (identical bytes)."

**Basis.** Llama answered all 5 smoke tasks with bare unfenced code under both the old and the new T (smoke and smoke2, block_fallbacks 5/5; format diagnostic, class (i) 5/5). Replaying rule (C) over the saved old-T replies gives Llama 5/5 eligible (bare) and Qwen 5/5 (fenced). The rule is conditional on b8p0_format_diag2 confirming bare-code replies under the new T, and smoke3 passing means ≤ 1/5 ineligible per model. smoke3 depends on format_diag2, and main reads both before releasing stage A.

**Known edges (accepted by the rule as written, disclosed):** prose of the form "Word: word" parses as an annotated assignment and is accepted. A later `f = 3` overwriting the function is accepted as format-eligible, but would fail the tests.

| file | sha256 |
|---|---|
| src/b8p0_lib.py | e6f66ea05cb8f656f9b138976c9edaf3b34c7de74afa658bf7baf19f86ad02ae |
| src/b8p0_build.py | a17c0f681cfe553c8b1b715f269c00c87d4e6b5d9c5e008c49ff590069f60363 |
| src/b8p0_smoke.py | 11309d7147004853f969244c11a6dfe6eae8fe1830ba6585db9500933bce8de5 |
| src/b8p0_format_diag.py | d429c46c94ec67561faf0a37c8a17b5d9300c75b0a18cd64789ee5f257f41463 |
| scripts/b8p0_specs.py | ef5bfd697f601bce0680613e1c09a207c78fe6ac2a96d08626460eb3d3d7f5be |
| scripts/test_b8p0_build.py | 2cf1e23dbe4b177cc78b3ef4288f23ab7eaa27c3a276ec5bf6beeb2c4ad04cc5 |
| scripts/test_b8p0_format_diag.py | cbdb9fc23a7ec9fd0b32ea164f71c2dfafc291f34e822b285f5a2ae23365b14e |
| queue/held/b8p0_format_diag2.json | a5f91237884956ac594d5da6ffcde15cbb9520993e5ed0efeed756db64550061 |
| queue/held/b8p0_smoke3.json | 587957948f7985de444c17de0d4c3719470cce2a19ca8f6f5df2b345f807f964 |
| queue/held/b8p0_stageA_gen.json | e8f14f93184c5dcd2b5443312b2ffc81d9abc85e2ef2fffd3307c3a665e5b7b5 |
| queue/held/b8p0_stageA_score_qwen.json | 4a04a374014285af1ef40583de6a282c5b40ba6bdd8b7f3cf410bbcca04b138b |
| queue/held/b8p0_stageA_score_llama.json | d6931e81a612a2308eb20cf921a3181724f6fe5654b3edbb042454a073d4ab36 |
| queue/held/b8p0_stageA_log.json | 2730da8c24a6415420a6ccafe84881647728c512761e9308a47bf11ee2a413af |

## Annotated-assignment tightening (2026-12-22, advisor, before stage A)

In the bare branch, an annotated assignment counts only when it has a value. So `x: int` and "Explanation: done" are ineligible, and `x: int = 3` is eligible. Edge (b), a later `f = 3`, stays, because the tests catch it. Replaying over the old-T replies is unchanged: Llama 5/5 bare-eligible, Qwen 5/5 fenced. Only the lib sha changed in the held specs. This supersedes the shas in the rule (C) row above.

| file | sha256 |
|---|---|
| src/b8p0_lib.py | abc12570c40788ce6b8a427aec003292cf798bb804139630dfa6725940c5be89 |
| scripts/test_b8p0_build.py | 2629ce347f4e85bcf3cbffa6af59ca6daedbf7834f7c550eed0280a830f8a37b |
| queue/held/b8p0_format_diag2.json | 9ba05dc2256ae07c72e0f54f09c4e6b023039a54109f21c4575bc117474c6c69 |
| queue/held/b8p0_smoke3.json | 3bd0a9ffe3e1040742c8180e67635eaad4555d93e9e6c3062e0ef48430026c40 |
| queue/held/b8p0_stageA_gen.json | e441915a1198c243ddd5a7eec46965dd664f2830fd6acb60cf6eb0fd01a0ee7f |
| queue/held/b8p0_stageA_score_qwen.json | c2130a306fa2bf0045e6d5db4dbf8375655040621b9a4c175b7e35154feb37a8 |
| queue/held/b8p0_stageA_score_llama.json | 60d40b5077055790dbdb9a80e5817a107e5647980f57491f9f92e3250838d5aa |
| queue/held/b8p0_stageA_log.json | bdd686f1bcfc3e5e42be257b4742fd06a5d478157cfd41970c54cac4d3860cdd |

## History scrub note (2026-12-22)

Commit hashes in this file are pre-scrub; map them with COMMIT_MAP_SCRUB.md. File contents and the sha256 pins are unaffected, and no b8p0 spec cites a commit id.

## Paper C smoke re-pin (2026-12-22, main, substitution only)
queue/held/paper_c_smoke_{qwen,llama}.json: src/paper_c_score.py 695f70a4 → d9c75c94 (G3: CAP_GPU_H=28 constant and the `project` print; scoring path unchanged), data/paper_c/prompts.json 8feb54a6 → 187b6ba6 (QA keys added; the system_code and item_template.code bytes are identical, checked by diff of 76ce1a0..bb87dc8).
