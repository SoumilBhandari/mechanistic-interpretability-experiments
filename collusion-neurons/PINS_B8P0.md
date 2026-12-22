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
