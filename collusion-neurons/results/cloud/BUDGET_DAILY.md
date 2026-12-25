# Delta budget, daily reconciliation (scripts/budget_reconcile.py)

## 2026-12-23 16:48 (Delta time)

Charged GPU-h. sreport windows below are closed at midnight; the ledger is clipped to the same window.

| Window (Delta time) | our ledger | sreport, us | ledger - sreport | sreport, others | sreport, account |
|---|---|---|---|---|---|
| month to date: 2026-12-01 to 2026-12-23 00:00 | 2.437 | 2.437 | 0.000 | 26.906 | 29.343 |
| year to date: 2026-01-01 to 2026-12-23 00:00 | 2.437 | 2.437 | 0.000 | 26.906 | 29.343 |

- `accounts`: balance **2966** of 3000 (used 34); sreport since 2026-01-01 to now: 31.001 (+2.999 (+9.7%)).
- Month to date, live (sreport, lags up to about 1 h): us 4.095; other user 1: 26.906; account 31.001. Our cap: 270.
- Year to date, live: us 4.095, others 26.906; account 31.001.
- Sustainable rate: 2966 left / 11.21 months to 2027-11-30 = **264.5 GPU-h per month for everyone on the account**.
- Flags: 
  - `accounts` used 34 vs sreport since 2026-01-01 31.001 differ by more than 5% (`accounts` is live and in whole hours; sreport lags by its hourly rollup)
  - our monthly cap 270 is above the sustainable rate for the WHOLE account, 264.5 GPU-h/month

## 2026-12-23 17:14 (Delta time)

Charged GPU-h. sreport windows below are closed at midnight; the ledger is clipped to the same window.

| Window (Delta time) | our ledger | sreport, us | ledger - sreport | sreport, others | sreport, account |
|---|---|---|---|---|---|
| month to date: 2026-12-01 to 2026-12-23 00:00 | 2.437 | 2.437 | 0.000 | 26.906 | 29.343 |
| year to date: 2026-01-01 to 2026-12-23 00:00 | 2.437 | 2.437 | 0.000 | 26.906 | 29.343 |

- `accounts`: balance **2966** of 3000 (used 34); sreport since 2026-01-01 to now: 31.001 (+2.999 (+9.7%)) (ALLOC_START unverified: not shown by Delta).
- Month to date, live (sreport, lags up to about 1 h): us 4.095; other user 1: 26.906; account 31.001. Our cap: 150.
- Year to date, live: us 4.095, others 26.906; account 31.001.
- Sustainable rate: 2966 left / 11.21 months to 2027-11-30 = **264.5 GPU-h per month for everyone on the account**.
- Flags: 
  - `accounts` used 34 vs sreport since 2026-01-01 31.001 differ by more than 5% (`accounts` is live and in whole hours; sreport lags by its hourly rollup)

Every job of our user in sacct counts here, whatever submitted it (streams, mm_submit.sh, cq_submit.sh, run_p1_chunks.sh, manual sbatch); the monthly guard counts the same jobs.

| Job name (month to date, live, our ledger) | jobs | charged |
|---|---|---|
| cns.s1pilot.qwen13.a100 | 1 | 3.680 |
| cn-p1-8b | 1 | 1.105 |
| cns.s1pilot.qwen13 | 3 | 0.918 |
| cn-phase0-diag | 1 | 0.339 |
| cn-phase0 | 1 | 0.151 |
| cn-smoke | 1 | 0.133 |
| **total** | 8 | **6.326** |

## 2026-12-23 23:04 (Delta time)

Charged GPU-h. sreport windows below are closed at midnight; the ledger is clipped to the same window.

| Window (Delta time) | our ledger | sreport, us | ledger - sreport | sreport, others | sreport, account |
|---|---|---|---|---|---|
| month to date: 2026-12-01 to 2026-12-23 00:00 | 2.437 | 2.437 | 0.000 | 26.906 | 29.343 |
| year to date: 2026-01-01 to 2026-12-23 00:00 | 2.437 | 2.437 | 0.000 | 26.906 | 29.343 |

- `accounts`: balance **2966** of 3000 (used 34); sreport since 2026-01-01 to now: 33.232 (+0.768 (+2.3%)) (ALLOC_START unverified: not shown by Delta).
- Month to date, live (sreport, lags up to about 1 h): us 6.326; other user 1: 26.906; account 33.232. Our cap: 150.
- Year to date, live: us 6.326, others 26.906; account 33.232.
- Sustainable rate: 2966 left / 11.20 months to 2027-11-30 = **264.7 GPU-h per month for everyone on the account**.
- Flags: none.

Every job of our user in sacct counts here, whatever submitted it (streams, mm_submit.sh, cq_submit.sh, run_p1_chunks.sh, manual sbatch); the monthly guard counts the same jobs.

| Job name (month to date, live, our ledger) | jobs | charged |
|---|---|---|
| cns.s1pilot.qwen13.a100 | 1 | 3.680 |
| cn-p1-8b | 1 | 1.105 |
| cns.s1pilot.qwen13 | 3 | 0.918 |
| cn-phase0-diag | 1 | 0.339 |
| cn-phase0 | 1 | 0.151 |
| cn-smoke | 1 | 0.133 |
| **total** | 8 | **6.326** |

## 2026-12-24 23:04 (Delta time)

Charged GPU-h. sreport windows below are closed at midnight; the ledger is clipped to the same window.

| Window (Delta time) | our ledger | sreport, us | ledger - sreport | sreport, others | sreport, account |
|---|---|---|---|---|---|
| month to date: 2026-12-01 to 2026-12-24 00:00 | 6.326 | 6.326 | 0.000 | 26.906 | 33.232 |
| year to date: 2026-01-01 to 2026-12-24 00:00 | 6.326 | 6.326 | 0.000 | 26.906 | 33.232 |

- `accounts`: balance **2963** of 3000 (used 37); sreport since 2026-01-01 to now: 36.871 (+0.129 (+0.4%)) (ALLOC_START unverified: not shown by Delta).
- Month to date, live (sreport, lags up to about 1 h): us 9.009; other user 1: 27.857, other user 2: 0.004; account 36.871. Our cap: 150.
- Year to date, live: us 9.009, others 27.862; account 36.871.
- Sustainable rate: 2963 left / 11.17 months to 2027-11-30 = **265.2 GPU-h per month for everyone on the account**.
- Flags: none.

Every job of our user in sacct counts here, whatever submitted it (streams, mm_submit.sh, cq_submit.sh, run_p1_chunks.sh, manual sbatch); the monthly guard counts the same jobs.

| Job name (month to date, live, our ledger) | jobs | charged |
|---|---|---|
| cns.s1pilot.qwen13.a100 | 1 | 3.680 |
| cns.em_a100.gen_mistral7b | 1 | 1.243 |
| cn-p1-8b | 1 | 1.105 |
| cns.s1pilot.qwen13 | 3 | 0.918 |
| cns.em_a100.gen_qwen8b | 1 | 0.656 |
| cns.em_a100.gen_llama8b | 1 | 0.430 |
| cns.f1_s0.record | 1 | 0.353 |
| cn-phase0-diag | 1 | 0.339 |
| cn-phase0 | 1 | 0.151 |
| cn-smoke | 1 | 0.133 |
| **total** | 12 | **9.009** |
