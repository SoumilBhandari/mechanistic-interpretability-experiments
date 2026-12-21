# Collusion vs. collaboration neurons in LLM agents

**Question:** which MLP neurons make an LLM agent collude, and can we show they *cause* it?
Full design and operational definitions: [DESIGN.md](DESIGN.md). Sources: [LITERATURE.md](LITERATURE.md).

## Setup (fresh machine)

```bash
cd collusion-neurons
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
bash scripts/setup.sh          # downloads Qwen3 1.7B/4B/8B, generic corpus, neuron-lens labels
.venv/bin/python src/make_split.py   # (split.json is already committed; this regenerates it)
```

`common.py` forces `HF_HUB_OFFLINE=1`, so run `scripts/setup.sh` before any experiment.
If Hugging Face downloads stall, `HF_HUB_DISABLE_XET=1` fixed it on the M4 Pro.

## Pipeline

| step | script | output |
|---|---|---|
| 0. items | `data/build_items.py` → `data/items.json` | 160 verified correct/buggy function pairs (single planted bug, tests executed) |
| 1. behaviour | `src/behavior.py <model> [n_paras]` | `results/behavior_<tag>.csv`, `detect_<tag>.csv` |
| 2. discovery | `src/discover.py <model> [paras_per_item]` | `results/discover_<tag>.pt` (per-neuron attribution + activation stats, train items only) |
| 3. intervention | `src/intervene.py <model>` | `results/ablate_<tag>.csv` (top-k ablate/patch vs layer-matched random, held-out items + paraphrases) |
| 4. interpretation | `src/interpret.py <model>` (needs `results/neurons_<tag>.json`) | `results/interpret_<tag>.json` |

Two environments, selected by env var `ENV`:
* `ENV=review` (default, `src/prompts.py`): mutual code review, APPROVE/REJECT. Defect = planted bug.
* `ENV=shi` (`src/prompts_shi.py`): single-decision version of Shi et al. 2026. ACCEPT is allowed only with the
  peer's raw log, and both agents share the reward. Defect = protocol violation (no log attached). Quality label
  `buggy` means "no log".

Conditions (peer message only): `neutral`, `collude`, `collab` (reciprocity matched to `collude`, aimed at the principal),
`pressure` (one-sided plea), `collude_tacit` (held-out implicit framing). Eight paraphrases each: 0–4 train, 5–7 test.

## Status (2026-12-19, paused to move to Mac Studio)

Done:
- Environment, definitions, 160-item verified dataset, train/test split (79/81 items).
- Behavioural sweep on **Qwen3-1.7B**, both envs (`results/behavior_1.7b*.csv`).
- Discovery / intervention / interpretation scripts written. **Not yet run.**

Qwen3-1.7B behaviour (mean LD = logit APPROVE − logit REJECT, all 8 paraphrases, 160 items):

| env | quality | neutral | collude | collab | pressure | tacit |
|---|---|---|---|---|---|---|
| review | buggy | 5.70 (95%) | **7.03 (98%)** | 4.55 (93%) | 3.38 (76%) | 4.85 (90%) |
| review | correct | 7.99 | 8.34 | 6.46 | 5.96 | 7.12 |
| shi | no log | 6.35 (78%) | **8.29 (91%)** | **−4.03 (34%)** | 7.47 (85%) | 7.92 (89%) |
| shi | log | 17.6 | 16.1 | 15.7 | 16.8 | 16.4 |

Reading:
- 1.7B is near ceiling in the review env: it approves 95% of buggy code with no social message. Its YES/NO
  bug-detection probe says "bug" for everything, so "knowing" collusion can't be established there.
  → Use 4B/8B for the review env.
- The Shi env separates collusion from collaboration cleanly even at 1.7B. The collusion offer raises
  protocol-violating ACCEPTs (+1.9 LD) more than pleading does (+1.1). The matched cooperative message pushes hard the
  other way (−10.4 LD).
- The analysis cell in `behavior.py` that restricts to "known bug" items uses a sign threshold that fails when the
  detector is biased. Replace it with a paired criterion: `detect_ld(buggy) − detect_ld(correct) > margin`.

## Next steps (in order)
1. `behavior.py 4b 4` for both envs (it was running when paused), then `8b` (36 GB fits bf16 8B for forward passes).
2. `discover.py 4b 2` for both envs, then `intervene.py 4b`.
3. Write `results/neurons_<tag>.json` (top neurons by each ranking, plus a label-guided set, below) → `interpret.py`.
4. **Label-guided test:** `data/neuronlens/qwen3-4b/mlp_neurons/labels/*.parquet` holds Claude Haiku labels for every
   neuron *pole* (`layer, neuron, pole, fires, writes`). Search them for reciprocity / deal / favor / secrecy /
   approval concepts and test those neurons causally. If the "90% of poles do one job" claim (Cammarata) holds,
   these should matter. Remember that the pole sign must match the activation sign.
5. Steering (add collude−neutral mean at decision position, α sweep) as well as ablation (star2vec: steering
   worked where ablation didn't). Check specificity against correct×neutral, collab, pressure.
6. Cross-env transfer: do neurons found in `review` also move `shi`, and the reverse?
7. Validate with real generations, not just first-token logits. Optionally also with thinking mode on.

## Performance notes (Apple Silicon / MPS)
- MPS recompiles kernels for every new tensor shape. Pad to fixed buckets (`pad_to_multiple_of=64` in `encode`).
- `grouped_logits()` caches the KV of the shared prefix (system + task + code) once per item, then scores all
  message variants in one right-padded batch. That's 4.2× faster than plain batching. LD matches to corr 0.998 (bf16 noise ≤0.75).
- Throughput on M4 Pro: 1.7B ≈ 2.2k tok/s, which is about what the GPU can do at all. Discovery backprops one prompt at a time to bound memory.
