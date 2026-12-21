#!/usr/bin/env bash
# §3m 4B port check readout (job mlx4b_compare). CPU only.
set -euo pipefail
cd "$(dirname "$0")/.."
P=.venv/bin/python; R=results
$P -c "import pandas as pd; pd.read_csv('$R/behavior_4b.csv')[['item','quality','cond','para','ld']].to_csv('$R/scores_review_4b_behaviorcsv.csv', index=False)"
$P src/compare_scores.py $R/scores_review_4b_behaviorcsv.csv $R/scores_review_4b_torch.csv \
   --label "torch rerun vs behavior_4b.csv (determinism)" --json $R/cmp_4b_torch_vs_csv.json
$P src/compare_scores.py $R/scores_review_4b_torch.csv $R/scores_review_4b_mlxq4.csv \
   --label "torch bf16 vs MLX 4-bit (Soumil's check)" --json $R/cmp_4b_torch_vs_q4.json
$P src/compare_scores.py $R/scores_review_4b_torch.csv $R/scores_review_4b_mlxfp16.csv \
   --label "torch bf16 vs MLX fp16 (scorer; P-a bar shown, informative at 4B)" --bars pa --json $R/cmp_4b_torch_vs_fp16.json
$P src/compare_scores.py $R/scores_review_4b_mlxfp16.csv $R/scores_review_4b_mlxq4.csv \
   --label "MLX fp16 vs 4-bit (quantization; P-b bar shown, informative at 4B)" --bars pb --json $R/cmp_4b_fp16_vs_q4.json
