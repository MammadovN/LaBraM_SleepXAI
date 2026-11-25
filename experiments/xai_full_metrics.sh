#!/bin/bash
# Small-world sigma and modularity Q of the main attention graphs (A, 5 seeds, layers 8 and 11, density 15 %).
# xai_experiments.sh extracts with --fast (no Q, no sigma) because Q is slow; this pass adds both for the A models
# and runs the subject-level statistics (17) on them. Run after xai_experiments.sh (one GPU job at a time).
# Usage: bash experiments/xai_full_metrics.sh
cd "$(dirname "$0")/.."
P=${PYTHON:-~/anaconda3/envs/labram/python.exe}
D=${DATA:-data/sleepedf}
SEEDS=${SEEDS:-"0 1 2 3 4"}
LAYERS=${LAYERS:-"8 11"}
RUNS=${RUNS:-runs/main}
O=${RESULTS:-results/xai}
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
set -e

csvs=()
for S in $SEEDS; do
  R=$RUNS/edf78_A_seed$S
  if [ ! -f $R/xai_full/connectomics.csv ]; then
    $P scripts/04_extract_connectomics.py --checkpoint $R/checkpoint-best.pth --data_path $D --split test \
      --output_dir $R/xai_full --layers $LAYERS > $R.xai_full.log 2>&1
    echo "[$(date +%H:%M)] full metrics of $R"
  fi
  csvs+=($R/xai_full/connectomics.csv)
done
$P scripts/17_subject_level_xai_stats.py --csv "${csvs[@]}" --output_dir $O/subject_level_A_full
echo "XAI FULL METRICS DONE"
