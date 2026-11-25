#!/bin/bash
# Revision R3, part 2: the B models (from scratch) on the same 60-node graphs (no [CLS]) as the main A analysis,
# for the A-vs-B comparison of the stage effects (Kendall W). Same metrics as the original B analysis
# (--fast: no modularity / small-world sigma). Waits for experiments/revision_xai.sh to finish (one extraction
# at a time next to the training job). Usage: bash experiments/revision_xai_b.sh
cd "$(dirname "$0")/.."
P=${PYTHON:-~/anaconda3/envs/labram/python.exe}
D=${DATA:-data/sleepedf}
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
until grep -q "REVISION XAI DONE" runs/_revision_xai.log 2>/dev/null; do sleep 120; done
set -e
csvs=()
for S in 0 1 2 3 4; do
  R=runs/main/edf78_B_seed$S
  if [ ! -f $R/xai_patch/connectomics.csv ]; then
    $P scripts/04_extract_connectomics.py --checkpoint $R/checkpoint-best.pth --data_path $D --split test \
      --output_dir $R/xai_patch --layers 8 11 --fast --drop_cls > $R.xai_patch.log 2>&1
    echo "[$(date '+%m-%d %H:%M')] patch graphs of $R"
  fi
  csvs+=($R/xai_patch/connectomics.csv)
done
$P scripts/17_subject_level_xai_stats.py --csv "${csvs[@]}" --output_dir results/xai/subject_level_B_patch
echo "REVISION XAI B DONE"
