#!/bin/bash
# Revision R3: one graph definition everywhere. The control analysis (untrained networks, signal graphs) can only
# use patch-token graphs (a signal graph has no [CLS] node), so the main analysis is redone on the same 60-node
# graphs: full metrics (incl. modularity Q and small-world sigma) of the A models without [CLS], then the
# subject-level statistics; the 10 % / 20 % densities (already extracted without [CLS]) as sensitivity.
# The 61-node results stay in results/xai/subject_level_A_full as the sensitivity analysis of the definition.
# Inference only - may run next to a training job. Usage: bash experiments/revision_xai.sh
cd "$(dirname "$0")/.."
P=${PYTHON:-~/anaconda3/envs/labram/python.exe}
D=${DATA:-data/sleepedf}
O=results/xai
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
set -e
csvs=(); d10=(); d20=()
for S in 0 1 2 3 4; do
  R=runs/main/edf78_A_seed$S
  if [ ! -f $R/xai_patch_full/connectomics.csv ]; then
    $P scripts/04_extract_connectomics.py --checkpoint $R/checkpoint-best.pth --data_path $D --split test \
      --output_dir $R/xai_patch_full --layers 8 11 --drop_cls > $R.xai_patch_full.log 2>&1
    echo "[$(date '+%m-%d %H:%M')] patch-graph full metrics of $R"
  fi
  csvs+=($R/xai_patch_full/connectomics.csv); d10+=($R/xai_patch_d10/connectomics.csv); d20+=($R/xai_patch_d20/connectomics.csv)
done
$P scripts/17_subject_level_xai_stats.py --csv "${csvs[@]}" --output_dir $O/subject_level_A_patch_full
$P scripts/17_subject_level_xai_stats.py --csv "${d10[@]}" --output_dir $O/sensitivity/subject_level_A_patch_d10
$P scripts/17_subject_level_xai_stats.py --csv "${d20[@]}" --output_dir $O/sensitivity/subject_level_A_patch_d20
echo "REVISION XAI DONE"
