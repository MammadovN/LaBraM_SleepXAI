#!/bin/bash
# Robustness checks after stages 4-7 (answers the limitations listed in the work report):
#   1. LoRA (C) with 50 epochs instead of 30, 5 seeds: was 30 epochs too short for C? (best epochs were 23-27)
#      -> results/robustness/lora50 (seed table C30 vs C50 vs A, subject-level A vs C50 and C50 vs C30)
#   2. Sleep-EDF-20 5-fold CV with seeds 0-2 instead of seed 0 only (main_experiments.sh, CV_SEEDS)
#      -> results/main/edf20_* are rewritten with 3 seeds per fold
#   3. Seed sensitivity of the stage-3 search: the three best step-1 settings with seeds 1 and 2 (validation only)
#      -> results/robustness/hparam_seeds.csv
# Same configuration as the main experiments (best validation run of the stage-3 table); finished runs are skipped.
# Usage: bash experiments/robustness.sh
cd "$(dirname "$0")/.."
P=${PYTHON:-~/anaconda3/envs/labram/python.exe}
D=${DATA:-data/sleepedf}
T=results/hparam_search/hparam_table.csv
O=results/robustness
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }

read LR LD BAL TE NORM <<< "$($P -c "import sys, pandas as pd; r = pd.read_csv(sys.argv[1]).iloc[0]; \
print(r.lr, r.layer_decay, r.balance, r.time_embed, r.normalization)" "$T")"
CFG="--lr $LR --layer_decay $LD --balance $BAL --time_embed $TE --normalization $NORM"
log "configuration: $CFG"

train() {   # train <run dir> <args...>: once, skipped when finished
  local R=$1; shift
  if [ -f $R/val_summary.json ]; then return; fi
  if [ -d $R ]; then log "incomplete $R - remove it to rerun"; exit 1; fi
  mkdir -p $(dirname $R)
  $P scripts/02_finetune.py --data_path $D --output_dir $R "$@" > $R.log 2>&1 || { log "FAILED $R"; exit 1; }
  log "trained $R: $(grep -- '--> done' $R.log)"
}
test_once() {
  [ -f $1/test/test_metrics.json ] && return
  $P scripts/03_evaluate_test.py --checkpoint $1/checkpoint-best.pth --data_path $D > $1.test.log 2>&1 \
    || { log "FAILED test of $1"; exit 1; }
}

# 1. LoRA, 50 epochs
L50=(); C30=(); A=()
for S in 0 1 2 3 4; do
  R=runs/lora50/edf78_C50_seed$S
  train $R --split_key edf78 --seed $S $CFG --lora --epochs 50
  test_once $R
  L50+=($R); C30+=(runs/main/edf78_C_seed$S); A+=(runs/main/edf78_A_seed$S)
done
set -e
$P scripts/10_aggregate_seeds.py --output_dir $O/lora50/seeds --group A "${A[@]}" --group C30 "${C30[@]}" \
  --group C50 "${L50[@]}"
$P scripts/16_subject_paired_test.py --output_dir $O/lora50/A_vs_C50 --a A "${A[@]}" --b C50 "${L50[@]}"
$P scripts/16_subject_paired_test.py --output_dir $O/lora50/C50_vs_C30 --a C50 "${L50[@]}" --b C30 "${C30[@]}"
set +e
log "LoRA 50 done"

# 2. Sleep-EDF-20 with three seeds per fold (edf78 runs are finished and skipped)
CV_SEEDS="0 1 2" bash experiments/main_experiments.sh || { log "main_experiments.sh (CV seeds) FAILED"; exit 1; }
log "EDF-20 seeds done"

# 3. seed sensitivity of the best three step-1 settings (validation only, test never touched)
$P -c "import sys, pandas as pd; t = pd.read_csv(sys.argv[1]); t = t[(t.balance == 'none') & \
(t.time_embed == 'interpolate') & (t.normalization == 'uv100')].head(3); \
[print(r.lr, r.layer_decay) for r in t.itertuples()]" "$T" | tr -d '\r' > $O.top3.tmp || exit 1
mkdir -p $O
while read lr ld; do
  for S in 1 2; do
    train runs/hp_seeds/hp_lr${lr}_ld${ld}_seed$S --split_key edf78 --seed $S --lr $lr --layer_decay $ld \
      --balance none --time_embed interpolate --normalization uv100
  done
done < $O.top3.tmp
rm -f $O.top3.tmp
$P scripts/15_hparam_table.py --runs "runs/hp_seeds/hp_*" --output $O/hparam_seeds_runs.csv
log "ROBUSTNESS DONE"
