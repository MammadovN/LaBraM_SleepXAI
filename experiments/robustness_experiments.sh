#!/bin/bash
# Robustness checks added after stages 4-7 (thesis gaps):
#   1. XAI (xai_experiments.sh): 10 untrained networks in the control analysis, graph density 10 / 15 / 20 %
#   2. Sleep-EDF-20 leave-one-subject-out (20-fold) CV, A and B, as in the sleep-staging literature
#      (splits_extra.json, scripts/01d_make_loso_splits.py); test once per run, then 09, 16 and 20 (pooled)
# (LoRA with 50 epochs, Sleep-EDF-20 5-fold with 3 seeds and the seed sensitivity of the stage-3 search are in
#  experiments/robustness.sh)
# Usage: bash experiments/robustness_experiments.sh        (finished runs are skipped)
#   overridable: DATA PYTHON LOSO_SEEDS HPARAM_TABLE RESULTS
cd "$(dirname "$0")/.."
P=${PYTHON:-~/anaconda3/envs/labram/python.exe}
D=${DATA:-data/sleepedf}
LOSO_SEEDS=${LOSO_SEEDS:-"0"}
T=${HPARAM_TABLE:-results/hparam_search/hparam_table.csv}
O=${RESULTS:-results}
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }

# Two concurrent jobs on this GPU (RTX 5060, torch cu118) have crashed a run with a CUDA error, so training waits
# until no other experiment script is running (XAI extraction is inference only and may run next to training).
running() {   # running <script regex>: a bash process runs one of these experiment scripts
  powershell.exe -NoProfile -Command "@(Get-CimInstance Win32_Process | Where-Object { \$_.Name -eq 'bash.exe' -and \$_.CommandLine -match 'bash\.exe\"?\s+(\S*/)?experiments/($1)\.sh\s*$' }).Count" \
    | tr -d '\r' | grep -qv '^0$'
}

# 1. XAI robustness (SKIP_XAI=1: already running or done separately)
if [ "${SKIP_XAI:-0}" != 1 ]; then
  log "xai_experiments.sh (10 untrained nets, densities 10/15/20 %)"
  bash experiments/xai_experiments.sh || { log "xai_experiments.sh FAILED"; exit 1; }
fi

read LR LD BAL TE NORM <<< "$($P -c "import sys, pandas as pd; r = pd.read_csv(sys.argv[1]).iloc[0]; \
print(r.lr, r.layer_decay, r.balance, r.time_embed, r.normalization)" "$T")"
[ -n "$NORM" ] || { log "could not read the configuration from $T"; exit 1; }
CFG="--balance $BAL --time_embed $TE --normalization $NORM"

train() {   # train <split_key> <seed> <run dir> <extra args...>
  local K=$1 S=$2 R=$3; shift 3
  if [ ! -f $R/val_summary.json ]; then
    [ -d $R ] && { log "incomplete $R - remove it to rerun"; exit 1; }
    mkdir -p $(dirname $R)
    $P scripts/02_finetune.py --data_path $D --split_key $K --seed $S --output_dir $R "$@" > $R.log 2>&1 \
      || { log "FAILED $R (see $R.log)"; exit 1; }
    log "trained $R: $(grep -- '--> done' $R.log)"
  fi
}

# 2. Sleep-EDF-20 leave-one-subject-out
log "waiting until experiments/robustness.sh, main_experiments.sh and xai_experiments.sh have finished"
while running "robustness|main_experiments|xai_experiments"; do sleep 300; done
log "starting the LOSO runs"
[ -f $D/splits_extra.json ] || $P scripts/01d_make_loso_splits.py --data_path $D || exit 1
declare -A FLAGS=([A]="" [B]="--from_scratch")
loso_runs() { for S in $LOSO_SEEDS; do for F in $(seq 0 19); do echo runs/loso/edf20_loso${F}_$1_seed$S; done; done; }
for S in $LOSO_SEEDS; do for F in $(seq 0 19); do for C in A B; do
  R=runs/loso/edf20_loso${F}_${C}_seed$S
  train edf20_loso$F $S $R --lr $LR --layer_decay $LD $CFG ${FLAGS[$C]}
  if [ ! -f $R/test/test_metrics.json ]; then
    $P scripts/03_evaluate_test.py --checkpoint $R/checkpoint-best.pth --data_path $D > $R.test.log 2>&1 \
      || { log "FAILED test evaluation of $R (see $R.test.log)"; exit 1; }
  fi
done; done; done
set -e
$P scripts/09_compare_runs.py --runs $(loso_runs A) $(loso_runs B) --output $O/main/edf20_loso_all_runs.csv
$P scripts/16_subject_paired_test.py --output_dir $O/main/edf20_loso_A_vs_B --a A $(loso_runs A) --b B $(loso_runs B)
$P scripts/20_pooled_cv_metrics.py --group A $(loso_runs A) --group B $(loso_runs B) \
  --output $O/main/edf20_loso_pooled.csv
log "ROBUSTNESS EXPERIMENTS DONE"
