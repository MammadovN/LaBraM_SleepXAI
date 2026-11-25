#!/bin/bash
# Thesis plan, stages 4-6: final experiments with the configuration chosen on the validation set in stage 3.
#   stage 4  Sleep-EDF-78:  A pretrained full fine-tuning, B from scratch, C LoRA r=8, D linear probe; 5 seeds each
#   stage 5  Sleep-EDF-20:  A and B on every fold of the 5-fold cross-validation
#   stage 6  test set evaluated once per run, then seed tables (09, 10) and subject-level paired tests (16)
# The configuration (lr, layer decay, balance, time_embed, normalization) is the best validation run of
# results/hparam_search/hparam_table.csv; the greedy search keeps each step's base run, so this is the final
# winner. D uses weight decay 0, as in the LaBraM paper's linear probing. Finished runs are skipped.
# Usage: bash experiments/main_experiments.sh
#   overridable: DATA PYTHON SEEDS CV_SEEDS CONDITIONS HPARAM_TABLE RUNS RESULTS EXTRA (extra 02_finetune args)
cd "$(dirname "$0")/.."
P=${PYTHON:-~/anaconda3/envs/labram/python.exe}
D=${DATA:-data/sleepedf}
SEEDS=${SEEDS:-"0 1 2 3 4"}
CV_SEEDS=${CV_SEEDS:-"0"}
CONDITIONS=${CONDITIONS:-"A B C D"}
T=${HPARAM_TABLE:-results/hparam_search/hparam_table.csv}
RUNS=${RUNS:-runs/main}
O=${RESULTS:-results/main}
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1

[ -f $T ] || { echo "$T missing - finish experiments/hparam_search.sh first"; exit 1; }
read LR LD BAL TE NORM <<< "$($P -c "import sys, pandas as pd; r = pd.read_csv(sys.argv[1]).iloc[0]; \
print(r.lr, r.layer_decay, r.balance, r.time_embed, r.normalization)" "$T")"
[ -n "$NORM" ] || { echo "could not read the configuration from $T"; exit 1; }
CFG="--lr $LR --layer_decay $LD --balance $BAL --time_embed $TE --normalization $NORM"
echo "configuration from $T: $CFG"

declare -A FLAGS=([A]="" [B]="--from_scratch" [C]="--lora" [D]="--linear_probe --weight_decay 0")

run() {   # run <split_key> <condition> <seed>: train once, then evaluate its test set once
  local R=$RUNS/$1_$2_seed$3
  if [ ! -f $R/val_summary.json ]; then
    if [ -d $R ]; then echo "[$(date +%H:%M)] incomplete $R - remove it to rerun"; exit 1; fi
    mkdir -p $RUNS
    $P scripts/02_finetune.py --data_path $D --split_key $1 --seed $3 --output_dir $R $CFG ${FLAGS[$2]} $EXTRA \
      > $R.log 2>&1 || { echo "FAILED $R (see $R.log)"; exit 1; }
    echo "[$(date +%H:%M)] trained $R: $(grep -- '--> done' $R.log)"
  fi
  if [ ! -f $R/test/test_metrics.json ]; then
    $P scripts/03_evaluate_test.py --checkpoint $R/checkpoint-best.pth --data_path $D > $R.test.log 2>&1 \
      || { echo "FAILED test evaluation of $R (see $R.test.log)"; exit 1; }
  fi
}
runs_of() { for S in $3; do echo $RUNS/$1_$2_seed$S; done; }                          # <split> <cond> <seeds>
cv_runs() { for S in $CV_SEEDS; do for F in 0 1 2 3 4; do echo $RUNS/edf20_fold${F}_$1_seed$S; done; done; }

# stage 4: Sleep-EDF-78; seeds in the outer loop so every condition has results early
for S in $SEEDS; do for C in $CONDITIONS; do run edf78 $C $S; done; done
# stage 5: Sleep-EDF-20 cross-validation, A and B
for S in $CV_SEEDS; do for F in 0 1 2 3 4; do for C in A B; do run edf20_fold$F $C $S; done; done; done

# stage 6: tables and subject-level paired tests
set -e
groups=(); all=()
for C in $CONDITIONS; do groups+=(--group $C $(runs_of edf78 $C "$SEEDS")); all+=($(runs_of edf78 $C "$SEEDS")); done
$P scripts/10_aggregate_seeds.py --output_dir $O/edf78_seeds "${groups[@]}"
$P scripts/09_compare_runs.py --runs "${all[@]}" --output $O/edf78_all_runs.csv
for C in $CONDITIONS; do
  [ $C = A ] && continue
  $P scripts/16_subject_paired_test.py --output_dir $O/edf78_A_vs_$C \
    --a A $(runs_of edf78 A "$SEEDS") --b $C $(runs_of edf78 $C "$SEEDS")
done
$P scripts/09_compare_runs.py --runs $(cv_runs A) $(cv_runs B) --output $O/edf20_cv_all_runs.csv
$P scripts/16_subject_paired_test.py --output_dir $O/edf20_A_vs_B --a A $(cv_runs A) --b B $(cv_runs B)
echo "MAIN EXPERIMENTS DONE"
