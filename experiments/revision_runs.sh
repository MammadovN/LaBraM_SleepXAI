#!/bin/bash
# Revision experiments requested by the thesis review (R4):
#   1. B (from scratch) gets its own small validation search: layer decay {0.65, 0.9} x lr {2e-4, 5e-4}
#      (Sleep-EDF-78, seed 0, validation only). The 0.65 / 2e-4 cell is the main B seed-0 run (same recipe as A).
#      If another cell wins, B is retrained with it on seeds 0-4, tested once, and A - B_tuned is tested per subject.
#   2. Single-channel A (Fpz-Cz only) on the Sleep-EDF-20 5-fold CV, seed 0, tested once; pooled CV metrics
#      next to the two-channel A of the same folds and seed.
# Finished runs are skipped. Usage: bash experiments/revision_runs.sh
cd "$(dirname "$0")/.."
P=${PYTHON:-~/anaconda3/envs/labram/python.exe}
D=${DATA:-data/sleepedf}
T=results/hparam_search/hparam_table.csv
O=results/revision
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }

read LR LD BAL TE NORM <<< "$($P -c "import sys, pandas as pd; r = pd.read_csv(sys.argv[1]).iloc[0]; \
print(r.lr, r.layer_decay, r.balance, r.time_embed, r.normalization)" "$T")"
[ -n "$NORM" ] || { log "could not read the configuration from $T"; exit 1; }
REST="--balance $BAL --time_embed $TE --normalization $NORM"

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

# 1. B validation search (seed 0); the 0.65 / 2e-4 cell is runs/main/edf78_B_seed0
mkdir -p runs/hp_B
for lr in 2e-4 5e-4; do for ld in 0.65 0.9; do
  [ "$lr" = 2e-4 ] && [ "$ld" = 0.65 ] && continue
  train runs/hp_B/hpB_lr${lr}_ld${ld} --split_key edf78 --seed 0 --from_scratch --lr $lr --layer_decay $ld $REST
done; done
mkdir -p $O
$P scripts/15_hparam_table.py --runs "runs/hp_B/hpB_*" --output $O/B_search_new_cells.csv > /dev/null || exit 1
read BLR BLD BF1 <<< "$($P -c "import json, sys, pandas as pd
t = pd.read_csv(sys.argv[1])[['lr', 'layer_decay', 'val_macro_f1']]
m = json.load(open('runs/main/edf78_B_seed0/val_summary.json'))['val_macro_f1']
t.loc[len(t)] = [float(sys.argv[2]), float(sys.argv[3]), m]
t = t.sort_values('val_macro_f1', ascending=False)
t.to_csv(sys.argv[4], index=False)
r = t.iloc[0]; print(r.lr, r.layer_decay, r.val_macro_f1)" $O/B_search_new_cells.csv $LR $LD $O/B_search.csv)"
log "B search best: lr $BLR, layer decay $BLD (val macro-F1 $BF1)"

if [ "$($P -c "import sys; print(abs(float(sys.argv[1]) - float(sys.argv[2])) < 1e-12 and abs(float(sys.argv[3]) - float(sys.argv[4])) < 1e-12)" $BLR $LR $BLD $LD)" = True ]; then
  log "the A recipe is also the best B recipe - main B runs stand, nothing to retrain"
  echo "same" > $O/B_tuned_status.txt
else
  BT=(); A=()
  for S in 0 1 2 3 4; do
    R=runs/B_tuned/edf78_Bt_seed$S
    train $R --split_key edf78 --seed $S --from_scratch --lr $BLR --layer_decay $BLD $REST
    test_once $R
    BT+=($R); A+=(runs/main/edf78_A_seed$S)
  done
  set -e
  $P scripts/10_aggregate_seeds.py --output_dir $O/B_tuned_seeds --group A "${A[@]}" \
    --group B $(for S in 0 1 2 3 4; do echo runs/main/edf78_B_seed$S; done) --group B_tuned "${BT[@]}"
  $P scripts/16_subject_paired_test.py --output_dir $O/A_vs_B_tuned --a A "${A[@]}" --b B_tuned "${BT[@]}"
  set +e
  echo "tuned lr $BLR layer_decay $BLD" > $O/B_tuned_status.txt
fi
log "B part done"

# 2. single-channel A (Fpz-Cz), Sleep-EDF-20 5-fold, seed 0
FZ=(); A2=()
for F in 0 1 2 3 4; do
  R=runs/fpz_only/edf20_fold${F}_A1ch_seed0
  train $R --split_key edf20_fold$F --seed 0 --lr $LR --layer_decay $LD $REST --channels 0 --electrodes FPZ
  test_once $R
  FZ+=($R); A2+=(runs/main/edf20_fold${F}_A_seed0)
done
set -e
$P scripts/20_pooled_cv_metrics.py --group A_2ch "${A2[@]}" --group A_FpzCz "${FZ[@]}" --output $O/fpz_only_pooled.csv
$P scripts/16_subject_paired_test.py --output_dir $O/A2ch_vs_FpzCz --a A_2ch "${A2[@]}" --b A_FpzCz "${FZ[@]}"
log "REVISION RUNS DONE"
