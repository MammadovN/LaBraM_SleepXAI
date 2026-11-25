#!/bin/bash
# Thesis plan, stage 3: hyper-parameter choice on the VALIDATION set only (Sleep-EDF-78, seed 0, pretrained LaBraM,
# full fine-tuning). Greedy, as planned: first lr x layer decay, then class balance, then time_embed;
# finally the input normalization (µV/100 = LaBraM's unit vs per-night / per-epoch z-score) with the chosen setting.
# Every step keeps the best validation macro-F1 so far. The test set is never used here.
# Usage: bash experiments/hparam_search.sh   (DATA, PYTHON, SEED can be overridden)
cd "$(dirname "$0")/.."
P=${PYTHON:-~/anaconda3/envs/labram/python.exe}
D=${DATA:-data/sleepedf}
S=${SEED:-0}
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1

run() {   # run <name> <args...>: train once into runs/hp_<name> unless it already finished
  local R=runs/hp_$1; shift
  if [ -f $R/val_summary.json ]; then echo "[$(date +%H:%M)] exists $R"; return; fi
  if [ -d $R ]; then echo "[$(date +%H:%M)] incomplete $R - remove it to rerun"; exit 1; fi
  $P scripts/02_finetune.py --data_path $D --split_key edf78 --seed $S --output_dir $R "$@" > $R.log 2>&1 \
    || { echo "FAILED $R (see $R.log)"; exit 1; }
  echo "[$(date +%H:%M)] done $R: $(grep -- '--> done' $R.log)"
}

# step 1: learning rate x layer decay (balance none, time_embed interpolate, µV/100)
for lr in 5e-4 2e-4; do for ld in 0.65 0.75 0.9; do
  run lr${lr}_ld${ld} --lr $lr --layer_decay $ld --balance none --time_embed interpolate --normalization uv100
done; done
read LR LD B1 <<< "$($P scripts/15_hparam_table.py --runs 'runs/hp_lr*' --pick lr layer_decay run)"
B1=${B1#hp_}
echo "step 1 best: lr $LR, layer decay $LD ($B1)"

# step 2: class balance (compared with the step-1 winner, which used balance none)
for b in oversample weighted_loss; do
  run ${B1}_bal${b} --lr $LR --layer_decay $LD --balance $b --time_embed interpolate --normalization uv100
done
read BAL B2 <<< "$($P scripts/15_hparam_table.py --runs "runs/hp_${B1}*" --pick balance run)"
B2=${B2#hp_}
echo "step 2 best: balance $BAL ($B2)"

# step 3: time_embed (interpolate was used so far)
run ${B2}_tecopy --lr $LR --layer_decay $LD --balance $BAL --time_embed copy --normalization uv100
read TE B3 <<< "$($P scripts/15_hparam_table.py --runs "runs/hp_${B2}*" --pick time_embed run)"
B3=${B3#hp_}
echo "step 3 best: time_embed $TE ($B3)"

# step 4: input normalization (uv100 was used so far)
for n in night zscore; do
  run ${B3}_norm${n} --lr $LR --layer_decay $LD --balance $BAL --time_embed $TE --normalization $n
done
read NORM B4 <<< "$($P scripts/15_hparam_table.py --runs "runs/hp_${B3}*" --pick normalization run)"
echo "step 4 best: normalization $NORM (${B4#hp_})"

$P scripts/15_hparam_table.py --runs 'runs/hp_*' --output results/hparam_search/hparam_table.csv
echo "HPARAM SEARCH DONE"
