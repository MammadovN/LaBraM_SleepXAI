#!/bin/bash
# Thesis plan, stage 7: explainability of the stage-4 Sleep-EDF-78 models (run after main_experiments.sh).
# Layers 8 and 11 are fixed in advance. All graphs are built on the test set of edf78.
#   1. attention graphs (04) of every A (pretrained) and B (from scratch) seed, epoch-level tables (05)
#   2. subject-level statistics across stages: Friedman + Wilcoxon (17)          <- the inferential result
#   3. seed consistency (11), controls: 10 untrained nets, pretrained without fine-tuning, signal graph (13),
#      learned vs architectural patterns (14), per-stage report (12); graph density 15 % (main) and 10 / 20 %
#      (sensitivity of 2 and 3)
#   4. electrode test: A retrained with only the data channels swapped (Pz-Oz in the Fpz slot), regional
#      asymmetry normal vs swapped (07)
#   5. attention vs signal connectivity: PLV and spectral similarity (08)
# Usage: bash experiments/xai_experiments.sh
#   overridable: DATA PYTHON SEEDS SWAP_SEEDS LAYERS EXTRACT_ARGS DENSITIES N_RANDOM HPARAM_TABLE RUNS RESULTS EXTRA
cd "$(dirname "$0")/.."
P=${PYTHON:-~/anaconda3/envs/labram/python.exe}
D=${DATA:-data/sleepedf}
SEEDS=${SEEDS:-"0 1 2 3 4"}
SWAP_SEEDS=${SWAP_SEEDS:-"0 1 2"}
LAYERS=${LAYERS:-"8 11"}
EXTRACT_ARGS=${EXTRACT_ARGS:-"--fast"}
DENSITIES=${DENSITIES:-"0.10 0.15 0.20"}   # must contain 0.15 (main analysis); the others: sensitivity
N_RANDOM=${N_RANDOM:-10}                   # untrained networks in the control analysis
T=${HPARAM_TABLE:-results/hparam_search/hparam_table.csv}
RUNS=${RUNS:-runs/main}
O=${RESULTS:-results/xai}
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
set -e

runs_of() { for S in $2; do echo $RUNS/edf78_$1_seed$S; done; }
for R in $(runs_of A "$SEEDS") $(runs_of B "$SEEDS"); do
  [ -f $R/test/test_metrics.json ] || { echo "$R is not finished - run experiments/main_experiments.sh first"; exit 1; }
done

# 1. attention graphs on the test set
extract() {   # extract <run>
  if [ ! -f $1/xai/connectomics.csv ]; then
    $P scripts/04_extract_connectomics.py --checkpoint $1/checkpoint-best.pth --data_path $D --split test \
      --output_dir $1/xai --layers $LAYERS $EXTRACT_ARGS > $1.xai.log 2>&1
    $P scripts/05_graph_statistics.py --csv $1/xai/connectomics.csv --output_dir $1/stats >> $1.xai.log 2>&1
    echo "[$(date +%H:%M)] graphs of $1"
  fi
}
for R in $(runs_of A "$SEEDS") $(runs_of B "$SEEDS"); do extract $R; done
# graph density: 15 % is the main analysis; 10 % and 20 % are the sensitivity analysis.
# The controls (13) are patch-token graphs (a signal graph has no CLS node), so the learned-vs-architectural
# comparison (14) needs the A graphs built the same way (--drop_cls).
pct() { $P -c "import sys; print(round(100 * float(sys.argv[1])))" $1; }
sub() { [ "$(pct $2)" = 15 ] && echo $1 || echo $1_d$(pct $2); }   # sub <folder> <density>: xai, xai_d10, ...
for R in $(runs_of A "$SEEDS"); do
  for DEN in $DENSITIES; do
    for MODE in xai xai_patch; do
      F=$(sub $MODE $DEN)
      if [ ! -f $R/$F/connectomics.csv ]; then
        $P scripts/04_extract_connectomics.py --checkpoint $R/checkpoint-best.pth --data_path $D --split test \
          --output_dir $R/$F --layers $LAYERS --density $DEN $EXTRACT_ARGS $([ $MODE = xai_patch ] && echo --drop_cls) \
          > $R.$F.log 2>&1
      fi
    done
  done
done
csvs_of() { for R in $(runs_of $1 "$SEEDS"); do echo $R/${2:-xai}/connectomics.csv; done; }

# 2. subject-level statistics (+ the same at the other densities)
$P scripts/17_subject_level_xai_stats.py --csv $(csvs_of A) --output_dir $O/subject_level_A
$P scripts/17_subject_level_xai_stats.py --csv $(csvs_of B) --output_dir $O/subject_level_B
for DEN in $DENSITIES; do
  [ "$(pct $DEN)" = 15 ] && continue
  $P scripts/17_subject_level_xai_stats.py --csv $(csvs_of A $(sub xai $DEN)) \
    --output_dir $O/sensitivity/subject_level_A_d$(pct $DEN)
done

# 3. consistency, controls, learned patterns, per-stage report
for L in $LAYERS; do
  $P scripts/11_seed_consistency.py --subdir xai --layer $L --output_dir $O/seed_consistency_L$L \
    --group A $(runs_of A "$SEEDS") --group B $(runs_of B "$SEEDS")
  $P scripts/12_per_stage_report.py --layer $L --output_dir $O/per_stage_L$L \
    --group A $(runs_of A "$SEEDS") --group B $(runs_of B "$SEEDS")
done
NORM=$($P -c "import json, sys; print(json.load(open(sys.argv[1]))['args']['normalization'])" \
  "$(runs_of A "${SEEDS%% *}")/config.json")
# "ckpt:<path>" is not a path to Git Bash, so an absolute /c/... path is converted to C:/... by hand
winpath() { if command -v cygpath > /dev/null; then cygpath -m "$1"; else echo "$1"; fi; }
ckpts=(); for R in $(runs_of A "$SEEDS"); do ckpts+=("ckpt:$(winpath $R/checkpoint-best.pth)"); done
randoms=(); for S in $(seq 0 $((N_RANDOM - 1))); do randoms+=(random:$S); done
for L in $LAYERS; do
  # one pass over the test set, one sub-folder per density: controls_L<L>/d10, d15, d20 (skipped when all exist)
  done_all=1
  for DEN in $DENSITIES; do [ -f $O/controls_L$L/d$(pct $DEN)/pattern_reproduction.csv ] || done_all=0; done
  if [ $done_all = 0 ]; then
    $P scripts/13_control_graphs.py --data_path $D --split_key edf78 --normalization $NORM --layer $L \
      --density $DENSITIES --output_dir $O/controls_L$L --source "${randoms[@]}" pretrained signal --source "${ckpts[@]}"
  fi
  for DEN in $DENSITIES; do
    PC=$(pct $DEN)
    $P scripts/11_seed_consistency.py --subdir $(sub xai_patch $DEN) --layer $L \
      --output_dir $O/consistency_A_L${L}_d$PC --group A $(runs_of A "$SEEDS")
    $P scripts/14_learned_patterns.py --consistency $O/consistency_A_L${L}_d$PC --controls $O/controls_L$L/d$PC \
      --layer $L --output $O/learned_patterns_L${L}_d$PC.csv
  done
done

# 4. electrode test: same training, only the data channels swapped
read LR LD BAL TE <<< "$($P -c "import sys, pandas as pd; r = pd.read_csv(sys.argv[1]).iloc[0]; \
print(r.lr, r.layer_decay, r.balance, r.time_embed)" "$T")"
pairs=()
for S in $SWAP_SEEDS; do
  R=$RUNS/edf78_Aswap_seed$S
  if [ ! -f $R/val_summary.json ]; then
    [ -d $R ] && { echo "incomplete $R - remove it to rerun"; exit 1; }
    $P scripts/02_finetune.py --data_path $D --split_key edf78 --seed $S --output_dir $R --channels 1 0 \
      --lr $LR --layer_decay $LD --balance $BAL --time_embed $TE --normalization $NORM $EXTRA > $R.log 2>&1
    echo "[$(date +%H:%M)] trained $R"
  fi
  extract $R
  pairs+=(--pair $S $RUNS/edf78_A_seed$S/xai/connectomics.csv $R/xai/connectomics.csv)
done
for L in $LAYERS; do $P scripts/07_regional_asymmetry.py --layer $L --output_dir $O/swap_L$L "${pairs[@]}"; done

# 5. attention vs signal connectivity
for L in $LAYERS; do for R in $(runs_of A "$SEEDS"); do
  $P scripts/08_biological_validation.py --checkpoint $R/checkpoint-best.pth --data_path $D --layer $L \
    --output_dir $O/biological_L$L/$(basename $R)
done; done
echo "XAI EXPERIMENTS DONE"
