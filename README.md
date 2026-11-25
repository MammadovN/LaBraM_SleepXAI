# Sleep staging with LaBraM and attention-graph explainability (XAI)

Code of a master's thesis. The LaBraM transformer classifies two-channel EEG (Sleep-EDF Expanded, Sleep Cassette,
Fpz-Cz + Pz-Oz) into 5 sleep stages (Wake, N1, N2, N3, REM); the model's self-attention matrices are then
interpreted as **functional connectivity graphs**, and stage differences in graph-theoretic metrics are tested
statistically.

```
30 s EEG epoch (200 Hz) ─► 2 channels × 30 patches (1 s) ─► LaBraM (12 blocks, 10 heads) ─► stage
                                                              │
                                   attention [10, 61, 61] ────┘
                                          │  head average, [CLS] removed (60 nodes), W = (A + Aᵀ)/2, strongest 15 % of edges
                                          ▼
        graph metrics (strength, efficiency, clustering, modularity, small-world, network entropy)
                                          ▼
                ANOVA / Kruskal-Wallis / Welch + FDR · hub, temporal, regional analysis
```

## Protocol (all parameters: `configs/sleepedf.yaml`)
- **Data:** Sleep-EDF-78 — 78 subjects, both nights (153 recordings); Sleep-EDF-20 = subjects 0–19 (39 recordings).
- **Preprocessing:** 0.5–45 Hz band-pass at 100 Hz (no notch: 50 Hz is the Nyquist frequency) → 200 Hz;
  W/1/2/3/4/R → W/N1/N2/N3/N3/REM, M and ? are dropped; Wake is kept 30 min before/after sleep;
  flat and >500 µV epochs are counted (not dropped — both are 0 in the final build).
- **Splits (`splits.json`, written once):** `edf78` — subject-wise 55/8/15, stratified by age;
  `edf20_fold0..4` — subject-wise 5-fold (14/2/4 per fold). Both nights of a subject are always in the same set.
- **Rule:** design decisions on validation only (`--skip_test`); the test set is used once, at the end.
- **Traceability:** every build and checkpoint stores the git commit (`git_commit`, `git_dirty`).

## Folder structure

```
LaBraM_SleepXAI/
├── configs/sleepedf.yaml      # all parameters of the dataset protocol
├── labram_sleep/              # Python package
│   ├── constants.py           # stages, patch size, token layout
│   ├── data/                  # sleepedf.py (preprocessing, splits), qa.py (quality checks), dataset.py, sampler, integrity
│   ├── models/                # LaBraM (labram.py), hierarchical head, LoRA, checkpoint loading
│   ├── training/              # training loop, losses, layer-decay optimizer, metrics, ECE
│   ├── xai/                   # attention → graph, graph metrics, regional analysis, signal references
│   └── analysis/              # statistical tests
├── scripts/
│   ├── _common.py                  # shared helpers of the scripts
│   ├── 00_download_sleepedf.py     # PhysioNet (AWS mirror) + SHA-256 check
│   ├── 01_build_dataset.py         # preprocessing + splits.json + QA (physiological checks)
│   ├── 01c_check_dataset.py        # stage 0: shapes, units, subject separation, class tables
│   ├── 01d_make_loso_splits.py     # edf20 leave-one-subject-out splits (splits_extra.json)
│   ├── 02_finetune.py              # fine-tuning: A pretrained / B --from_scratch / C --lora / D --linear_probe
│   ├── 02b_sanity_checks.py        # stage 2: loading, overfit test, majority baseline
│   ├── 03_evaluate_test.py         # one-time test → <run>/test/ (metrics, per subject, ECE, leakage check)
│   ├── 04_extract_connectomics.py  # attention graph + metrics for every epoch
│   ├── 05_graph_statistics.py      # statistical tests between stages
│   ├── 06_network_figures.py       # hubs, temporal trajectory, thresholding, regional table
│   ├── 07_regional_asymmetry.py    # channel swap / regional asymmetry
│   ├── 08_biological_validation.py # signal-level comparison (PLV, spectral similarity)
│   ├── 09_compare_runs.py          # results table of several runs
│   ├── 10_aggregate_seeds.py       # mean ± SD over seeds, paired differences, XAI η²
│   ├── 11_seed_consistency.py      # η² across layers, direction consistency
│   ├── 12_per_stage_report.py      # per-stage precision/recall/F1/κ + graph metrics
│   ├── 13_control_graphs.py        # controls: untrained networks, pretrained-no-FT, signal graph
│   ├── 14_learned_patterns.py      # seed-stable and learned graph patterns
│   ├── 15_hparam_table.py          # stage 3: table of validation runs / winner of each step
│   ├── 16_subject_paired_test.py   # stage 6: subject-level paired Wilcoxon + bootstrap CI
│   ├── 17_subject_level_xai_stats.py # stage 7: subject × stage means, Friedman + Wilcoxon
│   ├── 18_thesis_figures.py        # stage 8: figures and tables (results/figures)
│   ├── 20_pooled_cv_metrics.py     # CV / LOSO: metrics over all pooled test epochs
│   ├── 22_eta2_trained_vs_untrained.py # η²: 5 fine-tuned models vs 10 untrained networks (Mann–Whitney, FDR)
│   ├── 24_dataset_facts.py         # descriptive numbers of thesis sections 2.1–2.2 (age, EDF header, filter, patch etc.)
│   └── 25_age_and_errors.py        # A vs B: age vs per-subject F1, confusion changes
├── experiments/hparam_search.sh    # stage 3: hyperparameter selection (validation only)
├── experiments/queue_after_hparam.sh # runs stages 4–7 after the hyperparameter search finishes
├── experiments/main_experiments.sh # stages 4–6: A/B/C/D × 5 seeds (edf78), A/B × 5 folds (edf20), test, statistics
├── experiments/xai_experiments.sh  # stage 7: attention graphs, controls (10 untrained networks), swap, PLV
├── experiments/robustness.sh       # robustness: LoRA 50 epochs, edf20 seeds 0–2, hyperparameter seeds
├── experiments/robustness_experiments.sh # robustness: edf20 LOSO (A/B × 20 folds); SKIP_XAI=1
├── experiments/xai_full_metrics.sh # modularity Q and small-world σ for the A models (slow) + subject statistics
├── experiments/revision_runs.sh    # revision: B's own hyperparameter search, single-channel (Fpz-Cz) A
├── experiments/revision_xai.sh     # revision: main XAI analysis on 60-node graphs (no [CLS])
├── experiments/revision_xai_b.sh   # revision: the B models on the same 60-node graphs
├── checkpoints/                    # LaBraM-Base pre-trained weights go here (see checkpoints/README.md)
├── data/                           # SleepEDF_Raw (read-only) + sleepedf (preprocessed) — not in git
├── runs/                           # training runs — not in git
├── results/                        # result tables and figures (results/figures, results/main, results/xai, ...)
├── docs/SOTA_COMPARISON.md         # literature numbers (from the original papers)
├── tests/                          # python -m pytest tests -q
└── vendor/labram_original/         # official LaBraM code (license + reference)
```

This repository contains the code of the final protocol and the result tables/figures. The data (`data/`),
the runs (`runs/`) and the LaBraM checkpoint (`checkpoints/`, see `checkpoints/README.md`) are not included.
The per-epoch control-graph CSVs (`results/xai/controls_*/*/control_graphs_layer*.csv`, ~91 MB each) are not
included either; they are regenerated by `scripts/13_control_graphs.py`.

## Installation and running

```bash
conda activate labram          # Python 3.11, torch 2.7.1, timm 0.4.12
pip install -r requirements.txt
python scripts/00_download_sleepedf.py                     # ~6.6 GB, SHA-256 checked
python scripts/01_build_dataset.py                         # data/sleepedf + splits.json + qa/
python -m pytest tests -q
python scripts/01c_check_dataset.py && python scripts/02b_sanity_checks.py   # stages 0 and 2
bash experiments/hparam_search.sh                          # stage 3 (validation only)
bash experiments/main_experiments.sh                       # stages 4–6 (each run tested once)
bash experiments/xai_experiments.sh                        # stage 7
bash experiments/robustness.sh                             # robustness checks
SKIP_XAI=1 bash experiments/robustness_experiments.sh      # edf20 LOSO
bash experiments/xai_full_metrics.sh                       # Q and σ (after xai_experiments.sh)
python scripts/22_eta2_trained_vs_untrained.py --controls results/xai/controls_L8/d15 results/xai/controls_L11/d15 \
  --output results/xai/eta2_trained_vs_untrained.csv
bash experiments/revision_runs.sh && bash experiments/revision_xai.sh && bash experiments/revision_xai_b.sh  # revision
python scripts/25_age_and_errors.py                        # age and error analysis
python scripts/24_dataset_facts.py                         # descriptive numbers of thesis sections 2.1–2.2
python scripts/18_thesis_figures.py                        # stage 8
```
Single run: `python scripts/02_finetune.py --data_path data/sleepedf --split_key edf78 --seed 0 --output_dir runs/x`,
then `python scripts/03_evaluate_test.py --checkpoint runs/x/checkpoint-best.pth --data_path data/sleepedf`.
`timm` must stay at version 0.4.x. Scripts are run from the project root.
