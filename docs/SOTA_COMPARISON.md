# SOTA comparison — figures checked against the original papers

All on **Sleep-EDF-20** (Sleep Cassette, 20 subjects, both nights, Fpz-Cz), Wake kept **±30 min** before/after sleep,
subject-wise **20-fold CV**. Figures were read from the papers' own tables (2026-10-20).

| Model | Input | Acc (%) | κ | Macro-F1 | F1: W / N1 / N2 / N3 / REM | Source |
|---|---|---|---|---|---|---|
| DeepSleepNet (Supratak et al., 2017) | Fpz-Cz, sequence | 82.0 | 0.76 | 76.9 | 84.7 / 46.6 / 85.9 / 84.8 / 82.4 | arXiv 1703.04046, Table IV |
| AttnSleep (Eldele et al., 2021) | Fpz-Cz, single epoch + temporal context | 84.4 | 0.79 | 78.1 | 89.7 / 42.6 / 88.8 / 90.2 / 79.0 | IEEE TNSRE 2021, DOI 10.1109/TNSRE.2021.3076234 |
| IITNet | Fpz-Cz | 83.9 | 0.780 | 77.6 | — | XSleepNet paper, Sleep-EDF-20 table |
| SeqSleepNet (ARNN+RNN) | Fpz-Cz, sequence | 85.2 | 0.798 | 78.4 | — | XSleepNet paper (EEG) |
| XSleepNet2 (Phan et al., 2021) | Fpz-Cz, sequence | 86.3 | 0.813 | 80.6 | — | arXiv 2007.05492, Sleep-EDF-20 (±30 min) |
| **This work — LaBraM** | Fpz-Cz + Pz-Oz, single epoch | see `results/` | | | | `results/` |

## Dataset counts (same protocol as the literature)
Final build (`data/sleepedf/build_report.txt`), Wake ±30 min:
- Sleep-EDF-78: W 65 941, N1 21 522, N2 69 132, N3 13 039, REM 25 835 = 195 469.
  Published table (MSA-CNN, arXiv 2501.02949): 195 479 — N1–REM identical, only W differs by 10 epochs.
- Sleep-EDF-20: W 8 284, N1 2 804, N2 17 799, N3 5 703, REM 7 717 = 42 307
  (AttnSleep Table I distribution: W 19.6 %, N1 6.6 %, N2 42.1 %, N3 13.5 %, REM 18.2 %).

## Differences that limit the comparison
- Sleep-EDF-20: we use 5-fold CV (4 test subjects per fold); the literature uses 20-fold CV.
- Single-epoch input: DeepSleepNet, SeqSleepNet and XSleepNet see neighbouring epochs — the most important information for N1.
- Two channels (Fpz-Cz + Pz-Oz) and 100 → 200 Hz resampling (LaBraM's pre-training rate).

## Sources
- DeepSleepNet: https://ar5iv.labs.arxiv.org/html/1703.04046
- XSleepNet (the SeqSleepNet and IITNet rows are in the same table): https://ar5iv.labs.arxiv.org/html/2007.05492
- AttnSleep: https://personal.ntu.edu.sg/ctguan/Publications/2021_Emad_IEEE_TNSRE.pdf
- MSA-CNN (Sleep-EDF-78 counts): https://arxiv.org/pdf/2501.02949
