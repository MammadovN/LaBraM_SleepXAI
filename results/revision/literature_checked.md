# Literature numbers checked against the original papers (2026-11-18, thesis revision R1/R6/R2c)

Text extracted from the PDFs themselves; numbers copied verbatim.

## EEG foundation models that report LaBraM on sleep staging

| Paper | Dataset / protocol | LaBraM-Base (BAcc / κ / weighted F1) | Their model |
| --- | --- | --- | --- |
| EEGPT, Wang et al., NeurIPS 2024, Table 4 | Sleep-EDFx (197 recordings, 78 healthy subjects), 10-fold CV, 6:2:2; **linear probing** of frozen features + 4-layer transformer classifier; mV, 30 Hz low-pass, per-sample z-score | 0.6771 / 0.6710 / 0.7592 | EEGPT 0.6917 / 0.6857 / 0.7654; BENDR 0.6655 / 0.6659 / 0.7507; BIOT 0.6622 / 0.6461 / 0.7415 |
| NeuroLM, Jiang et al., ICLR 2025, Table 3 | HMC, 151 subjects, 4 ch, 256 Hz, 30 s; subjects 1–100 / 25 / 26 train/val/test; LaBraM fine-tuned single-task | 0.7286 / 0.6812 / 0.7554 | NeuroLM-B 0.6737 / 0.6188 / 0.7126; -L 0.6658 / 0.5929 / 0.6896; -XL 0.5761 / 0.4795 / 0.5883 |
| CBraMod, Wang et al., ICLR 2025, Table 7 | ISRUC sub-group 1 (100 subjects), 6 ch (F3-A2, C3-A2, O1-A2, F4-A1, C4-A1, O2-A1), 200 Hz; subjects 1–80 / 81–90 / 91–100; **20-epoch sequences**, model as epoch encoder + 1-layer transformer | 0.7633±0.0102 / 0.7231±0.0182 / 0.7810±0.0133 | CBraMod 0.7865 / 0.7442 / 0.8011; USleep 0.7586 / 0.7209 / 0.7805; DeepSleepNet 0.7419 / 0.7036 / 0.7643; BIOT 0.7527 / 0.7192 / 0.7790 |

Consequence: LaBraM has been evaluated on sleep staging as a baseline (three datasets, one of them Sleep-EDFx with frozen features). What is not in the literature: full fine-tuning of LaBraM on Sleep-EDF with a subject-level controlled comparison against the same architecture trained from scratch, LoRA / linear-probe variants, and attention-graph analysis.

## Sleep-EDF-78 (Sleep Cassette) task-specific models

| Paper | Protocol | Acc / MF1 / κ |
| --- | --- | --- |
| AttnSleep, Eldele et al., IEEE TNSRE 2021, Table V | Fpz-Cz, **single 30-s epoch**, subject-wise 20-fold CV | AttnSleep 81.3 / 75.1 / 0.74; DeepSleepNet (their re-run, single epoch) 77.8 / 71.8 / 0.70; SleepEEGNet 74.2 / 69.6 / 0.66; MultitaskCNN 79.6 / 72.8 / 0.72 |
| AttnSleep, Table VI | 3 epochs as input | AttnSleep 82.9 / 78.1 / 0.77; SeqSleepNet 82.6 / 76.3 / 0.76 |
| AttnSleep, Table V, Sleep-EDF-20 | single epoch, 20-fold (= LOSO) | AttnSleep 84.4 / 78.1 / 0.79 (input is a single epoch, not context) |
| XSleepNet, Phan et al., IEEE TPAMI 2022, Table 2 | SleepEDF-78, in-bed ± 30 min, Fpz-Cz EEG, 10-fold CV, sequence-to-sequence | XSleepNet2 84.0 / 77.9 / 0.778; SeqSleepNet 82.6 / 76.4 / 0.760; SleepEEGNet 80.0 / 73.6 / 0.730 |

## Human inter-scorer agreement

- Rosenberg & Van Hout, J Clin Sleep Med 2013;9(1):81–87: overall agreement 82.6 % (>2,500 scorers, 1,800 epochs); N1 63.0 %, N3 67.4 % (lowest stages).
- Danker-Hopfe et al., J Sleep Res 2009;18:74–84: AASM overall agreement 82.0 %, Cohen's κ = 0.76 (R&K 80.6 %, κ 0.68).

## Other

- SleepFM: Thapa et al., "A multimodal sleep foundation model for disease prediction", Nature Medicine 2026, doi 10.1038/s41591-025-04133-4; >585,000 h PSG, >65,000 participants, multimodal (EEG, ECG, EMG, respiratory). Staging numbers not checked in full text — do not quote them.
