# SOTA müqayisəsi — orijinal məqalələrdən yoxlanmış rəqəmlər

Hamısı **Sleep-EDF-20** (Sleep Cassette, 20 subyekt, hər iki gecə, Fpz-Cz), Wake yuxudan əvvəl/sonra **±30 dəq**,
subyekt-üzrə **20-fold CV**. Rəqəmlər məqalələrin öz cədvəllərindən oxunub (20.10.2026).

| Model | Giriş | Acc (%) | κ | Makro-F1 | F1: W / N1 / N2 / N3 / REM | Mənbə |
|---|---|---|---|---|---|---|
| DeepSleepNet (Supratak et al., 2017) | Fpz-Cz, ardıcıllıq | 82.0 | 0.76 | 76.9 | 84.7 / 46.6 / 85.9 / 84.8 / 82.4 | arXiv 1703.04046, Table IV |
| AttnSleep (Eldele et al., 2021) | Fpz-Cz, tək epoch + temporal context | 84.4 | 0.79 | 78.1 | 89.7 / 42.6 / 88.8 / 90.2 / 79.0 | IEEE TNSRE 2021, DOI 10.1109/TNSRE.2021.3076234 |
| IITNet | Fpz-Cz | 83.9 | 0.780 | 77.6 | — | XSleepNet məqaləsi, Sleep-EDF-20 cədvəli |
| SeqSleepNet (ARNN+RNN) | Fpz-Cz, ardıcıllıq | 85.2 | 0.798 | 78.4 | — | XSleepNet məqaləsi (EEG) |
| XSleepNet2 (Phan et al., 2021) | Fpz-Cz, ardıcıllıq | 86.3 | 0.813 | 80.6 | — | arXiv 2007.05492, Sleep-EDF-20 (±30 min) |
| **Bu iş — LaBraM** | Fpz-Cz + Pz-Oz, tək epoch | yekun test-dən sonra | | | | `results/` |

## Dataset sayları (ədəbiyyatla eyni protokol)
Yekun build (`data/sleepedf/build_report.txt`), Wake ±30 dəq:
- Sleep-EDF-78: W 65 941, N1 21 522, N2 69 132, N3 13 039, REM 25 835 = 195 469.
  Dərc olunmuş cədvəl (MSA-CNN, arXiv 2501.02949): 195 479 — N1–REM eyni, yalnız W-də 10 epoch fərq.
- Sleep-EDF-20: W 8 284, N1 2 804, N2 17 799, N3 5 703, REM 7 717 = 42 307
  (AttnSleep Cədvəl I paylanması: W 19.6 %, N1 6.6 %, N2 42.1 %, N3 13.5 %, REM 18.2 %).

## Müqayisəni məhdudlaşdıran fərqlər (tezisdə qeyd edilməli)
- Sleep-EDF-20: biz 5-fold CV (hər fold-da 4 test subyekti), ədəbiyyat 20-fold CV istifadə edir.
- Tək epoch giriş: DeepSleepNet, SeqSleepNet, XSleepNet qonşu epoch-ları görür — N1 üçün ən vacib məlumat.
- İki kanal (Fpz-Cz + Pz-Oz) və 100 → 200 Hz resampling (LaBraM-ın pretraining tezliyi).

## Mənbələr
- DeepSleepNet: https://ar5iv.labs.arxiv.org/html/1703.04046
- XSleepNet (SeqSleepNet, IITNet sətirləri də bu cədvəldədir): https://ar5iv.labs.arxiv.org/html/2007.05492
- AttnSleep: https://personal.ntu.edu.sg/ctguan/Publications/2021_Emad_IEEE_TNSRE.pdf
- MSA-CNN (Sleep-EDF-78 sayları): https://arxiv.org/pdf/2501.02949
