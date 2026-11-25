# LaBraM ilə yuxu mərhələlərinin təsnifatı və attention-qraf əsaslı izahlılıq (XAI)

Magistr dissertasiyasının kodu. İki kanallı EEG (Sleep-EDF Expanded, Sleep Cassette, Fpz-Cz + Pz-Oz) üzərində
LaBraM transformer modeli 5 yuxu mərhələsinə (Wake, N1, N2, N3, REM) təsnif edir; sonra modelin self-attention
matrisləri **funksional bağlantı qrafı** kimi şərh edilir və qraf-nəzəri metriklərin mərhələlər arasında
statistik fərqləri araşdırılır.

```
30 s EEG epoch (200 Hz) ─► 2 kanal × 30 patch (1 s) ─► LaBraM (12 blok, 10 head) ─► mərhələ
                                                         │
                                  attention [10, 61, 61] ┘
                                         │  head ortalaması, W = (A + Aᵀ)/2, ən güclü 15% kənar
                                         ▼
        qraf metrikləri (güc, effektivlik, klasterləşmə, modularlıq, small-world, şəbəkə entropiyası)
                                         ▼
                ANOVA / Kruskal-Wallis / Welch + FDR · hub, temporal, regional analiz
```

## Protokol (bütün parametrlər: `configs/sleepedf.yaml`)
- **Data:** Sleep-EDF-78 — 78 subyekt, hər iki gecə (153 qeyd); Sleep-EDF-20 = subyekt 0–19 (39 qeyd).
- **Emal:** 0.5–45 Hz band-pass 100 Hz-də (notch yoxdur: 50 Hz Nyquist tezliyidir) → 200 Hz;
  W/1/2/3/4/R → W/N1/N2/N3/N3/REM, M və ? atılır; Wake yuxudan 30 dəq əvvəl/sonra saxlanır;
  flat və >500 µV epoch-lar sayılır (atılmır — yekun build-də hər ikisi 0).
- **Bölgü (`splits.json`, bir dəfə yazılır):** `edf78` — subyekt üzrə 55/8/15, yaşa görə stratifikasiya;
  `edf20_fold0..4` — subyekt üzrə 5-fold (hər fold 14/2/4). Bir subyektin iki gecəsi həmişə eyni setdədir.
- **Qayda:** dizayn qərarları yalnız validasiyada (`--skip_test`), test sonda bir dəfə.
- **İzlənəbilirlik:** hər build və checkpoint git commit-ini saxlayır (`git_commit`, `git_dirty`).

## Qovluq strukturu

```
LaBraM_SleepXAI/
├── configs/sleepedf.yaml      # dataset protokolunun bütün parametrləri
├── labram_sleep/              # Python paketi
│   ├── constants.py           # mərhələlər, patch ölçüsü, token düzülüşü
│   ├── data/                  # sleepedf.py (emal, split), qa.py (keyfiyyət yoxlaması), dataset.py, sampler, integrity
│   ├── models/                # LaBraM (labram.py), hiyerarxik başlıq, LoRA, checkpoint yükləmə
│   ├── training/              # təlim dövrü, loss-lar, layer-decay optimizer, metriklər, ECE
│   ├── xai/                   # attention → qraf, qraf metrikləri, regional analiz, siqnal referansları
│   └── analysis/              # statistik testlər
├── scripts/
│   ├── 00_download_sleepedf.py     # PhysioNet (AWS güzgüsü) + SHA-256 yoxlaması
│   ├── 01_build_dataset.py         # emal + splits.json + QA (fizioloji yoxlamalar)
│   ├── 01c_check_dataset.py        # mərhələ 0: forma, vahid, subyekt ayrılığı, sinif cədvəlləri
│   ├── 01d_make_loso_splits.py     # edf20 leave-one-subject-out bölmələri (splits_extra.json)
│   ├── 02_finetune.py              # fine-tuning: A pretrained / B --from_scratch / C --lora / D --linear_probe
│   ├── 02b_sanity_checks.py        # mərhələ 2: yükləmə, overfit testi, çoxluq baseline
│   ├── 03_evaluate_test.py         # test bir dəfə → <run>/test/ (metriklər, subyekt üzrə, ECE, sızma yoxlaması)
│   ├── 04_extract_connectomics.py  # hər epoch üçün attention qrafı + metriklər
│   ├── 05_graph_statistics.py      # mərhələlər arası statistik testlər
│   ├── 06_network_figures.py       # hub, temporal trayektoriya, thresholding, regional cədvəl
│   ├── 07_regional_asymmetry.py    # kanal swap / regional asimmetriya
│   ├── 08_biological_validation.py # siqnal səviyyəsində müqayisə (PLV, spektral oxşarlıq)
│   ├── 09_compare_runs.py          # bir neçə run-un nəticə cədvəli
│   ├── 10_aggregate_seeds.py       # seed-lər üzrə orta ± SD, cüt fərqlər, XAI η²
│   ├── 11_seed_consistency.py      # qatlar üzrə η², istiqamət sabitliyi
│   ├── 12_per_stage_report.py      # hər mərhələ üzrə precision/recall/F1/κ + qraf metrikləri
│   ├── 13_control_graphs.py        # nəzarət: öyrədilməmiş şəbəkə, pretrained-no-FT, siqnal qrafı
│   ├── 14_learned_patterns.py      # seed-sabit və öyrənilmiş qraf nümunələri
│   ├── 15_hparam_table.py          # mərhələ 3: validasiya run-larının cədvəli / addım qalibi
│   ├── 16_subject_paired_test.py   # mərhələ 6: subyekt səviyyəsində cütlənmiş Wilcoxon + bootstrap CI
│   ├── 17_subject_level_xai_stats.py # mərhələ 7: subyekt × mərhələ ortalamaları, Friedman + Wilcoxon
│   ├── 18_thesis_figures.py        # mərhələ 8: fiqurlar və cədvəllər (results/figures)
│   ├── 19_work_report.py           # iş hesabatı (results/report/calisma_raporu.html)
│   ├── 20_pooled_cv_metrics.py     # CV / LOSO: bütün test epoch-ları birləşdirilmiş metriklər
│   ├── 22_eta2_trained_vs_untrained.py # η²: 5 fine-tune olunmuş model vs 10 öyrədilməmiş şəbəkə (Mann–Whitney, FDR)
│   └── 24_dataset_facts.py         # tezis 2.1–2.2-dəki təsviri rəqəmlər (yaş, EDF başlığı, filtr, patch və s.)
├── experiments/hparam_search.sh    # mərhələ 3: hiperparametr seçimi (yalnız validasiya)
├── experiments/main_experiments.sh # mərhələ 4–6: A/B/C/D × 5 seed (edf78), A/B × 5 fold (edf20), test, statistika
├── experiments/xai_experiments.sh  # mərhələ 7: attention qrafları, nəzarətlər (10 öyrədilməmiş şəbəkə), swap, PLV
├── experiments/robustness.sh       # sağlamlıq: LoRA 50 epoch, edf20 seed 0–2, hiperparametr seed-ləri
├── experiments/robustness_experiments.sh # sağlamlıq: edf20 LOSO (A/B × 20 fold); SKIP_XAI=1
├── experiments/xai_full_metrics.sh # A modelləri üçün modulyarlıq Q və small-world σ (yavaş) + subyekt statistikası
├── checkpoints/labram-base.pth     # rəsmi LaBraM-Base pretrained çəkiləri
├── data/                           # SleepEDF_Raw (yalnız oxunur) + sleepedf (emal olunmuş) — git-də deyil
├── runs/                           # təlim run-ları — git-də deyil
├── results/dataset/                # etiket yoxlaması (köhnə pipeline ilə eynilik)
├── docs/SOTA_MUQAYISE.md           # ədəbiyyat rəqəmləri (orijinal məqalələrdən)
├── tests/                          # python -m pytest tests -q
└── vendor/labram_original/         # rəsmi LaBraM kodu (lisenziya + istinad)
```

Bu repozitoriya yekun protokolun kodunu və nəticə cədvəllərini/şəkillərini saxlayır. Data (`data/`),
run-lar (`runs/`) və LaBraM checkpoint-i (`checkpoints/`, bax `checkpoints/README.md`) yüklənməyib.
Nəzarət qraflarının hər epoch üçün CSV-ləri (`results/xai/controls_*/*/control_graphs_layer*.csv`,
hər biri ~91 MB) da yüklənməyib; onlar `scripts/13_control_graphs.py` ilə yenidən yaradılır.
Birinci protokol (256 Hz, Sleep-EDF-20 gecə 1) bu repozitoriyaya daxil deyil.

## Quraşdırma və işə salma

```bash
conda activate labram          # Python 3.11, torch 2.7.1, timm 0.4.12
pip install -r requirements.txt
python scripts/00_download_sleepedf.py                     # ~6.6 GB, SHA-256 yoxlanır
python scripts/01_build_dataset.py                         # data/sleepedf + splits.json + qa/
python -m pytest tests -q
python scripts/01c_check_dataset.py && python scripts/02b_sanity_checks.py   # mərhələ 0 və 2
bash experiments/hparam_search.sh                          # mərhələ 3 (yalnız validasiya)
bash experiments/main_experiments.sh                       # mərhələ 4–6 (test hər run üçün bir dəfə)
bash experiments/xai_experiments.sh                        # mərhələ 7
bash experiments/robustness.sh                             # sağlamlıq yoxlamaları
SKIP_XAI=1 bash experiments/robustness_experiments.sh      # edf20 LOSO
bash experiments/xai_full_metrics.sh                       # Q və σ (xai_experiments.sh-dən sonra)
python scripts/22_eta2_trained_vs_untrained.py --controls results/xai/controls_L8/d15 results/xai/controls_L11/d15 \
  --output results/xai/eta2_trained_vs_untrained.csv
python scripts/24_dataset_facts.py                         # tezis 2.1–2.2 təsviri rəqəmləri
python scripts/18_thesis_figures.py && python scripts/19_work_report.py   # mərhələ 8
```
Tək run: `python scripts/02_finetune.py --data_path data/sleepedf --split_key edf78 --seed 0 --output_dir runs/x`,
sonra `python scripts/03_evaluate_test.py --checkpoint runs/x/checkpoint-best.pth --data_path data/sleepedf`.
`timm` 0.4.x versiyasında qalmalıdır. Skriptlər layihənin kök qovluğundan işə salınır.
