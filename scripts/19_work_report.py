"""Step 19 - Turkish work report (results/report/calisma_raporu.html; printed to PDF with headless Edge/Chrome)."""
import json
import glob
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "report"
OUT.mkdir(parents=True, exist_ok=True)
FIG = "../figures"
QA = "../../data/sleepedf/qa"


def tbl(df, cls=""):
    return df.to_html(index=False, border=0, classes=f"t {cls}", float_format=lambda v: f"{v:.4f}")


def csv(p):
    return pd.read_csv(ROOT / p)


def fig(name, cap, base=FIG):
    import base64
    data = base64.b64encode((OUT / base / name).resolve().read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{data}"><figcaption>{cap}</figcaption></figure>'


git_log = subprocess.run(["git", "log", "--reverse", "--format=%h|%ad|%s", "--date=short"], cwd=ROOT,
                         capture_output=True, text=True).stdout.strip().splitlines()
git_tbl = pd.DataFrame([l.split("|", 2) for l in git_log], columns=["commit", "tarih", "açıklama"])

demo = csv("data/sleepedf/qa/demographics.csv")
counts = csv("results/dataset/class_counts.csv")
folds = csv("results/dataset/edf20_folds.csv") if (ROOT / "results/dataset/edf20_folds.csv").exists() else None
hp = csv("results/figures/tab04_hparam_search.csv")
t1 = csv("results/figures/tab01_conditions_edf78.csv")
t2 = csv("results/figures/tab02_subject_paired.csv")
t3 = csv("results/figures/tab03_edf20_cv.csv")
allruns = csv("results/main/edf78_all_runs.csv")
allruns["run"] = allruns.run.str.replace("runs/main/", "", regex=False)
cv = csv("results/main/edf20_cv_all_runs.csv")
cv["run"] = cv.run.str.replace("runs/main/", "", regex=False)
fr_a = csv("results/xai/subject_level_A/friedman.csv")
fr_b = csv("results/xai/subject_level_B/friedman.csv")
swap = csv("results/xai/swap_L11/asymmetry_per_seed.csv")
swap8 = csv("results/xai/swap_L8/asymmetry_per_seed.csv")
lp8 = csv("results/xai/learned_patterns_L8_d15.csv")
lp11 = csv("results/xai/learned_patterns_L11_d15.csv")
rob = csv("results/figures/tab05_robustness_paired.csv")
rob = rob[rob.metric.isin(["macro_f1", "kappa", "f1_N1"])]
hps = csv("results/figures/tab06_hparam_seeds.csv")
loso = csv("results/figures/tab07_edf20_loso_pooled.csv")
lora = csv("results/robustness/lora50/seeds/classification_summary.csv")
lora = lora[lora.metric.isin(["accuracy", "macro_f1", "kappa", "f1_N1", "f1_REM"])].pivot(index="group", columns="metric", values="mean").round(4).reset_index()
dens = []
for name, path in [("15 %", "results/xai/subject_level_A"), ("10 %", "results/xai/sensitivity/subject_level_A_d10"),
                   ("20 %", "results/xai/sensitivity/subject_level_A_d20")]:
    d = csv(path + "/friedman.csv")
    d = d[d.graph_mode == d.graph_mode.iloc[0]]
    dens.append(d.set_index(["layer", "metric"]).kendall_w.rename(f"W, {name}"))
dens = pd.concat(dens, axis=1).round(3).reset_index()

val = []
for f in sorted(glob.glob(str(ROOT / "runs/main/edf78_*_seed*/val_summary.json"))):
    s = json.load(open(f, encoding="utf-8"))
    val.append({"run": Path(f).parent.name, "best_epoch": s["best_epoch"], "val_macro_f1": s["val_macro_f1"],
                "val_kappa": s["val_kappa"], "minutes": s["minutes"]})
val = pd.DataFrame(val)

bio = []
for L in (8, 11):
    for f in sorted(glob.glob(str(ROOT / f"results/xai/biological_L{L}/*/biological_per_epoch.csv"))):
        d = pd.read_csv(f)
        bio.append({"layer": L, "run": Path(f).parent.name,
                    "median ρ PLV–cross-attention": d.rho_plv_vs_cross_attention.median(),
                    "median ρ spektral–attention": d.rho_spectral_vs_attention.median()})
bio = pd.DataFrame(bio)

H = []
w = H.append
w("""<!doctype html><html lang="tr"><head><meta charset="utf-8"><title>LaBraM SleepXAI - çalışma raporu</title>
<style>
@page { size: A4; margin: 16mm 15mm 16mm 15mm; }
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 10pt; line-height: 1.45; color: #111; }
h1 { font-size: 20pt; margin: 0 0 4pt; } h2 { font-size: 14pt; margin: 18pt 0 6pt; border-bottom: 1.5px solid #2a78d6;
padding-bottom: 2pt; page-break-after: avoid; } h3 { font-size: 11.5pt; margin: 12pt 0 4pt; page-break-after: avoid; }
.sub { color: #52514e; } code { font-family: Consolas, monospace; font-size: 8.8pt; background: #f2f1ee; padding: 0 2px; }
table.t { border-collapse: collapse; font-size: 7.6pt; margin: 6pt 0 10pt; page-break-inside: avoid; }
table.t th { background: #eef3fb; text-align: left; padding: 2pt 4pt; border-bottom: 1px solid #9dbbe3; }
table.t td { padding: 1.5pt 4pt; border-bottom: 0.5px solid #e4e3df; }
table.small { font-size: 6.8pt; }
figure { margin: 8pt 0 12pt; page-break-inside: avoid; text-align: center; }
figure img { max-width: 100%; max-height: 120mm; } figcaption { font-size: 8.5pt; color: #52514e; margin-top: 3pt; text-align: left; }
.box { background: #f6f8fc; border-left: 3px solid #2a78d6; padding: 6pt 9pt; margin: 8pt 0; page-break-inside: avoid; }
.warn { background: #fff8ec; border-left: 3px solid #eda100; padding: 6pt 9pt; margin: 8pt 0; page-break-inside: avoid; }
.pb { page-break-before: always; } li { margin: 1.5pt 0; } ul, ol { margin: 3pt 0 6pt; padding-left: 18pt; }
</style></head><body>""")

w(f"""<h1>LaBraM ile uyku evresi sınıflandırması ve attention-graf XAI</h1>
<p class="sub">Baştan sona yapılan işlerin teknik kaydı · proje klasörü <code>LaBraM_SleepXAI</code> ·
son commit <code>{git_tbl.commit.iloc[-1]}</code> ({git_tbl['tarih'].iloc[-1]})</p>
<div class="warn"><b>Bu belge nedir?</b> Kodun, verinin ve deneylerin ne yapıldığını, hangi kararın neden alındığını,
hangi hataların bulunup düzeltildiğini ve hangi sayıların hangi dosyadan geldiğini kaydeden bir <b>teknik iş
günlüğüdür</b>. Tez metni değildir; tez metnini öğrenci kendisi yazar. Buradaki sayıların hepsi depodaki sonuç
dosyalarından otomatik okunmuştur (dosya yolları her bölümde verilmiştir).</div>

<h2>İçindekiler</h2>
<ol>
<li>Başlangıç durumu ve birinci protokol (arşiv)</li>
<li>Proje kuralları ve yapı</li>
<li>Verinin indirilmesi</li>
<li>Verinin işlenmesi (dataset protokolü, adım 0–13)</li>
<li>Bölme (split), demografi ve kalite kontrol (QA)</li>
<li>Klasör temizliği</li>
<li>Tez planı — Aşama 0: dataset kontrolü</li>
<li>Aşama 1: yeni eğitim ve test betikleri, model ayrıntıları</li>
<li>Aşama 2: sağlamlık (sanity) testleri</li>
<li>Eski konfigürasyonla normalizasyon denemesi (bırakıldı)</li>
<li>Aşama 3: hiperparametre araması</li>
<li>Uçtan uca kod denetimi ve istatistik düzeltmeleri</li>
<li>Aşama 4: ana deneyler (Sleep-EDF-78, A/B/C/D × 5 seed)</li>
<li>Aşama 6: subject seviyesinde eşleştirilmiş testler</li>
<li>Aşama 5: Sleep-EDF-20 5-fold çapraz doğrulama</li>
<li>Aşama 7: açıklanabilirlik (XAI)</li>
<li>Aşama 8: şekiller ve tablolar</li>
<li>Sağlamlık (robustness) kontrolleri</li>
<li>Karşılaşılan tüm hatalar ve düzeltmeleri</li>
<li>Sınırlamalar ve açık sorular</li>
<li>Yeniden üretme komutları ve dosya haritası</li>
<li>Git geçmişi</li>
</ol>

<div class="box"><b>Kısa özet.</b> Sleep-EDF-78 (78 kişi, 153 gece, 195 469 epoch) baştan işlendi. LaBraM-Base
önceden eğitilmiş ağırlıklarıyla (219/223 tensör) tam fine-tuning (A) yapıldığında test setinde 5 seed üzerinden
doğruluk 0,808, macro-F1 0,746 ± 0,005, κ 0,737 elde edildi. Bu, sıfırdan eğitimden (B: 0,708), LoRA'dan (C: 0,723)
ve linear probe'dan (D: 0,506) daha iyidir; A–B farkı test setindeki 15 kişinin 15'inde aynı yöndedir
(Wilcoxon p_FDR = 0,0002) ve Sleep-EDF-20'de tekrarlanır (5-fold × 3 seed: +0,025, 20 kişinin 18'i,
p_FDR = 0,001; leave-one-subject-out: +0,041, 20/20, p_FDR = 8e-6). Sağlamlık kontrolleri sonucu değiştirmez
(LoRA 50 epoch ile de A önde; hiperparametre seçimi seed'e duyarsız). Attention grafları uyku evreleri arasında güçlü biçimde
farklıdır (Friedman p ≈ 1e-9), ancak 10 eğitilmemiş ağ ile yapılan kontrol, bu örüntülerin hiçbirinin yalnız eğitimle ortaya
çıkmadığını (her biri en az bir eğitilmemiş ağda da görülüyor) göstermektedir; N2/N3'teki ön–arka asimetri ise kanal değişim testinde elektroda bağlı çıkmıştır.</div>
""")

# 1
w("""<h2 class="pb">1. Başlangıç durumu ve birinci protokol (arşiv)</h2>
<p>Çalışma, öğrencinin mevcut kodu (<code>Kod/</code>, <code>labram_pipeline/</code>) ile başladı. Bu klasörlere hiç
dokunulmadı. İlk olarak kod temizlenip yeni bir depoda (<code>LaBraM_SleepXAI</code>, git) toplandı. Bu ilk sürüm
(birinci protokol: Sleep-EDF-20, yalnız 1. gece, 256 Hz, seed-42 bölmesi 16/2/4 kişi) git'te
<code>first-protocol-archive</code> etiketiyle saklanıyor: <code>git checkout first-protocol-archive -- &lt;yol&gt;</code>.</p>
<p>Birinci protokolde bulunan ve yeni protokolü şekillendiren bulgular:</p>
<ul>
<li><b>Önceden eğitilmiş LaBraM ağırlıkları eski kodda hiç yüklenmemişti.</b> Checkpoint'teki anahtarlar
<code>student.</code> önekiyle başlıyor; eski kod bunları strict olmayan yükleyiciye ham hâliyle veriyordu, hiçbir
anahtar eşleşmiyor ve hata da vermiyordu. Önek kaldırılınca 246 tensörün 218'i yüklendi (yeni protokolde 223'ün
219'u, bkz. Bölüm 8).</li>
<li><b>Veri sızıntısı:</b> eski Faz 7/8'de seed-7 modeli seed-42 test seti üzerinde değerlendirilmişti (farklı bölmeler,
yani modelin eğitimde gördüğü kişiler test edildi). Çözüm: her checkpoint'e eğitim kişileri yazılıyor ve
değerlendirme sırasında otomatik kontrol ediliyor (<code>labram_sleep/data/integrity.py</code>).</li>
<li>Tez metnindeki ±150 µV artefakt kuralı kodda yoktu. Yeni protokolde artefaktlar sayılıp raporlanıyor.</li>
<li>Önceden eğitilmiş model sıfırdan eğitimden iyiydi (κ 0,871'e karşı 0,856, p = 0,0005; eski protokol).</li>
<li>XAI'da öğrenilmiş ve mimariden gelen örüntüleri ayırmak için eğitilmemiş ağ kontrolü gerekli çıktı
(kümelenme örüntüleri mimariden geliyordu).</li>
<li>time_embed "fit" ile "stretch" arasında fark yoktu (256 Hz, 38 patch).</li>
</ul>
<p>Bu bulgular üzerine öğrenci yeni bir dataset tasarım belgesi (adım 0–13) ve ardından 0–8 aşamalı bir tez planı
verdi. Bundan sonraki her şey bu iki belgeye göre yapıldı.</p>
""")

# 2
w("""<h2>2. Proje kuralları ve yapı</h2>
<ul>
<li><b>Tüm dataset parametreleri tek dosyada:</b> <code>configs/sleepedf.yaml</code>. Build bu dosyanın bir kopyasını
ve build raporunu işlenmiş verinin yanına yazar.</li>
<li><b>Ham veri yalnız okunur</b> (<code>data/SleepEDF_Raw</code>); işlenmiş veri ayrı klasörde (<code>data/sleepedf</code>).
Build, çıktı klasörü boş değilse hata verir (üzerine yazmaz).</li>
<li><b>Git ile izlenebilirlik:</b> her build, checkpoint ve test sonucu <code>git_commit</code> ve <code>git_dirty</code>
bilgisini saklar. <code>git_dirty</code> yalnız kod yollarına bakar (<code>labram_sleep, scripts, configs, experiments,
tests, requirements.txt</code>); bir koşunun yazdığı sonuç dosyaları kodu "kirli" göstermez.</li>
<li><b>Test seti yalnız bir kez:</b> tüm tasarım kararları doğrulama setinde verildi. <code>03_evaluate_test.py</code>
bir koşu için <code>test/test_metrics.json</code> zaten varsa çalışmayı reddeder.</li>
<li><b>Her eğitim boş bir klasöre yazar</b>; <code>config.json</code> (tüm argümanlar, git commit, eğitim/doğrulama
kişileri), <code>checkpoint-best.pth</code>, <code>history.json</code>, <code>val_summary.json</code>.</li>
<li><b>Ortam:</b> conda <code>labram</code> (Python 3.11, torch 2.7.1, timm 0.4.12), xlrd 2.0.1, pyyaml 6.0.3. GPU: RTX 5060
Laptop. Bu GPU'da aynı anda iki eğitim çalıştırılmadı (bir kez denendiğinde CUDA hatası oluştu, bkz. Bölüm 18).</li>
<li><b>Testler:</b> <code>python -m pytest tests -q</code>, son durumda 49/49 geçiyor. Model testleri, kendi LaBraM
uygulamamızın resmî LaBraM koduyla (<code>vendor/labram_original</code>) aynı rastgele ağırlıklarda aynı çıktıyı
verdiğini kontrol ediyor.</li>
</ul>
""")

# 3
w("""<h2>3. Verinin indirilmesi</h2>
<ul>
<li>Betik: <code>scripts/00_download_sleepedf.py</code>. physionet.org yaklaşık 5 KB/s hızındaydı; bu yüzden PhysioNet'in
resmî AWS aynası kullanıldı ve her dosya PhysioNet'in yayımladığı <b>SHA-256</b> değerleriyle doğrulandı.</li>
<li>Sonuç: Sleep Cassette'in 306/306 dosyası (153 PSG + 153 hipnogram), yaklaşık 6,6 GB. Demografi dosyası
<code>SC-subjects.xls</code> da indirildi ve SHA-256 ile doğrulandı.</li>
</ul>
""")

# 4
w("""<h2>4. Verinin işlenmesi (dataset protokolü)</h2>
<p>Kod: <code>labram_sleep/data/sleepedf.py</code>, betik: <code>scripts/01_build_dataset.py</code>. Adımlar:</p>
<ol>
<li><b>Kişi ve gece listesi:</b> kişi 0–82, PhysioNet'in hiç atamadığı numaralar (39, 68, 69, 78, 79) hariç, gece 1 ve 2.
Beklenen 78 kişi / 153 gece (13'ün 2. gecesi, 36 ve 52'nin 1. gecesi PhysioNet'te yok; loglanıyor).</li>
<li><b>Dosya bulma:</b> PhysioNet dosyaları E0/F0/G0 sürüm harfleriyle geliyor (102/31/20 kayıt). İlk sürüm yalnız E0'ı
tanıyordu (102'den 52'si bulunuyordu); düzeltildi, hipnogramın aynı harfi taşıması kontrol ediliyor.</li>
<li><b>Kanallar:</b> <code>EEG Fpz-Cz</code>, <code>EEG Pz-Oz</code>; sıra ve 100 Hz örnekleme hızı her dosyada kontrol ediliyor.</li>
<li><b>Etiketler:</b> hipnogram <code>set_annotations</code> + <code>events_from_annotations</code> ile okunuyor, 30 s
parçalara bölünüyor. W→0, 1→1 (N1), 2→2 (N2), 3 ve 4→3 (N3, AASM), R→4 (REM). "M" (hareket, 128 epoch) ve "?"
(skorlanmamış, 1335 epoch) atılıyor. <code>epoch_index = onset / 30 s</code>.</li>
<li><b>Filtre:</b> 0,5–45 Hz band geçiren filtre, kaynak 100 Hz hızında. <b>Notch yok</b>: 50 Hz, 100 Hz verinin Nyquist
frekansı; 45 Hz alçak geçiren filtre onu zaten kaldırıyor (öğrencinin kararı).</li>
<li><b>Yeniden örnekleme:</b> 100 → 200 Hz (LaBraM'ın ön eğitim hızı; 200 örneklik patch = 1 s). Bir epoch = 2 kanal ×
30 patch × 200 örnek.</li>
<li><b>Wake kırpma:</b> ilk uyku epoch'undan 30 dk önce ile son uyku epoch'undan 30 dk sonra arasındaki Wake korunuyor
(literatürdeki standart kural; öğrenci "kalsın" dedi). Wake payı %68,8'den %33,7'ye düştü.</li>
<li><b>Artefaktlar:</b> "flat" (herhangi kanalda std &lt; 1 µV) ve "extreme" (|genlik| &gt; 500 µV) epoch'lar sayılıyor, atılmıyor.
Sonuç: ikisi de 0. Ek olarak her eşik için (100–500 µV) evre bazında oranlar raporlanıyor.</li>
<li><b>Gece istatistikleri</b> (ortalama/std) "night" normalizasyonu için saklanıyor.</li>
<li><b>Saklama:</b> her gece için <code>nights/sub_XX_nY_X.npy</code> (memmap: 9 GB veri 15,6 GB RAM'e sığmadığı için
gerekli) ve <code>sub_XX_nY.npz</code>; tüm epoch'lar için <code>metadata.csv</code> (kişi, gece, epoch_index, etiket,
artefakt bayrakları, yaş, cinsiyet).</li>
</ol>
<h3>Build raporu (<code>data/sleepedf/build_report.txt</code>)</h3>
<table class="t"><tr><th></th><th>Wake</th><th>N1</th><th>N2</th><th>N3</th><th>REM</th><th>Toplam</th></tr>
<tr><td>kırpmadan önce</td><td>285 433</td><td>21 522</td><td>69 132</td><td>13 039</td><td>25 835</td><td>414 961</td></tr>
<tr><td>kırpmadan sonra (son)</td><td>65 941</td><td>21 522</td><td>69 132</td><td>13 039</td><td>25 835</td><td>195 469</td></tr>
<tr><td>flat / extreme</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td></tr></table>
<ul>
<li>Literatürdeki Sleep-EDF-78 tablosu 195 479 epoch veriyor: fark yalnız Wake'te 10 epoch.</li>
<li>Sleep-EDF-20 (kişi 0–19, iki gece, 39 kayıt) toplam 42 307 epoch.</li>
<li><b>Etiket kontrolü:</b> kişi 0–19, 1. gece için evre sayıları eski pipeline ile birebir aynı (W 37 410, N1 1 240,
N2 9 200, N3 2 981, REM 3 756): <code>results/dataset/label_check_vs_first_pipeline.csv</code>.</li>
<li>Tepe genlik &gt; 150 µV olan epoch payı: Wake %9,7, N1 %1,3, N2 %0,7, N3 %2,4, REM %0,8.</li>
<li>Wake payı yaşlı kişilerde daha yüksek (%37,6; EDF-20'de %19,6): gece içi uyanıklık (WASO) ve akşam tek N1 epoch'ları.</li>
</ul>
""")

# 5
w(f"""<h2 class="pb">5. Bölme, demografi ve kalite kontrol</h2>
<ul>
<li><b><code>splits.json</code> bir kez yazılır.</b> <code>edf78</code>: kişi bazında 55/8/15 (oran 0,7/0,1/0,2), yaşa göre
tabakalı (yaşa göre sıralanmış 10'luk bloklardan seçim). Bir kişinin iki gecesi her zaman aynı settedir.</li>
<li><code>edf20_fold0..4</code>: Sleep-EDF-20 için kişi bazında 5-fold; her fold 14 eğitim / 2 doğrulama / 4 test kişisi.
Her kişi tam olarak bir test fold'unda (assert ile kontrol).</li>
<li>Bölme seed'i 0, hiç ayarlanmadı.</li>
</ul>
<h3>Demografi (<code>data/sleepedf/qa/demographics.csv</code>)</h3>
{tbl(demo)}
<h3>Sınıf dağılımı (<code>results/dataset/class_counts.csv</code>)</h3>
{tbl(counts, "small")}
{fig("fig00_class_distribution.png", "Şekil 0. Sleep-EDF-78 eğitim/doğrulama/test setlerinde evre oranları.")}
<h3>Fizyolojik kalite kontrolü (<code>data/sleepedf/qa/qa_report.txt</code>, yalnız eğitim kişileri)</h3>
<ul>
<li>[PASS] N3 en yüksek delta gücüne sahip (Fpz-Cz: N3 141,6; Wake 107,5; N2 44,5 µV²/Hz). Pz-Oz'da da aynı.</li>
<li>[PASS] Wake'in mutlak alfa gücü en yüksek (Pz-Oz).</li>
<li>[PASS] Wake spektrumunda alfa bandında yerel tepe var: 9,25 Hz.</li>
<li>İlk sürümde "göreli alfa en yüksek Wake'te" testi yanlış FAIL veriyordu (REM'in göreli alfası daha yüksek çıkıyor);
bu fizyolojik olarak yanlış bir beklentiydi, mutlak alfa ve yerel tepe testiyle değiştirildi.</li>
<li>Kişi başına epoch: en az 824, medyan 2 306, en çok 4 985.</li>
</ul>
{fig("psd_per_stage.png", "QA. Eğitim kişilerinde evre bazında ortalama güç spektrumu.", QA)}
{fig("hypnograms.png", "QA. Yaş aralığını kapsayan üç eğitim kişisinin hipnogramı.", QA)}
""")

# 6
w("""<h2>6. Klasör temizliği</h2>
<ul>
<li>Birinci protokolün kodu ve belgeleri git'ten çıkarıldı (arşiv etiketinde duruyor). "v2" adları kaldırıldı;
tek bir <code>SleepEDFDataset</code> sınıfı kaldı. Eski varsayılanlar (256 Hz, 38 patch) silindi; her şey veriden ve
checkpoint'ten okunuyor.</li>
<li>Silinemeyen (izin verilmeyen) eski koşular ve veri <code>../_LaBraM_SleepXAI_silinecek/</code> klasörüne taşındı.
Öğrenci bu klasörü elle silebilir.</li>
<li><code>.gitignore</code> hatası: <code>data/</code> kuralı <code>labram_sleep/data/</code> kod klasörünü de dışarıda
bırakıyordu. Kural <code>/data/</code> ve <code>/runs/</code> olarak düzeltildi, eksik kod commit'lendi, arşiv etiketi
yeniden atandı.</li>
<li>Aşama 3'ten sonra eski <code>02_train.py</code>, <code>03_evaluate.py</code>, <code>experiments/normalization.sh</code>
silindi; eski <code>norm_*</code> koşuları <code>_silinecek</code> klasörüne taşındı.</li>
</ul>

<h2>7. Aşama 0: dataset kontrolü</h2>
<p>Betik <code>scripts/01c_check_dataset.py</code> → <code>results/dataset/</code>.</p>
<ul>
<li>Bir girdinin şekli (2, 30, 200) = (kanal, patch, patch başına örnek).</li>
<li>µV/100 biriminde değerler (2000 rastgele eğitim epoch'u): 0,5/2,5/50/97,5/99,5 persentil = −0,583 / −0,305 / 0,000 /
0,304 / 0,588. Örneklerin %100'ü ±2 içinde; tepesi ±2'yi aşan epoch %0,2 (yalnız Wake'te %0,7).</li>
<li>6 deneyin hepsinde eğitim/doğrulama/test kişileri ayrık (assert). EDF-20'de her kişi tam olarak bir test fold'unda.</li>
</ul>
""")

# 8
w("""<h2 class="pb">8. Aşama 1: yeni eğitim ve test betikleri, model ayrıntıları</h2>
<h3>Model</h3>
<ul>
<li>LaBraM-Base: 12 transformer bloğu, 10 head. Girdi: 2 kanal × 30 patch (1 s) + CLS = <b>61 token</b>.</li>
<li><b><code>qkv_bias=False</code></b> ve <b>elektrot (uzamsal) gömmesi açık</b> (<code>use_abs_pos_emb=True</code>). Böylece
önceden eğitilmiş 223 tensörün <b>219'u</b> yükleniyor; yalnız <code>fc_norm</code> (2) ve sınıflandırma başlığı (2) eksik,
bunlar yeni öğreniliyor.</li>
<li><b>Elektrot listesi</b> resmî LaBraM deposundan alındı (<code>labram_sleep/models/electrodes.py</code>, 136 ad):
FPZ → slot 2, PZ → slot 64, CLS → 0; <code>input_chans = [0, 2, 64]</code>. Bilinmeyen ad hata verir.</li>
<li><code>input_chans</code> hem eğitimde hem değerlendirmede modele veriliyor. Verilmezse model artık <b>hata veriyor</b>
(sessiz geri dönüş kaldırıldı).</li>
<li><b>time_embed:</b> önceden eğitilmiş 16 zaman pozisyonu var, bizde 30 patch. İki seçenek: <i>interpolate</i> (16
pozisyon 30'a esnetilir) ve <i>copy</i> (16 pozisyon slot 0–15'e kopyalanır, 16–29 rastgele başlar ve öğrenilir).
Aşama 3'te interpolate seçildi.</li>
<li>Kanal ayrıştırması "Fpz-Cz" ve "Pz-Oz" bipolar türevlerdir; elektrot gömmesinde bunlar FPZ ve PZ ile temsil edildi.</li>
</ul>
<h3>Eğitim (<code>scripts/02_finetune.py</code>)</h3>
<ul>
<li>Optimizasyon: AdamW, weight decay 0,05, katman bazında öğrenme oranı azaltma (layer decay γ), 5 epoch ısınma, kosinüs
azalma (min lr 1e-6), batch 64, 30 epoch, drop_path 0,1, layer_scale_init 0,1, label smoothing 0,1, CrossEntropy.</li>
<li>Son ayar (Aşama 3): <b>lr 2e-4, γ 0,65, balance none, time_embed interpolate, normalizasyon µV/100</b>.</li>
<li><b>Checkpoint seçimi:</b> doğrulama macro-F1'i en yüksek epoch. Test seti eğitim betiğinde hiç açılmıyor.</li>
<li>Normalizasyon seçenekleri: <code>uv100</code> (µV/100, LaBraM'ın ön eğitim birimi), <code>night</code> (gece
istatistikleri ile z-score), <code>zscore</code> (her epoch kendi içinde).</li>
<li>Sınıf dengeleme seçenekleri: <code>none</code>, <code>oversample</code> (ters frekanslı örnekleyici),
<code>weighted_loss</code> (ters frekanslı sınıf ağırlıkları, ortalaması 1).</li>
<li>Koşullar: <b>A</b> önceden eğitilmiş + tam fine-tuning; <b>B</b> <code>--from_scratch</code> (tüm ağırlıklar rastgele);
<b>C</b> <code>--lora</code> (gövde dondurulur, qkv projeksiyonlarına r = 8, α = 16 LoRA + başlık eğitilir; LoRA kendi
yazdığımız modül, çünkü LaBraM'ın attention'ı <code>F.linear(x, self.qkv.weight)</code> çağırdığı için hazır
<code>peft</code> sarmalayıcısı devre dışı kalırdı); <b>D</b> <code>--linear_probe --weight_decay 0</code> (yalnız
<code>fc_norm</code> + başlık, LaBraM makalesindeki gibi).</li>
<li><code>auto_resume</code> yok: yarım kalan koşu silinip baştan başlatılır (yarım koşudan devam sonucu değiştirebilir).</li>
</ul>
<h3>Test (<code>scripts/03_evaluate_test.py</code>)</h3>
<ul><li>Test bir kez; sızıntı kontrolü (checkpoint'teki eğitim kişileri ∩ test kişileri = ∅); doğruluk, dengeli doğruluk,
macro/weighted F1, κ, sınıf bazında F1, karışıklık matrisi, ECE (10 bin), kişi bazında metrikler →
<code>&lt;run&gt;/test/</code>.</li></ul>

<h2>9. Aşama 2: sağlamlık testleri (<code>results/sanity/</code>)</h2>
<ul>
<li>[PASS] Önceden eğitilmiş yükleme: 219/223 tensör; eksikler <code>fc_norm.bias, fc_norm.weight, head.bias, head.weight</code>.</li>
<li>[PASS] Aşırı uyum testi: 64 epoch, 100 adım, lr 1e-4, düzenlileştirme yok → kayıp 1,645 → 0,031, doğruluk 1,000.
Model ve veri hattı öğrenebiliyor.</li>
<li>Çoğunluk sınıfı (N2) referansı: edf78 test doğruluk 0,354, macro-F1 0,105, κ 0. EDF-20 fold'larında doğruluk 0,38–0,46.</li>
</ul>

<h2>10. Eski konfigürasyonla normalizasyon denemesi (bırakıldı)</h2>
<p>Öğrencinin isteğiyle eski eğitim betiğiyle (qkv bias'lı, elektrot gömmesiz, farklı seçim metriği) normalizasyon
koşuları başlatıldı. Seed 7 doğrulama sonuçları: zscore macro-F1 0,660 / κ 0,613; night 0,682 / 0,639. Kalan koşular
yarıda kaldı ve yeniden başlatılmadı: eski konfigürasyon yeni modele aktarılamaz ve aynı soru Aşama 3'ün 4. adımında
yeni modelle doğru biçimde yanıtlandı. Bu koşular <code>_silinecek</code> klasöründe.</p>
""")

# 11
w(f"""<h2 class="pb">11. Aşama 3: hiperparametre araması (yalnız doğrulama)</h2>
<p><code>experiments/hparam_search.sh</code>, Sleep-EDF-78, seed 0, A koşulu. Açgözlü (greedy) arama: her adımda en iyi
doğrulama macro-F1'i korunur ve sonraki adıma taşınır.</p>
<ol><li>lr ∈ {{5e-4, 2e-4}} × γ ∈ {{0,65; 0,75; 0,9}} (balance none, interpolate, µV/100)</li>
<li>balance ∈ {{oversample, weighted_loss}} (none ile karşılaştırma)</li>
<li>time_embed copy (interpolate ile karşılaştırma)</li>
<li>normalizasyon ∈ {{night, zscore}} (µV/100 ile karşılaştırma)</li></ol>
{tbl(hp, "small")}
{fig("fig06_hparam_search.png", "Şekil 6. Hiperparametre araması, doğrulama macro-F1 (seed 0). Koyu çubuk seçilen ayar.")}
<ul>
<li>1. adımdaki farklar çok küçük (≤ 0,012); tek seed ile bu gürültü düzeyinde. Tezde "lr ve γ'nın etkisi küçük" demek
"2e-4 en iyi" demekten daha doğru olur. Bu, 3 seed ile doğrulandı: en iyi üç ayarın ortalamaları 0,728–0,729 (Bölüm 18).</li>
<li>Sınıf dengeleme ~3 puan düşürdü ve N1-F1'i de artırmadı. µV/100, z-score'lardan ~3,5 puan iyi (LaBraM bu birimle
önceden eğitildi).</li>
<li>Eğitim kodu koşular arasında değişmedi (commit 1b57f1f → b029920 arasında <code>labram_sleep</code> ve
<code>02_finetune.py</code> aynı), yani tüm koşular karşılaştırılabilir. İlk koşu 203 dk, diğerleri ~111 dk sürdü.</li>
<li>En iyi epoch 4–13 arasında; sonrasında eğitim doğruluğu artarken doğrulama macro-F1 düşüyor (aşırı uyum). Checkpoint
en iyi epoch'tan seçildiği için sonuç doğru; protokol tutarlılığı için Aşama 4'te de 30 epoch korundu.</li>
<li>Arama sırasında bilgisayar iki kez kapandı (Windows oturumu kapandı, 0xC000026B); yarım kalan koşular silinip
baştan başlatıldı, bitmiş koşular atlandı.</li>
</ul>
""")

# 12
w("""<h2>12. Uçtan uca kod denetimi ve istatistik düzeltmeleri</h2>
<p>Aşama 3 çalışırken Aşama 4–7 betikleri hazırlandı ve 3 kişilik mini bir veri setiyle 1 epoch'luk uçtan uca denendi
(A/B/C/D eğitimi, <code>03_evaluate_test</code>, 04–14 betikleri). Bulunan ve düzeltilen hatalar:</p>
<ul>
<li>09/10/12 betikleri eski betiklerin dosya yerlerini okuyordu; 09 sonucu bulamayınca sessizce boş tablo veriyordu →
hepsi <code>run/test/</code> okuyor, bulamazsa hata veriyor.</li>
<li>14: "trained_models" sütunu sabit "6/6" yazıyordu → koşu sayısından hesaplanıyor.</li>
<li>15 <code>--pick</code>: arama yeniden başlatıldığında <code>runs/hp_lr*</code> sonraki adımların koşularını da
yakalayıp yanlış "kazanan" seçebiliyordu → yalnız bir adımın koşuları karşılaştırılıyor (test eklendi).</li>
<li>15 <code>--pick</code>: lr değeri "0.0005" olarak okunuyor, koşu adları "5e-4" kullanıyordu → adlar en iyi koşunun
adından türetiliyor.</li>
<li>13: başlıkta tanımsız <code>ds</code> değişkeni → düzeltildi; <code>--electrodes</code> ve <code>input_chans</code> kontrolü eklendi.</li>
<li>Sonradan (commit ab6bc27): 13'ün kontrol grafları CLS'siz (yalnız patch token) kuruluyor, ama 14'e giden A tutarlılık
tablosu CLS'li graflardan geliyordu; çoğu yönün kontrol karşılığı yoktu ("n/a"). <code>xai_experiments.sh</code> artık
A için <code>--drop_cls</code> graflarını ayrıca çıkarıyor; 14 eksik yönlerde uyarıyor. Sonuçlar yeniden üretildi.</li>
</ul>
<h3>Planın istatistik kısmına önerilen düzeltmeler (öğrenciye bildirildi)</h3>
<ul>
<li><b>5 seed üzerinde Wilcoxon p &lt; 0,05 veremez:</b> n = 5 ile iki yönlü işaretli sıra testinin en küçük p değeri
0,0625. Bu yüzden karşılaştırma <b>kişi seviyesinde</b> yapıldı: her test kişisinin skoru 5 seed üzerinden ortalanır,
kişiler eşleştirilmiş birimdir (<code>scripts/16_subject_paired_test.py</code>: Wilcoxon + bootstrap %95 GA, metrikler
üzerinde BH-FDR).</li>
<li><b>Swap testi:</b> veri ve <code>input_chans</code> birlikte değiştirilirse sonuç matematiksel olarak aynıdır (yalnız
kod kontrolü olur). "Model elektrodu tanıyor mu" testi = <b>yalnız veriyi</b> değiştirip yeniden eğitmek.</li>
<li><b>XAI evre karşılaştırması:</b> epoch'ları bağımsız saymak sözde-tekrardır (pseudo-replication). Kişi × evre
ortalamaları üzerinde Friedman + Wilcoxon post hoc (tekrarlı ölçüm) kullanıldı (<code>scripts/17_subject_level_xai_stats.py</code>).</li>
</ul>
<p>Ek yeni dosyalar: <code>16_subject_paired_test.py</code>, <code>17_subject_level_xai_stats.py</code>,
<code>experiments/main_experiments.sh</code> (Aşama 4–6), <code>experiments/xai_experiments.sh</code> (Aşama 7),
<code>experiments/queue_after_hparam.sh</code> (arama bitince 4–7'yi otomatik başlatan kuyruk).</p>
""")

# 13
w(f"""<h2 class="pb">13. Aşama 4: ana deneyler (Sleep-EDF-78 test)</h2>
<p>Kuyruk 31.10 06:31'de başladı, 02.11 03:18'de kesintisiz bitti. Her koşu: eğitim (A/B ~108 dk, C ~88 dk, D ~52 dk),
ardından test bir kez. Seed'ler dış döngüde (önce tüm koşulların seed 0'ı).</p>
{tbl(t1, "small")}
{fig("fig01_conditions_edf78.png", "Şekil 1. Test seti: doğruluk, macro-F1, κ. Çubuk = 5 seed ortalaması, bıyık = SD, noktalar = seed'ler.")}
{fig("fig02_per_class_f1.png", "Şekil 2. Evre bazında test F1 (ortalama ± SD, 5 seed).")}
{fig("fig03_confusion_matrices.png", "Şekil 3. Satıra göre normalize karışıklık matrisleri (5 seed ortalaması).")}
<ul>
<li>Sıralama A &gt; C &gt; B ≫ D. Seed'ler arası SD 0,01'in altında.</li>
<li>N1 en zor evre (A'da F1 0,42; N1'in %27'si N2, %15'i Wake, %17'si REM olarak tahmin ediliyor). N3'ün %22'si N2'ye kayıyor.</li>
<li>D (linear probe) N1 ve REM'i neredeyse hiç ayıramıyor (REM'in %74'ü N2): LaBraM'ın dondurulmuş temsilleri bu görev için
yetersiz, fine-tuning gerekli.</li>
<li>Kalibrasyon (ECE): A 0,043, B 0,042, C 0,055, D 0,135.</li>
</ul>
{fig("fig07_learning_curves.png", "Şekil 7. Öğrenme eğrileri (5 seed; bant = seed aralığı). A ve B'de doğrulama erken tepe yapıp düşüyor; C (LoRA) 30. epoch'a kadar yükseliyor.")}
<div class="warn">C'nin en iyi epoch'u 23–27 arasında, yani 30 epoch sınırına yakın. Bu yüzden 50 epoch'luk ek kontrol yapıldı
(Bölüm 18): C 0,723 → 0,730'a çıkıyor, A − C farkı 0,022 → 0,015'e iniyor ama anlamlı kalıyor.</div>
<h3>Koşu bazında doğrulama özeti</h3>
{tbl(val, "small")}
<h3>Koşu bazında test sonuçları (<code>results/main/edf78_all_runs.csv</code>)</h3>
{tbl(allruns, "small")}
""")

# 14
w(f"""<h2 class="pb">14. Aşama 6: kişi seviyesinde eşleştirilmiş testler</h2>
<p>Her test kişisinin metrikleri her koşulun 5 seed'i üzerinden ortalandı; kişiler eşleştirilmiş birim. İki yönlü Wilcoxon
işaretli sıra testi, bootstrap %95 güven aralığı, metrikler üzerinde Benjamini–Hochberg FDR.</p>
{fig("fig04_subject_paired.png", "Şekil 4. Kişi bazında macro-F1. Mavi çizgi = A o kişide daha iyi, gri = değil.")}
{tbl(t2, "small")}
<ul>
<li><b>A − B</b> (edf78, n = 15): macro-F1 +0,042 [0,031; 0,056], 15/15 kişi, p_FDR 0,0002. En büyük kazanç N1 (+0,076) ve REM (+0,078).</li>
<li><b>A − C</b>: +0,022 [0,012; 0,032], 13/15, p_FDR 0,002; fark N1 ve REM'de, N2/N3'te yok.</li>
<li><b>A − D</b>: +0,238, 15/15.</li>
<li>Kişi seviyesindeki macro-F1 değerleri epoch havuzundan hesaplanandan düşüktür (kişi içinde bazı evreler çok az örneğe sahip).</li>
</ul>

<h2>15. Aşama 5: Sleep-EDF-20 5-fold çapraz doğrulama</h2>
<p>A ve B, her fold'da seed 0, 1, 2 (önce yalnız seed 0 vardı; seed 1–2 sağlamlık kontrolünde eklendi); aynı
hiperparametreler. Her kişi tam olarak bir test fold'unda. Tablo: seed'ler fold içinde ortalandı, sonra fold'lar üzerinden ortalama ± SD.</p>
{tbl(t3, "small")}
{fig("fig05_edf20_folds.png", "Şekil 5. Fold bazında macro-F1 ve κ, A ve B (çubuk = 3 seed ortalaması, nokta = tek seed).")}
{tbl(cv, "small")}
<p>Kişi seviyesinde A − B (n = 20, her kişi 3 seed ortalaması): macro-F1 +0,025 [0,014; 0,037], 18/20, p_FDR 0,001;
κ +0,027, 16/20; N1-F1 +0,049. (Yalnız seed 0 ile: +0,026, 17/20.) Sonuç Sleep-EDF-20 protokolünde de tekrarlanıyor.
Not: Sleep-EDF-20'nin 20 kişisi Sleep-EDF-78'in ilk 20 kişisidir; bağımsız bir veri seti değil, aynı kaynaktan farklı bir
değerlendirme protokolüdür.</p>
""")

# 16
def fr(df):
    d = df[["layer", "metric", "n_subjects", "friedman_chi2", "kendall_w", "friedman_p_fdr"]].copy()
    return d


w(f"""<h2 class="pb">16. Aşama 7: açıklanabilirlik (XAI)</h2>
<h3>Yöntem</h3>
<ul>
<li>Katmanlar <b>önceden sabitlendi: 8 ve 11</b> (sonuçlara bakarak seçilmedi).</li>
<li>Her test epoch'u için (39 417 epoch, tümü) seçilen katmanın attention matrisi A [10 head × 61 × 61]; head ortalaması;
simetrikleştirme <b>W = ½(A + Aᵀ)</b>; her epoch'ta en güçlü <b>%15</b> kenar tutulur.</li>
<li>Metrikler: ortalama güç (strength), global verimlilik, kümelenme katsayısı, bölgesel bağlantılar (frontal içi, oksipital
içi, F→O, O→F) ve asimetri indeksi AI = (F→O − O→F)/(F→O + O→F). (Modülerlik ve small-world σ hız için <code>--fast</code> ile atlandı;
kontrollerde modülerlik hesaplandı.)</li>
<li>A ve B'nin 5'er seed'i; kişi × evre ortalamaları; <b>Friedman</b> (evre etkisi) + Wilcoxon post hoc, BH-FDR.</li>
</ul>
<h3>Evreler arası farklar (kişi seviyesinde)</h3>
{fig("fig08_xai_stages_L8.png", "Şekil 8a. Katman 8: evre bazında graf metrikleri. Üst sıra A, alt sıra B (B'nin değerleri çok farklı ölçekte olduğu için ayrı).")}
{fig("fig08_xai_stages_L11.png", "Şekil 8b. Katman 11.")}
<p><b>A (önceden eğitilmiş)</b>, Friedman:</p>{tbl(fr(fr_a), "small")}
<p><b>B (sıfırdan)</b>, Friedman:</p>{tbl(fr(fr_b), "small")}
<ul>
<li>Her iki modelde de attention grafları evreler arasında çok güçlü biçimde farklı (A katman 8: güç, verimlilik,
kümelenme için W 0,81–0,84, p ≈ 1e-8).</li>
<li>Katman 11'de A'da en güçlü etki asimetri indeksinde (W 0,88): N2 ve N3'te belirgin negatif (O→F baskın).</li>
<li>A ve B farklı örüntüler üretiyor: B'nin katman 8 attention'ı neredeyse düzgün (güç ~0,27, verimlilik ~0,02); ön eğitim
attention yapısını belirgin biçimde değiştiriyor.</li>
</ul>
<h3>Kontroller: öğrenilmiş mi, mimariden mi?</h3>
<p>Aynı graflar şu kaynaklardan da kuruldu: 10 eğitilmemiş (rastgele) ağ (önce 3 idi; sağlamlık için 10'a çıkarıldı), önceden eğitilmiş ama fine-tuning yapılmamış LaBraM,
ve sinyalden doğrudan kurulan graf (spektral benzerlik). Hepsi patch token'ları üzerinde (CLS yok), yoğunluk %15.</p>
{fig("fig10_controls_eta2.png", "Şekil 10. Her graf kaynağında evre etkisinin büyüklüğü (η²). Noktalar = tek tek ağlar.")}
<p>5/5 fine-tuned modelin aynı yönde olduğu örüntülerin sınıflandırması (<code>results/xai/learned_patterns_L*_d15.csv</code>):
<b>architectural</b> = 10/10 eğitilmemiş ağda da var; <b>learned</b> = hiçbir eğitilmemiş ağda yok; <b>mixed</b> = arada.</p>
<p>Katman 8:</p>{tbl(lp8, "small")}
<p>Katman 11:</p>{tbl(lp11, "small")}
<div class="warn">Tezde "model şunu öğrendi" denebilecek örüntüler yalnız "learned" olanlardır. 3 eğitilmemiş ağ ile katman 8'de
global verimlilik için 5 "learned" yön vardı; <b>10 eğitilmemiş ağ ile bunların hepsi "mixed" oldu</b> (her biri 10 ağdan
1–9'unda da görülüyor). Yani hiçbir evre örüntüsü yalnız eğitimden kaynaklanmıyor; daha çok ağ ile yapılan kontrol, önceki
"learned" bulgusunun az sayıda kontrol ağından kaynaklandığını gösterdi. Bir örüntünün eğitilmemiş ağlarda ne sıklıkta
görüldüğü (1/10 ile 9/10 arası) yine de bir derece bilgisi verir. "Architectural" örüntüler eğitilmemiş ağda da çıktığı
için uyku fizyolojisi hakkında bilgi taşıdığı söylenemez. Ayrıca önceden eğitilmiş ama fine-tuning yapılmamış model katman 11'de ortalama güç
için fine-tuned modelden daha yüksek η² veriyor (0,34'e karşı 0,13).</div>
<h3>Elektrot testi (kanal değişimi)</h3>
<p>A, aynı ayarlarla, yalnız veri kanalları yer değiştirilerek (Pz-Oz verisi Fpz slotunda) 3 seed için yeniden eğitildi
(<code>edf78_Aswap_seed0..2</code>). Asimetrinin işareti değişirse asimetri token pozisyonuna değil elektroda bağlıdır.</p>
{fig("fig09_channel_swap.png", "Şekil 9. Asimetri indeksi, normal ve kanalları değiştirilmiş A (noktalar = seed'ler).")}
<p>Katman 11:</p>{tbl(swap, "small")}
<p>Katman 8:</p>{tbl(swap8, "small")}
<ul><li>Katman 11'de N2 ve N3'te 3/3 seed'de işaret değişiyor: bu asimetri elektroda bağlı. Wake/N1/REM'de tutarlı değişim yok.</li>
<li>Katman 8'de işaret değişimi görülmüyor (asimetri pozisyona ya da mimariye bağlı olabilir).</li></ul>
<h3>Attention ile sinyal bağlantısı</h3>
<p>Her A modelinde, evre başına 200 test epoch'u: attention ile PLV (faz kilitlenmesi) ve spektral benzerlik arasında epoch
başına Spearman ρ.</p>
{fig("fig11_biological.png", "Şekil 11. Epoch başına Spearman ρ (medyan, IQR; 5 seed birleştirildi).")}
{tbl(bio, "small")}
<p>İlişki çoğu durumda istatistiksel olarak sıfırdan farklı ama <b>çok zayıf</b> (medyan ρ ~0,01–0,2). Attention'ın sinyal
düzeyindeki bağlantının doğrudan bir ölçüsü olduğu söylenemez.</p>
""")

# 17
w("""<h2 class="pb">17. Aşama 8: şekiller ve tablolar</h2>
<p><code>scripts/18_thesis_figures.py</code> yalnız bitmiş sonuç dosyalarını okur, <code>results/figures/</code>'a yazar
(her şekil PNG 300 dpi + PDF, her tablo CSV + LaTeX). Koşul renkleri her şekilde aynı (A mavi, B turuncu, C yeşil, D sarı).</p>
<table class="t"><tr><th>Dosya</th><th>İçerik</th></tr>
<tr><td>fig00_class_distribution</td><td>Evre oranları (train/val/test)</td></tr>
<tr><td>fig01_conditions_edf78</td><td>A/B/C/D doğruluk, macro-F1, κ</td></tr>
<tr><td>fig02_per_class_f1</td><td>Evre bazında F1</td></tr>
<tr><td>fig03_confusion_matrices</td><td>Karışıklık matrisleri</td></tr>
<tr><td>fig04_subject_paired</td><td>Kişi bazında eşleştirilmiş karşılaştırma</td></tr>
<tr><td>fig05_edf20_folds</td><td>EDF-20 fold sonuçları</td></tr>
<tr><td>fig06_hparam_search</td><td>Hiperparametre araması</td></tr>
<tr><td>fig07_learning_curves</td><td>Öğrenme eğrileri</td></tr>
<tr><td>fig08_xai_stages_L8 / L11</td><td>Evre bazında graf metrikleri</td></tr>
<tr><td>fig09_channel_swap</td><td>Kanal değişimi testi</td></tr>
<tr><td>fig10_controls_eta2</td><td>Kontrol graflarında η²</td></tr>
<tr><td>fig11_biological</td><td>Attention–sinyal ilişkisi</td></tr>
<tr><td>fig12_robustness</td><td>LoRA 30/50 epoch, hiperparametre seed'leri</td></tr>
<tr><td>tab01–tab07 (.csv/.tex)</td><td>Koşullar, eşleştirilmiş testler, EDF-20, hiperparametre, sağlamlık, hp seed'leri, LOSO pooled</td></tr></table>
""")

# 18 robustness
w(f"""<h2 class="pb">18. Sağlamlık (robustness) kontrolleri</h2>
<p>İlk sınırlamaları yanıtlamak için 02.11–05.11 arasında yapıldı (<code>experiments/robustness.sh</code>,
<code>experiments/robustness_experiments.sh</code>). Ayarlar ana deneylerle aynı; test her koşuda bir kez.</p>
{fig("fig12_robustness.png", "Şekil 12. Sol: LoRA 30 ve 50 epoch, A ile birlikte (EDF-78 test, nokta = seed). Sağ: Aşama 3'ün en iyi üç ayarı, seed 0–2 (yalnız doğrulama).")}
<h3>1. LoRA 50 epoch (5 seed)</h3>
{tbl(lora, "small")}
<ul><li>50 epoch C'yi az iyileştiriyor (+0,006 macro-F1, 13/15 kişi, p_FDR 0,007); en iyi epoch'lar 32–40.</li>
<li>A − C50: +0,015 [0,007; 0,024], 13/15, p_FDR 0,009. A'nın üstünlüğü eğitim süresinden kaynaklanmıyor.</li></ul>
<h3>2. Sleep-EDF-20: 5-fold × 3 seed ve leave-one-subject-out (LOSO)</h3>
<p>5-fold sonuçları Bölüm 15'te. LOSO: 20 fold, her fold'da bir test kişisi, kalan 19 kişiden eğitim ve doğrulama
(<code>splits_extra.json</code>, <code>scripts/01d_make_loso_splits.py</code>), seed 0, A ve B (40 koşu, ~39 dk).
Literatürde Sleep-EDF-20 sonuçları çoğunlukla LOSO ve tüm test epoch'ları birleştirilerek (pooled) raporlanır:</p>
{tbl(loso, "small")}
<ul><li>Pooled: A macro-F1 0,755, κ 0,761, doğruluk 0,826; B 0,715 / 0,717 / 0,795.</li>
<li>Kişi seviyesinde A − B: +0,041 [0,032; 0,051], <b>20/20</b> kişi, p_FDR 8e-6; N1 +0,092, REM +0,067.</li>
<li>LOSO'da eğitim için daha çok kişi kaldığından değerler 5-fold'dan biraz yüksek.</li></ul>
<h3>3. Hiperparametre seçiminin seed duyarlılığı</h3>
{tbl(hps, "small")}
<p>Üç ayarın 3 seed ortalaması 0,7282–0,7294; aralarındaki fark (~0,001) seed'ler arasındaki oynamadan (~0,008) çok küçük.
Seçilen ayar (lr 2e-4, γ 0,65) şans eseri bir kazanç değil; seçim sonuçları değiştirmiyor.</p>
<h3>4. XAI: 10 eğitilmemiş ağ ve graf yoğunluğu</h3>
<p>Kontrol analizi 10 eğitilmemiş ağ ile tekrarlandı (Bölüm 16; "learned" örüntü kalmadı). Kişi seviyesindeki Friedman
testi %10 ve %20 yoğunlukta da tekrarlandı (Kendall W):</p>
{tbl(dens, "small")}
<p>Evre etkileri yoğunluktan neredeyse bağımsız (bölgesel metrikler ve katman 8 değişmiyor; katman 11 güç/verimlilik/kümelenme
W 0,28–0,41 arasında). Sonuçlar %15 seçimine bağlı değil.</p>
<h3>Tüm sağlamlık testleri (kişi seviyesinde)</h3>
{tbl(rob, "small")}
""")

# 19
w("""<h2>19. Karşılaşılan tüm hatalar ve düzeltmeleri</h2>
<table class="t"><tr><th>Sorun</th><th>Neden</th><th>Çözüm</th></tr>
<tr><td>Eski kodda önceden eğitilmiş ağırlık yüklenmiyordu</td><td><code>student.</code> öneki, strict olmayan yükleme</td><td>Önek kaldırılıyor, yüklenen/eksik tensörler raporlanıyor</td></tr>
<tr><td>Eski kodda veri sızıntısı</td><td>Farklı bölmelerin checkpoint'i farklı test setinde</td><td>Checkpoint'e eğitim kişileri + otomatik kontrol</td></tr>
<tr><td>physionet.org çok yavaş (~5 KB/s)</td><td>Sunucu</td><td>AWS aynası + SHA-256</td></tr>
<tr><td>153 gecenin yalnız 52'si bulunuyordu</td><td>Yalnız E0 dosya sürümü tanınıyordu</td><td>E/F/G sürümleri, hipnogramla aynı harf</td></tr>
<tr><td>QA "göreli alfa" yanlış FAIL</td><td>REM'in göreli alfası yüksek; beklenti yanlıştı</td><td>Mutlak alfa + yerel tepe testi</td></tr>
<tr><td><code>labram_sleep/data/</code> git'te değildi</td><td><code>.gitignore</code> <code>data/</code> kuralı</td><td><code>/data/</code>, <code>/runs/</code></td></tr>
<tr><td>LoRA testi yanlış başarısız</td><td>Sabit <code>lora_B</code> q/k LayerNorm tarafından siliniyor</td><td>Test rastgele B kullanıyor</td></tr>
<tr><td><code>git_dirty</code> hep True</td><td>Sonuç dosyaları da sayılıyordu</td><td>Yalnız kod yolları</td></tr>
<tr><td>Hiperparametre "kazanan" adı uyuşmuyor</td><td>"0.0005" ile "5e-4"</td><td>Ad en iyi koşunun adından</td></tr>
<tr><td><code>--pick</code> yanlış adımı karşılaştırabilirdi</td><td>Glob sonraki adımları da yakalıyordu</td><td>Tek adım filtresi + test</td></tr>
<tr><td>Eski uv100 koşusu CUDA hatasıyla çöktü</td><td>Aynı anda GPU'da sanity testi çalıştırıldı</td><td>GPU'da asla eşzamanlı iş yok</td></tr>
<tr><td>Bilgisayar iki kez kapandı (0xC000026B)</td><td>Windows oturumu kapandı</td><td>Yarım koşular taşındı, baştan; uyanık tutma izni; laptop prizde ve kapağı açık</td></tr>
<tr><td>09/10/12 eski dosya yerleri, 09 sessiz boş tablo</td><td>Eski betik düzeni</td><td><code>run/test/</code>, yoksa hata</td></tr>
<tr><td>14 "6/6" sabit</td><td>Kodlanmış sayı</td><td>Koşu sayısından</td></tr>
<tr><td>13 tanımsız <code>ds</code></td><td>Yazım hatası</td><td>Düzeltildi</td></tr>
<tr><td>14'te çoğu yön "n/a"</td><td>Kontroller CLS'siz, A tutarlılığı CLS'li graflardan</td><td>A için <code>--drop_cls</code> grafları (ab6bc27)</td></tr>
<tr><td>hp_seeds koşu adları bozuk</td><td>Windows Python satır sonundaki \r klasör adına girdi</td><td><code>tr -d</code> ile temizlendi (fc06852), koşular yeniden</td></tr>
<tr><td>Aşama 4'ün ikinci kez başlatılması</td><td>Kuyruk zaten başlatmıştı</td><td>Betik yarım koşuyu görüp hiçbir şey yapmadan durdu (koruma çalıştı)</td></tr>
</table>

<h2>20. Sınırlamalar ve açık sorular</h2>
<ul>
<li>Aşama 3 seed 0 ile yapıldı; en iyi üç ayar 3 seed ile doğrulandı (Bölüm 18), diğer adımlar (balance, time_embed,
normalizasyon) tek seed.</li>
<li>LOSO tek seed (fold başına bir koşu); 5-fold 3 seed.</li>
<li>Sleep-EDF-20, Sleep-EDF-78'in alt kümesidir; bağımsız bir dış veri seti (ör. SHHS, MASS) ile test yapılmadı.</li>
<li>Wake ±30 dk kuralı literatürle karşılaştırma için seçildi; Wake oranı farklı tanımlarla değişir.</li>
<li>XAI: attention bir açıklama değil, bir model iç durumudur; 10 eğitilmemiş ağ ile hiçbir evre örüntüsü "learned"
çıkmadı. Attention–sinyal ilişkisi zayıf.</li>
<li>Fpz-Cz ve Pz-Oz bipolar türevler, elektrot gömmesinde tek elektrot (FPZ, PZ) olarak temsil edildi; bu bir yaklaştırma.</li>
<li><b>Öğrenciye açık sorular:</b> (1) time_embed "copy" tanımı yukarıdaki gibi mi kastedilmişti? (2) İstatistik düzeltmeleri
(kişi seviyesinde test) danışmanla paylaşılacak mı?</li>
</ul>

<h2>21. Yeniden üretme komutları ve dosya haritası</h2>
<pre><code>conda activate labram
pip install -r requirements.txt
python scripts/00_download_sleepedf.py          # ham veri + SHA-256
python scripts/01_build_dataset.py              # data/sleepedf + splits.json + QA
python -m pytest tests -q                       # 49 test
python scripts/01c_check_dataset.py             # Aşama 0
python scripts/02b_sanity_checks.py             # Aşama 2
bash experiments/hparam_search.sh               # Aşama 3
bash experiments/main_experiments.sh            # Aşama 4-6
bash experiments/xai_experiments.sh             # Aşama 7
bash experiments/robustness.sh                  # LoRA 50 ep, EDF-20 3 seed, hp seed'leri
SKIP_XAI=1 bash experiments/robustness_experiments.sh   # EDF-20 LOSO
python scripts/18_thesis_figures.py             # Aşama 8</code></pre>
<table class="t"><tr><th>Yol</th><th>İçerik</th></tr>
<tr><td>configs/sleepedf.yaml</td><td>Dataset protokolünün tüm parametreleri</td></tr>
<tr><td>data/sleepedf/</td><td>İşlenmiş veri, metadata.csv, splits.json, build raporu, qa/</td></tr>
<tr><td>runs/hp_*</td><td>Aşama 3 koşuları</td></tr>
<tr><td>runs/main/edf78_{A,B,C,D}_seed{0..4}</td><td>Aşama 4 koşuları (+ test/, xai/, xai_patch/, stats/)</td></tr>
<tr><td>runs/main/edf20_fold{0..4}_{A,B}_seed{0..2}</td><td>Aşama 5</td></tr>
<tr><td>runs/lora50, runs/hp_seeds, runs/loso</td><td>Sağlamlık kontrolleri</td></tr>
<tr><td>results/robustness, results/main/edf20_loso_*</td><td>Sağlamlık sonuçları</td></tr>
<tr><td>runs/main/edf78_Aswap_seed{0..2}</td><td>Kanal değişimi koşuları</td></tr>
<tr><td>results/dataset, results/sanity</td><td>Aşama 0 ve 2</td></tr>
<tr><td>results/hparam_search</td><td>Aşama 3 tablosu</td></tr>
<tr><td>results/main</td><td>Aşama 4–6 tabloları ve testleri</td></tr>
<tr><td>results/xai</td><td>Aşama 7 (subject_level_A/B, controls_L*/d10|d15|d20, swap_L*, biological_L*, learned_patterns_L*_d*, sensitivity/)</td></tr>
<tr><td>results/figures</td><td>Aşama 8 şekilleri ve tabloları</td></tr>
<tr><td>PROGRESS.md</td><td>İş günlüğü (Azerbaycan Türkçesi)</td></tr></table>
""")

w(f"""<h2 class="pb">22. Git geçmişi</h2>{tbl(git_tbl, "small")}</body></html>""")

(OUT / "calisma_raporu.html").write_text("\n".join(H), encoding="utf-8")
print("ok")
