"""Render the Task 10 final results note from checked research CSV outputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "artifacts/results/final_research"
ADV = ROOT / "artifacts/results/advanced"


def number(value: object, digits: int = 3) -> str:
    if pd.isna(value):
        return "—"
    return f"{float(value):.{digits}f}"


def table(frame: pd.DataFrame, columns: list[tuple[str, str]], digits: int = 3) -> str:
    headers = [label for _, label in columns]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for _, row in frame.iterrows():
        cells = []
        for key, _ in columns:
            value = row[key]
            if isinstance(value, (int, float)) and not pd.isna(value):
                value = number(value, digits)
            else:
                value = str(value)
            cells.append(value.replace("|", "\\|"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build() -> Path:
    d = pd.read_csv(FINAL / "D1-D14-complete-metrics.csv")
    folds = pd.read_csv(FINAL / "D1-D14-fold-metrics.csv")
    d15 = pd.read_csv(FINAL / "D15-sensor-coverage.csv")
    bootstrap = pd.read_csv(FINAL / "paired-patient-bootstrap.csv")
    selection = pd.read_csv(FINAL / "validation-only-foldwise-model-selection.csv")
    mrmr = pd.read_csv(FINAL / "mrmr-selected-counts-by-fold.csv")
    frequency = pd.read_csv(FINAL / "mrmr-feature-frequency.csv").head(10)
    events = pd.read_csv(ADV / "D14_event_level/event_metrics.csv")

    main_cols = [
        ("model", "Model / varyant"), ("accuracy", "Acc"), ("precision", "Prec"),
        ("recall_sensitivity", "Sens"), ("specificity", "Spec"), ("f1", "F1"),
        ("roc_auc", "ROC-AUC"), ("average_precision", "AP"),
        ("balanced_accuracy", "Bal. Acc"),
    ]
    variant_table = table(d.sort_values("model", kind="stable"), main_cols)
    d15_cols = [
        ("configuration", "D15 kümesi"), ("channel_count", "Kanal"),
        ("valid_window_count", "Geçerli pencere"), ("no_fog_windows", "No-FoG"),
        ("fog_windows", "FoG"), ("patients_with_windows", "Hasta"),
        ("patients_with_positive_windows", "Pozitif hasta"),
        ("evaluable_events_at_50_percent", "Değerlendirilebilir olay"),
        ("events_below_50_percent", "<%50 olay"),
        ("mean_event_coverage_fraction", "Ort. olay desteği"),
        ("no_fog_recording_time_coverage_fraction", "No-FoG süre desteği"),
    ]
    sensor_table = table(d15, d15_cols)
    event_cols = [
        ("model", "Model"), ("evaluable_fog_events", "Değerlendirilebilir FoG"),
        ("matched_events", "Eşleşen"), ("missed_events", "Kaçırılan"),
        ("false_positive_events", "Yanlış olay"), ("event_precision", "Olay P"),
        ("event_recall", "Olay R"), ("event_f1", "Olay F1"),
        ("false_positive_events_per_no_fog_hour", "FP / no-FoG saat"),
    ]
    event_table = table(events, event_cols)
    bootstrap_table = table(bootstrap, [
        ("comparison", "Karşılaştırma"), ("metric", "Metrik"),
        ("mean_delta", "Ortalama fark"), ("ci_2_5", "%95 alt"),
        ("ci_97_5", "%95 üst"), ("replicates", "Tekrar"),
    ])
    selection_table = table(selection, [
        ("fold", "Dış kat"), ("selected_by_validation", "Validation ile seçilen aile"),
        ("selected_validation_f1", "Validation F1"), ("selected_test_f1", "Seçilen test F1"),
        ("selected_test_average_precision", "Seçilen test AP"),
        ("selected_test_sensitivity", "Seçilen test sensitivity"),
    ])
    family_top = d.sort_values("f1", ascending=False).head(10)
    top_table = table(family_top, [
        ("model", "Model"), ("f1", "F1"), ("average_precision", "AP"),
        ("recall_sensitivity", "Sens"), ("specificity", "Spec"),
        ("f1_fold_mean", "Fold F1 ort."), ("f1_fold_std", "Fold F1 std."),
    ])
    mrmr_counts = table(mrmr, [("fold", "Fold"), ("selected_k", "Seçilen k")], digits=0)
    frequency_cols = [("feature", "Özellik"), ("selection_frequency", "5 fold içindeki seçim"), ("mean_rank", "Ort. sıra")]
    frequency_table = table(frequency, frequency_cols, digits=1)

    content = f"""# FoG-Detection — Final Results

**Kapsam:** Görev 10 P0 kanıt paketi. Bu dosya mevcut D1–D14 OOF sonuçlarını, D15 sensör kapsama analizini ve hasta eşleştirilmiş bootstrap analizini özetler. Yeni sensör modeli veya füzyon modeli eğitildiği iddia edilmez.

## Kısa sonuç

- D1–D14 tablosundaki 66 varyantın her biri aynı 8.988 pencere ve beş dış kat üzerinde karşılaştırıldı; bütün havuzlanmış metrikler ve kat kayıtları ek CSV dosyalarındadır.
- En yüksek pencere F1 değeri sabit 0,50 eşikli D11 RF+XGBoost+CNN ensemble için **0,655**; AP **0,699**, sensitivity **0,684**, specificity **0,901**. D11 üçlü ensemble'ın ayrıca F1-optimize varyantı F1 **0,641**, AP **0,699**, sensitivity **0,772** verdi.
- D14 olay ölçümünde, 101 ham olayın 78’i protokole göre değerlendirilebildi. D5 RF-threshold 67/78 olayı yakaladı; 177 yanlış olay üretti ve olay F1’i **0,416** oldu.
- D15’te S1 all-24 konfigürasyonundaki 23 düşük kapsamlı olayın tümünde, izin verilen kısa boşluk interpolasyonundan sonra bile 24 kanalın tamamı geçerli olan tek bir örnek yoktu. Kısa filtre segmenti ve pencere-grid kenarı bu 23 olay için neden değildi; gözlenen sebep eksik sensör satırlarıydı.
- D15 sağ ayak bileği IMU ve gyro kümelerinde 101/101 ham olay en az %50 destek buldu. Bu, **veri desteği** bulgusudur; sensör performansı veya klinik eşdeğerlik sonucu değildir.
- D16, D17 ve D18 bu çalışma bütçesinde eğitilmedi/çalıştırılmadı. Füzyon grafiği yalnız yöntem şemasıdır.

## Veri ve değerlendirme protokolü

Kaynak FoG-STAR veri setidir (DOI: [10.5281/zenodo.17838806](https://doi.org/10.5281/zenodo.17838806)); kaynak/kapsam notu `docs/dataset-source.md` içindedir. Ham dosya değiştirilmedi. Kilitli D1–D14 karşılaştırmasında 10.599 ham-grid aday pencereden 8.988 pencere tutuldu: 7.219 No-FoG ve 1.769 FoG; 22 hasta ve pozitif penceresi olan 15 hasta. Örnekleme 60 Hz, pencere 120 örnek, kaydırma 30 örnek, filtre Butterworth 0,5–20 Hz’dir. Beş dış kat hasta bazlıdır.

D15 aynı temel filtre, pencere boyutu, kaydırma, etiket eşiği ve kısa boşluk doldurma kuralını korudu. Kimlik eşlemesi kayıt anahtarı ile başlangıç ve bitiş timestamp’lerinden yapıldı. S1’in 8.988 baseline kimliği/etiketi/endpoint’i birebir doğrulandı; yeni ham-grid başlangıçlarına deterministik yeni kimlikler verildi. Sensör kümelerinin geçerli ek pencere kümeleri farklıdır; bunların metrikleri doğrudan eşdeğer değildir. D15 yalnız kapsam ölçtü, model eğitmedi.

## D1–D14: bütün 66 varyant

Aşağıdaki değerler havuzlanmış OOF tahminlerinden hesaplandı. Accuracy, precision, sensitivity, specificity, F1, ROC-AUC, AP ve balanced accuracy bu tablodadır. Kat F1 ortalama/std, eğitim süresi, model boyutu, sensör kanalı ve özellik/parametre sayısının tamamı `D1-D14-complete-metrics.csv` dosyasında; beş katın ham metrik kayıtları `D1-D14-fold-metrics.csv` içindedir. Kat std örnek standart sapmasıdır.

{variant_table}

### Sonuçların yorumu

- **D1–D3 baseline:** RF all-features F1 0,523 / AP 0,624 / sensitivity 0,405; RF+mRMR F1 0,550 / AP 0,597 / sensitivity 0,471; 1D-CNN F1 0,620 / AP 0,597 / sensitivity 0,754. CNN daha duyarlı, RF daha özgüldü.
- **D4 threshold seçimi:** Validation eşiği tüm modellere yarar sağlamadı. D1 ve D2 F1 sırasıyla +0,057 ve +0,038 arttı, sensitivity artarken specificity düştü. D3 CNN F1 −0,008 değişti. Bütün fixed-vs-optimized farkları `D1-D14-optimization-deltas.csv` içindedir.
- **D5 RF optimizasyonu:** Sabit eşikte D5 RF F1 0,625 ve AP 0,645 ile D1 RF’den F1’de +0,101 yüksekti. D5’in validation ile optimize edilen eşiği sensitivity’yi +0,223 artırdı, specificity’yi −0,171 ve F1’i −0,045 değiştirdi. Bu eşik, yüksek duyarlılık tercihine karşı alarm/precision maliyeti getirdi.
- **D6 mRMR:** Seçilen özellik sayısı fold’larda {', '.join(str(int(v)) for v in mrmr.selected_k)} idi. Özellik sıralamaları yalnız eğitim fold’larında öğrenildi. En sık seçilen özellikler aşağıdadır; tam sıralama ve frekans CSV’leri pakette.

{mrmr_counts}

{frequency_table}

- **D7 CNN optimizasyonu:** F1-optimize varyant F1 0,632; fixed-0,50 varyant 0,587 oldu. D7 optimized için beş kat F1 ortalaması 0,562 ± 0,106; pooled AP 0,603.
- **D8 Multi-Scale CNN:** Fixed-threshold F1 0,628; baseline D3 CNN’den +0,008 yüksek, AP 0,638’e karşı 0,597. D7 optimized F1 0,632 ile biraz yüksek kaldı; D8 optimized eşik F1’i 0,572’ye indirdi. Multi-scale kazanımı küçük ve eşik seçimine duyarlı.
- **D9 focal loss:** Gamma 1/2 focal varyantları weighted BCE’nin F1 0,620 ve AP 0,597 değerlerini geçmedi. Gamma 1 fixed F1 0,550; gamma 2 fixed F1 0,517 oldu. Bu koşudaki focal-loss ayarları katkı sağlamadı.
- **D10 XGBoost:** All-feature fixed F1 0,628 ve ROC-AUC 0,886; D5 RF fixed F1 0,625 ve ROC-AUC 0,859. XGBoost’un AP’si 0,617, RF’ninki 0,645; performans üstünlüğü tek metrikte değildi. XGBoost’un validation eşiği F1’i 0,588’e indirdi. mRMR XGBoost F1’i 0,602 fixed oldu.
- **D11 ensemble:** Sabit eşikli üçlü RF+XGBoost+CNN ensemble pooled F1 0,655 ve AP 0,699 ile tablodaki en yüksek F1/AP değerlerini verdi; sensitivity 0,684’tü. Eşik optimize varyant sensitivity’yi 0,772’ye çıkardı, specificity ve F1’i düşürdü. Model bileşenlerinin ayrı eğitim/artefakt maliyeti CSV’de bulunur; ensemble’a ait tek checkpoint/boyut veya bağımsız toplam maliyet ölçülmedi.
- **D12 sensor ablation:** Aynı ortak 8.988 pencerede CNN all-accelerometer (12 kanal) fixed F1 0,624; all-24 CNN F1 0,620; all-gyroscope CNN F1 0,600; both-ankle CNN F1 0,568 oldu. D12 konfigürasyon adları D15 S1–S8 tanımlarıyla karıştırılmamalı.
- **D13 temporal post-processing:** CNN post-process sonrası window F1 0,630 ve sensitivity 0,844 oldu; D3 optimized’a göre F1 +0,018 ve sensitivity +0,075. Olay seviyesinde yanlış alarm sayısı 175’ten 137’ye indi; event recall ise 0,731’den 0,692’ye düştü. RF post-processing window F1’e yalnız +0,003 katkı verdi.
- **D14 event analysis:** Olay eşleşmesi sabit kaydedilmiş protokol ile yapıldı; yalnız en az %50 işlenmiş zaman desteği olan FoG olayları değerlendirildi. Tabloda olay precision/recall/F1 ve no-FoG-saat başına yanlış olay sayısı yer alır. Bu protokol birden çok pencere alarmını olay düzeyinde eşleştirdiği için pencere F1’inden farklı bir ölçektir.

### Validation-only fold-wise model selection

Sekiz önceden listelenen model ailesi içinde seçim her dış fold’un validation F1 değeriyle yapıldı; seçilen modelin dış test fold’u yalnız raporlama için kullanıldı. “Testteki en iyi” aile alanı yalnız bağlam karşılaştırmasıdır ve seçim kuralında kullanılmadı. Sayısal fold kayıtları `validation-only-foldwise-model-selection.csv` içindedir.

{selection_table}

### En yüksek havuzlanmış pencere F1 değerleri

{top_table}

## D14 olay düzeyi sonuçları

101 ham FoG olayı vardı; 78’i ≥%50 işlenmiş zaman desteğiyle değerlendirilebilir, 23’ü dışarıda kaldı. Matching kuralı, GT overlap ≥0,5’tir; düşük kapsamlı olaylarla çakışan tahminler protokole göre puan dışıdır. No-FoG değerlendirilebilir süre 1,040 saat.

{event_table}

## D15 sensör-spesifik kapsama

Ortak ham-grid aday sayısı 10.599’dur. Her satırın sınıf sayısı kendi filtrelenmiş, geçerli pencere kümesinin sınıf dağılımıdır. Tüm konfigürasyonlar aynı ilk 8.988 baseline kimliklerini tuttu; ek pencere sayısı ve sınıf oranları bu ortak kümeden farklıdır.

{sensor_table}

S1’de 23/101 olay <%50 kapsama nedeniyle değerlendirme dışı kaldı. Bu 23 olay boyunca 11.382 ham örnek satırında en az bir sensör kanalı eksikti; 23 olayın hiçbirinde tüm 24 kanalın birlikte geçerli olduğu satır yoktu. Eksik konum örüntüsü: yalnız sırt 11 olay, sol ayak bileği+sırt 6, el bileği 5 (ikisi altı el-bileği kanalının tamamı; üçü yalnız `wrist_gyro_x`), sırt+el bileği 1. Bu düşük kapsamlı olaylarda izin verilen kısa boşluk interpolasyonu sonrasında kısa filtre segmenti 0, grid kenarı/alignment kaybı 0 örnek satırıydı. Aggregate kanıt `D15-low-coverage-channel-patterns.json` ve `D15-low-coverage-event-causes.csv` içindedir.

S1’den sağ ayak bileği IMU S4’e geçince geçerli pencere sayısı 8.988’den 10.223’e (+1.235), değerlendirilebilir olay sayısı 78’den 101’e (+23) çıktı. Sağ ayak bileği gyro S6 da 101 olayı destekledi. Sol ayak bileği S3 95 olayı destekledi. Bu fark, kayıt kapsaması farkıdır; D16 model skorları olmadığı için “en başarılı model sensörü” sonucu çıkarılamaz.

## Eşleştirilmiş hasta bootstrap

Hasta (22 kişi) birimiyle, 1.000 tekrar, seed 42 ve percentile %95 aralık kullanıldı. Pencereler bağımsız örnek kabul edilmedi. Analiz sabit OOF tahminlerine koşulludur ve çoklu test katları daha önce incelendiği için keşifseldir.

{bootstrap_table}

F1 ve sensitivity aralıkları iki karşılaştırmada da sıfırı içerir; bu sonuçlar kesin üstünlük kanıtı değildir. AP farkı bootstrap aralıklarında pozitif olsa da aynı keşifsel sınırlama geçerlidir. Protokol `bootstrap-protocol.json` içinde kayıtlıdır.

## D16–D18 durumu

Bu çalışma oturumunda D16 bağımsız sol/sağ ayak bileği, sırt ve el bileği CNN’leri eğitilmedi; D17 validation-ağırlıklı late fusion çalıştırılmadı; D18 kontrollü inference-time sensör kaybı simülasyonu yapılmadı. Bu nedenle bu görevler için F1, kapsama, olay recall/precision veya sensör kaybı dayanıklılık sonucu yoktur. `adaptive-fusion-protocol-schematic.png` bir yöntem şemasıdır, ölçülen sonuç değildir. D15 kapsama sonuçları bu boşluğu doldurmaz.

## Grafikler

Paket içindeki grafikler 300 DPI PNG olarak, gerçek D1–D15 sayısal çıktılarına dayanır. Adaptive fusion şekli yöntem şemasıdır ve üzerinde D16–D18’in çalıştırılmadığı belirtilir. Sensör-loss robustness grafiği üretilmedi; ilgili senaryolar çalıştırılmadı.

## Sınırlılıklar

- Tek veri kaynağı ve 22 katılımcı vardır; hasta sayısı genellenebilirlik için sınırlıdır.
- D1–D14 varyantları ve test katları daha önce incelendiğinden performans/CI sonuçları keşifseldir; bağımsız doğrulama seti değildir.
- Ön işleme `sosfiltfilt` ile iki yönlü/çevrimdışı filtre kullanır; gerçek zamanlı nedensel çıkarım performansı göstermez.
- Timestamp’in 60 Hz örnek aralığına göre yorumlanması veri üstündeki örüntüye dayanır; kaynak formatındaki birim beyanı ile karıştırılmamalıdır.
- D15’te konfigürasyona göre geçerli pencere/etiket kümeleri değişir. Ek pencerelerde model eğitimi ve eşlenmiş performans kıyası yapılmadı.
- D14 “yanlış olay/saat” sayısı kayıt protokolüne ve 1,040 saat değerlendirilebilir no-FoG desteğine bağlı offline metriktir; gerçek zamanlı alarm yükü olarak yorumlanamaz.
- D16–D18 ve sensör kaybı dayanıklılığı tamamlanmadı.

## Testler, koruma kontrolleri ve Git

- Test komutu: `PYTHONPATH=src:. .venv/bin/pytest -q`; kesin test sayısı ve checksum karşılaştırması kanıt paketindeki `test-results.json` içinde kaydedilir.
- `.venv/bin/python -m pip check` — bozuk bağımlılık bulunmadı.
- Ham veri, processed pencere/metadata, hasta split manifesti, D1–D14 sonuçları ve checkpoint dosyaları için görev öncesi SHA-256 listesiyle karşılaştırma yapılır; bu liste paket içine alınmaz.
- Git görev başında temizdi; çalışma çıktısı Conventional Commit ile kaydedilir. Push yapılmaz.

## Kanıt dosyaları

- `D1-D14-complete-metrics.csv`: 66 varyant için bütün havuzlanmış metrikler, kat ortalama/std, ölçülen maliyet, sensör ve özellik/parametre sayısı.
- `D1-D14-fold-metrics.csv`: 330 kat satırı.
- `D1-D14-optimization-deltas.csv`, `D1-D14-config-summary.json`.
- `mrmr-selected-counts-by-fold.csv`, `mrmr-feature-rankings.csv`, `mrmr-feature-frequency.csv`.
- `D15-sensor-coverage.csv`, `D15-low-coverage-channel-patterns.json`, `D15-low-coverage-event-causes.csv`.
- `paired-patient-bootstrap.csv`, `bootstrap-protocol.json`, `validation-only-foldwise-model-selection.csv`.
- D14 aggregate event metrikleri ve D1–D15 grafik PNG’leri.

Tam, izin listesine göre oluşturulmuş kanıt paketi: `artifacts/results/final_research/FoG-Detection-Final-Evidence.zip`.
"""
    target = ROOT / "FINAL_RESULTS.md"
    target.write_text(content, encoding="utf-8")
    return target


if __name__ == "__main__":
    print(build())
