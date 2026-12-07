# FoG-Detection — Final Results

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

| Model / varyant | Acc | Prec | Sens | Spec | F1 | ROC-AUC | AP | Bal. Acc |
|---|---|---|---|---|---|---|---|---|
| D10_xgboost/all_features::fixed_050 | 0.839 | 0.575 | 0.690 | 0.875 | 0.628 | 0.886 | 0.617 | 0.783 |
| D10_xgboost/all_features::optimized | 0.800 | 0.494 | 0.725 | 0.818 | 0.588 | 0.886 | 0.617 | 0.772 |
| D10_xgboost/mrmr_optimum_k::fixed_050 | 0.820 | 0.533 | 0.691 | 0.852 | 0.602 | 0.856 | 0.552 | 0.772 |
| D10_xgboost/mrmr_optimum_k::optimized | 0.816 | 0.524 | 0.694 | 0.846 | 0.597 | 0.856 | 0.552 | 0.770 |
| D11_ensemble/RF_CNN::fixed_050 | 0.846 | 0.593 | 0.695 | 0.883 | 0.640 | 0.885 | 0.686 | 0.789 |
| D11_ensemble/RF_CNN::optimized | 0.831 | 0.551 | 0.763 | 0.848 | 0.640 | 0.885 | 0.686 | 0.805 |
| D11_ensemble/RF_XGBoost_CNN::fixed_050 | 0.858 | 0.629 | 0.684 | 0.901 | 0.655 | 0.898 | 0.699 | 0.793 |
| D11_ensemble/RF_XGBoost_CNN::optimized | 0.830 | 0.548 | 0.772 | 0.844 | 0.641 | 0.898 | 0.699 | 0.808 |
| D12_sensor_ablation/S1_all_24/CNN::fixed_050 | 0.818 | 0.526 | 0.754 | 0.833 | 0.620 | 0.883 | 0.597 | 0.794 |
| D12_sensor_ablation/S1_all_24/CNN::optimized | 0.808 | 0.508 | 0.769 | 0.817 | 0.612 | 0.883 | 0.597 | 0.793 |
| D12_sensor_ablation/S1_all_24/RF::fixed_050 | 0.855 | 0.738 | 0.405 | 0.965 | 0.523 | 0.857 | 0.624 | 0.685 |
| D12_sensor_ablation/S1_all_24/RF::optimized | 0.763 | 0.445 | 0.834 | 0.745 | 0.580 | 0.857 | 0.624 | 0.790 |
| D12_sensor_ablation/S2_both_ankles_12/CNN::fixed_050 | 0.808 | 0.509 | 0.643 | 0.848 | 0.568 | 0.851 | 0.552 | 0.746 |
| D12_sensor_ablation/S2_both_ankles_12/CNN::optimized | 0.801 | 0.496 | 0.708 | 0.823 | 0.583 | 0.851 | 0.552 | 0.766 |
| D12_sensor_ablation/S2_both_ankles_12/RF::fixed_050 | 0.829 | 0.615 | 0.356 | 0.945 | 0.451 | 0.831 | 0.552 | 0.651 |
| D12_sensor_ablation/S2_both_ankles_12/RF::optimized | 0.815 | 0.533 | 0.481 | 0.897 | 0.506 | 0.831 | 0.552 | 0.689 |
| D12_sensor_ablation/S3_left_ankle_6/CNN::fixed_050 | 0.798 | 0.489 | 0.640 | 0.836 | 0.555 | 0.854 | 0.556 | 0.738 |
| D12_sensor_ablation/S3_left_ankle_6/CNN::optimized | 0.822 | 0.548 | 0.560 | 0.887 | 0.554 | 0.854 | 0.556 | 0.723 |
| D12_sensor_ablation/S3_left_ankle_6/RF::fixed_050 | 0.820 | 0.567 | 0.363 | 0.932 | 0.442 | 0.818 | 0.526 | 0.647 |
| D12_sensor_ablation/S3_left_ankle_6/RF::optimized | 0.806 | 0.507 | 0.535 | 0.873 | 0.521 | 0.818 | 0.526 | 0.704 |
| D12_sensor_ablation/S4_right_ankle_6/CNN::fixed_050 | 0.820 | 0.544 | 0.533 | 0.891 | 0.539 | 0.838 | 0.579 | 0.712 |
| D12_sensor_ablation/S4_right_ankle_6/CNN::optimized | 0.830 | 0.589 | 0.458 | 0.922 | 0.516 | 0.838 | 0.579 | 0.690 |
| D12_sensor_ablation/S4_right_ankle_6/RF::fixed_050 | 0.821 | 0.581 | 0.319 | 0.944 | 0.412 | 0.818 | 0.504 | 0.631 |
| D12_sensor_ablation/S4_right_ankle_6/RF::optimized | 0.767 | 0.446 | 0.769 | 0.766 | 0.565 | 0.818 | 0.504 | 0.768 |
| D12_sensor_ablation/S5_left_ankle_gyro_3/CNN::fixed_050 | 0.802 | 0.497 | 0.612 | 0.848 | 0.548 | 0.862 | 0.596 | 0.730 |
| D12_sensor_ablation/S5_left_ankle_gyro_3/CNN::optimized | 0.838 | 0.593 | 0.570 | 0.904 | 0.582 | 0.862 | 0.596 | 0.737 |
| D12_sensor_ablation/S5_left_ankle_gyro_3/RF::fixed_050 | 0.807 | 0.512 | 0.362 | 0.916 | 0.424 | 0.798 | 0.471 | 0.639 |
| D12_sensor_ablation/S5_left_ankle_gyro_3/RF::optimized | 0.805 | 0.506 | 0.504 | 0.879 | 0.505 | 0.798 | 0.471 | 0.692 |
| D12_sensor_ablation/S6_right_ankle_gyro_3/CNN::fixed_050 | 0.825 | 0.548 | 0.618 | 0.875 | 0.581 | 0.850 | 0.620 | 0.747 |
| D12_sensor_ablation/S6_right_ankle_gyro_3/CNN::optimized | 0.799 | 0.491 | 0.572 | 0.855 | 0.528 | 0.850 | 0.620 | 0.713 |
| D12_sensor_ablation/S6_right_ankle_gyro_3/RF::fixed_050 | 0.821 | 0.569 | 0.366 | 0.932 | 0.445 | 0.817 | 0.503 | 0.649 |
| D12_sensor_ablation/S6_right_ankle_gyro_3/RF::optimized | 0.724 | 0.396 | 0.767 | 0.714 | 0.522 | 0.817 | 0.503 | 0.740 |
| D12_sensor_ablation/S7_all_accelerometers_12/CNN::fixed_050 | 0.833 | 0.559 | 0.705 | 0.864 | 0.624 | 0.865 | 0.592 | 0.785 |
| D12_sensor_ablation/S7_all_accelerometers_12/CNN::optimized | 0.811 | 0.516 | 0.656 | 0.849 | 0.578 | 0.865 | 0.592 | 0.753 |
| D12_sensor_ablation/S7_all_accelerometers_12/RF::fixed_050 | 0.849 | 0.711 | 0.389 | 0.961 | 0.503 | 0.854 | 0.620 | 0.675 |
| D12_sensor_ablation/S7_all_accelerometers_12/RF::optimized | 0.735 | 0.413 | 0.823 | 0.714 | 0.550 | 0.854 | 0.620 | 0.768 |
| D12_sensor_ablation/S8_all_gyroscopes_12/CNN::fixed_050 | 0.829 | 0.555 | 0.655 | 0.871 | 0.600 | 0.863 | 0.537 | 0.763 |
| D12_sensor_ablation/S8_all_gyroscopes_12/CNN::optimized | 0.828 | 0.550 | 0.690 | 0.862 | 0.612 | 0.863 | 0.537 | 0.776 |
| D12_sensor_ablation/S8_all_gyroscopes_12/RF::fixed_050 | 0.848 | 0.701 | 0.393 | 0.959 | 0.504 | 0.846 | 0.601 | 0.676 |
| D12_sensor_ablation/S8_all_gyroscopes_12/RF::optimized | 0.765 | 0.445 | 0.776 | 0.763 | 0.565 | 0.846 | 0.601 | 0.769 |
| D13_temporal/D3_1D_CNN::postprocessed | 0.805 | 0.502 | 0.844 | 0.795 | 0.630 | 0.883 | 0.597 | 0.820 |
| D13_temporal/D5_RF_optimized::postprocessed | 0.762 | 0.445 | 0.845 | 0.742 | 0.583 | 0.859 | 0.645 | 0.793 |
| D4_threshold/D1_RF_all_features::fixed_050 | 0.855 | 0.738 | 0.405 | 0.965 | 0.523 | 0.857 | 0.624 | 0.685 |
| D4_threshold/D1_RF_all_features::optimized | 0.763 | 0.445 | 0.834 | 0.745 | 0.580 | 0.857 | 0.624 | 0.790 |
| D4_threshold/D2_RF_mRMR::fixed_050 | 0.848 | 0.660 | 0.471 | 0.941 | 0.550 | 0.865 | 0.597 | 0.706 |
| D4_threshold/D2_RF_mRMR::optimized | 0.781 | 0.467 | 0.796 | 0.777 | 0.589 | 0.865 | 0.597 | 0.787 |
| D4_threshold/D3_1D_CNN::fixed_050 | 0.818 | 0.526 | 0.754 | 0.833 | 0.620 | 0.883 | 0.597 | 0.794 |
| D4_threshold/D3_1D_CNN::optimized | 0.808 | 0.508 | 0.769 | 0.817 | 0.612 | 0.883 | 0.597 | 0.793 |
| D5_rf_optimization::fixed_050 | 0.854 | 0.633 | 0.616 | 0.913 | 0.625 | 0.859 | 0.645 | 0.764 |
| D5_rf_optimization::optimized | 0.761 | 0.443 | 0.839 | 0.742 | 0.580 | 0.859 | 0.645 | 0.790 |
| D6_D5param_plus_mRMR::fixed_050 | 0.827 | 0.553 | 0.627 | 0.876 | 0.588 | 0.861 | 0.573 | 0.752 |
| D6_D5param_plus_mRMR::optimized | 0.816 | 0.524 | 0.711 | 0.842 | 0.604 | 0.861 | 0.573 | 0.777 |
| D6_feature_count::fixed_050 | 0.838 | 0.613 | 0.486 | 0.925 | 0.542 | 0.848 | 0.547 | 0.705 |
| D6_feature_count::optimized | 0.824 | 0.542 | 0.690 | 0.857 | 0.607 | 0.848 | 0.547 | 0.774 |
| D7_cnn_optimization::fixed_050 | 0.800 | 0.494 | 0.724 | 0.818 | 0.587 | 0.858 | 0.603 | 0.771 |
| D7_cnn_optimization::optimized | 0.838 | 0.572 | 0.706 | 0.870 | 0.632 | 0.858 | 0.603 | 0.788 |
| D8_multiscale_cnn::fixed_050 | 0.824 | 0.539 | 0.752 | 0.842 | 0.628 | 0.881 | 0.638 | 0.797 |
| D8_multiscale_cnn::optimized | 0.767 | 0.448 | 0.791 | 0.761 | 0.572 | 0.881 | 0.638 | 0.776 |
| D9_focal_loss/focal_gamma_1::fixed_050 | 0.835 | 0.593 | 0.513 | 0.914 | 0.550 | 0.809 | 0.578 | 0.713 |
| D9_focal_loss/focal_gamma_1::optimized | 0.808 | 0.508 | 0.691 | 0.836 | 0.586 | 0.809 | 0.578 | 0.764 |
| D9_focal_loss/focal_gamma_2::fixed_050 | 0.840 | 0.635 | 0.436 | 0.939 | 0.517 | 0.849 | 0.582 | 0.688 |
| D9_focal_loss/focal_gamma_2::optimized | 0.789 | 0.472 | 0.621 | 0.830 | 0.536 | 0.849 | 0.582 | 0.725 |
| D9_focal_loss/unweighted_bce::fixed_050 | 0.837 | 0.607 | 0.487 | 0.923 | 0.540 | 0.836 | 0.586 | 0.705 |
| D9_focal_loss/unweighted_bce::optimized | 0.826 | 0.556 | 0.564 | 0.890 | 0.560 | 0.836 | 0.586 | 0.727 |
| D9_focal_loss/weighted_bce::fixed_050 | 0.818 | 0.526 | 0.754 | 0.833 | 0.620 | 0.883 | 0.597 | 0.794 |
| D9_focal_loss/weighted_bce::optimized | 0.808 | 0.508 | 0.769 | 0.817 | 0.612 | 0.883 | 0.597 | 0.793 |

### Sonuçların yorumu

- **D1–D3 baseline:** RF all-features F1 0,523 / AP 0,624 / sensitivity 0,405; RF+mRMR F1 0,550 / AP 0,597 / sensitivity 0,471; 1D-CNN F1 0,620 / AP 0,597 / sensitivity 0,754. CNN daha duyarlı, RF daha özgüldü.
- **D4 threshold seçimi:** Validation eşiği tüm modellere yarar sağlamadı. D1 ve D2 F1 sırasıyla +0,057 ve +0,038 arttı, sensitivity artarken specificity düştü. D3 CNN F1 −0,008 değişti. Bütün fixed-vs-optimized farkları `D1-D14-optimization-deltas.csv` içindedir.
- **D5 RF optimizasyonu:** Sabit eşikte D5 RF F1 0,625 ve AP 0,645 ile D1 RF’den F1’de +0,101 yüksekti. D5’in validation ile optimize edilen eşiği sensitivity’yi +0,223 artırdı, specificity’yi −0,171 ve F1’i −0,045 değiştirdi. Bu eşik, yüksek duyarlılık tercihine karşı alarm/precision maliyeti getirdi.
- **D6 mRMR:** Seçilen özellik sayısı fold’larda 10, 10, 10, 10, 30 idi. Özellik sıralamaları yalnız eğitim fold’larında öğrenildi. En sık seçilen özellikler aşağıdadır; tam sıralama ve frekans CSV’leri pakette.

| Fold | Seçilen k |
|---|---|
| 1 | 10 |
| 2 | 10 |
| 3 | 10 |
| 4 | 10 |
| 5 | 30 |

| Özellik | 5 fold içindeki seçim | Ort. sıra |
|---|---|---|
| ankleL_acc_y__freezing_index | 5.0 | 5.6 |
| wrist_acc_x__mean | 5.0 | 6.0 |
| ankleR_acc_y__freezing_index | 5.0 | 6.6 |
| ankleL_acc_x__freezing_index | 5.0 | 7.8 |
| back_gyro_y__mean | 5.0 | 7.8 |
| wrist_gyro_y__dominant_frequency_hz | 4.0 | 9.2 |
| wrist_gyro_x__mean | 3.0 | 4.0 |
| wrist_gyro_z__dominant_frequency_hz | 3.0 | 6.3 |
| ankleL_gyro_z__locomotion_band_power | 2.0 | 1.0 |
| ankleR_gyro_z__locomotion_band_power | 2.0 | 1.0 |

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

| Dış kat | Validation ile seçilen aile | Validation F1 | Seçilen test F1 | Seçilen test AP | Seçilen test sensitivity |
|---|---|---|---|---|---|
| 1.000 | Optimized CNN | 0.551 | 0.524 | 0.440 | 0.556 |
| 2.000 | Optimized CNN | 0.095 | 0.475 | 0.548 | 0.389 |
| 3.000 | Optimized CNN | 0.791 | 0.513 | 0.690 | 0.955 |
| 4.000 | XGBoost | 0.160 | 0.574 | 0.596 | 0.525 |
| 5.000 | D2 RF + mRMR | 0.836 | 0.705 | 0.746 | 0.775 |

### En yüksek havuzlanmış pencere F1 değerleri

| Model | F1 | AP | Sens | Spec | Fold F1 ort. | Fold F1 std. |
|---|---|---|---|---|---|---|
| D11_ensemble/RF_XGBoost_CNN::fixed_050 | 0.655 | 0.699 | 0.684 | 0.901 | 0.625 | 0.072 |
| D11_ensemble/RF_XGBoost_CNN::optimized | 0.641 | 0.699 | 0.772 | 0.844 | 0.612 | 0.055 |
| D11_ensemble/RF_CNN::fixed_050 | 0.640 | 0.686 | 0.695 | 0.883 | 0.603 | 0.084 |
| D11_ensemble/RF_CNN::optimized | 0.640 | 0.686 | 0.763 | 0.848 | 0.591 | 0.091 |
| D7_cnn_optimization::optimized | 0.632 | 0.603 | 0.706 | 0.870 | 0.562 | 0.106 |
| D13_temporal/D3_1D_CNN::postprocessed | 0.630 | 0.597 | 0.844 | 0.795 | 0.561 | 0.119 |
| D8_multiscale_cnn::fixed_050 | 0.628 | 0.638 | 0.752 | 0.842 | 0.615 | 0.060 |
| D10_xgboost/all_features::fixed_050 | 0.628 | 0.617 | 0.690 | 0.875 | 0.572 | 0.126 |
| D5_rf_optimization::fixed_050 | 0.625 | 0.645 | 0.616 | 0.913 | 0.589 | 0.099 |
| D12_sensor_ablation/S7_all_accelerometers_12/CNN::fixed_050 | 0.624 | 0.592 | 0.705 | 0.864 | 0.566 | 0.110 |

## D14 olay düzeyi sonuçları

101 ham FoG olayı vardı; 78’i ≥%50 işlenmiş zaman desteğiyle değerlendirilebilir, 23’ü dışarıda kaldı. Matching kuralı, GT overlap ≥0,5’tir; düşük kapsamlı olaylarla çakışan tahminler protokole göre puan dışıdır. No-FoG değerlendirilebilir süre 1,040 saat.

| Model | Değerlendirilebilir FoG | Eşleşen | Kaçırılan | Yanlış olay | Olay P | Olay R | Olay F1 | FP / no-FoG saat |
|---|---|---|---|---|---|---|---|---|
| D3_fixed_050 | 78.000 | 57.000 | 21.000 | 175.000 | 0.246 | 0.731 | 0.368 | 168.213 |
| D3_validation_threshold | 78.000 | 52.000 | 26.000 | 147.000 | 0.261 | 0.667 | 0.375 | 141.299 |
| D5_RF_threshold | 78.000 | 67.000 | 11.000 | 177.000 | 0.275 | 0.859 | 0.416 | 170.136 |
| D13_temporal_CNN | 78.000 | 54.000 | 24.000 | 137.000 | 0.283 | 0.692 | 0.401 | 131.687 |

## D15 sensör-spesifik kapsama

Ortak ham-grid aday sayısı 10.599’dur. Her satırın sınıf sayısı kendi filtrelenmiş, geçerli pencere kümesinin sınıf dağılımıdır. Tüm konfigürasyonlar aynı ilk 8.988 baseline kimliklerini tuttu; ek pencere sayısı ve sınıf oranları bu ortak kümeden farklıdır.

| D15 kümesi | Kanal | Geçerli pencere | No-FoG | FoG | Hasta | Pozitif hasta | Değerlendirilebilir olay | <%50 olay | Ort. olay desteği | No-FoG süre desteği |
|---|---|---|---|---|---|---|---|---|---|---|
| S1_all_24 | 24.000 | 8988.000 | 7219.000 | 1769.000 | 22.000 | 15.000 | 78.000 | 23.000 | 0.767 | 0.849 |
| S2_both_ankles_12 | 12.000 | 10002.000 | 7902.000 | 2100.000 | 22.000 | 15.000 | 95.000 | 6.000 | 0.934 | 0.929 |
| S3_left_ankle_6 | 6.000 | 10274.000 | 8174.000 | 2100.000 | 22.000 | 15.000 | 95.000 | 6.000 | 0.934 | 0.961 |
| S4_right_ankle_6 | 6.000 | 10223.000 | 8079.000 | 2144.000 | 22.000 | 16.000 | 101.000 | 0.000 | 0.993 | 0.951 |
| S5_left_ankle_gyro_3 | 3.000 | 10274.000 | 8174.000 | 2100.000 | 22.000 | 15.000 | 95.000 | 6.000 | 0.934 | 0.961 |
| S6_right_ankle_gyro_3 | 3.000 | 10223.000 | 8079.000 | 2144.000 | 22.000 | 16.000 | 101.000 | 0.000 | 0.993 | 0.951 |
| S7_back_imu_6 | 6.000 | 9692.000 | 7795.000 | 1897.000 | 22.000 | 15.000 | 83.000 | 18.000 | 0.816 | 0.916 |
| S8_wrist_imu_6 | 6.000 | 10076.000 | 8073.000 | 2003.000 | 22.000 | 16.000 | 95.000 | 6.000 | 0.934 | 0.950 |

S1’de 23/101 olay <%50 kapsama nedeniyle değerlendirme dışı kaldı. Bu 23 olay boyunca 11.382 ham örnek satırında en az bir sensör kanalı eksikti; 23 olayın hiçbirinde tüm 24 kanalın birlikte geçerli olduğu satır yoktu. Eksik konum örüntüsü: yalnız sırt 11 olay, sol ayak bileği+sırt 6, el bileği 5 (ikisi altı el-bileği kanalının tamamı; üçü yalnız `wrist_gyro_x`), sırt+el bileği 1. Bu düşük kapsamlı olaylarda izin verilen kısa boşluk interpolasyonu sonrasında kısa filtre segmenti 0, grid kenarı/alignment kaybı 0 örnek satırıydı. Aggregate kanıt `D15-low-coverage-channel-patterns.json` ve `D15-low-coverage-event-causes.csv` içindedir.

S1’den sağ ayak bileği IMU S4’e geçince geçerli pencere sayısı 8.988’den 10.223’e (+1.235), değerlendirilebilir olay sayısı 78’den 101’e (+23) çıktı. Sağ ayak bileği gyro S6 da 101 olayı destekledi. Sol ayak bileği S3 95 olayı destekledi. Bu fark, kayıt kapsaması farkıdır; D16 model skorları olmadığı için “en başarılı model sensörü” sonucu çıkarılamaz.

## Eşleştirilmiş hasta bootstrap

Hasta (22 kişi) birimiyle, 1.000 tekrar, seed 42 ve percentile %95 aralık kullanıldı. Pencereler bağımsız örnek kabul edilmedi. Analiz sabit OOF tahminlerine koşulludur ve çoklu test katları daha önce incelendiği için keşifseldir.

| Karşılaştırma | Metrik | Ortalama fark | %95 alt | %95 üst | Tekrar |
|---|---|---|---|---|---|
| ensemble_vs_D3_baseline_CNN | f1 | 0.023 | -0.031 | 0.093 | 1000.000 |
| ensemble_vs_D3_baseline_CNN | average_precision | 0.094 | 0.023 | 0.168 | 1000.000 |
| ensemble_vs_D3_baseline_CNN | recall_sensitivity | 0.016 | -0.079 | 0.101 | 1000.000 |
| ensemble_vs_D7_optimized_CNN | f1 | 0.017 | -0.068 | 0.135 | 1000.000 |
| ensemble_vs_D7_optimized_CNN | average_precision | 0.093 | 0.045 | 0.161 | 1000.000 |
| ensemble_vs_D7_optimized_CNN | recall_sensitivity | 0.076 | -0.044 | 0.236 | 1000.000 |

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
