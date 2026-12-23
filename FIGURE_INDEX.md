# FoG-Detection Figure Index

The archive contains the 52 PNG files already present under `artifacts/figures/`. Each file was decoded successfully and matched to its plot-generating code or experiment output. No chart was generated or edited for this package. Archive paths retain the `figures/` directory structure.

## Dataset, EDA, and signal examples

| Archive path | What it shows |
|---|---|
| `figures/fog_class_distribution.png` | Raw sample-level No-FoG, FoG, and missing/other label counts. |
| `figures/subject_class_distribution.png` | No-FoG/FoG/missing sample counts for each pseudonymous subject. |
| `figures/subject_recording_duration.png` | Recorded duration by pseudonymous subject. |
| `figures/fog_event_duration_distribution.png` | Durations of annotated FoG events. |
| `figures/sensor_channel_missingness.png` | Missing raw values by IMU channel. |
| `figures/example_fog_accelerometer.png` | Example accelerometer signals from a FoG segment across sensor locations. |
| `figures/example_fog_gyroscope.png` | Example gyroscope signals from a FoG segment across sensor locations. |
| `figures/example_no_fog_accelerometer.png` | Example accelerometer signals from a No-FoG segment. |
| `figures/example_no_fog_gyroscope.png` | Example gyroscope signals from a No-FoG segment. |
| `figures/fog_event_boundaries.png` | Raw ankle accelerometer/gyroscope signals with annotated FoG onset and offset. |
| `figures/signal_filter_spectrum.png` | Raw versus zero-phase filtered signal and its one-sided frequency spectrum with locomotion/freezing bands. The FFT/spectrum view is combined here. |

## Window, feature, and baseline model results

| Archive path | What it shows |
|---|---|
| `figures/window_class_distribution.png` | Counts of processed No-FoG and FoG windows; it is not a window-geometry schematic. |
| `figures/patient_fold_distribution.png` | Patient-level train/validation/test assignments across outer folds. |
| `figures/freezing_index_class_distribution.png` | Ankle acceleration Freezing Index distribution by window label. |
| `figures/mrmr_top_features.png` | D2 mRMR features appearing in the top-20 rankings across folds. |
| `figures/rf_feature_importance.png` | D1 Random Forest mean feature importance. |
| `figures/confusion_matrices.png` | D1–D3 baseline pooled out-of-fold confusion matrices. |
| `figures/roc_curves.png` | D1–D3 pooled out-of-fold ROC curves. |
| `figures/precision_recall_curves.png` | D1–D3 pooled out-of-fold precision–recall curves with AP. |
| `figures/model_comparison.png` | D1–D3 fold-mean classification metrics. |
| `figures/cnn_training_history.png` | D3 CNN training/validation loss and validation F1 by fold. |
| `figures/patient_performance.png` | D1–D3 held-out F1 by pseudonymous patient. |

## Advanced experiments D4–D14

| Archive path | What it shows |
|---|---|
| `figures/advanced/D4_threshold/D1_RF_all_features_validation_f1_threshold.png` | D4 D1 Random Forest validation F1 across candidate thresholds and folds. |
| `figures/advanced/D4_threshold/D2_RF_mRMR_validation_f1_threshold.png` | D4 D2 mRMR Random Forest validation F1 across candidate thresholds and folds. |
| `figures/advanced/D4_threshold/D3_1D_CNN_validation_f1_threshold.png` | D4 D3 CNN validation F1 across candidate thresholds and folds. |
| `figures/advanced/D4_validation_threshold_metrics.png` | Validation F1, sensitivity, and specificity as decision threshold changes. |
| `figures/advanced/D5_rf_candidates_validation_f1.png` | D5 candidate Random Forest validation F1; candidate tuning chart, not a threshold curve. |
| `figures/advanced/D6_feature_count_validation_f1.png` | D6 validation F1 by mRMR feature count across folds. |
| `figures/advanced/D6_selected_feature_frequency.png` | D6 frequency of features selected by mRMR across folds. |
| `figures/advanced/D7_cnn_optimization_comparison.png` | D7 CNN optimization comparison for F1, sensitivity, and specificity. |
| `figures/advanced/D8_multiscale_cnn_comparison.png` | D8 multi-scale CNN comparison for F1, sensitivity, and specificity. |
| `figures/advanced/D9_focal_loss_comparison.png` | D9 weighted-BCE and focal-loss CNN variants. |
| `figures/advanced/D10_xgboost_comparison.png` | D10 XGBoost comparison for F1, sensitivity, and specificity. |
| `figures/advanced/D11_ensemble_comparison.png` | D11 ensemble comparison for F1, sensitivity, and specificity. |
| `figures/advanced/D12_sensor_ablation.png` | D12 model metrics by sensor-channel ablation configuration. |
| `figures/advanced/D12_sensor_coverage.png` | D12 candidate-window and channel-availability coverage; coverage only, not sensor-model performance. |
| `figures/advanced/D13_temporal_comparison.png` | D13 temporal post-processing comparison for F1, sensitivity, and specificity. |
| `figures/advanced/D14_event_metrics.png` | D14 event precision, recall, and F1 on evaluable FoG events. |
| `figures/advanced/D14_event_error_breakdowns.png` | D14 event sensitivity by severity/duration and false-positive events by activity. |
| `figures/advanced/pooled_oof_primary_comparison.png` | Pooled OOF metrics for the primary advanced model variants. |
| `figures/advanced/pooled_oof_roc_pr.png` | Pooled OOF ROC and precision–recall curves for advanced variants. |
| `figures/advanced/pooled_oof_confusion_matrices.png` | Pooled OOF confusion matrices for advanced variants. |
| `figures/advanced/per_patient_f1_primary.png` | Advanced primary-model pooled OOF F1 by pseudonymous patient. |
| `figures/advanced/model_cost_size_comparison.png` | Recorded training/search cost and model/checkpoint size comparisons. |

## Final aggregate and D15 coverage figures

| Archive path | What it shows |
|---|---|
| `figures/final_research/model-family-comparison.png` | Selected D1–D14 model-family pooled OOF F1, AP, sensitivity, and specificity. The complete 66-variant table is in the results CSV, not this chart. |
| `figures/final_research/model-complexity-performance.png` | Pooled OOF F1 against sensor-channel count for selected model families. |
| `figures/final_research/sensitivity-specificity-balance.png` | Sensitivity versus specificity across all 66 D1–D14 variants, colored by F1. |
| `figures/final_research/paired-bootstrap-intervals.png` | Patient-paired bootstrap differences and 95% percentile intervals for the recorded ensemble comparisons; conditional on fixed OOF predictions. |
| `figures/final_research/event-level-comparison.png` | D14 event-level precision, recall, and F1 for the four evaluated methods. |
| `figures/final_research/sensor-window-coverage.png` | D15 valid-window counts by sensor configuration against the shared 8,988-window baseline. |
| `figures/final_research/sensor-channel-event-coverage.png` | D15 available channel count versus mean raw FoG event coverage. This is data support, not model performance. |
| `figures/final_research/adaptive-fusion-protocol-schematic.png` | Proposed adaptive-fusion method schematic only. D16–D18 models/simulations were not run; this is not an experimental result. |

## Requested figures not present as standalone plots

- A separate windowing-geometry diagram is not present. `window_class_distribution.png` shows processed class counts only.
- A separate FFT-only chart is not present; the raw/filtered signal and frequency spectrum are combined in `signal_filter_spectrum.png`.
- D16–D18 sensor-specific model/fusion and sensor-loss robustness result charts are not present because those experiments were not run. The adaptive-fusion schematic is explicitly a method diagram.
