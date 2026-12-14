# Result exports

| File | Contents |
|---|---|
| table_values.csv | 381 accuracy and macro-F1 cells for the six primary transfer settings and selected encoder comparisons |
| paired_tests.csv | 358 paired comparisons for the primary and encoder analyses, with within-setting FDR-adjusted values |
| paired_ablation.csv | 56 matched low-support EEGNet contrasts in percentage points |
| calibration_tests.csv | 18 paired tests comparing target calibration with the structured source-only fit |
| readout_tests.csv | 35 paired comparisons between the structured readout and readout controls |
| electrode_pairs.csv | The homologous channel pairs used for each dataset |
| friedman.csv | 15 omnibus rank tests across methods by setting and calibration budget |
| sensitivity.csv | 60 parameter-sensitivity comparisons across the reported axes and budgets |
| time_windows.csv | Two paired comparisons for the supplementary time-window analysis |
| bci_class_confusions.csv | Pooled four-class BCI IV 2a confusion counts |
| bci_class_paired.csv | BCI IV 2a class-level paired comparisons |
| physiology_tests.csv | 18 exploratory sensor laterality tests |
| occlusion_tests.csv | 11 frozen-EEGNet C3/C4 occlusion contrasts |

These files contain aggregated summaries and statistical comparisons. They do not contain trial-level predictions or raw EEG. Run `python scripts/verify_results.py` to check table coverage, headline accuracy values, paired effect directions, correction families, and selected supplementary summaries.
