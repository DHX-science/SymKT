# Result exports

| File | Contents |
|---|---|
| table_values.csv | 261 primary EEGNet/FBCSP accuracy and macro-F1 cells plus the encoder summary cells |
| paired_tests.csv | Paired comparisons for the primary and encoder analyses |
| paired_ablation.csv | 56 matched low-support EEGNet contrasts in percentage points |
| bci_class_confusions.csv | Pooled four-class BCI IV 2a confusion counts |
| bci_class_paired.csv | BCI IV 2a class-level paired comparisons |
| physiology_tests.csv | 18 exploratory sensor laterality tests |
| occlusion_tests.csv | 11 frozen-EEGNet C3/C4 occlusion contrasts |

Run `python scripts/verify_results.py` to check table coverage and the headline accuracy values.
