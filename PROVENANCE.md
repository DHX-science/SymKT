# Release provenance

The code and aggregate result exports were checked against the 12 December 2026 local manuscript and supplementary material. The public `symkt.decode` interface implements the structured shared fit and margin-gated target correction. Benchmark runners retain their dataset-specific preprocessing, split conventions, and architecture adapters. In particular, the EEGMMIDB trial-level runner retains its benchmark-specific binary adapter, while the EEGMMIDB complete-run runner calls the public decoder. These entry points have not been established as numerically interchangeable across all settings.

- Tests compare the shared head against explicit block KRR, compare balanced deletion with an explicit refit, and check that adding queries does not change the gate threshold or existing predictions.
- The EEGMMIDB trial-level splits were checked against the classical benchmark manifest for every participant, fold, and budget.
- The BCI IV 2a and OpenBMI runners use the definitive 160 Hz source-only EEGNet setup. The OpenBMI cross-session extension compares the remaining representation networks.
- The ablation interface uses the manuscript's matched readout and mapping control solvers. Aggregate exports include the manuscript's paired analyses and correction families. `scripts/verify_results.py` checks 381 result-table rows, 358 paired benchmark comparisons, effect directions, multiple-testing adjustments, ablation coverage, and selected supplementary summaries.

## Local validation

The source ZIP was tested after extraction. The decoder passed eight tests and synthetic two- and four-class inference. One EEGMMIDB trial-fold replay matched the two archived readouts within 4e-8. EEGMMIDB complete-run holdout, BCI IV 2a cross-session, OpenBMI cross-session, and OpenBMI cross-subject completed single-participant CPU checks. The Lajtos check verified the prepared input and frozen split for P001. The statistics scripts reproduced the 56 paired ablation contrasts, 18 sensor tests, and 11 model-occlusion contrasts from the archived intermediates. These checks cover small runs or existing intermediate data. Full multi-encoder and full-cohort training requires the environment and data described in the reproduction guide.
