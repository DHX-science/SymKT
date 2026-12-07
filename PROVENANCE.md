# Release provenance

The code and summaries follow the 7 December 2026 SymKT manuscript. The public decoder wraps the projector-decomposed implementation from the 160 Hz benchmark. Historical benchmark entry points retain their own split conventions and architecture adapters.

- Tests compare the shared head against explicit block KRR, compare balanced deletion with an explicit refit, and check that adding queries does not change the gate threshold or existing predictions.
- The EEGMMIDB trial-level splits were checked against the classical benchmark manifest for every participant, fold and budget.
- The BCI IV 2a and OpenBMI runners use the definitive 160 Hz source-only EEGNet setup. The OpenBMI cross-session extension compares the remaining representation networks.
- The ablation interface uses the manuscript's matched readout and mapping control solvers. The aggregate tests retain the original correction families.

## Local validation

The source ZIP was tested after extraction. The decoder passed eight tests and synthetic two- and four-class inference. One EEGMMIDB trial-fold replay matched the two archived readouts within 4e-8. EEGMMIDB run holdout, BCI IV 2a cross-session, OpenBMI cross-session, and OpenBMI cross-subject completed single-participant CPU checks. The Lajtos check verified the prepared input and frozen split for P001. The statistics scripts reproduced the 56 paired ablation contrasts, 18 sensor tests, and 11 model-occlusion contrasts from the archived intermediates. These checks cover small runs or existing intermediate data. Full multi-encoder and full-cohort training requires the environment and data described in the reproduction guide.
