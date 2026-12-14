# Reproduction guide

## Data and environment

| Dataset | Source and expected input |
|---|---|
| EEGMMIDB | [PhysioNet](https://physionet.org/content/eegmmidb/1.0.0/). The cross-task runners expect preprocessed FIF files under ME and MI directories, with 64 EEG channels, 160 Hz and 640 post-cue samples. Run IDs and trial IDs must match the supplied manifests. |
| Lajtos 2023 | [Dataset publication](https://doi.org/10.3389/fpsyg.2023.1161613). Extract the original EEGLAB recordings to the layout with a rawdata subdirectory. The scripts below prepare P001/ME.npz and P001/MI.npz at 160 Hz. |
| BCI IV 2a | [BCI Competition IV](https://www.bbci.de/competition/iv/). Put each GDF and its official label MAT file in the same input directory with the same stem, for example A01E.gdf and A01E.mat. |
| OpenBMI | [GigaDB 100542](https://doi.org/10.5524/100542). The preparation script reads the ZIP containing the original session/participant MAT files. |

Install the decoder with `python -m pip install -e .` and install the benchmark dependencies with `python -m pip install -r requirements-experiments.txt`. The EEGMMIDB runners use the bundled EEGNet compatibility model. Install Braindecode 1.5.0 for Lajtos and the modern-backbone comparisons. Install CUDA-enabled PyTorch for GPU runs. [Archived Lajtos environment](../experiments/lajtos_trial/reference/server_runtime.json)

    python experiments/mi_transfer/prepare.py bci --raw data/bci_raw --out data/bci
    python experiments/mi_transfer/prepare.py open --raw data/openbmi.zip --out data/open
    python experiments/preprocess_lajtos/preprocess_lajtos.py --raw data/lajtos_raw --output data/lajtos_intermediate
    python experiments/preprocess_lajtos/prepare_v53_no_reject.py --source data/lajtos_intermediate --out data/lajtos

The split manifests use dataset-assigned participant and trial identifiers to match separately acquired data. They carry allocations and checksums. Use trusted local checkpoints. The release includes source code and aggregate results.

## Primary benchmark

Commands run from the repository root. Use separate output directories for smoke checks and formal runs.

### A and B. EEGMMIDB

    python experiments/eegmmidb_trial/scripts/run_v34_server.py run --data-root data/eegmmidb --checkpoint-root data/eegnet_me --output-root runs/A --device cuda:0
    python experiments/eegmmidb_run/scripts/run_cross_run_v34_server.py run --data-root data/eegmmidb --checkpoint-root data/eegnet_me --output-root runs/B --device cuda:0

A uses the benchmark-specific binary adapter retained with its original feature and split pipeline. B uses the public `symkt.decode` interface and runs seven neural comparators. The runners preserve their benchmark-specific data adapters and are not claimed to be interchangeable implementations. Both require compatible source-only EEGNet checkpoints and standardizers. Start with `check --subjects S001 --fractions 0.2 --folds 0 --smoke`.

For setting B, the decoder returns two class scores. The runner exports the signed score `(score[class 1] - score[class 0]) / 2`, so positive values correspond to class 1, matching the binary benchmark metric convention.

The A MI-only rerun is in `experiments/AC_six_backbones/train_missing.py`. Its A/C report takes the earlier participant-level summary via `--archive` and the earlier per-trial prediction export via `--prediction-archive`. Several archived A encoder and baseline training runs rely on the original result archives. The public package has the aggregate comparisons.

### C. Lajtos 2023

    python experiments/lajtos_trial/scripts/run_lajtos.py run --config experiments/lajtos_trial/configs/lajtos2023_v34.json --data-root /absolute/path/to/lajtos --output-root /absolute/path/to/runs/C --kinds v34 mi_only me_finetune me_joint deep_coral dann cdan ea --device cuda:0 --allow-runtime-difference

The runner trains the source backbones and evaluates on the frozen trial allocation. For a narrow engineering run use `--subjects P001 --backbones eegnet --kinds v34 --smoke`. Override the archived runtime check when deliberately using a different compatible environment.

### D, E and F. MI-to-MI transfer

    python experiments/mi_transfer/benchmark.py --setting bci2a --data data/bci --output runs/D --backbones eegnet --device cuda
    python experiments/mi_transfer/benchmark.py --setting cross_session --data data/open --output runs/E --backbones eegnet --device cuda
    python experiments/mi_transfer/benchmark.py --setting loso --data data/open --output runs/F --backbones eegnet --device cuda

The prepared directory needs its matching audit metadata. Run `experiments/mi_transfer/report.py` with the same setting, output, and backbones after the complete cohort. The five extra OpenBMI encoders use `experiments/openbmi_encoders/run_all.py` with `--prepared data/open --shared-eegnet-results runs/E --output runs/E_encoders`. This extension verifies the fixed trial IDs and reuses the classical baselines from the EEGNet run.

### Classical comparators for A, B and C

    python experiments/ABC_classical/run_abc.py --eegmmidb data/eegmmidb --lajtos data/lajtos --output runs/ABC
    python experiments/ABC_classical/report_abc.py --output runs/ABC

Provide the corresponding participant-level reference CSV via `--symkt-reference` to add paired SymKT comparisons.

## Paired ablations

Use `python -m symkt.ablation episode.npz readouts.npz` with the ablation extra installed. Add source_hr, support_hr and query_hr feature arrays for the randomly re-paired channel view, maintaining the same trial order. The historical random-pair control permutes the exchangeable channels with NumPy seed 20261125, pairs adjacent indices in that permutation, and keeps fixed channels fixed. The function `symkt.ablation.random_pair_map` generates that channel map. Apply channel re-pairing before the same source-fitted scaling and frozen encoder. Use `--large-binary` for the blocked OpenBMI leave-one-subject-out solver and `--device cuda` for its CUDA kernel path.

For full case-by-case replay, supply the original experiment folds and their trained encoders or matching feature pairs. The supplementary physiological and occlusion outputs are aggregate exports. With the original participant-level NPZ intermediates, the statistics can be regenerated by the following commands. Signal preprocessing and occlusion replay require the original analysis environment.

The original participant-paired analysis is available in `scripts/summarize_ablation.py`. It takes archived EEGMMIDB readout and mapping summaries plus a directory containing the six new settings' fold records. Run with `--help` for the three input locations. The participant-level archives are separate inputs.

## Supplementary physiology

    python scripts/summarize_physiology.py sensor --cache data/physiology --output runs/physiology.csv
    python scripts/summarize_physiology.py occlusion --cache data/physiology --eegmmidb-occlusion data/eegmmidb_occlusion --output runs/occlusion.csv

The sensor cache uses the archived participant arrays maps and channels. The cross-session occlusion archives use y, loss and budgets. EEGMMIDB uses channels, labels and signed_margin_loss.
