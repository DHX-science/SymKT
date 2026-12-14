# SymKT

**SymKT for Few-Trial EEG Motor Imagery Decoding via Symmetry-Structured Kernel Transfer**

Research code accompanying the SymKT manuscript by Haoxiang Ding and Ke Liu. SymKT keeps the source-trained EEG encoder frozen and fits a classifier using labeled source trials and a small target calibration set. It uses paired original and channel-reflected representations, a label-permutation-aware kernel readout, and a margin-gated target residual.

## Quick start

Python 3.11 is recommended. The decoder and synthetic test require NumPy and SciPy.

    python -m pip install -e ".[test,ablation]"
    python -m pytest -q
    symkt smoke --write-example example.npz
    symkt predict example.npz predictions.npz
    python scripts/verify_results.py

The smoke command uses synthetic features. All feature pairs use the same frozen encoder and source-fitted standardizer.

| NPZ arrays | Shape or meaning |
|---|---|
| source_h, source_ht | Original and reflected source features, [N, D] or [N, D, L] |
| support_h, support_ht | Labeled target calibration features in the same format |
| query_h, query_ht | Held-out target features in the same format |
| source_y, support_y | Zero-based integer labels for source and calibration trials |
| permutation | Zero-based class involution. For BCI IV 2a, [1, 0, 2, 3] swaps the hand classes and fixes feet and tongue. |

Outputs contain scores, predicted labels, shared scores and gate diagnostics. See the [reproduction guide](docs/reproduction.md) for the experiment commands and required external artifacts.

## Paper settings

| ID | Dataset and task | Target protocol |
|---|---|---|
| A | EEGMMIDB execution → imagery, 104 participants | Five stratified trial folds |
| B | EEGMMIDB execution → imagery, 104 participants | Hold out one complete imagery run |
| C | Lajtos 2023 execution → imagery, 31 participants | Five stratified trial folds |
| D | BCI IV 2a cross-session, 9 participants | Four classes, session 1 to session 2 |
| E | OpenBMI cross-session, 54 participants | Two classes, session 1 to session 2 |
| F | OpenBMI cross-subject, 54 participants | Two classes, leave one participant out |

The roughly 20% frozen-EEGNet ablation also covers the supplementary strict Lajtos run holdout. The ablation command uses an additional randomly re-paired feature view for each split. [Ablation inputs](docs/reproduction.md#paired-ablations)

## Results and citation

The repository includes the aggregate accuracy and macro-F1 tables, paired benchmark and calibration tests, ablation and readout comparisons, BCI IV 2a class-level summaries, encoder sensitivity and rank analyses, time-window checks, and exploratory physiology and occlusion summaries. These are aggregate exports and do not include participant EEG, model checkpoints, or fold-level predictions. [Result definitions](results/README.md)

Cite the accompanying manuscript and the software version used. [Citation metadata](CITATION.cff) · [Archived ReAKT binary prototype](https://github.com/DHX-science/ReAKT/releases/tag/v0.2.0)

The authors' code uses the MIT license. Bundled or adapted architecture code retains upstream notices. Obtain EEG recordings from their original providers. [License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
