"""Summarize paired 20% ablations and verify full protocol coverage."""
from pathlib import Path
from itertools import product
import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon


SETTINGS = {
    "eegmmidb_trial": (104, 5, "EEGMMIDB trial-level"),
    "eegmmidb_run": (104, 3, "EEGMMIDB run holdout"),
    "lajtos_trial": (31, 5, "Lajtos trial-level"),
    "lajtos_run": (31, 3, "Lajtos run holdout"),
    "bci_session": (9, 1, "BCI IV 2a cross-session"),
    "open_session": (54, 1, "OpenBMI cross-session"),
    "open_subject": (54, 1, "OpenBMI cross-subject"),
}
COMPONENTS = {
    "matched_mirror_augmentation": "Matched mirror augmentation",
    "direct_double_view": "Direct double-view kernel",
    "structured_shared": "No local correction",
    "structured_no_gate": "Always apply local correction",
}
MAPS = {
    "channel_only": ("channel_swap_label_identity", "Bilateral channels, fixed labels"),
    "label_only": ("identity_input_label_swap", "Fixed channels, exchanged labels"),
    "random_pairs": ("random_channel_pairs_label_swap", "Random channel pairs"),
    "identity": ("identity_input_identity_labels", "Identity channels and labels"),
}
CONTROLS = COMPONENTS | {key: value[1] for key, value in MAPS.items()}


def paired(reference, control):
    delta = np.round(np.asarray(reference) - np.asarray(control), 12)
    nonzero = delta[delta != 0]
    if not len(nonzero):
        p = 1.0
    elif len(nonzero) <= 12:
        ranks = rankdata(np.abs(nonzero))
        observed = abs(ranks @ np.sign(nonzero))
        signs = np.array(list(product((-1, 1), repeat=len(nonzero))))
        p = float(np.mean(np.abs(signs @ ranks) >= observed))
    else:
        p = float(wilcoxon(nonzero, method="asymptotic", alternative="two-sided").pvalue)
    indices = np.random.default_rng(6101).integers(0, len(delta), size=(10000, len(delta)))
    low, high = np.percentile(delta[indices].mean(axis=1), [2.5, 97.5])
    return dict(n=len(delta), reference_mean=np.mean(reference), control_mean=np.mean(control),
                delta_pp=delta.mean(), ci_low=low, ci_high=high, p=p,
                wins=sum(delta > 0), ties=sum(delta == 0), losses=sum(delta < 0))


def archived_results(readout, mapping):
    component = pd.read_csv(readout / "subject_metrics.csv").query(
        "cohort == 'repeated_draws' and budget == .2"
    ).pivot(index="subject", columns="method", values="accuracy")
    component_tests = pd.read_csv(readout / "paired_accuracy.csv").query(
        "cohort == 'repeated_draws' and budget == .2"
    ).set_index("comparator")
    mappings = pd.read_csv(mapping / "d4_mapping_ablation_subject_metrics.csv").pivot(
        index="subject", columns="method", values="accuracy"
    ) * 100
    mapping_tests = pd.read_csv(mapping / "d4_mapping_ablation_paired.csv").set_index("comparator")
    assert len(mappings) == len(component) == 104
    rows = []
    individual = []
    for method in COMPONENTS:
        ref = component["reakt_complete"]
        alt = component[method]
        test = component_tests.loc[method]
        stats = paired(ref, alt)
        assert np.isclose(stats["delta_pp"], test.mean_difference_pp)
        stats.update(p=test.p, q=test.q, ci_low=test.ci_low, ci_high=test.ci_high,
                     family="Archived repeated-support readouts (35 tests)")
        rows.append(dict(setting="eegmmidb_trial", control=method, **stats))
        individual.extend(dict(setting="eegmmidb_trial", subject=s, control=method,
                               reference_pp=ref[s], control_pp=alt[s]) for s in ref.index)
    for method, (name, _) in MAPS.items():
        ref = mappings["matched_bilateral_swap"]
        alt = mappings[name]
        test = mapping_tests.loc[name]
        stats = paired(ref, alt)
        assert np.isclose(stats["delta_pp"], test.mean_difference_pp)
        stats.update(p=test.p, q=test.q_bh_4, ci_low=test.ci_low_pp, ci_high=test.ci_high_pp,
                     family="Archived fixed-support mapping (4 tests)")
        rows.append(dict(setting="eegmmidb_trial", control=method, **stats))
        individual.extend(dict(setting="eegmmidb_trial", subject=s, control=method,
                               reference_pp=ref[s], control_pp=alt[s]) for s in ref.index)
    return rows, individual


def replay_results(setting, records):
    n, n_folds, _ = SETTINGS[setting]
    if len(records) != n:
        raise ValueError(f"{setting}: expected {n} participants, found {len(records)}")
    assert len({record["subject"] for record in records}) == n
    if setting in ("bci_session", "open_session", "open_subject"):
        assert {record["subject"] for record in records} == {f"S{i:02d}" for i in range(1, n + 1)}
    individual = []
    for record in records:
        assert record["setting"] == setting
        folds = record["folds"]
        assert len(folds) == n_folds and sorted(f["fold"] for f in folds) == list(range(n_folds))
        assert record["provenance"]["max_score_error"] < 2e-4
        query = [trial for fold in folds for trial in fold["query"]]
        assert len(query) == len(set(query))
        for fold in folds:
            assert set(fold["support"]).isdisjoint(fold["query"])
            received = np.asarray(fold["support_per_class"])
            available = np.asarray(fold["pool_per_class"])
            assert len(fold["support"]) == len(set(fold["support"])) == received.sum()
            assert np.all((received >= 2) & (received <= available))
            assert len(fold["truth"]) == len(fold["query"])
            if setting != "eegmmidb_run":
                np.testing.assert_array_equal(received, np.floor(0.2 * available + .5))
        for method in CONTROLS:
            ref = "structured_shared" if method in MAPS else "reakt_complete"
            def score(name):
                correct = [np.asarray(f["predictions"][name]) == f["truth"] for f in folds]
                if setting == "eegmmidb_run":
                    return 100 * np.concatenate(correct).mean()
                return 100 * np.mean([v.mean() for v in correct])
            individual.append(dict(setting=setting, subject=record["subject"], control=method,
                                   reference_pp=score(ref), control_pp=score(method)))
    df = pd.DataFrame(individual)
    assert not df.duplicated(["subject", "control"]).any()
    rows = []
    for control, values in df.groupby("control", sort=False):
        stats = paired(values.reference_pp, values.control_pp)
        rows.append(dict(setting=setting, control=control, **stats))
    return rows, individual


def bh(p):
    p = np.asarray(p)
    order = p.argsort()
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    result = np.empty_like(p)
    result[order] = np.minimum(1, np.minimum.accumulate(ranked[::-1])[::-1])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archived-readout", type=Path, required=True,
                        help="Directory containing subject_metrics.csv and paired_accuracy.csv")
    parser.add_argument("--archived-mapping", type=Path, required=True,
                        help="Directory containing the two EEGMMIDB mapping CSVs")
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    historical, subjects = archived_results(args.archived_readout, args.archived_mapping)
    new = []
    coverage = {}
    for setting, (n, _, _) in list(SETTINGS.items())[1:]:
        records = [json.loads(p.read_text(encoding="utf-8")) for p in
                   sorted((args.analysis / "records").glob(f"{setting}_*.json"))]
        coverage[setting] = len(records)
        if args.partial and len(records) != n:
            continue
        rows, individual = replay_results(setting, records)
        new.extend(rows)
        subjects.extend(individual)
    print("Participant coverage", coverage)
    frame = pd.DataFrame([*historical, *new])
    if not args.partial:
        assert len(new) == 48
        for row, q in zip(new, bh([entry["p"] for entry in new])):
            row.update(q=q, family="New cross-protocol ablations (48 tests)")
        frame = pd.DataFrame([*historical, *new])
        frame.to_csv(args.analysis / "paired_ablation.csv", index=False)
        pd.DataFrame(subjects).to_csv(args.analysis / "participant_ablation.csv", index=False)
    print(frame.pivot(index="control", columns="setting", values="delta_pp").round(2).to_string())
    if not args.partial:
        print(frame.pivot(index="control", columns="setting", values="q").round(4).to_string())


if __name__ == "__main__":
    main()
