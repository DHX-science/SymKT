from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from .data import TrialSet, frozen_dataset_manifest
from .randomness import derive_seed


def fraction_key(fraction: float) -> str:
    """Return the canonical calibration key for a registered MI fraction.

    The protocol supports 5%, 10% and 30% MI budgets.  A one-decimal
    representation (for example ``f"{fraction:.1f}"``) aliases 0.05 and
    0.1, so split manifests use integer percentage points instead.
    """

    value = float(fraction)
    if not 0.0 < value <= 1.0:
        raise ValueError(f"MI fraction must be in (0, 1], got {fraction!r}")
    percentage = int(round(value * 100.0))
    if not np.isclose(value, percentage / 100.0, rtol=0.0, atol=1e-9):
        raise ValueError(
            "MI fractions must be representable as whole percentage points "
            f"for frozen split keys, got {fraction!r}"
        )
    return f"mi_{percentage:03d}"


def joint_strata(y: np.ndarray, runs: np.ndarray) -> np.ndarray:
    return np.asarray([f"{run}:{int(label)}" for run, label in zip(runs, y)])


def make_outer_folds(trials: TrialSet, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    strata = joint_strata(trials.y, trials.runs)
    _, counts = np.unique(strata, return_counts=True)
    if len(counts) == 0 or int(counts.min()) < n_splits:
        raise ValueError(
            f"{trials.subject}: every run x class stratum needs at least {n_splits} trials; "
            f"minimum is {int(counts.min()) if len(counts) else 0}"
        )
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(train.astype(np.int64), test.astype(np.int64)) for train, test in splitter.split(trials.x, strata)]


def _balanced_nested_order(indices: np.ndarray, strata: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    queues: dict[str, list[int]] = {}
    for name in sorted(np.unique(strata[indices])):
        values = indices[strata[indices] == name].copy()
        rng.shuffle(values)
        queues[str(name)] = values.tolist()

    order: list[int] = []
    while any(queues.values()):
        names = [name for name, values in queues.items() if values]
        rng.shuffle(names)
        for name in names:
            order.append(queues[name].pop(0))
    result = np.asarray(order, dtype=np.int64)
    # The minimum 5%/10% calibration budget is four trials for this dataset.
    # A random ordering of run×class strata can otherwise put three or four
    # trials from one class in that prefix, making the registered inner split
    # impossible.  Repair only the first four positions while preserving the
    # one-to-one order and therefore the nested-prefix property.
    if len(result) >= 4:
        labels = np.asarray(
            [int(str(strata[index]).rsplit(":", 1)[-1]) for index in result],
            dtype=np.int64,
        )
        for label in (0, 1):
            if int(np.sum(labels[:4] == label)) < 2:
                replacement = np.flatnonzero(labels[4:] == label)
                if len(replacement) == 0:
                    continue
                missing_position = int(np.flatnonzero(labels[:4] != label)[0])
                replacement_position = int(replacement[0]) + 4
                result[missing_position], result[replacement_position] = (
                    result[replacement_position],
                    result[missing_position],
                )
                labels[missing_position], labels[replacement_position] = (
                    labels[replacement_position],
                    labels[missing_position],
                )
    return result


def calibration_size(n_available: int, fraction: float, n_classes: int = 2) -> int:
    if not 0 < fraction <= 1:
        raise ValueError(f"MI fraction must be in (0, 1], got {fraction}")
    requested = int(math.floor(n_available * fraction + 0.5))
    return min(n_available, max(2 * n_classes, requested))


def train_validation_indices(
    selected: np.ndarray,
    y: np.ndarray,
    validation_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    selected = np.asarray(selected, dtype=np.int64)
    labels = y[selected]
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) < 2 or int(counts.min()) < 2:
        raise ValueError("Calibration subset needs at least two examples from each class")
    validation_size = max(len(classes), int(math.ceil(len(selected) * validation_fraction)))
    validation_size = min(validation_size, len(selected) - len(classes))
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=validation_size, random_state=seed)
    fit_local, validation_local = next(splitter.split(np.zeros(len(selected)), labels))
    return selected[fit_local], selected[validation_local]


def epoch_selection_folds(
    selected: np.ndarray,
    y: np.ndarray,
    n_splits: int,
    seed: int,
) -> list[dict[str, list[int]]]:
    selected = np.asarray(selected, dtype=np.int64)
    labels = np.asarray(y, dtype=np.int64)[selected]
    _, counts = np.unique(labels, return_counts=True)
    if len(counts) < 2 or int(counts.min()) < n_splits:
        raise ValueError(
            f"Epoch-selection CV needs {n_splits} examples per class; minimum is "
            f"{int(counts.min()) if len(counts) else 0}"
        )
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    result: list[dict[str, list[int]]] = []
    for fit_local, validation_local in splitter.split(np.zeros(len(selected)), labels):
        result.append(
            {
                "fit": selected[fit_local].tolist(),
                "validation": selected[validation_local].tolist(),
            }
        )
    return result


def build_subject_split(config: dict[str, Any], trials: TrialSet) -> dict[str, Any]:
    base_seed = int(config["split_seed"])
    subject_seed = derive_seed(base_seed, trials.subject)
    n_splits = int(config["outer_folds"])
    fractions = [float(value) for value in config["mi_fractions"]]
    strata = joint_strata(trials.y, trials.runs)
    folds = make_outer_folds(trials, n_splits=n_splits, seed=subject_seed)

    result: dict[str, Any] = {
        "protocol_version": config["protocol_version"],
        "subject": trials.subject,
        "seed": subject_seed,
        "stratification": "run_x_class",
        "trial_ids": trials.trial_ids.tolist(),
        "labels": trials.y.tolist(),
        "runs": trials.runs.tolist(),
        "dataset_manifest": frozen_dataset_manifest(config, trials),
        "folds": [],
    }
    seen_test: list[int] = []
    for fold, (outer_train, outer_test) in enumerate(folds):
        fold_seed = derive_seed(base_seed, trials.subject, fold)
        order = _balanced_nested_order(outer_train, strata, fold_seed)
        calibration: dict[str, Any] = {}
        previous: set[int] = set()
        for fraction_index, fraction in enumerate(fractions):
            size = calibration_size(len(order), fraction)
            selected = order[:size]
            current = set(selected.tolist())
            if not previous.issubset(current):
                raise AssertionError("MI calibration subsets must be nested")
            fit, validation = train_validation_indices(
                selected,
                trials.y,
                validation_fraction=float(config["validation_fraction"]),
                seed=derive_seed(base_seed, trials.subject, fold, fraction_index),
            )
            key = fraction_key(fraction)
            low_budget = config.get("low_budget_epoch_selection", {})
            threshold = float(low_budget.get("maximum_mi_fraction", 0.0))
            if fraction <= threshold:
                per_fraction_folds = low_budget.get("inner_folds_by_fraction", {})
                inner_n_splits = int(
                    per_fraction_folds.get(
                        fraction_key(fraction),
                        low_budget.get("inner_folds", 3),
                    )
                )
                epoch_selection = {
                    "mode": "stratified_kfold",
                    "n_splits": inner_n_splits,
                    "folds": epoch_selection_folds(
                        selected,
                        trials.y,
                        n_splits=inner_n_splits,
                        seed=(derive_seed(base_seed, trials.subject, fold, fraction_index) + 701) % (2**31 - 1),
                    ),
                }
            else:
                epoch_selection = {
                    "mode": "holdout",
                    "n_splits": 1,
                    "folds": [{"fit": fit.tolist(), "validation": validation.tolist()}],
                }
            calibration[key] = {
                "fraction": fraction,
                "n_selected": int(len(selected)),
                "selected": selected.tolist(),
                "fit": fit.tolist(),
                "validation": validation.tolist(),
                "epoch_selection": epoch_selection,
            }
            previous = current

        if set(outer_train.tolist()) & set(outer_test.tolist()):
            raise AssertionError("Outer train/test overlap")
        seen_test.extend(outer_test.tolist())
        result["folds"].append(
            {
                "fold": fold,
                "outer_train": outer_train.tolist(),
                "outer_test": outer_test.tolist(),
                "calibration": calibration,
            }
        )

    if sorted(seen_test) != list(range(len(trials.y))):
        raise AssertionError("Every trial must occur in exactly one outer test fold")
    return result


def validate_subject_split(split: dict[str, Any]) -> None:
    n_trials = len(split["trial_ids"])
    manifest = split.get("dataset_manifest")
    if not isinstance(manifest, dict) or not manifest.get("manifest_sha256"):
        raise ValueError("Frozen split lacks a complete dataset manifest")
    if manifest.get("trial_ids") != split["trial_ids"]:
        raise ValueError("Dataset manifest trial IDs differ from the split")
    if manifest.get("labels") != split["labels"] or manifest.get("runs") != split["runs"]:
        raise ValueError("Dataset manifest labels/runs differ from the split")
    if int(manifest.get("n_trials", 0)) != n_trials:
        raise ValueError("Dataset manifest trial count differs from the split")
    all_test: list[int] = []
    for fold in split["folds"]:
        train = set(fold["outer_train"])
        test = set(fold["outer_test"])
        if train & test:
            raise ValueError(f"Fold {fold['fold']} has train/test overlap")
        all_test.extend(test)
        previous: set[int] = set()
        for item in sorted(fold["calibration"].values(), key=lambda value: value["fraction"]):
            selected = set(item["selected"])
            fit = set(item["fit"])
            validation = set(item["validation"])
            if not selected <= train:
                raise ValueError("Calibration trial outside outer training fold")
            if fit & validation or fit | validation != selected:
                raise ValueError("Invalid fit/validation partition")
            if not previous <= selected:
                raise ValueError("Calibration subsets are not nested")
            epoch_selection = item.get("epoch_selection")
            if not isinstance(epoch_selection, dict) or not epoch_selection.get("folds"):
                raise ValueError("Calibration entry lacks epoch-selection folds")
            validation_seen: list[int] = []
            for inner in epoch_selection["folds"]:
                inner_fit = set(inner["fit"])
                inner_validation = set(inner["validation"])
                if inner_fit & inner_validation or inner_fit | inner_validation != selected:
                    raise ValueError("Invalid epoch-selection fold")
                validation_seen.extend(inner_validation)
            if epoch_selection["mode"] == "stratified_kfold":
                if sorted(validation_seen) != sorted(selected):
                    raise ValueError("Inner validation folds must cover every selected trial exactly once")
            previous = selected
    if sorted(all_test) != list(range(n_trials)):
        raise ValueError("Outer tests do not form a one-time partition of all trials")
