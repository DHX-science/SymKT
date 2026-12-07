"""Within-support and source splits from the manuscript A/C protocol."""
import math
import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit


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

def target_selection(labels, fraction, seed, cfg):
    selected = np.arange(len(labels))
    fit, valid = train_validation_indices(selected, labels, cfg["validation_fraction"], seed)
    plan = cfg["low_budget_epoch_selection"]
    if fraction > plan["maximum_mi_fraction"]:
        return fit, valid, None
    inner = epoch_selection_folds(selected, labels, plan["inner_folds"], (seed + 701) % (2**31 - 1))
    return fit, valid, [(np.asarray(row["fit"]), np.asarray(row["validation"])) for row in inner]
