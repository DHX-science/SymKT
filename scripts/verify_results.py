"""Check protocol coverage, effect directions and multiplicity corrections."""

import csv
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import false_discovery_control

ROOT = Path(__file__).resolve().parents[1] / "results"
SIZES = dict(A=104, B=104, C=31, D=9, E=54, F=54)
BUDGETS = dict(A=(20, 40, 60, 80, 100), B=(20, 40, 60, 80, 100),
               C=(25, 50, 75, 100), D=(6, 12, 18, 24, 30))
BUDGETS["E"] = BUDGETS["F"] = BUDGETS["D"]
ENCODERS = ("eegnet", "eegconformer", "eegnex", "eegtcnet", "atcnet", "msvtnet")
NEURAL = ("mi_only", "joint", "ea", "finetune", "cdan", "dann", "deep_coral")
ACCURACY = {
    "A": [77.15, 79.04, 79.76, 80.26, 79.75],
    "B": [76.35, 77.93, 78.44, 79.88, 79.84],
    "C": [76.02, 75.97, 75.54, 76.40],
    "D": [71.11, 72.22, 73.33, 74.31, 74.72],
    "E": [66.53, 68.01, 67.78, 68.47, 68.75],
    "F": [79.86, 80.56, 81.06, 80.69, 80.93],
}


def read(name, count, keys):
    with (ROOT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != count or len({tuple(r[k] for k in keys.split()) for r in rows}) != count:
        raise ValueError(f"{name} requires {count} unique rows keyed by {keys}")
    for row in rows:
        if "ci_low" in row and not float(row["ci_low"]) <= float(row["ci_high"]):
            raise ValueError(f"Invalid interval in {name}")
        if "low" in row and not float(row["low"]) <= float(row["high"]):
            raise ValueError(f"Invalid interval in {name}")
    return rows


def check_bh(rows):
    p = [float(r["p"]) for r in rows]
    q = [float(r["q"]) for r in rows]
    np.testing.assert_allclose(q, false_discovery_control(p), atol=1e-14)


def benchmark():
    expected = set()
    contrasts = set()
    for setting, budgets in BUDGETS.items():
        for budget, method in product(budgets, (*NEURAL, "fbcsp_lda", "SymKT")):
            key = setting, "eegnet", budget, method
            expected.add(key)
            if method != "SymKT":
                contrasts.add(("benchmark", *key))
    for encoder, budget, method in product(ENCODERS, (6, 12, 30), (*NEURAL, "SymKT")):
        key = "E", encoder, budget, method
        expected.add(key)
        if method != "SymKT":
            contrasts.add(("encoders", *key))

    means = {}
    for row in read("table_values", 381, "setting backbone budget item"):
        setting, encoder = row["setting"], row["backbone"]
        key = setting, encoder, int(row["budget"]), row["item"]
        expected.remove(key)
        if row["table"] != ("main" if encoder == "eegnet" else "encoders"):
            raise ValueError(f"Wrong table at {key}")
        if int(row["n"]) != SIZES[setting]:
            raise ValueError(f"Wrong sample size at {key}")
        if any(not 0 <= float(row[k]) <= 100 for k in ("mean", "sd", "macro_f1", "macro_f1_sd")):
            raise ValueError(f"Out-of-range metric at {key}")
        means[key] = float(row["mean"])
    for setting, budgets in BUDGETS.items():
        observed = [round(means[setting, "eegnet", b, "SymKT"], 2) for b in budgets]
        np.testing.assert_equal(observed, ACCURACY[setting])

    families = {}
    for row in read("paired_tests", 358, "family setting backbone budget right"):
        family, setting, encoder = row["family"], row["setting"], row["backbone"]
        key = setting, encoder, int(row["budget"])
        contrasts.remove((family, *key, row["right"]))
        if row["left"] != "SymKT" or int(row["n"]) != SIZES[setting]:
            raise ValueError(f"Incorrect paired sample at {key}")
        difference = means[(*key, "SymKT")] - means[(*key, row["right"])]
        np.testing.assert_allclose(float(row["mean_pp"]), difference, atol=1e-9)
        families.setdefault((setting, family), []).append(row)
    for group in families.values():
        check_bh(group)
    return means


def check_classes(means):
    counts = {}
    for row in read("bci_class_confusions", 45, "budget method"):
        budget, method = int(row["budget"]), row["method"]
        matrix = np.array([[int(row[i + j]) for j in "LRFT"] for i in "LRFT"])
        np.testing.assert_equal(matrix.sum(1), [180] * 4)
        np.testing.assert_allclose(100 * matrix.trace() / matrix.sum(), means["D", "eegnet", budget, method])
        for label, value in zip(("left", "right", "feet", "tongue"), matrix.diagonal()):
            counts[budget, method, label] = value
    paired = read("bci_class_paired", 160, "budget true_class baseline")
    check_bh(paired)
    for row in paired:
        budget, label = int(row["budget"]), row["true_class"]
        gap = counts[budget, "SymKT", label] - counts[budget, row["baseline"], label]
        np.testing.assert_allclose(float(row["symkt_minus_baseline_pp"]), gap * 100 / 180, atol=1e-9)


def check_controls():
    readouts = read("readout_tests", 35, "budget comparator")
    check_bh(readouts)
    repeated = {(r["budget"], r["comparator"]): r for r in readouts}
    ablations = read("paired_ablation", 56, "setting control")
    for family in ("4", "48"):
        check_bh([r for r in ablations if r["family"] == family])
    for row in ablations:
        effect = float(row["reference_mean"]) - float(row["control_mean"])
        np.testing.assert_allclose(float(row["delta_pp"]), effect, atol=1e-9)
        if row["family"] == "35":
            check_repeated(row, repeated["0.2", row["control"]])
    calibration = read("calibration_tests", 18, "protocol budget")
    for name in ("eegmmidb_run", "lajtos_trial", "lajtos_run"):
        check_bh([r for r in calibration if r["protocol"] == name])
    for row in calibration:
        if row["protocol"] == "eegmmidb_trial":
            check_repeated(row, repeated[row["budget"], "source_only_structured"])


def check_repeated(row, comparison):
    for key in ("delta_pp", "ci_low", "ci_high", "p", "q"):
        np.testing.assert_allclose(float(row[key]), float(comparison[key]), atol=1e-10)


def main():
    check_classes(benchmark())
    check_controls()
    for name, count, keys in [
        ("sensitivity", 60, "axis value budget"), ("friedman", 15, "axis budget"),
        ("physiology_tests", 18, "cohort contrast detail"),
        ("occlusion_tests", 11, "cohort contrast detail"),
    ]:
        check_bh(read(name, count, keys))
    windows = read("time_windows", 2, "window")
    np.testing.assert_equal({r["window"]: round(float(r["delta_pp"]), 2) for r in windows},
                            {"same": 2.18, "nonoverlap": 0.77})
    pairs = read("electrode_pairs", 71, "dataset pair")
    for dataset, n in [("EEGMMIDB", 27), ("Lajtos 2023", 13), ("BCI IV 2a", 8), ("OpenBMI", 23)]:
        channels = [ch for r in pairs if r["dataset"] == dataset for ch in r["pair"].split("/")]
        if len(channels) != 2 * n or len(set(channels)) != 2 * n:
            raise ValueError(f"Invalid electrode pairs for {dataset}")
    print("Verified 261 main and 120 additional encoder rows, 358 paired comparisons, "
          "class results, ablations and supplementary summaries.")


if __name__ == "__main__":
    main()
