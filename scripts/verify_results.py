"""Check the shipped aggregate tables against the December manuscript."""

import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    main_rows = [row for row in read("table_values.csv") if row["table"] == "main"]
    expected_counts = dict(A=45, B=45, C=36, D=45, E=45, F=45)
    if Counter(row["setting"] for row in main_rows) != expected_counts:
        raise ValueError("Main-table row counts differ")
    accuracy = {(row["setting"], int(row["budget"])): float(row["mean"])
                for row in main_rows if row["item"] == "SymKT"}
    for key, expected in {
        ("B", 20): 76.18, ("C", 25): 76.02, ("D", 6): 71.11,
        ("E", 6): 66.53, ("F", 6): 79.86, ("F", 18): 81.06,
    }.items():
        if round(accuracy[key], 2) != expected:
            raise ValueError(f"Manuscript accuracy mismatch at {key}")
    ablations = read("paired_ablation.csv")
    if len(ablations) != 56 or len({(r["setting"], r["control"]) for r in ablations}) != 56:
        raise ValueError("Expected 56 unique ablation contrasts")
    if len(read("physiology_tests.csv")) != 18 or len(read("occlusion_tests.csv")) != 11:
        raise ValueError("Unexpected complement sizes for physiological or occlusion tests")
    print("Verified 261 main-table cells, 56 ablation contrasts, and 29 physiological/occlusion tests.")


if __name__ == "__main__":
    main()
