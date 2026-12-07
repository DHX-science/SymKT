"""Validate the frozen OpenBMI cross-session participant allocations."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EXPECTED_BUDGETS = {"6": 12, "12": 24, "30": 60}


def main():
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    reference = json.loads((ROOT / "reference_splits.json").read_text(encoding="utf-8"))
    expected_subjects = {f"cross_session/{subject}" for subject in range(1, 55)}
    actual_subjects = {key for key in reference if key.startswith("cross_session/")}
    if actual_subjects != expected_subjects:
        raise ValueError("reference split file must contain all 54 cross-session subjects")
    if config["budgets"] != [6, 12, 30]:
        raise ValueError(f"unexpected MI budgets: {config['budgets']}")

    for subject in range(1, 55):
        key = f"cross_session/{subject}"
        row = reference[key]
        if row["source_sessions"] != [[subject, 1]]:
            raise ValueError(f"source session mismatch for {key}")
        query = set(row["query"])
        if len(query) != 40:
            raise ValueError(f"expected 40 fixed query trials for {key}")
        previous = set()
        for budget, count in EXPECTED_BUDGETS.items():
            support = set(row["supports"][budget])
            if len(support) != count:
                raise ValueError(f"support size mismatch for {key}, budget {budget}")
            if support & query:
                raise ValueError(f"query/support overlap for {key}, budget {budget}")
            if not previous <= support:
                raise ValueError(f"supports are not nested for {key}, budget {budget}")
            previous = support

    print("Protocol OK: 54 subjects, Session 1 to Session 2, 40 fixed query trials,")
    print("nested budgets 6/12/30 per class, and no query/support overlap.")


if __name__ == "__main__":
    main()
