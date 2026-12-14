"""Build the manuscript benchmark tables from participant accuracy and macro-F1."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from summarize_ablation import paired
from verify_results import BUDGETS, ENCODERS, NEURAL, SIZES


def summarize(data):
    keys = ["setting", "backbone", "budget", "method"]
    if data.duplicated(keys + ["subject"]).any() or data[keys + ["subject"]].isna().any().any():
        raise ValueError("Expected a single result per participant and condition")
    for metric in ("accuracy", "macro_f1"):
        if not data[metric].between(0, 100).all():
            raise ValueError(f"Invalid {metric} percentage")
    data = data[(data.method != "fbcsp_lda") | (data.backbone == "eegnet")]
    summary = data.groupby(keys, as_index=False).agg(
        n=("subject", "size"), mean=("accuracy", "mean"), sd=("accuracy", "std"),
        macro_f1=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
    ).rename(columns={"method": "item"})
    summary.insert(0, "table", np.where(summary.backbone == "eegnet", "main", "encoders"))
    if len(summary) != 381:
        raise ValueError("Expected all six settings and the OpenBMI encoder benchmark")
    comparisons = []
    for setting, budgets in BUDGETS.items():
        subset = data[data.setting == setting]
        subjects = sorted(subset.subject.unique())
        if len(subjects) != SIZES[setting]:
            raise ValueError(f"Unexpected participant count for {setting}")
        for encoder in ENCODERS if setting == "E" else ["eegnet"]:
            for budget in budgets if encoder == "eegnet" else (6, 12, 30):
                group = subset[(subset.backbone == encoder) & (subset.budget == budget)]
                scores = group.pivot(index="subject", columns="method", values="accuracy")
                baselines = (*NEURAL, "fbcsp_lda") if encoder == "eegnet" else NEURAL
                if (scores.index.tolist() != subjects or scores.isna().any().any()
                        or set(scores.columns) != {"SymKT", *baselines}):
                    raise ValueError(f"Incomplete pairs for {setting}, {encoder}, {budget}")
                for method in baselines:
                    test = paired(scores.SymKT, scores[method], digits=10)
                    row = dict(setting=setting, backbone=encoder, budget=budget,
                               left="SymKT", right=method, n=len(scores), mean_pp=test["delta_pp"],
                               ci_low=test["ci_low"], ci_high=test["ci_high"], p=test["p"])
                    if encoder == "eegnet":
                        comparisons.append(dict(family="benchmark", **row))
                    if setting == "E" and budget in (6, 12, 30) and method in NEURAL:
                        comparisons.append(dict(family="encoders", **row))
    tests = pd.DataFrame(comparisons)
    tests["q"] = tests.groupby(["setting", "family"]).p.transform(
        lambda p: false_discovery_control(p.to_numpy()))
    return summary, tests


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("participants", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    summary, tests = summarize(pd.read_csv(args.participants))
    args.output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output / "table_values.csv", index=False)
    tests.to_csv(args.output / "paired_tests.csv", index=False)
