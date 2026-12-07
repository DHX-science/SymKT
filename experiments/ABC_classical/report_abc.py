"""Summarize complete fixed-support cohorts and compare against the paper's EEGNet TASK."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, wilcoxon

from run_abc import CATALOG, HERE, METHODS, PRIMARY, cell_path, check_cell

METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "recall_left", "recall_right")
CELLS = ("tn", "fp", "fn", "tp")


def metrics(cm):
    recall = np.diag(cm) / cm.sum(axis=1)
    return np.array([cm.trace() / cm.sum(), recall.mean(),
                     (2 * np.diag(cm) / (cm.sum(0) + cm.sum(1))).mean(), *recall])


def participant(output, setting, person, entry, stamp):
    counts = {}
    warnings_log = []
    for fold in entry["folds"]:
        for budget in fold["support"]:
            path = cell_path(output, setting, person, fold["fold"], budget)
            cell = json.loads(path.read_text())
            check_cell(cell, entry, fold, budget, setting, person, stamp)
            if stamp is None:
                stamp = cell["identity"]
            for msg in cell["warnings"]:
                warnings_log.append(dict(subject=person, fold=fold["fold"], budget=int(budget), warning=msg))
            truth = np.asarray(cell["truth"])
            for method, score in cell["scores"].items():
                pred = np.asarray(score) >= 0
                cm = np.bincount(2 * truth + pred, minlength=4).reshape(2, 2)
                counts.setdefault((int(budget), method), []).append(cm)
    rows = []
    for (budget, method), folds in counts.items():
        pooled = sum(folds)
        scores = metrics(pooled) if setting == "B" else np.mean([metrics(cm) for cm in folds], axis=0)
        rows.append(dict(subject=person, budget=budget, method=method, **dict(zip(METRICS, scores)),
                         **dict(zip(CELLS, pooled.ravel()))))
    return rows, stamp, warnings_log


def paired(frame, reference):
    tests = []
    for budget, group in frame.groupby("budget"):
        pivot = group.pivot(index="subject", columns="method", values="accuracy").sort_index()
        task = reference.loc[reference.budget == budget].set_index("subject").accuracy.sort_index()
        if not task.index.equals(pivot.index):
            raise ValueError("Incomplete paired TASK cohort")
        draws = np.random.default_rng(6101).integers(len(task), size=(10000, len(task)))
        for method in PRIMARY:
            diff = np.round(100 * (task - pivot[method]).to_numpy(), 10)
            p = float(wilcoxon(diff, alternative="two-sided", method="approx").pvalue) if diff.any() else 1.
            ci = np.quantile(diff[draws].mean(axis=1), [.025, .975])
            tests.append(dict(budget=budget, comparator=method, n=len(task), mean_difference_pp=diff.mean(),
                              ci_low_pp=ci[0], ci_high_pp=ci[1], p=p, wins=sum(diff>0),
                              ties=sum(diff==0), losses=sum(diff<0)))
    tests = pd.DataFrame(tests)
    tests["q_bh"] = false_discovery_control(tests.p.to_numpy(), method="bh")
    return tests


def report(output, setting, preview=False, reference_path=None):
    cohort = CATALOG[setting]
    rows, diagnostics = [], []
    stamp = None
    for person, entry in cohort.items():
        if preview and not all(cell_path(output, setting, person, f["fold"], b).exists()
                               for f in entry["folds"] for b in f["support"]):
            continue
        data, stamp, messages = participant(output, setting, person, entry, stamp)
        rows.extend(data)
        diagnostics.extend(messages)
    if not rows:
        raise ValueError(f"{setting}: no participants with every fold and budget")
    frame = pd.DataFrame(rows)
    dest = output / setting / ("preview" if preview else "report")
    dest.mkdir(parents=True, exist_ok=True)
    frame.to_csv(dest / "participant_metrics.csv", index=False)
    groups = frame.groupby(["budget", "method"])
    summary = groups[list(METRICS)].agg(["mean", "std"])
    summary.columns = ["_".join(col) for col in summary.columns]
    summary["n"] = groups.size()
    summary.to_csv(dest / "summary.csv")
    groups[list(CELLS)].sum().to_csv(dest / "confusions.csv")
    pd.DataFrame(diagnostics, columns=["subject","fold","budget","warning"]).to_csv(dest / "warnings.csv", index=False)
    if not preview and reference_path is not None:
        reference = pd.read_csv(reference_path)
        paired(frame, reference[reference.setting == setting]).to_csv(dest / "paired_accuracy.csv", index=False)
    print(f"{setting}: {frame.subject.nunique()}/{len(cohort)} participants -> {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--settings", nargs="+", choices=list(CATALOG), default=list(CATALOG))
    parser.add_argument("--preview", action="store_true", help="Descriptive summary of complete participants only")
    parser.add_argument("--symkt-reference", type=Path, help="Optional participant-level SymKT CSV for paired tests")
    args = parser.parse_args()
    for setting in args.settings:
        report(args.output, setting, args.preview, args.symkt_reference)
