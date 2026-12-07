"""Generate paired results for the recovered fixed-support EEGNet baselines."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, false_discovery_control

HERE = Path(__file__).resolve().parent
COUNTS = ["tn","fp","fn","tp"]
KEYS = ["setting","method","subject","budget"]


def scores(counts):
    tn, fp, fn, tp = (counts[c] for c in COUNTS)
    left, right = tn/(tn+fp), tp/(tp+fn)
    return counts.assign(accuracy=(tn+tp)/(tn+fp+fn+tp), recall_left=left, recall_right=right,
                         balanced_accuracy=(left+right)/2, macro_f1=tn/(2*tn+fp+fn)+tp/(2*tp+fp+fn))


def report(pred=None, dest=HERE):
    if pred is None:
        pred = pd.read_csv(HERE/"predictions.csv.gz")
    for i,c in enumerate(COUNTS):
        pred[c] = ((2*pred.truth+pred.prediction)==i).astype(int)
    cells = pred.groupby(KEYS+["fold"])[COUNTS].sum()
    if len(cells)!=6440 or not (cells.groupby(KEYS).size()==5).all():
        raise ValueError("Incomplete fold grid")
    pooled = scores(cells.groupby(KEYS).sum())
    metrics = ["accuracy","macro_f1","balanced_accuracy","recall_left","recall_right"]
    matched = scores(cells).groupby(KEYS)[metrics].mean()
    matched.to_csv(dest/"participant_fold_mean.csv")
    pooled.to_csv(dest/"participant_pooled.csv")
    pooled.groupby(["setting","method","budget"])[COUNTS].sum().to_csv(dest/"confusions.csv")
    for name, data in [("fold_mean",matched),("pooled",pooled)]:
        summary=data.groupby(["setting","method","budget"])[metrics].agg(["mean","std"])
        summary.columns=["_".join(c) for c in summary.columns]
        summary.to_csv(dest/f"summary_{name}.csv")
    reference=pd.read_csv(HERE.parent/"ABC_classical/task_reference.csv")
    pairs=matched.reset_index().merge(reference, on=["setting","subject","budget"],suffixes=("_base","_task"),
                                     validate="many_to_one",how="left")
    tests=[]
    for (key,method,budget),block in pairs.groupby(["setting","method","budget"]):
        delta=(100*(block.accuracy_task-block.accuracy_base)).round(10).to_numpy()
        n=len(delta)
        if not np.isfinite(delta).all() or n!={"A":104,"C":31}[key]:
            raise ValueError("Incomplete paired cohort")
        draw=np.random.default_rng(6101).integers(n,size=(10000,n))
        lo,hi=np.quantile(delta[draw].mean(1),[.025,.975])
        p=wilcoxon(delta,alternative="two-sided",method="approx").pvalue if delta.any() else 1.
        tests.append(dict(setting=key,method=method,budget=budget,n=n,task_minus_baseline_pp=delta.mean(),
                          ci_low=lo,ci_high=hi,p=p,wins=sum(delta>0),ties=sum(delta==0),losses=sum(delta<0)))
    stats=pd.DataFrame(tests)
    stats["q_new_baselines"]=stats.groupby("setting").p.transform(lambda s:false_discovery_control(s,method="bh"))
    stats.to_csv(dest/"paired_accuracy.csv",index=False)
    old=pd.read_csv(HERE/"previous_six_methods.csv")
    additions=pd.read_csv(dest/"summary_pooled.csv")
    additions=additions.rename(columns={"accuracy_mean":"accuracy","macro_f1_mean":"macro_f1","macro_f1_std":"macro_f1_sd","accuracy_std":"accuracy_sd"})
    additions["budget"]=additions.budget/100
    additions["method"]=additions.method.map({"eegnet_ea":"EA","eegnet_mi_only":"MI-only"})
    cols=["accuracy","macro_f1","accuracy_sd","macro_f1_sd"]
    additions[cols]=100*additions[cols]
    matrix=pd.concat([old,additions[old.columns]],ignore_index=True)
    if not (matrix.groupby(["setting","budget"]).method.nunique()==8).all() or len(matrix)!=72:
        raise ValueError("Incomplete main table")
    matrix.sort_values(["setting","budget","method"]).to_csv(dest/"eight_methods.csv",index=False)


if __name__=="__main__":
    report()
