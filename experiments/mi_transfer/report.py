"""Export participant metrics and prespecified paired accuracy tests per complete setting."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from symkt.evaluation import signed_rank_p
from sklearn.metrics import confusion_matrix, f1_score

from eegmmidb_within.backbone_choice import NAMES
from benchmark import METHODS, CLASSIC, PEOPLE, HERE, BCI_PEOPLE, BCI_SETTINGS, source_sessions, select_backbones
from openbmi_task.io import read_json


def report(root,setting,backbone="eegnet"):
    select_backbones(setting, [backbone])
    base=root/"formal"/setting
    if setting in BCI_SETTINGS:
        base=base/backbone
    methods=[m for m in METHODS if backbone=="eegnet" or m not in (*CLASSIC,"source_only_network")]
    rows=[]
    source_rows=[]
    budgets=read_json(HERE/"config.json")["budgets"]
    cohort = BCI_PEOPLE if setting in BCI_SETTINGS else PEOPLE
    names = ["left","right","feet","tongue"] if setting in BCI_SETTINGS else ["left","right"]
    recalls = [f"{c}_recall" for c in names]
    cells = [f"{a[0].upper()}{b[0].upper()}" for a in names for b in names]
    for person in cohort:
        fold=base/f"S{person:02d}"
        manifest=read_json(fold/"fold.json")
        if manifest["smoke"] or manifest["setting"]!=setting or manifest["subject"]!=person:
            raise ValueError(f"Invalid fold {fold}")
        if setting=="bci2a_loso":
            sources = [tuple(v) for v in manifest["source_sessions"]]
            if (sources != source_sessions(setting,person) or manifest["target_session"] != [person,2]
                    or manifest["backbone"]!=backbone or len(set(manifest["query"]))!=80):
                raise ValueError(f"Invalid BCI LOSO allocation {fold}")
        if backbone=="eegnet":
            source=read_json(fold/"source_evaluation.json")
            if source["identity"]!=manifest["identity"] or source["query_ids"]!=manifest["query"]:
                raise ValueError(f"Invalid source evaluation {fold}")
            source_rows.append(dict(subject=person,full=source["accuracy_full"],query=source["accuracy_query"]))
        for budget in budgets:
            cell=read_json(fold/f"budget_{budget}.json")
            if (cell["identity"]!=manifest["identity"] or cell["query_ids"]!=manifest["query"]
                    or cell["support_ids"]!=manifest["supports"][str(budget)] or set(cell["scores"])!=set(methods)):
                raise ValueError(f"Invalid cell {fold} {budget}")
            for method,score in cell["scores"].items():
                y=cell["y_true"]
                prediction=np.argmax(score,axis=1) if setting in BCI_SETTINGS else np.array(score)>=0
                cm=confusion_matrix(y,prediction,labels=range(len(names)))
                recall=cm.diagonal()/cm.sum(1)
                rows.append(dict(subject=person,budget=budget,method=method,accuracy=np.mean(prediction==y),
                            macro_f1=f1_score(y,prediction,average="macro"),balanced_accuracy=recall.mean(),
                            **dict(zip(recalls,recall)),**dict(zip(cells,cm.ravel()))))
    if source_rows:
        pure=pd.DataFrame(source_rows).set_index("subject")
        pure.to_csv(base/"source_only_participants.csv")
        pure.agg(["mean","std"]).to_csv(base/"source_only_summary.csv")
    frame=pd.DataFrame(rows)
    frame.to_csv(base/"participant_metrics.csv",index=False)
    frame.groupby(["method","budget"])[["accuracy","macro_f1","balanced_accuracy",*recalls]].agg(["mean","std"]).to_csv(base/"summary.csv")
    frame.groupby(["method","budget"])[cells].sum().to_csv(base/"confusions.csv")
    tests=[]
    draws=np.random.default_rng(6101).integers(0,len(cohort),(10000,len(cohort)))
    for budget,block in frame.groupby("budget"):
        acc=block.pivot(index="subject",columns="method",values="accuracy")
        for method in methods:
            if method in ("task","ts_source","fbcsp_source","source_only_network"):
                continue
            delta=np.round((acc.task-acc[method]).to_numpy()*100,10)
            ci=np.quantile(delta[draws].mean(1),[.025,.975])
            p=signed_rank_p(delta)
            tests.append(dict(budget=budget,baseline=method,family="additional" if method in CLASSIC and method != "fbcsp_lda" else "benchmark",
                          mean_pp=delta.mean(),ci_low=ci[0],ci_high=ci[1],p=p,n=len(delta)))
    stats=pd.DataFrame(tests)
    stats["q"]=stats.groupby("family")["p"].transform(lambda v:false_discovery_control(v,method="bh"))
    stats.to_csv(base/"paired_accuracy.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--setting",choices=("cross_session","loso",*BCI_SETTINGS),required=True)
    parser.add_argument("--backbones",nargs="+",choices=NAMES)
    args=parser.parse_args()
    try:
        networks = select_backbones(args.setting, args.backbones)
    except ValueError as exc:
        parser.error(str(exc))
    for name in networks:
        report(args.output,args.setting,name)
