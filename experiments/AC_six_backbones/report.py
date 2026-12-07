"""Export six-backbone accuracy, enforcing the manuscript budgets and complete cohorts."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import numpy as np
import pandas as pd
from train_missing import HERE, CAT, BONES, BUDGETS_BY_BONE, LEGACY_CODE, path_for, validate, fingerprint

NETWORKS=("eegnet","eegconformer","eegnex","eegtcnet","atcnet","msvtnet")
METHODS=("TASK","mi_only","joint","ea","finetune","cdan","dann","deep_coral")


def report(root, preview, archive, prediction_archive=None):
    data=pd.read_csv(archive)
    archived = (data.setting=="A") & (data.backbone=="eegnet") & (data.method=="mi_only")
    data=data.loc[~archived].copy()
    rerun_trials=[]
    extra=[]
    code=fingerprint()
    identities={}
    for bone in BONES:
        for pct in BUDGETS_BY_BONE[bone]:
            for person in CAT:
                correct=total=0
                for fold in range(5):
                    path=path_for(root/"formal",person,bone,pct,fold)
                    if preview and not path.exists():
                        break
                    cell=json.loads(path.read_bytes())
                    stamp=dict(cell["identity"])
                    if bone != "eegnet" and stamp["code"]==LEGACY_CODE:
                        stamp["code"]=code
                    if stamp["smoke"] or stamp["code"]!=code:
                        raise ValueError("Different code or smoke output")
                    identity=identities.setdefault(bone,stamp)
                    validate(cell,person,bone,pct,fold,identity)
                    y=np.array(cell["truth"])
                    correct+=sum(np.argmax(cell["probability"],axis=1)==y)
                    total+=len(y)
                    if bone=="eegnet" and not preview:
                        prob=np.asarray(cell["probability"])
                        for trial,truth,pred,right in zip(cell["query_ids"],y,prob.argmax(1),prob[:,1]):
                            rerun_trials.append(("A","eegnet_mi_only",person,pct,fold,trial,truth,pred,right,cell["seed"]))
                else:
                    extra.append(dict(setting="A",backbone=bone,method="mi_only",mi_fraction=pct/100,
                                      subject=person,accuracy=correct/total,source="train_missing"))
    if extra:
        data=pd.concat([data,pd.DataFrame(extra)],ignore_index=True)
    # The six-encoder table uses the three registered common A budgets.
    data=data.loc[(data.setting!="A") | data.mi_fraction.isin([.2,.4,1.])]
    keys=["setting","backbone","mi_fraction","method"]
    if data.duplicated(keys+["subject"]).any() or not data.accuracy.between(0,1).all():
        raise ValueError("Duplicate participant or invalid accuracy")
    grid=[(k,b,f,m) for k,fr in [("A",(.2,.4,1.)),("C",(.25,.50,.75,1.))]
          for b in NETWORKS for f in fr for m in METHODS]
    summary=data.groupby(keys).accuracy.agg(["count","mean","std"]).reindex(pd.MultiIndex.from_tuples(grid,names=keys)).reset_index()
    summary["n_expected"]=summary.setting.map({"A":104,"C":31})
    summary["count"]=summary["count"].fillna(0).astype(int)
    summary["complete"]=summary["count"]==summary.n_expected
    summary.loc[~summary.complete,["mean","std"]]=np.nan
    if not preview and not summary.complete.all():
        raise ValueError("Incomplete cohort")
    dest=root/("preview" if preview else "report")
    dest.mkdir(parents=True,exist_ok=True)
    summary.to_csv(dest/"matrix.csv",index=False)
    data.to_csv(dest/"subject_accuracy.csv.gz",index=False)
    if not preview:
        archive_dir=HERE.parent/"AC_EEGNet"
        prior=pd.read_csv(prediction_archive)
        prior=prior.loc[~((prior.setting=="A") & (prior.method=="eegnet_mi_only"))]
        new=pd.DataFrame(rerun_trials,columns=["setting","method","subject","budget","fold","trial_id","truth","prediction","probability_right","seed"])
        dest_eeg=dest/"EEGNet"
        dest_eeg.mkdir(exist_ok=True)
        spec=spec_from_file_location("archived_paired_report",archive_dir/"report.py")
        paired=module_from_spec(spec)
        spec.loader.exec_module(paired)
        combined=pd.concat([prior,new],ignore_index=True)
        combined.to_csv(dest_eeg/"predictions.csv.gz",index=False)
        paired.report(combined,dest_eeg)
    print(summary.groupby("setting").complete.agg(["sum","size"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=HERE/"results")
    p.add_argument("--preview",action="store_true")
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--prediction-archive", type=Path)
    args=p.parse_args()
    if not args.preview and args.prediction_archive is None:
        p.error('formal report requires --prediction-archive')
    report(args.output, args.preview, args.archive, args.prediction_archive)
