"""Fill only the experiment A MI-only rows under the 150-epoch protocol using the archived trainer."""
import argparse
import gzip
import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
from filelock import FileLock

HERE = Path(__file__).resolve().parent
BONES = ("eegnet", "eegconformer", "msvtnet")
BUDGETS_BY_BONE = {"eegnet": (20, 40, 100, 60, 80), "eegconformer": (20, 40, 100), "msvtnet": (20, 40, 100)}
LEGACY_CODE = "72da20efae917212ea539f6b96847e6f4905860692d121bacec67b610679cb0e"
BUDGETS = (20, 40, 100)
SPLITS = json.loads(gzip.decompress((HERE / "training_splits.json.gz").read_bytes()))
CAT = json.loads((HERE.parent / "ABC_classical/protocol.json").read_bytes())["A"]


extra_splits = json.loads(gzip.decompress((HERE/"eegnet_extra_splits.json.gz").read_bytes()))
for subject, additions in extra_splits.items():
    for plan, additional in zip(SPLITS[subject], additions, strict=True):
        plan["cal"].update(additional)


def fingerprint():
    files = sorted((HERE/"eegmmidb_within").glob("*.py")) + [
        HERE/"train_missing.py", HERE/"training.json", HERE/"training_splits.json.gz", HERE/"eegnet_extra_splits.json.gz"]
    h = hashlib.sha256()
    for path in files:
        h.update(path.read_bytes())
    return h.hexdigest()


def path_for(root, person, bone, budget, fold):
    return root / person / bone / f"budget_{budget}_fold_{fold}.json"


def validate(cell, person, bone, budget, fold, stamp):
    entry = CAT[person]
    plan = SPLITS[person][fold]
    query = plan["query"]
    saved_stamp = dict(cell["identity"])
    if bone in ("eegconformer","msvtnet") and saved_stamp.get("code") == LEGACY_CODE:
        saved_stamp["code"] = stamp["code"]
    if (saved_stamp != stamp or cell["key"] != [person,bone,budget,fold]
            or cell["support_ids"] != [entry["ids"][i] for i in plan["cal"][str(budget)]["selected"]]
            or cell["query_ids"] != [entry["ids"][i] for i in query]
            or cell["truth"] != [entry["labels"][i] for i in query]):
        raise ValueError(f"Different protocol or trial split: {person} {bone} {budget} {fold}")
    prob = np.asarray(cell["probability"])
    if (prob.shape != (len(query),2) or not np.isfinite(prob).all() or (prob<0).any()
            or not np.allclose(prob.sum(1),1,atol=1e-5)):
        raise ValueError("Invalid probability")


def run(args):
    import torch
    from eegmmidb_within.data import load_trials
    from eegmmidb_within.modern_backbone_transfer import fit_predict_modern
    from eegmmidb_within.randomness import derive_seed
    if version("braindecode") != "1.5.0":
        raise RuntimeError("Install braindecode==1.5.0 as used by the archived modern backbones")
    torch.set_num_threads(1)
    cfg = json.loads((HERE/"training.json").read_bytes())
    cfg["data_root"] = str(args.data)
    os.environ.setdefault("EEGMMIDB_DISABLE_NUMBA","0")
    stamp = dict(code=fingerprint(),python=platform.python_version(),smoke=args.smoke,
                 runtime={p:version(p) for p in ("torch","numpy","mne","braindecode","scikit-learn","scipy")})
    root = args.output / ("smoke" if args.smoke else "formal")
    if args.smoke:
        cfg["deep_training"].update(max_epochs=2,patience=1)
    for person in args.subjects or (["S001"] if args.smoke else sorted(CAT)):
        for file,sha in CAT[person]["files"].items():
            if file.startswith("MI/") and hashlib.sha256((args.data/file).read_bytes()).hexdigest()!=sha:
                raise ValueError(f"Data checksum mismatch: {file}")
        mi=load_trials(cfg,person,"MI")
        if mi.trial_ids.tolist()!=CAT[person]["ids"] or mi.y.tolist()!=CAT[person]["labels"]:
            raise ValueError(f"Unexpected trial order {person}")
        for bone in args.backbones:
            for slot,budget in enumerate(BUDGETS_BY_BONE[bone]):
                for fold in SPLITS[person]:
                    i=fold["fold"]
                    if args.smoke and (i or slot):
                        continue
                    path=path_for(root,person,bone,budget,i)
                    path.parent.mkdir(parents=True,exist_ok=True)
                    with FileLock(str(path)+".lock"):
                        if path.exists():
                            validate(json.loads(path.read_bytes()),person,bone,budget,i,stamp)
                            continue
                        c=fold["cal"][str(budget)]
                        sel,fit,val=(np.asarray(c[k]) for k in ("selected","fit","validation"))
                        query=fold["query"]
                        inner=None
                        if c["epoch_selection"]["mode"]=="stratified_kfold":
                            positions={int(g):j for j,g in enumerate(sel)}
                            inner=[tuple(np.array([positions[v] for v in row[k]]) for k in ("fit","validation"))
                                   for row in c["epoch_selection"]["folds"]]
                        seed=derive_seed(cfg["split_seed"],person,i,slot)
                        probs,training=fit_predict_modern(bone+"_mi_only",None,None,mi.x[fit],mi.y[fit],
                            mi.x[val],mi.y[val],mi.x[sel],mi.y[sel],mi.x[query],mi.sfreq,cfg,seed,args.device,
                            epoch_selection_folds=inner)
                        cell=dict(identity=stamp,key=[person,bone,budget,i],seed=seed,training=training,
                                  support_ids=mi.trial_ids[sel].tolist(),query_ids=mi.trial_ids[query].tolist(),
                                  truth=mi.y[query].tolist(),probability=np.asarray(probs).tolist())
                        validate(cell,person,bone,budget,i,stamp)
                        tmp=path.with_suffix(".tmp")
                        tmp.write_text(json.dumps(cell,allow_nan=False))
                        tmp.replace(path)
                        print(person,bone,budget,i,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--output",type=Path,default=HERE/"results")
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--subjects",choices=sorted(CAT),nargs="+")
    p.add_argument("--backbones",choices=BONES,nargs="+",default=BONES)
    p.add_argument("--smoke",action="store_true")
    run(p.parse_args())
