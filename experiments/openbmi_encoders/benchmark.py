"""OpenBMI binary MI benchmark. Run from the extracted package directory."""
import argparse
import json
import os
import platform
import warnings
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from scipy.spatial.distance import pdist, cdist
from threadpoolctl import threadpool_limits

from epoch_selection import train_validation_indices, target_selection
from eegmmidb_within.randomness import derive_seed
from bci_data import read_bci, bci_allocation
from bci_kernels import structured_predict
from eegmmidb_within import backbone_choice
from preprocessing import RATE
from classical import Classical
from eegmmidb_within.deep import ChannelStandardizer, build_model, predict_probabilities, train_with_validation, refit_fixed_epochs, fit_predict_deep
from eegmmidb_within.domain_baselines import build_exact_eegnet_with_features, fit_predict_domain_baseline
from openbmi_task.data import load_session, split_target
from openbmi_task.io import digest, digest_file, read_json, save_json, nested_support
from openbmi_task.kernels import task_predict

HERE = Path(__file__).resolve().parent
PEOPLE = tuple(range(1,55))
BCI_PEOPLE = tuple(range(1,10))
BCI_SETTINGS = ("bci2a","bci2a_loso")
OFFSETS = {"finetune":0,"joint":202,"dann":303,"deep_coral":404,"cdan":505,"ea":606,"mi_only":707}
CLASSIC = ("fbcsp_lda","ts_lr","ea_ts_lr","rpa_ts_lr","fbcsp_source","ts_source")
METHODS = ("task",*OFFSETS,"source_only_network",*CLASSIC)


def shared_classical_cell(args, setting, subject, budget):
    """Find the registered EEGNet classical cell in an existing result tree."""
    roots = []
    if args.shared_eegnet_results is not None:
        roots.append(args.shared_eegnet_results)
    roots.append(args.output)
    candidates = []
    for root in roots:
        candidates.extend((
            root/"formal"/setting/"eegnet"/f"S{subject:02d}"/f"budget_{budget}.json",
            root/"formal"/setting/f"S{subject:02d}"/f"budget_{budget}.json",
        ))
    for path in candidates:
        if path.is_file():
            return path
    searched = "\n".join(str(path) for path in candidates)
    raise FileNotFoundError(f"EEGNet cell with shared classical results was not found. Checked:\n{searched}")


def select_backbones(setting, requested=None):
    available = backbone_choice.NAMES
    if requested and any(name not in available for name in requested):
        raise ValueError(f"{setting} supports: {', '.join(available)}")
    return requested or available


def source_sessions(setting, target):
    if setting in ("cross_session","bci2a"):
        return [(target,1)]
    if setting in ("loso","bci2a_loso"):
        cohort = BCI_PEOPLE if setting=="bci2a_loso" else PEOPLE
        return [(i,2) for i in cohort if i!=target]
    raise ValueError(setting)


def read_pair(root, person, session, row):
    name = f"subject_{person:02d}_session_{session}.npz"
    p = root/"prepared"/name
    if digest_file(p)!=row["npz_sha256"]:
        raise ValueError(f"cache hash mismatch for {name}")
    main = load_session(p)
    return main, main["x"]


def source_checkpoint(path,x,y,fit,val,cfg,seed,device):
    if path.exists():
        saved=torch.load(path,map_location="cpu",weights_only=False)
        return saved["weights"],ChannelStandardizer.from_dict(saved["scaler"])
    inner=ChannelStandardizer.fit(x[fit])
    chosen=train_with_validation("eegnet",inner.transform(x[fit]),y[fit],inner.transform(x[val]),y[val],
                                 RATE,cfg,seed,device)
    final=ChannelStandardizer.fit(x)
    weights=refit_fixed_epochs("eegnet",final.transform(x),y,RATE,cfg,seed,device,chosen.epochs)
    tmp=path.with_suffix(".tmp")
    torch.save(dict(weights=weights,scaler=final.to_dict(),epochs=chosen.epochs,
                    validation=val.tolist(),selection=chosen.history),tmp)
    os.replace(tmp,path)
    return weights,final


def task_kernels(state,scaler,source,target,mirror,device):
    model=build_model("eegnet",source.shape[1],source.shape[2],RATE,backbone_choice.class_count(state)).to(device).eval()
    model.load_state_dict(state)
    odd,even=[],[]
    with torch.no_grad():
        for domain in (source,target):
            for start in range(0,len(domain),16):
                batch=domain[start:start+16]
                def extract(v):
                    inp=torch.from_numpy(scaler.transform(v)).to(device)
                    features = model.forward_features(inp)
                    if features.ndim == 4:
                        features = features.squeeze(2)
                    return features.cpu().numpy().astype(np.float64)
                first,second=extract(batch),extract(batch[:,mirror,:])
                odd.append((first-second)/2)
                even.append((first+second)/2)
    odd,even=np.concatenate(odd),np.concatenate(even)
    n=len(source)
    ko=np.zeros((len(odd),len(odd)))
    ke=np.zeros_like(ko)
    for j in range(odd.shape[1]):
        a=np.ascontiguousarray(odd[:,j])
        b=np.ascontiguousarray(even[:,j])
        ds=max(np.median(pdist(a[:n],"sqeuclidean")),1e-8)
        dt=max(np.median(pdist(b[:n],"sqeuclidean")),1e-8)
        for k in range(0,len(a),128):
            v=a[k:k+128]
            same=np.exp(cdist(v,a,"sqeuclidean")/(-2*ds))
            rev=np.exp(cdist(v,-a,"sqeuclidean")/(-2*ds))
            ko[k:k+128]+=(same-rev)/(2*odd.shape[1])
        # Binary invariant score projection is zero. Only support/query even entries
        # enter the residual. Each source diagonal RBF value is exactly one.
        if backbone_choice.class_count(state) > 2:
            ke+=np.exp(cdist(b,b,"sqeuclidean")/(-2*dt))/even.shape[1]
            continue
        ke[n:,n:]+=np.exp(cdist(b[n:],b[n:],"sqeuclidean")/(-2*dt))/even.shape[1]
    ko/=max(np.diag(ko)[:n].mean(),1e-8)
    return {"odd":ko,"even":ke}


def solve_fold(args,sub,setting,rows,cfg,folder,code):
    backbone=backbone_choice.selected.get()
    with_classical=backbone=="eegnet"
    sources=source_sessions(setting,sub)
    if args.smoke and setting in ("loso","bci2a_loso"):
        sources=sources[:2]
    target_key=(sub,2)
    keys=sources+[target_key]
    shared_classical_fingerprints = {}
    if not with_classical:
        shared_classical_fingerprints = {
            str(b): digest_file(shared_classical_cell(args, setting, sub, b))
            for b in cfg["budgets"]
        }
    identity=digest([backbone,cfg,code,setting,sub,keys,args.smoke,
                     [[rows[k]["npz_sha256"],rows[k]["wide_sha256"]] for k in keys],
                     shared_classical_fingerprints])
    manifest=folder/"fold.json"
    if manifest.exists() and read_json(manifest)["identity"]!=identity:
        raise ValueError(f"resume mismatch at {folder}. Choose a fresh output.")
    budgets=cfg["budgets"][:1] if args.smoke else cfg["budgets"]
    def complete(b):
        path=folder/f"budget_{b}.json"
        if not path.exists():
            return False
        result=read_json(path)
        if result["identity"]!=identity or set(result["scores"])!=set(METHODS):
            raise ValueError(f"incompatible cell {path}")
        return True
    source_report = folder/"source_evaluation.json"
    if all(complete(b) for b in budgets) and source_report.is_file():
        return
    bci = setting in BCI_SETTINGS
    read = read_bci if bci else read_pair
    classes = range(4 if bci else 2)
    target,tw=read(args.data,*target_key,rows[target_key])
    ty=target["y"]
    if bci:
        pool,q=bci_allocation(ty,cfg["query_seed"])
    else:
        pool,q=split_target(ty,20,cfg["query_seed"])
    supports=nested_support(ty,pool,budgets,cfg["support_seed"])
    pool_ids=target["ids"]
    reference=read_json(HERE/"reference_splits.json")[f"{setting}/{sub}"]
    if (pool_ids[q].tolist()!=reference["query"] or any(
            pool_ids[s].tolist()!=reference["supports"][b] or np.intersect1d(q,s).size
            for b,s in supports.items())):
        raise ValueError("Trial allocation disagrees with the previous formal experiment")
    if not args.smoke and [list(k) for k in sources]!=reference["source_sessions"]:
        raise ValueError("Source assignment differs from previous formal fold")
    source_trials = 288 if bci else 100
    n=len(sources)*source_trials
    sx=np.empty((n,*target["x"].shape[1:]),np.float32)
    sy=np.empty(n,int)
    for i,key in enumerate(sources):
        main,wide=read(args.data,*key,rows[key])
        if not np.array_equal(main["channels"],target["channels"]):
            raise ValueError("inconsistent montage")
        index=slice(i*source_trials,(i+1)*source_trials)
        sx[index],sy[index]=main["x"],main["y"]
    del main,wide
    seed=cfg["seed"]
    source_fit, val = train_validation_indices(
        np.arange(len(sy)), sy, cfg["validation_fraction"], seed)
    save_json(manifest,dict(identity=identity,setting=setting,subject=sub,backbone=backbone,smoke=args.smoke,
                             source_sessions=sources,source_fit_indices=source_fit.tolist(),source_validation_indices=val,target_session=target_key,
                             query=pool_ids[q],unused=pool_ids[np.setdiff1d(np.arange(len(ty)),np.r_[pool,q])],supports={b:pool_ids[s] for b,s in supports.items()},
                             seed=seed,protocol=cfg,python=platform.python_version(),torch=str(torch.__version__),
                             device=args.device))
    domains=np.repeat([f"S{i:02d}" for i,_ in sources],source_trials)
    classic=Classical(sx,sy,sx,target["x"],tw,domains,seed) if with_classical else None
    del tw
    sx*=np.float32(1e-6)
    tx=target["x"]*np.float32(1e-6)
    dt=cfg["deep_training"]
    state,scaler=source_checkpoint(folder/"source.pt",sx,sy,source_fit,val,dt,seed,args.device)
    probabilities = predict_probabilities("eegnet",state,scaler.transform(tx),RATE,args.device,dt["batch_size"])
    if probabilities.shape != (len(ty),len(classes)) or not np.isfinite(probabilities).all():
        raise ValueError("Invalid source-only probabilities")
    save_json(source_report,dict(identity=identity, ids=pool_ids, y_true=ty, probabilities=probabilities,
              query_ids=pool_ids[q], accuracy_full=float(np.mean(probabilities.argmax(1)==ty)),
              accuracy_query=float(np.mean(probabilities[q].argmax(1)==ty[q])),
              backbone=backbone, eegnet_dropout=backbone_choice.eegnet_dropout.get()))
    bank=task_kernels(state,scaler,sx,tx,target["mirror"],args.device)
    for bi,b in enumerate(budgets):
        if complete(b):
            continue
        s=supports[str(b)]
        y=ty[s]
        pool_per_class = len(pool) // len(classes)
        fraction = b / pool_per_class
        split_seed = derive_seed(cfg["split_seed"], f"S{sub:03d}", 0, bi)
        fit, valid, folds = target_selection(y, fraction, split_seed, cfg)
        inner_ids = [
            dict(fit_ids=pool_ids[s[train]].tolist(), validation_ids=pool_ids[s[validation]].tolist())
            for train, validation in (folds or [(fit, valid)])
        ]
        with warnings.catch_warnings(record=True) as diagnostic:
            warnings.simplefilter("always")
            if with_classical:
                scores=classic.evaluate(s,y,q)
            else:
                classical_cell = shared_classical_cell(args, setting, sub, b)
                shared = read_json(classical_cell)
                if (shared.get("setting") != setting or shared.get("subject") != sub
                        or shared.get("budget") != b
                        or shared["query_ids"] != pool_ids[q].tolist()
                        or shared["support_ids"] != pool_ids[s].tolist()):
                    raise ValueError("Shared classical cell uses a different support/query allocation")
                if not set(CLASSIC) <= set(shared["scores"]):
                    raise ValueError(f"Shared EEGNet cell lacks classical methods: {classical_cell}")
                scores={name:shared["scores"][name] for name in CLASSIC}
        if bci:
            result,gate=structured_predict(bank,n,sy,n+s,y,n+q,[1,0,2,3])
            scores["task"]=result["reakt_complete"]
        else:
            task,gate=task_predict(bank,n,sy,n+s,y,n+q,max_inner=b*b)
            scores["task"]=task[:,1]
        scores["source_only_network"]=2*probabilities[q,1]-1
        logs={"task":gate,"classical_warnings":sorted({str(w.message) for w in diagnostic})}
        for method,offset in OFFSETS.items():
            print(f"{setting} S{sub:02d} {b}/class {method}",flush=True)
            common=(tx[s[fit]],y[fit],tx[s[valid]],y[valid],tx[s],y,tx[q],RATE,cfg,seed+offset,args.device)
            if method in ("mi_only","finetune"):
                pretrained=method=="finetune"
                proba,log=fit_predict_deep("eegnet",*common,initial_state=state if pretrained else None,
                                          source_standardizer=scaler if pretrained else None,
                                          learning_rate=dt["finetune_learning_rate" if pretrained else "learning_rate"],
                                          epoch_selection_folds=folds)
            else:
                name="eegnet_me_joint" if method=="joint" else "eegnet_"+method
                proba,log=fit_predict_domain_baseline(name,sx,sy,*common,
                          initial_state=state if method not in ("joint","ea") else None,
                          source_standardizer=scaler,epoch_selection_folds=folds)
            scores[method]=proba if bci else 2*proba[:,1]-1
            logs[method]=log
        expected_shape = (len(q),4) if bci else (len(q),)
        for method,values in scores.items():
            if np.shape(values)!=expected_shape or not np.isfinite(values).all():
                raise ValueError(f"Invalid predictions {method}: {np.shape(values)} finite={np.isfinite(values).sum()}")
        save_json(folder/f"budget_{b}.json",dict(identity=identity,subject=sub,setting=setting,budget=b,
                 support_ids=pool_ids[s],epoch_selection_folds=inner_ids,query_ids=pool_ids[q],
                 y_true=ty[q],scores=scores,training=logs))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbones",nargs="+",choices=backbone_choice.NAMES)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--shared-eegnet-results",type=Path,
                        help="existing EEGNet results root used to source the six backbone-independent classical MI baselines")
    parser.add_argument("--setting",choices=("cross_session",),default="cross_session")
    parser.add_argument("--subjects",nargs="+",type=int,choices=PEOPLE)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--smoke",action="store_true",help="isolated single-budget, one-epoch engineering run")
    args=parser.parse_args()
    try:
        networks = select_backbones(args.setting, args.backbones)
    except ValueError as exc:
        parser.error(str(exc))
    if any(name != "eegnet" for name in networks) and args.shared_eegnet_results is None and "eegnet" not in networks:
        parser.error("--shared-eegnet-results is required when running additional backbones without EEGNet")
    torch.set_num_threads(args.threads)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Select --device cpu or install CUDA PyTorch.")
    cfg=read_json(HERE/"config.json")
    if args.smoke:
        cfg["deep_training"]["max_epochs"]=1
    args.subjects=args.subjects or list(PEOPLE)
    audit=read_json(args.data/"audit.json")
    rows={(r["subject"],r["session"]):r for r in audit["sessions"]}
    if not args.smoke and len(rows)!=108:
        raise ValueError("expected 54 participants with two sessions")
    code=digest({p.relative_to(HERE).as_posix():digest_file(p)
                 for p in [*sorted(HERE.rglob("*.py")),HERE/"reference_splits.json"]})
    settings=(args.setting,)
    with threadpool_limits(limits=args.threads):
        for setting in settings:
            backbone_choice.eegnet_dropout.set(0.25 if setting in ("loso","bci2a_loso") else 0.5)
            for name in networks:
                backbone_choice.selected.set(name)
                for sub in args.subjects:
                    base=args.output/("smoke" if args.smoke else "formal")/setting/f"S{sub:02d}"
                    base=base.parent/name/base.name
                    base.mkdir(parents=True,exist_ok=True)
                    with FileLock(str(base/"fold.lock"),timeout=0):
                        solve_fold(args,sub,setting,rows,cfg,base,code)


if __name__=="__main__":
    main()
